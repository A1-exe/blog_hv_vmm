//! Single-core NPT Copy-on-Write (CoW) snapshot and fast-reset fuzzing engine.
//!
//! Implements Phase 4 of `docs/GUEST_OS_IMPLEMENTATION.md`:
//! - Zero-copy snapshot capture by saving `Vmcb`, `GuestRegisters`, `XSaveArea`,
//!   and baseline `TSC`, then write-protecting guest NPT leaf pages.
//! - On-demand huge-page splitting (`1 GiB -> 2 MiB -> 4 KiB`) and 4 KiB CoW
//!   remapping on write `#NPF` exits using a pre-allocated `ScratchFramePool`.
//! - Microsecond-scale resets that revert dirty NPT entries back to read-only
//!   golden frames, return scratch frames to the pool, flush guest ASID TLB,
//!   restore CPU/FPU/SSE/AVX state, and recompute `vmcb.control.tsc_offset`.
//! - Optional fuzz-isolation mode with `IOIO_PROT` hardware I/O bailout and
//!   CoW-safe mutated input injection into guest virtual memory.

use x86_64::PhysAddr;

use super::paging::{
    NPT_RO_FLAGS, NPT_RW_FLAGS, PAGE_SIZE_4K, PagingError, lookup_page, remap_4k,
    translate_gva_to_gpa, write_protect_all_leaves,
};
use super::vmcb::{GuestRegisters, Vmcb, XSaveArea, intercept1, npf_info1};
use crate::utils::{PhysMemory, ScratchFramePool, copy_frame};

/// Hypercall protocol magic prefix (`"BLOGHV\0\0"` in big-endian ASCII).
pub const HYPERCALL_MAGIC_MASK: u64 = 0xFFFF_FFFF_FFFF_0000;
pub const HYPERCALL_MAGIC: u64 = 0x424C_4F47_4856_0000;
/// `HC_PING` return magic (`"BLOGHVOK"`).
pub const HYPERCALL_PING_REPLY: u64 = 0x424C_4F47_4856_4F4B;

/// Hypercall operation codes carried in the low 16 bits of `RAX`.
pub mod hypercall {
    /// Query hypervisor presence and feature flags.
    pub const PING: u16 = 0x0001;
    /// Capture a single-core snapshot at the instruction following `VMMCALL`.
    /// Returns `0` on initial capture, or `reset_count` (`1, 2, ...`) upon restore.
    pub const SNAPSHOT_CAPTURE: u16 = 0x0002;
    /// Restore the active snapshot, rewinding guest CPU + RAM + FPU + TSC.
    pub const SNAPSHOT_RESTORE: u16 = 0x0003;
    /// Query snapshot engine statistics in `RAX..RSI`.
    pub const SNAPSHOT_STATS: u16 = 0x0004;
    /// Exit snapshot mode and restore normal writable guest execution.
    pub const SNAPSHOT_RELEASE: u16 = 0x0005;
    /// Enter fuzz-isolation mode (`IOIO_PROT` bailout) and capture snapshot.
    pub const FUZZ_START: u16 = 0x0006;
    /// Finish one fuzz iteration (restores snapshot if iterations remain).
    pub const FUZZ_DONE: u16 = 0x0007;
    /// Emit a single debug byte (`RDI as u8`) to the hypervisor serial console.
    pub const LOG_CHAR: u16 = 0x0008;
}

/// Decode a `VMMCALL` `RAX` value into a `BLOGHV` hypercall opcode, if it matches.
#[inline]
pub const fn decode_hypercall(rax: u64) -> Option<u16> {
    if (rax & HYPERCALL_MAGIC_MASK) == HYPERCALL_MAGIC {
        Some((rax & 0xFFFF) as u16)
    } else {
        None
    }
}

/// Record of one guest 4 KiB page dirtied via Copy-on-Write since capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyPage {
    /// 4 KiB-aligned guest physical address.
    pub gpa: u64,
    /// Original golden host physical frame address.
    pub original_hpa: PhysAddr,
    /// Writable scratch host physical frame currently mapped for `gpa`.
    pub scratch_hpa: PhysAddr,
}

impl DirtyPage {
    const EMPTY: Self = Self {
        gpa: 0,
        original_hpa: PhysAddr::zero(),
        scratch_hpa: PhysAddr::zero(),
    };
}

/// Runtime telemetry collected by `SnapshotEngine`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotStats {
    /// Number of snapshots captured.
    pub captures: u64,
    /// Number of snapshot restores executed.
    pub resets: u64,
    /// Number of 4 KiB `#NPF` Copy-on-Write faults serviced.
    pub cow_faults: u64,
    /// Number of intermediate NPT table frames allocated while splitting huge pages.
    pub huge_page_splits: u64,
    /// Number of fuzz iterations aborted due to unexpected I/O or unmapped MMIO.
    pub io_bailouts: u64,
    /// Highest dirty-page count observed in any single run.
    pub peak_dirty_pages: usize,
    /// Number of NPT leaf entries write-protected during the latest capture.
    pub protected_leaves: usize,
}

/// Errors produced by `SnapshotEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotError {
    /// No snapshot has been captured yet.
    NoActiveSnapshot,
    /// Nested Paging (`NP_ENABLE = 1`) is required for CoW snapshotting.
    NptRequired,
    /// Pre-allocated scratch frame pool ran out of 4 KiB frames.
    ScratchPoolExhausted,
    /// Dirty-page tracking table reached `MAX_DIRTY`.
    DirtyListFull,
    /// Guest `#NPF` was not a present write fault (e.g., unmapped MMIO or protected hypervisor RAM).
    NonCowFault { exit_info_1: u64, gpa: u64 },
    /// Failed to translate a guest virtual address during input injection.
    TranslationFailed { gva: u64 },
    /// Underlying NPT manipulation error.
    Paging(PagingError),
}

impl From<PagingError> for SnapshotError {
    fn from(err: PagingError) -> Self {
        Self::Paging(err)
    }
}

/// Pages that may stay writable from one fuzz run to the next. Every run of a target writes
/// to much the same pages, and the CPU counts each guest page table it walks as written. To
/// copy such a page back costs far less than another copy-on-write fault.
const MAX_KEPT: usize = 128;
/// Runs after which the kept pages start from nothing again. Without this, pages from one
/// unusual run would cost time in every later run.
const KEPT_RUNS: u64 = 256;

/// Single-core NPT Copy-on-Write snapshot and reset engine.
pub struct SnapshotEngine<const MAX_DIRTY: usize, const POOL_CAP: usize> {
    active: bool,
    fuzz_mode: bool,
    preserve_rax_on_restore: bool,
    /// Leave pages writable across resets. Only a snapshot with private scratch frames
    /// and fixed golden RAM allows this.
    keep_pages: bool,
    saved_vmcb: Vmcb,
    saved_regs: GuestRegisters,
    saved_xsave: XSaveArea,
    baseline_tsc: u64,
    saved_tsc_offset: u64,
    saved_intercept_misc1: u32,
    dirty: [DirtyPage; MAX_DIRTY],
    dirty_len: usize,
    scratch_pool: ScratchFramePool<POOL_CAP>,
    /// First of `MAX_DIRTY` contiguous frames. Frame `i` holds the content that
    /// `dirty[i]` had when the guest first wrote to it.
    pristine_base: Option<PhysAddr>,
    stats: SnapshotStats,
}

impl<const MAX_DIRTY: usize, const POOL_CAP: usize> SnapshotEngine<MAX_DIRTY, POOL_CAP> {
    /// Construct a new inactive snapshot engine owning `scratch_pool`.
    pub fn new(scratch_pool: ScratchFramePool<POOL_CAP>) -> Self {
        Self {
            active: false,
            fuzz_mode: false,
            preserve_rax_on_restore: false,
            keep_pages: false,
            // SAFETY: `Vmcb` is plain-old-data (`#[repr(C)]` integers/arrays).
            saved_vmcb: unsafe { core::mem::zeroed() },
            saved_regs: GuestRegisters::default(),
            saved_xsave: XSaveArea::new_initial(),
            baseline_tsc: 0,
            saved_tsc_offset: 0,
            saved_intercept_misc1: 0,
            dirty: [DirtyPage::EMPTY; MAX_DIRTY],
            dirty_len: 0,
            scratch_pool,
            pristine_base: None,
            stats: SnapshotStats::default(),
        }
    }

    /// Keep the original content of each dirty page in `MAX_DIRTY` frames at `base`.
    ///
    /// A live guest needs this. Devices keep writing to the original frames during a
    /// snapshot, and a release must not overwrite their data with the guest's copy.
    pub fn keep_pristine_copies(&mut self, base: PhysAddr) {
        self.pristine_base = Some(base);
    }

    fn pristine_frame(&self, index: usize) -> Option<PhysAddr> {
        self.pristine_base.map(|base| base + index as u64 * PAGE_SIZE_4K)
    }

    /// Initialize a `SnapshotEngine` in place at `dst` without creating large
    /// temporary copies on small kernel/UEFI stacks.
    ///
    /// # Safety
    /// `dst` must point to valid, properly aligned, writable storage for `Self`.
    pub unsafe fn init_in_place(dst: *mut Self, scratch_pool: ScratchFramePool<POOL_CAP>) {
        unsafe {
            core::ptr::write_bytes(dst as *mut u8, 0, core::mem::size_of::<Self>());
            core::ptr::addr_of_mut!((*dst).saved_xsave).write(XSaveArea::new_initial());
            core::ptr::addr_of_mut!((*dst).scratch_pool).write(scratch_pool);
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn is_fuzz_mode(&self) -> bool {
        self.fuzz_mode
    }

    pub fn stats(&self) -> SnapshotStats {
        self.stats
    }

    pub fn dirty_count(&self) -> usize {
        self.dirty_len
    }

    pub fn dirty_pages(&self) -> &[DirtyPage] {
        &self.dirty[..self.dirty_len]
    }

    pub fn scratch_available(&self) -> usize {
        self.scratch_pool.available()
    }

    /// Capture a live single-core snapshot of `vmcb`, `regs`, `xsave`, and NPT.
    ///
    /// Caller must advance `vmcb.save.rip` past the trigger instruction (such as
    /// `VMMCALL`) *before* calling `capture` so restores resume directly after
    /// the capture call.
    pub fn capture(
        &mut self,
        vmcb: &mut Vmcb,
        regs: &GuestRegisters,
        xsave: &XSaveArea,
        npt_root: PhysAddr,
        mem: &impl PhysMemory,
        current_tsc: u64,
        flush_by_asid: bool,
    ) -> Result<usize, SnapshotError> {
        // The new snapshot replaces an active one, so keep the guest's current memory.
        if self.active {
            self.commit_dirty_pages(mem, npt_root)?;
        }

        // Write-protect every present leaf in the guest's NPT.
        let protected = write_protect_all_leaves(mem, npt_root);

        // Flush guest ASID TLB immediately so cached writable translations cannot
        // bypass `#NPF` Copy-on-Write after capture!
        vmcb.control.tlb_control = if flush_by_asid { 3 } else { 1 };
        vmcb.control.vmcb_clean = 0;

        self.saved_vmcb = *vmcb;
        self.saved_regs = *regs;
        self.saved_xsave = *xsave;
        self.baseline_tsc = current_tsc;
        self.saved_tsc_offset = vmcb.control.tsc_offset;
        self.saved_intercept_misc1 = vmcb.control.intercept_misc1;
        self.active = true;
        // `enable_fuzz_isolation` turns it on again for a fuzz snapshot.
        self.fuzz_mode = false;
        self.preserve_rax_on_restore = false;
        self.keep_pages = false;
        // Guests read the reset count from RAX, so it restarts with each snapshot.
        self.stats = SnapshotStats {
            captures: self.stats.captures + 1,
            protected_leaves: protected,
            ..SnapshotStats::default()
        };

        Ok(protected)
    }

    /// Arm the snapshot engine directly from an immutable static snapshot whose
    /// private NPT is already mapped read-only to shared golden physical frames.
    ///
    /// Preserves the exact original `RAX` register across resets (unlike live
    /// `VMMCALL(SNAPSHOT_CAPTURE)` which returns the reset counter in `RAX`).
    pub fn arm_static(
        &mut self,
        vmcb: &mut Vmcb,
        regs: &GuestRegisters,
        xsave: &XSaveArea,
        iopm_pa: PhysAddr,
        protected_leaves: usize,
        current_tsc: u64,
        flush_by_asid: bool,
    ) {
        vmcb.control.iopm_base_pa = iopm_pa.as_u64();
        vmcb.control.intercept_misc1 |= intercept1::IOIO_PROT;
        vmcb.control.tlb_control = if flush_by_asid { 3 } else { 1 };
        vmcb.control.vmcb_clean = 0;

        self.saved_vmcb = *vmcb;
        self.saved_regs = *regs;
        self.saved_xsave = *xsave;
        self.baseline_tsc = current_tsc;
        self.saved_tsc_offset = vmcb.control.tsc_offset;
        self.saved_intercept_misc1 = vmcb.control.intercept_misc1;
        self.active = true;
        self.fuzz_mode = true;
        self.preserve_rax_on_restore = true;
        self.keep_pages = true;
        self.dirty_len = 0;
        self.stats.captures += 1;
        self.stats.protected_leaves = protected_leaves;
    }

    /// Enable fuzz-isolation mode by activating `IOIO_PROT` with an all-intercept
    /// `IOPM` so any hardware port access triggers an immediate bailout + reset.
    pub fn enable_fuzz_isolation(&mut self, vmcb: &mut Vmcb, iopm_pa: PhysAddr) {
        self.fuzz_mode = true;
        vmcb.control.iopm_base_pa = iopm_pa.as_u64();
        vmcb.control.intercept_misc1 |= intercept1::IOIO_PROT;
        self.saved_vmcb.control.iopm_base_pa = iopm_pa.as_u64();
        self.saved_vmcb.control.intercept_misc1 |= intercept1::IOIO_PROT;
    }

    /// Record an I/O bailout during fuzz mode and immediately restore the snapshot.
    pub fn handle_io_bailout(
        &mut self,
        vmcb: &mut Vmcb,
        regs: &mut GuestRegisters,
        xsave: &mut XSaveArea,
        npt_root: PhysAddr,
        mem: &impl PhysMemory,
        current_tsc: u64,
        flush_by_asid: bool,
    ) -> Result<u64, SnapshotError> {
        self.stats.io_bailouts += 1;
        self.restore(vmcb, regs, xsave, npt_root, mem, current_tsc, flush_by_asid)
    }

    /// Ensure the 4 KiB page containing `gpa` has a writable CoW scratch frame
    /// mapped in `npt_root`. Returns the writable host physical frame address.
    ///
    /// If `gpa` is already writable (already CoW'd in this run), returns its
    /// existing writable frame without allocating a second scratch frame.
    pub fn ensure_cow_writable(
        &mut self,
        mem: &mut impl PhysMemory,
        npt_root: PhysAddr,
        gpa: u64,
    ) -> Result<PhysAddr, SnapshotError> {
        if !self.active {
            return Err(SnapshotError::NoActiveSnapshot);
        }

        let gpa_page = gpa & !(PAGE_SIZE_4K - 1);
        let lookup = lookup_page(mem, npt_root, gpa_page).ok_or(SnapshotError::NonCowFault {
            exit_info_1: 0,
            gpa: gpa_page,
        })?;

        // Already writable (e.g., previously CoW'd during this iteration).
        if (lookup.entry & super::paging::PTE_WRITABLE) != 0 {
            return Ok(PhysAddr::new(lookup.phys_addr.as_u64() & !(PAGE_SIZE_4K - 1)));
        }

        if self.dirty_len >= MAX_DIRTY {
            return Err(SnapshotError::DirtyListFull);
        }
        let scratch_hpa = self
            .scratch_pool
            .pop()
            .ok_or(SnapshotError::ScratchPoolExhausted)?;

        let original_hpa = PhysAddr::new(lookup.phys_addr.as_u64() & !(PAGE_SIZE_4K - 1));

        // Copy the 4 KiB golden page into the scratch frame before exposing it.
        // SAFETY: Both frames are valid 4 KiB physical pages and distinct.
        // Both copies must come from one read, because a device may write in between.
        unsafe {
            match self.pristine_frame(self.dirty_len) {
                Some(pristine) => {
                    copy_frame(mem, pristine, original_hpa);
                    copy_frame(mem, scratch_hpa, pristine);
                }
                None => copy_frame(mem, scratch_hpa, original_hpa),
            }
        }

        // Split any enclosing 1 GiB / 2 MiB huge page and remap this single 4 KiB
        // leaf to `(scratch_hpa, RW)` while keeping all sibling pages read-only.
        let mut splits = 0u64;
        let remap_result = remap_4k(
            mem,
            npt_root,
            gpa_page,
            scratch_hpa,
            NPT_RW_FLAGS,
            NPT_RW_FLAGS,
            |_| splits += 1,
        );

        match remap_result {
            Ok(prev_hpa) => {
                debug_assert_eq!(prev_hpa, original_hpa);
                self.dirty[self.dirty_len] = DirtyPage {
                    gpa: gpa_page,
                    original_hpa,
                    scratch_hpa,
                };
                self.dirty_len += 1;
                self.stats.cow_faults += 1;
                self.stats.huge_page_splits += splits;
                if self.dirty_len > self.stats.peak_dirty_pages {
                    self.stats.peak_dirty_pages = self.dirty_len;
                }
                Ok(scratch_hpa)
            }
            Err(err) => {
                let _ = self.scratch_pool.push(scratch_hpa);
                Err(SnapshotError::Paging(err))
            }
        }
    }

    /// Service a guest `#NPF` (`exit_code::NPF = 0x400`) Copy-on-Write fault.
    ///
    /// Handles both final-translation writes (`NPF_FINAL_TRANSLATION`) and
    /// guest page-table walk writes (`NPF_PAGE_TABLE_WALK`, where hardware sets
    /// `Accessed`/`Dirty` bits in a write-protected guest PTE).
    ///
    /// Caller does NOT advance `RIP` on success so the guest retries the
    /// faulting memory access against the newly mapped writable scratch frame.
    pub fn handle_npf_cow(
        &mut self,
        mem: &mut impl PhysMemory,
        npt_root: PhysAddr,
        exit_info_1: u64,
        faulting_gpa: u64,
    ) -> Result<PhysAddr, SnapshotError> {
        if !self.active {
            return Err(SnapshotError::NoActiveSnapshot);
        }

        let is_present = (exit_info_1 & npf_info1::PRESENT) != 0;
        let is_write = (exit_info_1 & npf_info1::WRITE) != 0;
        if !is_present || !is_write {
            return Err(SnapshotError::NonCowFault {
                exit_info_1,
                gpa: faulting_gpa,
            });
        }

        self.ensure_cow_writable(mem, npt_root, faulting_gpa)
    }

    /// Inject mutated fuzz input bytes into a guest virtual buffer without
    /// modifying the underlying golden snapshot frames (CoW-safe).
    pub fn inject_guest_bytes(
        &mut self,
        mem: &mut impl PhysMemory,
        guest_cr3: u64,
        npt_root: PhysAddr,
        target_gva: u64,
        data: &[u8],
    ) -> Result<(), SnapshotError> {
        let mut offset = 0usize;
        while offset < data.len() {
            let cur_gva = target_gva.wrapping_add(offset as u64);
            let gpa = translate_gva_to_gpa(mem, guest_cr3, Some(npt_root), cur_gva)
                .ok_or(SnapshotError::TranslationFailed { gva: cur_gva })?;

            let page_off = (gpa & (PAGE_SIZE_4K - 1)) as usize;
            let chunk_len = (data.len() - offset).min((PAGE_SIZE_4K as usize) - page_off);

            let writable_hpa = self.ensure_cow_writable(mem, npt_root, gpa)?;
            let dst_va = mem.phys_to_virt(PhysAddr::new(writable_hpa.as_u64() + page_off as u64));
            unsafe {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr().add(offset),
                    dst_va.as_mut_ptr::<u8>(),
                    chunk_len,
                );
            }
            offset += chunk_len;
        }
        Ok(())
    }

    /// Restore all dirty pages back to their original read-only golden frames,
    /// return scratch frames to the pool, flush guest ASID TLB, restore
    /// `Vmcb`/`GuestRegisters`/`XSaveArea`, and recompute `tsc_offset`.
    ///
    /// Sets `vmcb.save.rax` to the new reset count (`1, 2, ...`) so the guest
    /// can distinguish a restored iteration from the initial capture (`0`).
    pub fn restore(
        &mut self,
        vmcb: &mut Vmcb,
        regs: &mut GuestRegisters,
        xsave: &mut XSaveArea,
        npt_root: PhysAddr,
        mem: &impl PhysMemory,
        current_tsc: u64,
        flush_by_asid: bool,
    ) -> Result<u64, SnapshotError> {
        if !self.active {
            return Err(SnapshotError::NoActiveSnapshot);
        }

        let keep = if self.keep_pages && (self.stats.resets + 1) % KEPT_RUNS != 0 {
            self.dirty_len.min(MAX_KEPT)
        } else {
            0
        };
        for entry in &self.dirty[..keep] {
            // SAFETY: both are valid, distinct frames, and the guest does not run.
            unsafe { copy_frame(mem, entry.scratch_hpa, entry.original_hpa) };
        }
        // Revert every other dirty 4 KiB entry back to `(original_hpa, read-only)`.
        for i in keep..self.dirty_len {
            let entry = self.dirty[i];
            restore_ro_4k_entry(mem, npt_root, entry.gpa, entry.original_hpa)?;
            let _ = self.scratch_pool.push(entry.scratch_hpa);
        }
        self.dirty_len = keep;

        // Restore CPU + VMCB + FPU/SSE/AVX state.
        *vmcb = self.saved_vmcb;
        *regs = self.saved_regs;
        *xsave = self.saved_xsave;

        // Recompute tsc_offset so guest RDTSC restarts at the exact snapshot timestamp:
        //   current_tsc + new_tsc_offset == baseline_tsc + saved_tsc_offset
        let snapshot_guest_tsc = self.baseline_tsc.wrapping_add(self.saved_tsc_offset);
        vmcb.control.tsc_offset = snapshot_guest_tsc.wrapping_sub(current_tsc);

        // Flush guest ASID TLB (3 = FlushByAsid, 1 = flush all).
        vmcb.control.tlb_control = if flush_by_asid { 3 } else { 1 };
        vmcb.control.vmcb_clean = 0;

        self.stats.resets += 1;
        if !self.preserve_rax_on_restore {
            vmcb.save.rax = self.stats.resets;
        }

        Ok(self.stats.resets)
    }

    /// Count the pages that a reset left writable and that differ from golden RAM. Call
    /// this between two runs. Anything but 0 means that a run can see an earlier one.
    pub fn stale_pages(&self, mem: &impl PhysMemory) -> usize {
        let frame = |pa| unsafe { crate::utils::phys_as_ref::<[u64; 512]>(mem, pa) };
        let pages = self.dirty_pages().iter();
        pages.filter(|page| frame(page.scratch_hpa) != frame(page.original_hpa)).count()
    }

    /// Release snapshot mode and restore normal writable permissions on the
    /// guest's NPT, committing any dirty CoW scratch pages back to their
    /// original physical frames so a live guest OS continues without state loss.
    pub fn release(
        &mut self,
        vmcb: &mut Vmcb,
        npt_root: PhysAddr,
        mem: &impl PhysMemory,
        flush_by_asid: bool,
    ) -> Result<(), SnapshotError> {
        if !self.active {
            return Ok(());
        }
        self.commit_dirty_pages(mem, npt_root)?;
        make_all_leaves_writable(mem, npt_root);
        vmcb.control.intercept_misc1 = self.saved_intercept_misc1;
        vmcb.control.tlb_control = if flush_by_asid { 3 } else { 1 };
        vmcb.control.vmcb_clean = 0;
        self.active = false;
        self.fuzz_mode = false;
        Ok(())
    }

    fn commit_dirty_pages(
        &mut self,
        mem: &impl PhysMemory,
        npt_root: PhysAddr,
    ) -> Result<(), SnapshotError> {
        for i in 0..self.dirty_len {
            let entry = self.dirty[i];
            // Copy the guest's changes back into the original frame before restoring
            // the identity mapping and reclaiming the scratch frame.
            unsafe {
                match self.pristine_frame(i) {
                    Some(pristine) => {
                        merge_changes(mem, entry.original_hpa, pristine, entry.scratch_hpa)
                    }
                    None => copy_frame(mem, entry.original_hpa, entry.scratch_hpa),
                }
            }
            restore_ro_4k_entry(mem, npt_root, entry.gpa, entry.original_hpa)?;
            let _ = self.scratch_pool.push(entry.scratch_hpa);
        }
        self.dirty_len = 0;
        Ok(())
    }
}

/// Write to `target` the bytes that differ between `before` and `after`.
///
/// # Safety
/// All three must be distinct, valid 4 KiB frames.
unsafe fn merge_changes(mem: &impl PhysMemory, target: PhysAddr, before: PhysAddr, after: PhysAddr) {
    let frame = |pa| mem.phys_to_virt(pa).as_mut_ptr::<u8>();
    let (target, before, after) = (frame(target), frame(before), frame(after));
    for i in 0..PAGE_SIZE_4K as usize {
        unsafe {
            let byte = after.add(i).read();
            if byte != before.add(i).read() {
                // A device may write to the neighbouring bytes at the same time.
                target.add(i).write_volatile(byte);
            }
        }
    }
}

/// Fast-path restore of an already-4 KiB NPT leaf back to `(original_hpa, RO)`
/// without needing `&mut PhysMemory` (since the PT frame already exists).
fn restore_ro_4k_entry(
    mem: &impl PhysMemory,
    npt_root: PhysAddr,
    gpa: u64,
    original_hpa: PhysAddr,
) -> Result<(), PagingError> {
    use super::paging::{PTE_HUGE, PTE_PRESENT, RawPageTable};
    use crate::utils::{phys_as_mut, phys_as_ref};

    const ADDR_MASK_4K: u64 = 0x000F_FFFF_FFFF_F000;

    let pml4_e =
        unsafe { phys_as_ref::<RawPageTable>(mem, npt_root).entries[((gpa >> 39) & 0x1FF) as usize] };
    if (pml4_e & PTE_PRESENT) == 0 {
        return Err(PagingError::NotMapped);
    }
    let pdpt_pa = PhysAddr::new(pml4_e & ADDR_MASK_4K);
    let pdpt_e =
        unsafe { phys_as_ref::<RawPageTable>(mem, pdpt_pa).entries[((gpa >> 30) & 0x1FF) as usize] };
    if (pdpt_e & PTE_PRESENT) == 0 || (pdpt_e & PTE_HUGE) != 0 {
        return Err(PagingError::NotMapped);
    }
    let pd_pa = PhysAddr::new(pdpt_e & ADDR_MASK_4K);
    let pd_e =
        unsafe { phys_as_ref::<RawPageTable>(mem, pd_pa).entries[((gpa >> 21) & 0x1FF) as usize] };
    if (pd_e & PTE_PRESENT) == 0 || (pd_e & PTE_HUGE) != 0 {
        return Err(PagingError::NotMapped);
    }
    let pt_pa = PhysAddr::new(pd_e & ADDR_MASK_4K);
    let pt_i = ((gpa >> 12) & 0x1FF) as usize;
    unsafe {
        phys_as_mut::<RawPageTable>(mem, pt_pa).entries[pt_i] =
            (original_hpa.as_u64() & ADDR_MASK_4K) | NPT_RO_FLAGS;
    }
    Ok(())
}

/// Re-enable `PTE_WRITABLE` on all present leaf pages in `pml4_pa`.
fn make_all_leaves_writable(mem: &impl PhysMemory, pml4_pa: PhysAddr) {
    use super::paging::{PTE_HUGE, PTE_PRESENT, PTE_WRITABLE, RawPageTable};
    use crate::utils::{phys_as_mut, phys_as_ref};

    const ADDR_MASK_4K: u64 = 0x000F_FFFF_FFFF_F000;

    let pml4 = unsafe { phys_as_ref::<RawPageTable>(mem, pml4_pa) };
    for &pml4_e in &pml4.entries {
        if (pml4_e & PTE_PRESENT) == 0 {
            continue;
        }
        let pdpt = unsafe { phys_as_mut::<RawPageTable>(mem, PhysAddr::new(pml4_e & ADDR_MASK_4K)) };
        for pdpt_e in &mut pdpt.entries {
            if (*pdpt_e & PTE_PRESENT) == 0 {
                continue;
            }
            if (*pdpt_e & PTE_HUGE) != 0 {
                *pdpt_e |= PTE_WRITABLE;
                continue;
            }
            let pd =
                unsafe { phys_as_mut::<RawPageTable>(mem, PhysAddr::new(*pdpt_e & ADDR_MASK_4K)) };
            for pd_e in &mut pd.entries {
                if (*pd_e & PTE_PRESENT) == 0 {
                    continue;
                }
                if (*pd_e & PTE_HUGE) != 0 {
                    *pd_e |= PTE_WRITABLE;
                    continue;
                }
                let pt =
                    unsafe { phys_as_mut::<RawPageTable>(mem, PhysAddr::new(*pd_e & ADDR_MASK_4K)) };
                for pt_e in &mut pt.entries {
                    if (*pt_e & PTE_PRESENT) != 0 {
                        *pt_e |= PTE_WRITABLE;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svm::paging::{PAGE_SIZE_2M, PTE_PRESENT, PTE_USER, PTE_WRITABLE, identity_map_range, map_4k};
    use crate::utils::{phys_as_mut, phys_as_ref};
    use x86_64::VirtAddr;

    #[repr(C, align(4096))]
    struct MockRam([[u8; 4096]; 128]);

    struct MockPhysMemory {
        ram: MockRam,
        next_frame: usize,
    }

    impl MockPhysMemory {
        fn new() -> Self {
            Self {
                ram: MockRam([[0; 4096]; 128]),
                next_frame: 1,
            }
        }
    }

    impl PhysMemory for MockPhysMemory {
        fn allocate_zeroed_frame(&mut self) -> Option<PhysAddr> {
            if self.next_frame >= self.ram.0.len() {
                return None;
            }
            let idx = self.next_frame;
            self.next_frame += 1;
            self.ram.0[idx].fill(0);
            Some(PhysAddr::new((idx * 4096) as u64))
        }

        fn phys_to_virt(&self, phys: PhysAddr) -> VirtAddr {
            VirtAddr::new(self.ram.0.as_ptr() as u64 + phys.as_u64())
        }
    }

    #[test]
    fn release_keeps_what_a_device_wrote_during_the_snapshot() {
        let mut mem = MockPhysMemory::new();
        let npt = mem.allocate_zeroed_frame().unwrap();
        let page = mem.allocate_zeroed_frame().unwrap();
        // The mock hands out consecutive frames.
        let frames: [PhysAddr; 8] = core::array::from_fn(|_| mem.allocate_zeroed_frame().unwrap());
        let (scratch, pristine) = (frames[0], frames[4]);
        let flags = super::super::paging::NPT_RW_FLAGS;
        map_4k(&mut mem, npt, page.as_u64(), page, flags, flags, |_| {}).unwrap();

        let pool = ScratchFramePool::<4>::from_contiguous(scratch, 4);
        let mut engine = SnapshotEngine::<4, 4>::new(pool);
        engine.keep_pristine_copies(pristine);
        let mut vmcb: Vmcb = unsafe { core::mem::zeroed() };
        let (regs, xsave) = (GuestRegisters::default(), XSaveArea::new_initial());
        engine.capture(&mut vmcb, &regs, &xsave, npt, &mem, 0, true).unwrap();

        let copy = engine.ensure_cow_writable(&mut mem, npt, page.as_u64()).unwrap();
        unsafe {
            phys_as_mut::<[u8; 4096]>(&mem, copy)[10] = 1; // the guest
            phys_as_mut::<[u8; 4096]>(&mem, page)[11] = 2; // a device
        }
        engine.release(&mut vmcb, npt, &mem, true).unwrap();
        let bytes = unsafe { phys_as_ref::<[u8; 4096]>(&mem, page) };
        assert_eq!(bytes[9..13], [0, 1, 2, 0]);
    }

    #[test]
    fn snapshot_cow_split_inject_and_repeated_reset_leaves_golden_ram_intact() {
        let mut mem = MockPhysMemory::new();
        let npt = mem.allocate_zeroed_frame().unwrap();
        let guest_pml4 = mem.allocate_zeroed_frame().unwrap();
        let golden_page = mem.allocate_zeroed_frame().unwrap();

        // Populate golden page with recognizable data.
        unsafe {
            let bytes = phys_as_mut::<[u8; 4096]>(&mem, golden_page);
            bytes[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
            bytes[100..108].copy_from_slice(b"GOLDEN!!");
        }

        // Map guest virtual 0x4000 -> GPA = golden_page.as_u64()
        let mut guest_pts = [PhysAddr::zero(); 8];
        let mut pt_cnt = 0;
        guest_pts[pt_cnt] = guest_pml4;
        pt_cnt += 1;
        map_4k(
            &mut mem,
            guest_pml4,
            0x4000,
            golden_page,
            PTE_PRESENT | PTE_WRITABLE,
            PTE_PRESENT | PTE_WRITABLE | PTE_USER,
            |pa| {
                guest_pts[pt_cnt] = pa;
                pt_cnt += 1;
            },
        )
        .unwrap();

        // Identity-map guest RAM using a 2 MiB huge page so CoW tests 2M -> 4K splitting!
        identity_map_range(&mut mem, npt, 0, PAGE_SIZE_2M, NPT_RW_FLAGS, NPT_RW_FLAGS, |_| {})
            .unwrap();

        let pool = ScratchFramePool::<16>::preallocate(&mut mem, 16).unwrap();
        let mut engine = SnapshotEngine::<32, 16>::new(pool);

        let mut vmcb = unsafe { core::mem::zeroed::<Vmcb>() };
        vmcb.save.rip = 0x1000;
        vmcb.save.cr3 = guest_pml4.as_u64();
        vmcb.control.tsc_offset = 0;

        let mut regs = GuestRegisters {
            rbx: 0xABCD,
            ..Default::default()
        };
        let mut xsave = XSaveArea::new_initial();
        xsave.set_xmm(0, 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0);

        // Capture snapshot at TSC = 10_000.
        let protected = engine
            .capture(&mut vmcb, &regs, &xsave, npt, &mem, 10_000, true)
            .unwrap();
        assert_eq!(protected, 1); // single 2 MiB leaf write-protected
        assert_eq!(vmcb.control.tlb_control, 3); // FlushByAsid

        // Simulate 50 fuzz iterations: mutate registers, XMM, inject input, fault on CoW, reset!
        for iter in 1..=50u64 {
            // Mutate CPU & XMM state
            vmcb.save.rip = 0x9999;
            regs.rbx = 0xFFFF;
            xsave.set_xmm(0, 0);

            // Inject mutated bytes into guest VA 0x4064 (offset 100 in golden_page)
            let mutated = [b'F', b'U', b'Z', b'Z', iter as u8, 0, 0, 0];
            engine
                .inject_guest_bytes(&mut mem, guest_pml4.as_u64(), npt, 0x4064, &mutated)
                .unwrap();

            // Verify guest sees mutated bytes in scratch frame, while golden_page is UNTOUCHED!
            let active_hpa = lookup_page(&mem, npt, golden_page.as_u64()).unwrap().phys_addr;
            assert_ne!(active_hpa, golden_page);
            let active_slice = unsafe { phys_as_ref::<[u8; 4096]>(&mem, active_hpa) };
            assert_eq!(&active_slice[100..108], &mutated);
            let golden_slice = unsafe { phys_as_ref::<[u8; 4096]>(&mem, golden_page) };
            assert_eq!(&golden_slice[100..108], b"GOLDEN!!");

            // Simulate a second #NPF CoW write on a guest page-table frame (PAGE_TABLE_WALK).
            let pt_hpa = engine
                .handle_npf_cow(
                    &mut mem,
                    npt,
                    npf_info1::PRESENT | npf_info1::WRITE | npf_info1::PAGE_TABLE_WALK,
                    guest_pml4.as_u64(),
                )
                .unwrap();
            assert_ne!(pt_hpa, guest_pml4);
            assert_eq!(engine.dirty_count(), 2);
            assert_eq!(engine.scratch_available(), 14);

            // Restore at advancing host TSC (10_000 + iter * 50_000).
            let host_tsc = 10_000 + iter * 50_000;
            let resets = engine
                .restore(&mut vmcb, &mut regs, &mut xsave, npt, &mem, host_tsc, true)
                .unwrap();
            assert_eq!(resets, iter);
            assert_eq!(vmcb.save.rax, iter);
            assert_eq!(vmcb.save.rip, 0x1000);
            assert_eq!(regs.rbx, 0xABCD);
            assert_eq!(xsave.xmm(0), 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0);
            assert_eq!(host_tsc.wrapping_add(vmcb.control.tsc_offset), 10_000);
            assert_eq!(engine.dirty_count(), 0);
            assert_eq!(engine.scratch_available(), 16); // Zero frame leaks!

            // NPT points back to golden_page read-only.
            let reverted = lookup_page(&mem, npt, golden_page.as_u64()).unwrap();
            assert_eq!(reverted.phys_addr, golden_page);
            assert_eq!(reverted.entry & PTE_WRITABLE, 0);
        }

        let stats = engine.stats();
        assert_eq!(stats.resets, 50);
        assert_eq!(stats.cow_faults, 100);
        assert_eq!(stats.huge_page_splits, 1); // Split 2M->4K only once on first iteration!
        assert_eq!(stats.peak_dirty_pages, 2);

        // Verify release() commits live dirty pages back to golden RAM so a live OS continues cleanly.
        engine
            .inject_guest_bytes(&mut mem, guest_pml4.as_u64(), npt, 0x4064, b"COMMIT!!")
            .unwrap();
        engine.release(&mut vmcb, npt, &mem, true).unwrap();
        assert!(!engine.is_active());
        assert_eq!(engine.dirty_count(), 0);
        assert_eq!(engine.scratch_available(), 16);
        let committed = unsafe { phys_as_ref::<[u8; 4096]>(&mem, golden_page) };
        assert_eq!(&committed[100..108], b"COMMIT!!");
    }

    #[test]
    fn fuzz_resets_keep_busy_pages_mapped_with_golden_content() {
        let mut mem = MockPhysMemory::new();
        let npt = mem.allocate_zeroed_frame().unwrap();
        let golden: [PhysAddr; 2] = core::array::from_fn(|_| mem.allocate_zeroed_frame().unwrap());
        for page in golden {
            unsafe { phys_as_mut::<[u8; 4096]>(&mem, page).fill(7) };
            map_4k(&mut mem, npt, page.as_u64(), page, NPT_RO_FLAGS, NPT_RW_FLAGS, |_| {}).unwrap();
        }
        let pool = ScratchFramePool::<4>::preallocate(&mut mem, 4).unwrap();
        let mut engine = SnapshotEngine::<4, 4>::new(pool);
        let mut vmcb: Vmcb = unsafe { core::mem::zeroed() };
        let (mut regs, mut xsave) = (GuestRegisters::default(), XSaveArea::new_initial());
        engine.arm_static(&mut vmcb, &regs, &xsave, PhysAddr::zero(), 2, 0, true);

        for run in 1..=2 * KEPT_RUNS {
            // Only the first run touches the second page.
            for page in golden.iter().take(if run == 1 { 2 } else { 1 }) {
                let copy = engine.ensure_cow_writable(&mut mem, npt, page.as_u64()).unwrap();
                let bytes = unsafe { phys_as_mut::<[u8; 4096]>(&mem, copy) };
                assert!(copy != *page && bytes.iter().all(|b| *b == 7), "run {run}");
                bytes[(run % 4096) as usize] = 9;
                assert_eq!(engine.stale_pages(&mem), 1 + usize::from(*page == golden[1]));
            }
            engine.restore(&mut vmcb, &mut regs, &mut xsave, npt, &mem, 0, true).unwrap();
            assert_eq!(engine.stale_pages(&mem), 0);
            let kept = match run {
                _ if run % KEPT_RUNS == 0 => 0,
                _ if run < KEPT_RUNS => 2,
                _ => 1,
            };
            assert_eq!((engine.dirty_count(), engine.scratch_available()), (kept, 4 - kept));
        }
        assert_eq!(engine.stats().cow_faults, 3);
        for page in golden {
            assert_eq!(lookup_page(&mem, npt, page.as_u64()).unwrap().phys_addr, page);
            assert!(unsafe { phys_as_ref::<[u8; 4096]>(&mem, page) }.iter().all(|b| *b == 7));
        }
    }

    #[test]
    fn decodes_bloghv_hypercalls() {
        assert_eq!(
            decode_hypercall(HYPERCALL_MAGIC | hypercall::PING as u64),
            Some(hypercall::PING)
        );
        assert_eq!(
            decode_hypercall(HYPERCALL_MAGIC | hypercall::SNAPSHOT_CAPTURE as u64),
            Some(hypercall::SNAPSHOT_CAPTURE)
        );
        assert_eq!(decode_hypercall(1), None);
        assert_eq!(decode_hypercall(0xDEAD_BEEF), None);
    }
}
