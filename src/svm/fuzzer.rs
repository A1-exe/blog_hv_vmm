//! Architecture B lock-free, per-core bare-metal static-snapshot fuzzing engine.
//!
//! Each physical AMD core owns an independent `FuzzWorker` with:
//! - Its own private Nested Page Table (`npt_root`) mapped read-only to the
//!   shared, immutable `GoldenRamSegment` physical frames.
//! - Its own private `SnapshotEngine` and `ScratchFramePool` (zero shared locks).
//! - Its own deterministic `XorShift64Star` PRNG and `FuzzMutator`.
//! - Its own `Vmcb`, `host_vmcb_pa`, `hsave_pa`, `msrpm_pa`, and `iopm_pa`.
//!
//! Zero NMI rendezvous and zero cross-core spinlocks run on the hot fuzzing path,
//! enabling linear execution scaling across all bare-metal AMD cores.

use core::cell::UnsafeCell;
use core::fmt::{self, Write as _};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use x86_64::PhysAddr;

use super::SvmCapabilities;
use super::corpus::{COMPARISONS_PAGE, COVERAGE_MAP_PAGES, Comparisons, Feedback};
use super::exceptions::{Delivery, Fault, FaultLog, deliver, is_trap, is_trap_event};
use super::fatal::{Diagnosis, Fatal, FatalAddress, FatalKind, MAX_FATAL, ReadGuest, diagnose};
use super::mutator::FuzzMutator;
use super::paging::{
    NPT_RO_FLAGS, NPT_RW_FLAGS, PAGE_SIZE_4K, PagingError, map_4k, translate_gpa_to_hpa,
    translate_gva_to_gpa,
};
use super::passthrough::{
    CpuidFilter, MsrExitResult, handle_fuzz_msr_exit, handle_passthrough_cpuid, init_fuzz_msrpm,
    inject_ud,
};
use super::snapshot::{
    HYPERCALL_PING_REPLY, SnapshotEngine, SnapshotError, decode_hypercall, hypercall,
};
use super::static_snapshot::{SNAP_FLAG_FULL_CPU, StaticSnapshotHeader};
use super::vmcb::{
    GuestRegisters, Iopm, Msrpm, Vmcb, XSaveArea, event_inj, exit_code, npf_info1,
};
use super::vmrun::{svm_vmrun_xsave, vmrun_flags};
use crate::utils::{PhysMemory, ScratchFramePool, phys_as_mut, phys_as_ref};

/// Maximum input payload bytes mutated per fuzz iteration.
pub const MAX_MUTATION_LEN: usize = 4096;
/// VM exits one run may cause before the fuzzer abandons it.
pub const MAX_EXITS: u32 = 4096;

/// One shared, immutable physical RAM segment backing a sparse region from a
/// `.bhs` static snapshot. Multiple cores map these HPAs read-only into their
/// own private NPT roots simultaneously without duplicating golden RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoldenRamSegment {
    /// 4 KiB-aligned guest physical address.
    pub gpa: u64,
    /// 4 KiB-aligned host physical address holding immutable golden bytes.
    pub hpa: PhysAddr,
    /// 4 KiB-aligned byte length of this segment.
    pub size: u64,
    /// `hpa` names one zeroed frame that backs every page of this segment.
    pub zero_filled: bool,
}

/// Classification of one completed static-snapshot fuzzing iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuzzCaseOutcome {
    /// Target finished cleanly (`VMMCALL(FUZZ_DONE)` or reached `stop_rip`).
    NormalCompletion,
    /// Target executed `HLT` or `MWAIT` before it finished. No interrupt ever wakes it.
    Idle,
    /// Target triggered a CPU exception (`#DE`, `#UD`, `#GP`, `#PF`, `#DF`, `#SS`, `#OF`, `#BP`)
    /// or reached an address that only a fatal failure reaches.
    Crash(CrashReport),
    /// Target used an MSR or instruction that reaches hardware state a reset
    /// cannot restore, so the fuzzer abandoned the run.
    Unsupported { exit_code: u64 },
    /// Target attempted hardware port I/O (`IOIO_PROT` bailout).
    IoBailout { info1: u64 },
    /// Target accessed unmapped MMIO / non-present physical memory (`#NPF` bailout).
    MmioBailout { gpa: u64 },
    /// Target exceeded the per-iteration cycle budget.
    Timeout { cycles: u64 },
    /// Target caused more than `MAX_EXITS` VM exits.
    ExitLimitExceeded,
    /// Target dirtied more pages than this worker's scratch frame pool holds.
    DirtyLimitExceeded,
    /// Input injection failed to translate `input_gva` through guest `CR3`.
    InjectionFailed { gva: u64 },
}

/// Copy of the input that caused a crash or gap, or of the guest's report about it.
/// Atomics let the reporting core read it while the owner runs. Prints as
/// `(<len> bytes): <hex>`.
pub struct SavedBytes {
    len: AtomicUsize,
    bytes: [AtomicU8; MAX_MUTATION_LEN],
}

impl SavedBytes {
    pub(super) fn store(&self, input: &[u8]) {
        for (dst, &b) in self.bytes.iter().zip(input) {
            dst.store(b, Ordering::Relaxed);
        }
        // Last, so another core that sees the length also sees the bytes.
        self.len
            .store(input.len().min(MAX_MUTATION_LEN), Ordering::Release);
    }

    /// Copy as much as fits into `to`, and return the length.
    pub fn copy_to(&self, to: &mut [u8]) -> usize {
        self.copy_range_to(0, to)
    }

    /// The same for the bytes from `start` on.
    pub fn copy_range_to(&self, start: usize, to: &mut [u8]) -> usize {
        let from = &self.bytes[start.min(self.len())..self.len()];
        for (to, from) in to.iter_mut().zip(from) {
            *to = from.load(Ordering::Relaxed);
        }
        from.len().min(to.len())
    }

    pub fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    /// Copy zero-terminated text from guest memory.
    fn store_text(&self, guest: &impl ReadGuest, va: u64, max: usize) {
        let mut len = 0;
        let mut part = [0; 64];
        'text: for (part_va, dst) in (va..).step_by(part.len()).zip(self.bytes.chunks(64)) {
            if len >= max || !guest.read(part_va, &mut part) {
                break;
            }
            for (dst, &b) in dst.iter().zip(&part) {
                if b == 0 || len == max {
                    break 'text;
                }
                dst.store(b, Ordering::Relaxed);
                len += 1;
            }
        }
        self.len.store(len, Ordering::Relaxed);
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes as lines of printable text.
    pub fn text_lines(&self) -> impl Iterator<Item = TextLine<'_>> {
        let len = self.len.load(Ordering::Relaxed);
        self.bytes[..len]
            .split(|b| b.load(Ordering::Relaxed) == b'\n')
            .map(TextLine)
            .filter(|line| !line.0.is_empty())
    }
}

/// One line of `SavedBytes`.
pub struct TextLine<'a>(&'a [AtomicU8]);

impl fmt::Display for TextLine<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| {
            let b = b.load(Ordering::Relaxed);
            let printable = b == b' ' || b.is_ascii_graphic();
            f.write_char(if printable { b as char } else { ' ' })
        })
    }
}

impl fmt::Display for SavedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.len.load(Ordering::Relaxed);
        write!(f, "({len} bytes): ")?;
        self.bytes[..len]
            .iter()
            .try_for_each(|b| write!(f, "{:02x}", b.load(Ordering::Relaxed)))
    }
}

/// Registers at the end of a run. Prints as `RAX=0x1 RBX=0x2 ...` on one line.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuState {
    pub regs: GuestRegisters,
    pub rax: u64,
    pub rsp: u64,
    pub rflags: u64,
    pub cr3: u64,
    /// Privilege level: 3 for user mode, 0 for the kernel.
    pub cpl: u8,
}

impl CpuState {
    pub fn new(vmcb: &Vmcb, regs: &GuestRegisters) -> Self {
        Self {
            regs: *regs,
            rax: vmcb.save.rax,
            rsp: vmcb.save.rsp,
            rflags: vmcb.save.rflags,
            cr3: vmcb.save.cr3,
            cpl: vmcb.save.cpl,
        }
    }

    pub fn mode(&self) -> &'static str {
        if self.cpl == 3 { "user" } else { "kernel" }
    }
}

impl fmt::Display for CpuState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = &self.regs;
        for (name, value) in [
            ("RAX", self.rax),
            ("RBX", r.rbx),
            ("RCX", r.rcx),
            ("RDX", r.rdx),
            ("RSI", r.rsi),
            ("RDI", r.rdi),
            ("RBP", r.rbp),
            ("RSP", self.rsp),
            ("R8", r.r8),
            ("R9", r.r9),
            ("R10", r.r10),
            ("R11", r.r11),
            ("R12", r.r12),
            ("R13", r.r13),
            ("R14", r.r14),
            ("R15", r.r15),
            ("RFLAGS", self.rflags),
        ] {
            write!(f, "{name}={value:#x} ")?;
        }
        write!(f, "CR3={:#x}", self.cr3)
    }
}

/// One crash. Prints as `vec=#14 RIP=0x1 CR2=0x2 ERR=0x3 MODE=user`, or with `vec=none`
/// if no exception came first. A fatal failure adds `FAILED=abort@0x4 CODE=0x5`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrashReport {
    pub iteration: u64,
    /// The original exception. `None` if the program or OS gave up without one.
    pub vector: Option<u8>,
    /// The faulting instruction. Without an exception, the code that gave up.
    pub rip: u64,
    pub cr2: u64,
    pub error_code: u64,
    /// State of the CPU at `rip`.
    pub cpu: CpuState,
    /// The fatal failure that followed, if the guest reached one.
    pub fatal: Option<Fatal>,
}

impl CrashReport {
    /// What tells this crash from others: the original exception, or the chain of
    /// callers if none came first.
    pub fn key(&self) -> (Option<u8>, u64) {
        match (self.vector, &self.fatal) {
            (None, Some(fatal)) => (None, fatal.callers.hash() ^ self.rip),
            (vector, _) => (vector, self.rip),
        }
    }
}

impl fmt::Display for CrashReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.vector {
            Some(vector) => write!(f, "vec=#{vector}")?,
            None => write!(f, "vec=none")?,
        }
        write!(
            f,
            " RIP={:#x} CR2={:#x} ERR={:#x} MODE={}",
            self.rip,
            self.cr2,
            self.error_code,
            self.cpu.mode()
        )?;
        if let Some(fatal) = &self.fatal {
            let name = fatal.kind.name();
            write!(f, " FAILED={name}@{:#x} CODE={:#x}", fatal.address, fatal.code)?;
        }
        Ok(())
    }
}

struct CrashRecord {
    published: AtomicBool,
    crash: UnsafeCell<CrashReport>,
    input: SavedBytes,
    /// What the guest wrote about the crash. Empty for most crashes.
    report: SavedBytes,
}

// SAFETY: only the owning worker writes `crash`, and only before it sets `published`.
// Other cores read `crash` only after they see `published`.
unsafe impl Sync for CrashRecord {}

/// Distinct crashes a worker remembers. Counters still include any overflow.
pub const MAX_CRASHES: usize = 32;

/// Fixed-size, single-writer table of crashes that differ in `CrashReport::key`.
/// Zeroed memory is an empty table, so it never has to pass through a stack.
pub struct CrashTable {
    records: [CrashRecord; MAX_CRASHES],
}

impl CrashTable {
    /// Remember the first crash of each kind, with its input. `save_report` adds what the
    /// guest wrote about it.
    pub fn record(&self, crash: CrashReport, input: &[u8], save_report: impl FnOnce(&SavedBytes)) {
        for r in &self.records {
            if !r.published.load(Ordering::Relaxed) {
                // SAFETY: no other core reads the crash until this one publishes it.
                unsafe { *r.crash.get() = crash };
                r.input.store(input);
                save_report(&r.report);
                // Publish last so a reader never sees a half-written record.
                r.published.store(true, Ordering::Release);
                return;
            }
            // SAFETY: a published crash never changes.
            let known = unsafe { &*r.crash.get() };
            if known.key() == crash.key() {
                return;
            }
        }
    }

    /// Iterate over `(crash, input, report)`.
    pub fn iter(&self) -> impl Iterator<Item = (CrashReport, &SavedBytes, &SavedBytes)> + '_ {
        self.records
            .iter()
            .take_while(|r| r.published.load(Ordering::Acquire))
            // SAFETY: the owner published the crash, and it never changes after that.
            .map(|r| (unsafe { *r.crash.get() }, &r.input, &r.report))
    }
}

/// Why a run ended without exercising the target as the real machine would.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum GapKind {
    /// `detail` = guest physical page absent from the snapshot.
    MissingPage = 1,
    /// `detail` = MSR number, with bit 63 set for writes.
    Msr = 2,
    /// `detail` = I/O port.
    Port = 3,
    /// `detail` = SVM exit code without a handler.
    Exit = 4,
    /// `detail` = dirty-page capacity.
    DirtyLimit = 5,
    /// `detail` = guest virtual address the injector could not write.
    Injection = 6,
    /// `detail` = 0. A failed reset may leak state into later runs.
    Reset = 7,
    /// `detail` = guest virtual page that was executing when the budget ran out.
    Timeout = 8,
    /// `detail` = address of the `HLT` or `MWAIT`.
    Idle = 9,
    /// `detail` = guest virtual page that was executing at the last allowed exit.
    ExitLimit = 10,
}

impl GapKind {
    pub fn from_raw(raw: u64) -> Option<Self> {
        Some(match raw {
            1 => Self::MissingPage,
            2 => Self::Msr,
            3 => Self::Port,
            4 => Self::Exit,
            5 => Self::DirtyLimit,
            6 => Self::Injection,
            7 => Self::Reset,
            8 => Self::Timeout,
            9 => Self::Idle,
            10 => Self::ExitLimit,
            _ => return None,
        })
    }
}

/// `detail` bit marking an MSR write in `GapKind::Msr` records.
pub const GAP_MSR_WRITE: u64 = 1 << 63;

/// One distinct gap. Atomics let the reporting core read it while the owner runs.
pub struct GapRecord {
    kind: AtomicU64,
    detail: AtomicU64,
    rip: AtomicU64,
    count: AtomicU64,
    input: SavedBytes,
}

/// Distinct gaps a worker remembers. Counters still include any overflow.
pub const MAX_GAPS: usize = 32;

/// Fixed-size, single-writer table of distinct gaps. Zeroed memory is an empty table.
pub struct GapTable {
    records: [GapRecord; MAX_GAPS],
}

impl GapTable {
    /// Count a gap, remembering the first `rip` and input that hit it.
    pub fn record(&self, kind: GapKind, detail: u64, rip: u64, input: &[u8]) {
        for r in &self.records {
            let seen = r.kind.load(Ordering::Relaxed);
            if seen == 0 {
                r.detail.store(detail, Ordering::Relaxed);
                r.rip.store(rip, Ordering::Relaxed);
                r.count.store(1, Ordering::Relaxed);
                r.input.store(input);
                // Publish last so a reader never sees a half-written record.
                r.kind.store(kind as u64, Ordering::Release);
                return;
            }
            if seen == kind as u64 && r.detail.load(Ordering::Relaxed) == detail {
                r.count.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
    }

    /// Iterate over `(kind, detail, first_rip, count, first_input)`.
    pub fn iter(&self) -> impl Iterator<Item = (GapKind, u64, u64, u64, &SavedBytes)> + '_ {
        self.records.iter().map_while(|r| {
            let kind = GapKind::from_raw(r.kind.load(Ordering::Acquire))?;
            Some((
                kind,
                r.detail.load(Ordering::Relaxed),
                r.rip.load(Ordering::Relaxed),
                r.count.load(Ordering::Relaxed),
                &r.input,
            ))
        })
    }
}

/// Per-worker execution counters (owned exclusively by one core; zero lock contention).
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkerCounters {
    pub executions: u64,
    pub normal_completions: u64,
    pub idle: u64,
    pub crashes: u64,
    pub io_bailouts: u64,
    pub mmio_bailouts: u64,
    pub timeouts: u64,
    pub exit_limit_hits: u64,
    pub dirty_limit_hits: u64,
    pub unsupported: u64,
    pub injection_failures: u64,
    pub reset_failures: u64,
    pub cow_faults: u64,
    /// Exceptions handed to the guest OS.
    pub os_faults: u64,
}

/// Guest memory as the worker's guest sees it, with the writes of the current run.
struct GuestMemory<'a, M> {
    mem: &'a M,
    cr3: u64,
    npt_root: PhysAddr,
}

impl<M: PhysMemory> ReadGuest for GuestMemory<'_, M> {
    fn read(&self, mut va: u64, mut buf: &mut [u8]) -> bool {
        while !buf.is_empty() {
            let hpa = translate_gva_to_gpa(self.mem, self.cr3, Some(self.npt_root), va)
                .and_then(|gpa| translate_gpa_to_hpa(self.mem, Some(self.npt_root), gpa));
            let Some(hpa) = hpa else { return false };
            let in_page = (PAGE_SIZE_4K - (va & (PAGE_SIZE_4K - 1))) as usize;
            let (part, rest) = buf.split_at_mut(in_page.min(buf.len()));
            // SAFETY: the nested page table maps only frames that hold guest RAM, and
            // the guest does not run now.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.mem.phys_to_virt(hpa).as_ptr::<u8>(),
                    part.as_mut_ptr(),
                    part.len(),
                );
            }
            va = va.wrapping_add(part.len() as u64);
            buf = rest;
        }
        true
    }
}

/// Independent, lock-free per-core fuzzing worker for Architecture B.
#[repr(C, align(4096))]
pub struct FuzzWorker<const MAX_DIRTY: usize, const POOL_CAP: usize> {
    pub worker_id: usize,
    pub asid: u32,
    pub capabilities: SvmCapabilities,
    pub hsave_pa: PhysAddr,
    pub host_vmcb_pa: PhysAddr,
    pub guest_vmcb_pa: PhysAddr,
    pub msrpm_pa: PhysAddr,
    pub iopm_pa: PhysAddr,
    pub npt_root: PhysAddr,

    pub input_gva: u64,
    pub input_max_len: u64,
    pub input_len_gva: u64,
    pub input_len_bytes: usize,
    pub stop_rip: u64,
    pub max_cycles: u64,
    /// Addresses that hold an `int3` in golden RAM because only a fatal failure
    /// reaches them. The host fills this in after it plants the breakpoints.
    pub fatal: [Option<FatalAddress>; MAX_FATAL],
    /// Hand exceptions to the guest OS instead of reporting each one as a crash. Needs a
    /// snapshot of all guest RAM.
    pub pass_exceptions: bool,
    /// Exceptions that the guest OS received in the latest run.
    pub faults: FaultLog,
    /// Address and size of the buffer where the guest reports a sanitizer's finding.
    pub report_buffer: Option<(u64, usize)>,
    pub use_xsave: bool,
    /// Acknowledges a physical interrupt after `VMEXIT_INTR`. The host sets this
    /// once its watchdog timer runs; without it, a guest that never exits hangs
    /// the worker.
    pub ack_host_interrupt: Option<fn()>,

    pub guest_regs: GuestRegisters,
    pub guest_xsave: XSaveArea,
    pub host_xsave: XSaveArea,
    pub cpuid_filter: CpuidFilter,
    pub snapshot: SnapshotEngine<MAX_DIRTY, POOL_CAP>,
    pub mutator: FuzzMutator,
    /// Inputs and coverage that all workers share.
    pub feedback: &'static Feedback,
    /// How many entries of the corpus come from the user.
    pub seeds: usize,
    /// Byte strings that the input format uses.
    pub tokens: &'static [&'static [u8]],
    /// Guest physical pages of the target's coverage map, if it has one.
    pub coverage: Option<[u64; COVERAGE_MAP_PAGES]>,
    pub counters: WorkerCounters,
    pub crashes: CrashTable,
    pub gaps: GapTable,
}

impl<const MAX_DIRTY: usize, const POOL_CAP: usize> FuzzWorker<MAX_DIRTY, POOL_CAP> {
    /// Initialize a `FuzzWorker` in place inside pre-allocated physical memory,
    /// building its own private read-only NPT over `golden_segments`.
    ///
    /// # Safety
    /// `dst` must point to zeroed, 4 KiB-aligned, exclusively owned memory large
    /// enough for `Self`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn init_in_place<M: PhysMemory>(
        dst: *mut Self,
        worker_id: usize,
        asid: u32,
        capabilities: SvmCapabilities,
        header: &StaticSnapshotHeader,
        feedback: &'static Feedback,
        golden_segments: &[GoldenRamSegment],
        mem: &mut M,
        scratch_pool: ScratchFramePool<POOL_CAP>,
        use_xsave: bool,
    ) -> Result<(), PagingError> {
        let hsave_pa = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
        let host_vmcb_pa = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
        let guest_vmcb_pa = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
        let msrpm_pa = mem
            .allocate_contiguous_zeroed_frames(2)
            .ok_or(PagingError::OutOfMemory)?;
        let iopm_pa = mem
            .allocate_contiguous_zeroed_frames(3)
            .ok_or(PagingError::OutOfMemory)?;
        let npt_root = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;

        unsafe {
            init_fuzz_msrpm(phys_as_mut::<Msrpm>(mem, msrpm_pa));
            phys_as_mut::<Iopm>(mem, iopm_pa).intercept_all();
        }

        // Map every shared immutable golden RAM frame READ-ONLY into this worker's
        // private NPT so any guest write immediately faults into this worker's private CoW pool.
        let mut protected_leaves = 0usize;
        for seg in golden_segments {
            let mut off = 0u64;
            while off < seg.size {
                map_4k(
                    mem,
                    npt_root,
                    seg.gpa + off,
                    if seg.zero_filled {
                        seg.hpa
                    } else {
                        PhysAddr::new(seg.hpa.as_u64() + off)
                    },
                    NPT_RO_FLAGS,
                    NPT_RW_FLAGS,
                    |_| {},
                )?;
                protected_leaves += 1;
                off += PAGE_SIZE_4K;
            }
        }

        let vmcb = unsafe { phys_as_mut::<Vmcb>(mem, guest_vmcb_pa) };
        header.populate_fuzz_vmcb(vmcb, asid, msrpm_pa, iopm_pa, npt_root);
        let tsc = unsafe { core::arch::x86_64::_rdtsc() };
        if (header.flags & SNAP_FLAG_FULL_CPU) != 0 {
            // Resume guest time at the captured value instead of this machine's.
            vmcb.control.tsc_offset = header.tsc.wrapping_sub(tsc);
        }

        let rng_seed = 0x517C_C1B7_2722_0A95u64
            ^ ((worker_id as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        unsafe {
            core::ptr::write_bytes(dst as *mut u8, 0, core::mem::size_of::<Self>());
            core::ptr::addr_of_mut!((*dst).worker_id).write(worker_id);
            core::ptr::addr_of_mut!((*dst).asid).write(asid);
            core::ptr::addr_of_mut!((*dst).capabilities).write(capabilities);
            core::ptr::addr_of_mut!((*dst).hsave_pa).write(hsave_pa);
            core::ptr::addr_of_mut!((*dst).host_vmcb_pa).write(host_vmcb_pa);
            core::ptr::addr_of_mut!((*dst).guest_vmcb_pa).write(guest_vmcb_pa);
            core::ptr::addr_of_mut!((*dst).msrpm_pa).write(msrpm_pa);
            core::ptr::addr_of_mut!((*dst).iopm_pa).write(iopm_pa);
            core::ptr::addr_of_mut!((*dst).npt_root).write(npt_root);

            core::ptr::addr_of_mut!((*dst).input_gva).write(header.input_gva);
            core::ptr::addr_of_mut!((*dst).input_max_len).write(header.input_max_len);
            core::ptr::addr_of_mut!((*dst).input_len_gva).write(header.input_len_gva);
            core::ptr::addr_of_mut!((*dst).input_len_bytes).write(header.input_len_bytes());
            core::ptr::addr_of_mut!((*dst).stop_rip).write(header.stop_rip);
            core::ptr::addr_of_mut!((*dst).max_cycles).write(if header.max_cycles == 0 {
                50_000_000
            } else {
                header.max_cycles
            });
            core::ptr::addr_of_mut!((*dst).fatal).write([None; MAX_FATAL]);
            core::ptr::addr_of_mut!((*dst).pass_exceptions).write(false);
            core::ptr::addr_of_mut!((*dst).faults).write(FaultLog::default());
            core::ptr::addr_of_mut!((*dst).report_buffer).write(None);
            core::ptr::addr_of_mut!((*dst).use_xsave).write(use_xsave);

            core::ptr::addr_of_mut!((*dst).guest_regs).write(header.regs);
            core::ptr::addr_of_mut!((*dst).guest_xsave).write(header.xsave);
            core::ptr::addr_of_mut!((*dst).host_xsave).write(XSaveArea::new_initial());
            core::ptr::addr_of_mut!((*dst).cpuid_filter).write(CpuidFilter::default());
            SnapshotEngine::init_in_place(core::ptr::addr_of_mut!((*dst).snapshot), scratch_pool);
            // The host sets the real order of the seeds once it knows all workers.
            let max_len = header.input_max_len as usize;
            core::ptr::addr_of_mut!((*dst).mutator)
                .write(FuzzMutator::new(rng_seed, max_len, worker_id, 1));
            core::ptr::addr_of_mut!((*dst).feedback).write(feedback);
            core::ptr::addr_of_mut!((*dst).seeds).write(0);
            core::ptr::addr_of_mut!((*dst).tokens).write(&[]);
            core::ptr::addr_of_mut!((*dst).coverage).write(None);
            core::ptr::addr_of_mut!((*dst).counters).write(WorkerCounters::default());
            core::ptr::addr_of_mut!((*dst).ack_host_interrupt).write(None);
            // The zeroed `crashes` and `gaps` tables are empty.

            (*dst).snapshot.arm_static(
                vmcb,
                &(*dst).guest_regs,
                &(*dst).guest_xsave,
                iopm_pa,
                protected_leaves,
                tsc,
                capabilities.flush_by_asid,
            );
        }

        Ok(())
    }

    #[inline]
    fn advance_rip(&self, vmcb: &mut Vmcb, fallback_len: u64) {
        if self.capabilities.nrip_save && vmcb.control.nrip != 0 {
            vmcb.save.rip = vmcb.control.nrip;
        } else {
            vmcb.save.rip = vmcb.save.rip.wrapping_add(fallback_len);
        }
    }

    /// Execute one complete mutate -> inject -> VMRUN -> classify -> CoW reset
    /// fuzzing iteration exclusively on this core (zero shared locks).
    ///
    /// # Safety
    /// Caller must have already enabled `EFER.SVME` and programmed `MSR_VM_HSAVE_PA`
    /// to `self.hsave_pa` on the current physical CPU.
    pub unsafe fn run_one_iteration<M: PhysMemory>(&mut self, mem: &mut M) -> FuzzCaseOutcome {
        if self.input_gva != 0 && self.input_max_len > 0 {
            self.mutator.mutate_next(&self.feedback.corpus, self.seeds, self.tokens);
        } else {
            self.mutator.current_len = 0;
        }
        unsafe { self.run_current(mem) }
    }

    /// Largest input that `run_input` accepts.
    pub fn input_limit(&self) -> usize {
        self.mutator.max_len()
    }

    /// Run `input` exactly as given, then reset.
    ///
    /// # Safety
    /// The same as for `run_one_iteration`. `input` must fit in `input_limit` bytes.
    pub unsafe fn run_input<M: PhysMemory>(&mut self, mem: &mut M, input: &[u8]) -> FuzzCaseOutcome {
        self.mutator.current[..input.len()].copy_from_slice(input);
        self.mutator.current_len = input.len();
        unsafe { self.run_current(mem) }
    }

    /// Run the mutator's current input.
    unsafe fn run_current<M: PhysMemory>(&mut self, mem: &mut M) -> FuzzCaseOutcome {
        let flush_by_asid = self.capabilities.flush_by_asid;
        let mut run_flags = 0;
        if self.use_xsave {
            run_flags |= vmrun_flags::USE_XSAVE;
        }
        if self.ack_host_interrupt.is_some() {
            run_flags |= vmrun_flags::HOST_INTR_EXITS;
        }

        // 1. Inject the input into guest virtual memory via CoW.
        let input = &self.mutator.current[..self.mutator.current_len];
        if !input.is_empty() {
            let vmcb_cr3 = unsafe { phys_as_mut::<Vmcb>(mem, self.guest_vmcb_pa).save.cr3 };
            let mut injected = self
                .snapshot
                .inject_guest_bytes(mem, vmcb_cr3, self.npt_root, self.input_gva, input)
                .map_err(|_| self.input_gva);
            if injected.is_ok() && self.input_len_gva != 0 {
                injected = self
                    .snapshot
                    .inject_guest_bytes(
                        mem,
                        vmcb_cr3,
                        self.npt_root,
                        self.input_len_gva,
                        &(input.len() as u64).to_le_bytes()[..self.input_len_bytes],
                    )
                    .map_err(|_| self.input_len_gva);
            }
            if let Err(gva) = injected {
                // Running with a partial input would report misleading results.
                self.counters.injection_failures += 1;
                self.gaps.record(GapKind::Injection, gva, 0, &[]);
                self.finish_iteration(mem, flush_by_asid);
                return FuzzCaseOutcome::InjectionFailed { gva };
            }
        }

        // 2. Run guest inside AMD-V until completion, crash, bailout, or timeout.
        let start_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let mut exit_count = 0u32;
        self.faults.clear();
        // `INT3` or `INTO` that the guest OS is receiving.
        let mut trap_rip = None;

        let outcome = loop {
            exit_count += 1;
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            let elapsed = now_tsc.wrapping_sub(start_tsc);
            let rip = unsafe { phys_as_ref::<Vmcb>(mem, self.guest_vmcb_pa) }.save.rip;
            if elapsed > self.max_cycles {
                self.counters.timeouts += 1;
                self.gaps.record(GapKind::Timeout, rip & !0xFFF, rip, input);
                break FuzzCaseOutcome::Timeout { cycles: elapsed };
            }
            if exit_count > MAX_EXITS {
                self.counters.exit_limit_hits += 1;
                self.gaps.record(GapKind::ExitLimit, rip & !0xFFF, rip, input);
                break FuzzCaseOutcome::ExitLimitExceeded;
            }

            {
                let vmcb = unsafe { phys_as_mut::<Vmcb>(mem, self.guest_vmcb_pa) };
                vmcb.control.vmcb_clean = 0;
                // The CPU pushes this as the return address of an injected trap.
                vmcb.control.nrip = trap_rip.map_or(0, |rip: u64| rip.wrapping_add(1));
            }

            unsafe {
                svm_vmrun_xsave(
                    self.guest_vmcb_pa.as_u64(),
                    self.host_vmcb_pa.as_u64(),
                    &mut self.guest_regs as *mut GuestRegisters,
                    &mut self.guest_xsave as *mut XSaveArea,
                    &mut self.host_xsave as *mut XSaveArea,
                    run_flags,
                );
            }

            let vmcb = unsafe { phys_as_mut::<Vmcb>(mem, self.guest_vmcb_pa) };
            vmcb.control.tlb_control = 0;

            let code = vmcb.control.exit_code;
            let info1 = vmcb.control.exit_info_1;
            let info2 = vmcb.control.exit_info_2;
            let rip = vmcb.save.rip;

            // Captured guests never take external interrupts, so only exceptions recur.
            let interrupted = vmcb.control.exit_int_info;
            vmcb.control.event_inj = event_inj::redeliver(interrupted);
            if let Some(trap) = trap_rip {
                if is_trap_event(interrupted) {
                    // `RIP` already points past the instruction, so it cannot run again.
                    vmcb.save.rip = trap.wrapping_add(1);
                    vmcb.control.event_inj = interrupted;
                } else {
                    trap_rip = None;
                }
            }

            if self.stop_rip != 0 && vmcb.save.rip == self.stop_rip {
                self.counters.normal_completions += 1;
                break FuzzCaseOutcome::NormalCompletion;
            }

            match code {
                exit_code::NPF => {
                    let is_present = (info1 & npf_info1::PRESENT) != 0;
                    let is_write = (info1 & npf_info1::WRITE) != 0;
                    if is_present && is_write {
                        match self
                            .snapshot
                            .handle_npf_cow(mem, self.npt_root, info1, info2)
                        {
                            Ok(_) => {
                                self.counters.cow_faults += 1;
                                vmcb.control.tlb_control = if flush_by_asid { 3 } else { 1 };
                            }
                            Err(
                                SnapshotError::ScratchPoolExhausted | SnapshotError::DirtyListFull,
                            ) => {
                                self.counters.dirty_limit_hits += 1;
                                self.gaps
                                    .record(GapKind::DirtyLimit, rip & !0xFFF, rip, input);
                                break FuzzCaseOutcome::DirtyLimitExceeded;
                            }
                            Err(_) => {
                                self.counters.mmio_bailouts += 1;
                                self.gaps
                                    .record(GapKind::MissingPage, info2 & !0xFFF, rip, input);
                                break FuzzCaseOutcome::MmioBailout { gpa: info2 };
                            }
                        }
                    } else {
                        self.counters.mmio_bailouts += 1;
                        self.gaps
                            .record(GapKind::MissingPage, info2 & !0xFFF, rip, input);
                        break FuzzCaseOutcome::MmioBailout { gpa: info2 };
                    }
                }

                exit_code::INTR | exit_code::NMI => {
                    // The watchdog tick lands here; the loop head checks the budget.
                    // Hardware delivers a pending NMI to the host when GIF reopens.
                    if let (exit_code::INTR, Some(ack)) = (code, self.ack_host_interrupt) {
                        ack();
                    }
                }

                // Cache flushes never change architectural guest state here. INVD
                // would discard dirty host cache lines, so it must not reach hardware.
                exit_code::INVD | exit_code::WBINVD => self.advance_rip(vmcb, 2),
                exit_code::MONITOR => self.advance_rip(vmcb, 3),

                exit_code::HLT | exit_code::MWAIT | exit_code::MWAIT_ARMED => {
                    self.counters.idle += 1;
                    self.gaps.record(GapKind::Idle, rip, rip, input);
                    break FuzzCaseOutcome::Idle;
                }

                exit_code::VMMCALL => match decode_hypercall(vmcb.save.rax) {
                    Some(hypercall::FUZZ_DONE | hypercall::SNAPSHOT_RESTORE) => {
                        self.counters.normal_completions += 1;
                        break FuzzCaseOutcome::NormalCompletion;
                    }
                    Some(hypercall::PING) => {
                        vmcb.save.rax = HYPERCALL_PING_REPLY;
                        self.guest_regs.rbx = 1;
                        self.advance_rip(vmcb, 3);
                    }
                    _ => {
                        inject_ud(vmcb);
                    }
                },

                exit_code::CPUID => {
                    handle_passthrough_cpuid(vmcb, &mut self.guest_regs, self.cpuid_filter);
                    self.advance_rip(vmcb, 2);
                }

                exit_code::MSR => {
                    let is_write = info1 != 0;
                    match handle_fuzz_msr_exit(vmcb, &mut self.guest_regs, is_write) {
                        MsrExitResult::Handled => self.advance_rip(vmcb, 2),
                        MsrExitResult::InjectedGp => {}
                        MsrExitResult::Unhandled(msr) => {
                            let write = if is_write { GAP_MSR_WRITE } else { 0 };
                            self.counters.unsupported += 1;
                            self.gaps.record(GapKind::Msr, msr as u64 | write, rip, input);
                            break FuzzCaseOutcome::Unsupported { exit_code: code };
                        }
                    }
                }

                exit_code::IOIO => {
                    self.counters.io_bailouts += 1;
                    self.gaps
                        .record(GapKind::Port, (info1 >> 16) & 0xFFFF, rip, input);
                    break FuzzCaseOutcome::IoBailout { info1 };
                }

                // Hardware exceptions: #DE (0x40), #BP (0x43), #OF (0x44), #UD (0x46),
                // #DF (0x48), #SS (0x4C), #GP (0x4D), #PF (0x4E).
                0x40..=0x5F => {
                    let vector = (code - 0x40) as u8;
                    // Treat #BP at stop_rip (or explicit int3 completion when stop_rip == 0
                    // if caller uses int3 as done) — otherwise report as crash!
                    if vector == 3 && self.stop_rip != 0 && vmcb.save.rip == self.stop_rip {
                        self.counters.normal_completions += 1;
                        break FuzzCaseOutcome::NormalCompletion;
                    }
                    let cpu = CpuState::new(vmcb, &self.guest_regs);
                    let fatal = self.fatal.iter().flatten().find(|f| vector == 3 && f.rip == rip);
                    let mut fatal = fatal.map(|f| (f.rip, f.kind));
                    if fatal.is_none() && self.pass_exceptions {
                        // A fault while the CPU delivers a trap points back at the trap.
                        let rip = trap_rip.take().unwrap_or(rip);
                        self.counters.os_faults += 1;
                        if vector == 14 {
                            vmcb.save.cr2 = info2;
                        }
                        let (cr2, error_code) = (vmcb.save.cr2, info1);
                        self.faults.push(Fault { vector, rip, cr2, error_code, cpu });
                        match deliver(interrupted, vector, error_code as u32) {
                            Delivery::Inject(event) => {
                                vmcb.control.event_inj = event;
                                vmcb.save.rip = rip;
                                if is_trap(vector) {
                                    vmcb.save.rip = rip.wrapping_add(1);
                                    trap_rip = Some(rip);
                                }
                                continue;
                            }
                            Delivery::Shutdown => fatal = Some((rip, FatalKind::Shutdown)),
                        }
                    }
                    let crash = match fatal {
                        Some((address, kind)) => {
                            let guest = GuestMemory { mem, cr3: cpu.cr3, npt_root: self.npt_root };
                            let found = diagnose(&guest, address, kind, &cpu);
                            self.fatal_crash(&found)
                        }
                        None => CrashReport {
                            iteration: self.counters.executions + 1,
                            vector: Some(vector),
                            rip,
                            cr2: if vector == 14 { info2 } else { vmcb.save.cr2 },
                            error_code: info1,
                            cpu,
                            fatal: None,
                        },
                    };
                    self.counters.crashes += 1;
                    self.record_crash(mem, crash, input);
                    break FuzzCaseOutcome::Crash(crash);
                }

                exit_code::SHUTDOWN => {
                    let cpu = CpuState::new(vmcb, &self.guest_regs);
                    let crash = if self.pass_exceptions {
                        let guest = GuestMemory { mem, cr3: cpu.cr3, npt_root: self.npt_root };
                        self.fatal_crash(&diagnose(&guest, rip, FatalKind::Shutdown, &cpu))
                    } else {
                        CrashReport {
                            iteration: self.counters.executions + 1,
                            vector: Some(8),
                            rip,
                            cr2: vmcb.save.cr2,
                            error_code: 0,
                            cpu,
                            fatal: None,
                        }
                    };
                    self.counters.crashes += 1;
                    self.record_crash(mem, crash, input);
                    break FuzzCaseOutcome::Crash(crash);
                }

                _ => {
                    self.counters.unsupported += 1;
                    self.gaps.record(GapKind::Exit, code, rip, input);
                    break FuzzCaseOutcome::Unsupported { exit_code: code };
                }
            }
        };

        // Other inputs lead nowhere new: a run that failed ends at the same place again.
        let completed = matches!(outcome, FuzzCaseOutcome::NormalCompletion);
        let (new, comparisons) = if completed { self.read_coverage(mem) } else { (false, None) };
        if new && !self.mutator.unchanged {
            self.feedback.corpus.add(input);
        }
        self.mutator.comparisons = comparisons;

        // 3. Reset this worker's private NPT dirty pages and CPU/FPU state back to golden.
        self.finish_iteration(mem, flush_by_asid);
        outcome
    }

    /// Merge the coverage map of the finished run into the shared record. Returns whether the
    /// run reached anything new, and what it compared.
    fn read_coverage<M: PhysMemory>(&self, mem: &M) -> (bool, Option<Comparisons>) {
        let (mut new, mut comparisons) = (false, None);
        let Some(map) = &self.coverage else {
            return (new, comparisons);
        };
        // The map is zero in golden RAM, so only pages that the run wrote can matter.
        for page in self.snapshot.dirty_pages() {
            if let Some(index) = map.iter().position(|gpa| *gpa == page.gpa) {
                if index == COMPARISONS_PAGE {
                    // SAFETY: the page belongs to this worker, and any bytes make a valid value.
                    comparisons = Some(unsafe { *phys_as_ref::<Comparisons>(mem, page.scratch_hpa) });
                } else {
                    let bytes = unsafe { phys_as_ref::<[u8; 4096]>(mem, page.scratch_hpa) };
                    new |= self.feedback.merge(index, bytes);
                }
            }
        }
        (new, comparisons)
    }

    /// Remember a crash, with what the guest wrote about it.
    fn record_crash<M: PhysMemory>(&self, mem: &M, crash: CrashReport, input: &[u8]) {
        self.crashes.record(crash, input, |report| {
            if let Some((va, size)) = self.report_buffer {
                let guest = GuestMemory { mem, cr3: crash.cpu.cr3, npt_root: self.npt_root };
                report.store_text(&guest, va, size);
            }
        });
    }

    /// Describe a fatal failure, with the exception that led to it if there was one.
    fn fatal_crash(&self, found: &Diagnosis) -> CrashReport {
        let user = found.cpu.cpl == 3;
        let seen = found.from_exception.then(|| self.faults.original(user, &found.hints));
        let mut crash = CrashReport {
            iteration: self.counters.executions + 1,
            vector: None,
            rip: found.rip,
            cr2: 0,
            error_code: 0,
            cpu: found.cpu,
            fatal: Some(found.fatal),
        };
        if let Some(fault) = seen.flatten() {
            crash.vector = Some(fault.vector);
            crash.rip = fault.rip;
            crash.cr2 = fault.cr2;
            crash.error_code = fault.error_code;
            crash.cpu = fault.cpu;
        } else if let Some(fault) = found.fault {
            crash.vector = Some(fault.vector);
            crash.cr2 = fault.cr2;
        }
        crash
    }

    fn finish_iteration<M: PhysMemory>(&mut self, mem: &M, flush_by_asid: bool) {
        self.counters.executions += 1;
        if self.reset_state(mem, flush_by_asid).is_err() {
            self.counters.reset_failures += 1;
            self.gaps.record(GapKind::Reset, 0, 0, &[]);
        }
    }

    fn reset_state<M: PhysMemory>(
        &mut self,
        mem: &M,
        flush_by_asid: bool,
    ) -> Result<u64, SnapshotError> {
        let vmcb = unsafe { phys_as_mut::<Vmcb>(mem, self.guest_vmcb_pa) };
        let tsc = unsafe { core::arch::x86_64::_rdtsc() };
        self.snapshot.restore(
            vmcb,
            &mut self.guest_regs,
            &mut self.guest_xsave,
            self.npt_root,
            mem,
            tsc,
            flush_by_asid,
        )
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::{boxed::Box, format, vec::Vec};

    use super::*;

    #[test]
    fn gap_table_counts_distinct_gaps() {
        // SAFETY: every field is an atomic integer, so zeroed memory is valid.
        let table = unsafe { Box::<GapTable>::new_zeroed().assume_init() };
        table.record(GapKind::MissingPage, 0x5000, 0x10, b"first");
        table.record(GapKind::MissingPage, 0x5000, 0x20, b"second");
        table.record(GapKind::Msr, 0x5000, 0x30, &[]);
        let found: Vec<_> = table
            .iter()
            .map(|(kind, detail, rip, count, input)| (kind, detail, rip, count, format!("{input}")))
            .collect();
        assert_eq!(
            found,
            [
                (GapKind::MissingPage, 0x5000, 0x10, 2, "(5 bytes): 6669727374".into()),
                (GapKind::Msr, 0x5000, 0x30, 1, "(0 bytes): ".into()),
            ]
        );
        for i in 0..100 {
            table.record(GapKind::Port, i, 0, &[]);
        }
        assert_eq!(table.iter().count(), MAX_GAPS);
    }

    #[test]
    fn crash_table_keeps_first_run_of_each_site() {
        // SAFETY: every field is an integer, so zeroed memory is valid.
        let table = unsafe { Box::<CrashTable>::new_zeroed().assume_init() };
        assert_eq!(table.iter().count(), 0);
        let crash = |iteration, vector, rip| CrashReport {
            iteration,
            vector: Some(vector),
            rip,
            cr2: 0xDEAD_BEEF,
            error_code: 2,
            ..Default::default()
        };
        let long = [0xA5; MAX_MUTATION_LEN];
        table.record(crash(1, 0, 0x1000), &long, |_| ()); // vector 0 is #DE, not a free record
        table.record(crash(2, 14, 0x1000), b"pf", |_| ());
        table.record(crash(3, 14, 0x1000), b"later", |_| ());
        let found: Vec<_> = table.iter().map(|(c, input, _)| (c, format!("{input}"))).collect();
        assert_eq!(
            found,
            [
                (crash(1, 0, 0x1000), format!("(4096 bytes): {}", "a5".repeat(4096))),
                (crash(2, 14, 0x1000), "(2 bytes): 7066".into()),
            ]
        );
        for rip in 0..100 {
            table.record(crash(4, 6, rip), b"", |_| ());
        }
        assert_eq!(table.iter().count(), MAX_CRASHES);
        assert_eq!(table.iter().next().unwrap().0, crash(1, 0, 0x1000));
    }

    #[test]
    fn guest_text_ends_at_zero_or_the_limit() {
        struct Text(Vec<u8>);
        impl ReadGuest for Text {
            fn read(&self, va: u64, buf: &mut [u8]) -> bool {
                let bytes = self.0.get(va as usize..va as usize + buf.len());
                bytes.map(|bytes| buf.copy_from_slice(bytes)).is_some()
            }
        }
        // SAFETY: every field is an atomic integer, so zeroed memory is valid.
        let saved = unsafe { Box::<SavedBytes>::new_zeroed().assume_init() };
        let lines = |text: &str, max| {
            let mut bytes = text.as_bytes().to_vec();
            bytes.resize(1024, 0);
            saved.store_text(&Text(bytes), 0, max);
            saved.text_lines().map(|line| format!("{line}")).collect::<Vec<_>>()
        };
        let long = "x".repeat(100);
        assert_eq!(lines(&format!("one\n\n\ttwo\x7F\n{long}\n"), 1024), ["one", " two ", &long]);
        assert_eq!(lines("one\ntwo", 5), ["one", "t"]);
        assert!(lines("", 1024).is_empty());
        saved.store_text(&Text(Vec::new()), 0, 1024);
        assert!(saved.is_empty());
    }

    #[test]
    fn crash_line_names_the_mode() {
        let mut crash = CrashReport {
            vector: Some(14),
            rip: 0x1000,
            cr2: 0xDEAD,
            error_code: 6,
            ..Default::default()
        };
        assert_eq!(format!("{crash}"), "vec=#14 RIP=0x1000 CR2=0xdead ERR=0x6 MODE=kernel");
        crash.cpu.cpl = 3;
        assert!(format!("{crash}").ends_with(" MODE=user"));
        let fatal = |code| Fatal {
            kind: super::super::fatal::FatalKind::Abort,
            address: 0x4000,
            code,
            callers: Default::default(),
        };
        crash.fatal = Some(fatal(7));
        assert!(format!("{crash}").ends_with(" MODE=user FAILED=abort@0x4000 CODE=0x7"));
        // The original exception identifies the crash, whatever follows it.
        assert_eq!(crash.key(), (Some(14), 0x1000));
        crash.vector = None;
        assert!(format!("{crash}").starts_with("vec=none RIP=0x1000 "));
        assert_eq!(crash.key().0, None);
    }
}
