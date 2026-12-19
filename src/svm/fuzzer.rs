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

use x86_64::PhysAddr;

use super::SvmCapabilities;
use super::paging::{NPT_RO_FLAGS, NPT_RW_FLAGS, PAGE_SIZE_4K, PagingError, map_4k};
use super::passthrough::{
    CpuidFilter, MsrExitResult, handle_efer_msr_exit, handle_passthrough_cpuid,
    init_efer_shadow_msrpm, inject_ud,
};
use super::snapshot::{
    HYPERCALL_PING_REPLY, SnapshotEngine, SnapshotError, decode_hypercall, hypercall,
};
use super::static_snapshot::StaticSnapshotHeader;
use super::vmcb::{GuestRegisters, Iopm, Msrpm, Vmcb, XSaveArea, exit_code, npf_info1};
use super::vmrun::{svm_vmrun_xsave, vmrun_flags};
use crate::utils::{PhysMemory, ScratchFramePool, phys_as_mut};

/// Maximum input payload bytes mutated per fuzz iteration.
pub const MAX_MUTATION_LEN: usize = 4096;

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
}

/// Fast, deterministic `no_std` 64-bit PRNG (xorshift64*).
#[derive(Debug, Clone, Copy)]
pub struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

/// Interesting boundary byte values used during mutation.
const INTERESTING_U8: [u8; 9] = [0x00, 0x01, 0x7F, 0x80, 0xFF, b'A', b'B', b'/', b'%'];
/// Interesting 16-bit boundary values.
const INTERESTING_U16: [u16; 6] = [0x0000, 0x0001, 0x00FF, 0x7FFF, 0x8000, 0xFFFF];
/// Interesting 32-bit boundary values.
const INTERESTING_U32: [u32; 6] = [
    0x0000_0000,
    0x0000_0001,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x4141_4141,
];

/// In-place havoc/bit-flip/boundary mutator starting from a seed corpus buffer.
pub struct FuzzMutator {
    rng: XorShift64Star,
    seed: [u8; MAX_MUTATION_LEN],
    seed_len: usize,
    max_len: usize,
    pub current: [u8; MAX_MUTATION_LEN],
    pub current_len: usize,
}

impl FuzzMutator {
    pub fn new(rng_seed: u64, initial_seed: &[u8], max_len: usize) -> Self {
        let capped_max = max_len.min(MAX_MUTATION_LEN);
        let copy_len = initial_seed.len().min(capped_max);
        let mut seed = [0u8; MAX_MUTATION_LEN];
        seed[..copy_len].copy_from_slice(&initial_seed[..copy_len]);
        let mut current = [0u8; MAX_MUTATION_LEN];
        current[..copy_len].copy_from_slice(&initial_seed[..copy_len]);
        Self {
            rng: XorShift64Star::new(rng_seed),
            seed,
            seed_len: copy_len,
            max_len: capped_max,
            current,
            current_len: copy_len.max(1).min(capped_max),
        }
    }

    /// Generate the next mutated input slice from the seed corpus.
    pub fn mutate_next(&mut self) -> &[u8] {
        if self.max_len == 0 {
            self.current_len = 0;
            return &[];
        }

        // Start from the golden seed on every iteration (stateless mutation over
        // golden corpus) with occasional stacked havoc mutations.
        let base_len = if self.seed_len > 0 {
            self.current[..self.seed_len].copy_from_slice(&self.seed[..self.seed_len]);
            self.seed_len
        } else {
            let l = (self.rng.next_usize(self.max_len) + 1).min(self.max_len);
            for b in &mut self.current[..l] {
                *b = self.rng.next_u64() as u8;
            }
            l
        };

        let mut len = base_len;
        let ops = 1 + self.rng.next_usize(4);
        for _ in 0..ops {
            let choice = self.rng.next_usize(7);
            match choice {
                // Single-bit flip
                0 if len > 0 => {
                    let pos = self.rng.next_usize(len);
                    let bit = 1u8 << self.rng.next_usize(8);
                    self.current[pos] ^= bit;
                }
                // Random byte overwrite
                1 if len > 0 => {
                    let pos = self.rng.next_usize(len);
                    self.current[pos] = self.rng.next_u64() as u8;
                }
                // Small arithmetic delta (+/- 1..16)
                2 if len > 0 => {
                    let pos = self.rng.next_usize(len);
                    let delta = (1 + self.rng.next_usize(16)) as u8;
                    if (self.rng.next_u64() & 1) == 0 {
                        self.current[pos] = self.current[pos].wrapping_add(delta);
                    } else {
                        self.current[pos] = self.current[pos].wrapping_sub(delta);
                    }
                }
                // Interesting u8 boundary value
                3 if len > 0 => {
                    let pos = self.rng.next_usize(len);
                    let v = INTERESTING_U8[self.rng.next_usize(INTERESTING_U8.len())];
                    self.current[pos] = v;
                }
                // Interesting u16 boundary value
                4 if len >= 2 => {
                    let pos = self.rng.next_usize(len - 1);
                    let v = INTERESTING_U16[self.rng.next_usize(INTERESTING_U16.len())];
                    self.current[pos..pos + 2].copy_from_slice(&v.to_le_bytes());
                }
                // Interesting u32 boundary value
                5 if len >= 4 => {
                    let pos = self.rng.next_usize(len - 3);
                    let v = INTERESTING_U32[self.rng.next_usize(INTERESTING_U32.len())];
                    self.current[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                }
                // Resize within [1..=max_len] and fill new tail bytes
                _ => {
                    let new_len = (1 + self.rng.next_usize(self.max_len)).min(self.max_len);
                    if new_len > len {
                        for b in &mut self.current[len..new_len] {
                            *b = self.rng.next_u64() as u8;
                        }
                    }
                    len = new_len;
                }
            }
        }

        self.current_len = len;
        &self.current[..len]
    }
}

/// Classification of one completed static-snapshot fuzzing iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuzzCaseOutcome {
    /// Target finished cleanly (`VMMCALL(FUZZ_DONE)`, `HLT`, or reached `stop_rip`).
    NormalCompletion,
    /// Target triggered a CPU exception (`#DE`, `#UD`, `#GP`, `#PF`, `#DF`, `#SS`, `#OF`, `#BP`).
    Crash {
        vector: u8,
        rip: u64,
        cr2: u64,
        error_code: u64,
    },
    /// Target attempted hardware port I/O (`IOIO_PROT` bailout).
    IoBailout { info1: u64 },
    /// Target accessed unmapped MMIO / non-present physical memory (`#NPF` bailout).
    MmioBailout { gpa: u64 },
    /// Target exceeded the per-iteration cycle or exit budget.
    Timeout { cycles: u64 },
    /// Target dirtied more pages than this worker's scratch frame pool holds.
    DirtyLimitExceeded,
    /// Input injection failed to translate `input_gva` through guest `CR3`.
    InjectionFailed { gva: u64 },
}

/// Recorded crash artifact captured by a worker when it finds a crash.
#[derive(Clone, Copy)]
pub struct CrashReport {
    pub valid: bool,
    pub worker_id: usize,
    pub iteration: u64,
    pub vector: u8,
    pub rip: u64,
    pub cr2: u64,
    pub error_code: u64,
    pub input_len: usize,
    pub input: [u8; 256],
}

impl CrashReport {
    pub const fn empty() -> Self {
        Self {
            valid: false,
            worker_id: 0,
            iteration: 0,
            vector: 0,
            rip: 0,
            cr2: 0,
            error_code: 0,
            input_len: 0,
            input: [0u8; 256],
        }
    }
}

/// Per-worker execution counters (owned exclusively by one core; zero lock contention).
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkerCounters {
    pub executions: u64,
    pub normal_completions: u64,
    pub crashes: u64,
    pub io_bailouts: u64,
    pub mmio_bailouts: u64,
    pub timeouts: u64,
    pub dirty_limit_hits: u64,
    pub cow_faults: u64,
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
    pub stop_rip: u64,
    pub max_cycles: u64,
    pub use_xsave: bool,

    pub guest_regs: GuestRegisters,
    pub guest_xsave: XSaveArea,
    pub host_xsave: XSaveArea,
    pub cpuid_filter: CpuidFilter,
    pub snapshot: SnapshotEngine<MAX_DIRTY, POOL_CAP>,
    pub mutator: FuzzMutator,
    pub counters: WorkerCounters,
    pub first_crash: CrashReport,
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
        seed_bytes: &[u8],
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
            init_efer_shadow_msrpm(phys_as_mut::<Msrpm>(mem, msrpm_pa));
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
                    PhysAddr::new(seg.hpa.as_u64() + off),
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
            core::ptr::addr_of_mut!((*dst).stop_rip).write(header.stop_rip);
            core::ptr::addr_of_mut!((*dst).max_cycles).write(if header.max_cycles == 0 {
                50_000_000
            } else {
                header.max_cycles
            });
            core::ptr::addr_of_mut!((*dst).use_xsave).write(use_xsave);

            core::ptr::addr_of_mut!((*dst).guest_regs).write(header.regs);
            core::ptr::addr_of_mut!((*dst).guest_xsave).write(header.xsave);
            core::ptr::addr_of_mut!((*dst).host_xsave).write(XSaveArea::new_initial());
            core::ptr::addr_of_mut!((*dst).cpuid_filter).write(CpuidFilter::default());
            SnapshotEngine::init_in_place(core::ptr::addr_of_mut!((*dst).snapshot), scratch_pool);
            core::ptr::addr_of_mut!((*dst).mutator).write(FuzzMutator::new(
                rng_seed,
                seed_bytes,
                header.input_max_len as usize,
            ));
            core::ptr::addr_of_mut!((*dst).counters).write(WorkerCounters::default());
            core::ptr::addr_of_mut!((*dst).first_crash).write(CrashReport::empty());

            let tsc = core::arch::x86_64::_rdtsc();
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
        let flush_by_asid = self.capabilities.flush_by_asid;
        let run_flags = if self.use_xsave {
            vmrun_flags::USE_XSAVE
        } else {
            0
        };

        // 1. Mutate next input and inject into guest virtual memory via CoW.
        let mutated_len = if self.input_gva != 0 && self.input_max_len > 0 {
            let input_slice = self.mutator.mutate_next();
            let len = input_slice.len();
            let vmcb_cr3 = unsafe { phys_as_mut::<Vmcb>(mem, self.guest_vmcb_pa).save.cr3 };
            if let Err(SnapshotError::TranslationFailed { gva }) = self
                .snapshot
                .inject_guest_bytes(mem, vmcb_cr3, self.npt_root, self.input_gva, input_slice)
            {
                self.counters.executions += 1;
                let _ = self.reset_state(mem, flush_by_asid);
                return FuzzCaseOutcome::InjectionFailed { gva };
            }
            if self.input_len_gva != 0 {
                let len_bytes = (len as u64).to_le_bytes();
                let _ = self.snapshot.inject_guest_bytes(
                    mem,
                    vmcb_cr3,
                    self.npt_root,
                    self.input_len_gva,
                    &len_bytes,
                );
            }
            len
        } else {
            0
        };

        // 2. Run guest inside AMD-V until completion, crash, bailout, or timeout.
        let start_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let max_exits = 4096u32;
        let mut exit_count = 0u32;

        let outcome = loop {
            exit_count += 1;
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            let elapsed = now_tsc.wrapping_sub(start_tsc);
            if elapsed > self.max_cycles || exit_count > max_exits {
                self.counters.timeouts += 1;
                break FuzzCaseOutcome::Timeout { cycles: elapsed };
            }

            {
                let vmcb = unsafe { phys_as_mut::<Vmcb>(mem, self.guest_vmcb_pa) };
                vmcb.control.vmcb_clean = 0;
                vmcb.control.nrip = 0;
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
                                break FuzzCaseOutcome::DirtyLimitExceeded;
                            }
                            Err(_) => {
                                self.counters.mmio_bailouts += 1;
                                break FuzzCaseOutcome::MmioBailout { gpa: info2 };
                            }
                        }
                    } else {
                        self.counters.mmio_bailouts += 1;
                        break FuzzCaseOutcome::MmioBailout { gpa: info2 };
                    }
                }

                exit_code::HLT => {
                    self.counters.normal_completions += 1;
                    break FuzzCaseOutcome::NormalCompletion;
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

                exit_code::PAUSE => {
                    self.advance_rip(vmcb, 2);
                }

                exit_code::MSR => {
                    let is_write = info1 != 0;
                    match handle_efer_msr_exit(vmcb, &mut self.guest_regs, is_write) {
                        MsrExitResult::Handled => self.advance_rip(vmcb, 2),
                        MsrExitResult::InjectedGp => {}
                        MsrExitResult::Unhandled(_) => {
                            self.counters.io_bailouts += 1;
                            break FuzzCaseOutcome::IoBailout { info1 };
                        }
                    }
                }

                exit_code::IOIO => {
                    self.counters.io_bailouts += 1;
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
                    let rip = vmcb.save.rip;
                    let cr2 = if vector == 14 { info2 } else { vmcb.save.cr2 };
                    self.counters.crashes += 1;
                    if !self.first_crash.valid {
                        self.first_crash.valid = true;
                        self.first_crash.worker_id = self.worker_id;
                        self.first_crash.iteration = self.counters.executions + 1;
                        self.first_crash.vector = vector;
                        self.first_crash.rip = rip;
                        self.first_crash.cr2 = cr2;
                        self.first_crash.error_code = info1;
                        let copy_n = mutated_len.min(self.first_crash.input.len());
                        self.first_crash.input_len = copy_n;
                        self.first_crash.input[..copy_n]
                            .copy_from_slice(&self.mutator.current[..copy_n]);
                    }
                    break FuzzCaseOutcome::Crash {
                        vector,
                        rip,
                        cr2,
                        error_code: info1,
                    };
                }

                exit_code::SHUTDOWN => {
                    let rip = vmcb.save.rip;
                    self.counters.crashes += 1;
                    break FuzzCaseOutcome::Crash {
                        vector: 8,
                        rip,
                        cr2: vmcb.save.cr2,
                        error_code: 0,
                    };
                }

                _ => {
                    self.counters.io_bailouts += 1;
                    break FuzzCaseOutcome::IoBailout { info1: code };
                }
            }
        };

        // 3. Reset this worker's private NPT dirty pages and CPU/FPU state back to golden.
        self.counters.executions += 1;
        let _ = self.reset_state(mem, flush_by_asid);
        outcome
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
    use super::*;

    #[test]
    fn xorshift_and_mutator_produce_diverse_deterministic_inputs() {
        let mut m1 = FuzzMutator::new(42, b"BLOG_SEED_0001", 64);
        let mut m2 = FuzzMutator::new(42, b"BLOG_SEED_0001", 64);

        let mut changed_count = 0usize;
        for _ in 0..32 {
            let a = m1.mutate_next().to_vec();
            let b = m2.mutate_next().to_vec();
            assert_eq!(a, b);
            assert!(!a.is_empty() && a.len() <= 64);
            if a.as_slice() != b"BLOG_SEED_0001" {
                changed_count += 1;
            }
        }
        assert!(changed_count >= 25);
    }
}
