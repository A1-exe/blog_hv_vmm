//! AMD-V (SVM) hypervisor initialization, virtual machine setup, pass-through
//! mode, single-core NPT CoW snapshotting, and exit loop.

pub mod ap_trampoline;
pub mod corpus;
pub mod exceptions;
pub mod fatal;
pub mod fuzzer;
pub mod lapic;
pub mod live_registers;
pub mod mutator;
pub mod paging;
pub mod passthrough;
pub mod snapshot;
pub mod preload;
pub mod records;
pub mod static_snapshot;
pub mod vmcb;
pub mod vmrun;

use raw_cpuid::CpuId;
use x86_64::{
    PhysAddr,
    registers::model_specific::{Efer, EferFlags, Msr},
};

use crate::utils::{PhysMemory, phys_as_mut, phys_as_ref};
use paging::{PTE_PRESENT, PTE_USER, PTE_WRITABLE, PagingError, map_4k};
use vmcb::{
    DEFAULT_G_PAT, GuestRegisters, MSR_VM_CR, MSR_VM_HSAVE_PA, VM_CR_SVMDIS, Vmcb, VmcbSeg,
    XSaveArea, exit_code, intercept_exception, intercept1, intercept2,
};

/// Default guest virtual address for the 4 KiB guest code page.
pub const GUEST_CODE_VADDR: u64 = 0x0000_0000_0000_1000;
/// Default guest virtual address for the 4 KiB guest data page.
pub const GUEST_DATA_VADDR: u64 = 0x0000_0000_0000_2000;
/// Default guest virtual address for the 4 KiB guest stack page.
pub const GUEST_STACK_VADDR: u64 = 0x0000_0000_0000_3000;
/// Initial guest stack pointer (top of the 4 KiB stack page).
pub const GUEST_STACK_TOP: u64 = GUEST_STACK_VADDR + 0x1000;

/// Hardware SVM capabilities reported by `CPUID Fn8000_000A`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SvmCapabilities {
    pub revision: u8,
    pub nasid: u32,
    pub npt: bool,
    pub nrip_save: bool,
    pub svm_lock: bool,
    pub vmcb_clean: bool,
    pub flush_by_asid: bool,
    pub decode_assists: bool,
}

/// Errors from SVM detection, VM setup, or guest execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvmError {
    /// CPU does not advertise SVM (`CPUID Fn8000_0001_ECX[2] == 0`).
    NotSupported,
    /// Firmware disabled SVM and locked it (`VM_CR.SVMDIS == 1`, `SVML == 0`).
    DisabledInBios,
    /// Firmware disabled SVM with an unlockable key (`VM_CR.SVMDIS == 1`, `SVML == 1`).
    DisabledWithKey,
    /// CPU reported fewer than 2 ASIDs (at least 1 guest ASID is required).
    InsufficientAsids,
    /// Host physical frame allocator ran out of memory.
    OutOfMemory,
    /// Failed to construct guest or nested page tables.
    Paging(PagingError),
    /// Guest payload exceeds the single 4 KiB guest code page.
    CodeTooLarge { size: usize, max: usize },
    /// `VMRUN` rejected the VMCB state with `VMEXIT_INVALID` (`-1`).
    InvalidVmcbState,
    /// Guest triggered an unhandled `#VMEXIT`.
    UnexpectedVmExit {
        exit_code: u64,
        exit_info_1: u64,
        exit_info_2: u64,
        rip: u64,
    },
    /// Guest exceeded the caller's safety limit on `#VMEXIT` iterations.
    MaxExitsExceeded,
}

impl From<PagingError> for SvmError {
    fn from(err: PagingError) -> Self {
        Self::Paging(err)
    }
}

/// Check whether AMD-V (SVM) is present and allowed by firmware.
///
/// Follows the detection algorithm in AMD64 Architecture Programmer's Manual
/// Volume 2, Section 15.4 ("Enabling SVM").
pub fn check_svm_support() -> Result<SvmCapabilities, SvmError> {
    let cpuid = CpuId::new();

    let ext_features = cpuid
        .get_extended_processor_and_feature_identifiers()
        .ok_or(SvmError::NotSupported)?;
    if !ext_features.has_svm() {
        return Err(SvmError::NotSupported);
    }

    let svm_info = cpuid.get_svm_info().ok_or(SvmError::NotSupported)?;

    // SAFETY: `CPUID` confirmed SVM support, so `MSR VM_CR` (0xC001_0114) exists.
    let vm_cr = unsafe { Msr::new(MSR_VM_CR).read() };
    if (vm_cr & VM_CR_SVMDIS) != 0 {
        if svm_info.has_svm_lock() {
            return Err(SvmError::DisabledWithKey);
        } else {
            return Err(SvmError::DisabledInBios);
        }
    }

    let nasid = svm_info.supported_asids();
    if nasid < 2 {
        return Err(SvmError::InsufficientAsids);
    }

    Ok(SvmCapabilities {
        revision: svm_info.revision(),
        nasid,
        npt: svm_info.has_nested_paging(),
        nrip_save: svm_info.has_nrip(),
        svm_lock: svm_info.has_svm_lock(),
        vmcb_clean: svm_info.has_vmcb_clean_bits(),
        flush_by_asid: svm_info.has_flush_by_asid(),
        decode_assists: svm_info.has_decode_assists(),
    })
}

/// Enable SVM on the current logical processor by setting `EFER.SVME`.
///
/// # Safety
/// The caller must verify that `check_svm_support()` succeeded before enabling `EFER.SVME`.
pub unsafe fn enable_svm() {
    unsafe {
        Efer::update(|flags| *flags |= EferFlags::SECURE_VIRTUAL_MACHINE_ENABLE);
    }
}

/// Host-side AMD-V hypervisor state.
pub struct Hypervisor {
    capabilities: SvmCapabilities,
    hsave_pa: PhysAddr,
    host_vmcb_pa: PhysAddr,
    next_asid: u32,
}

impl Hypervisor {
    /// Detect AMD-V support, enable `EFER.SVME`, and initialize `VM_HSAVE_PA`.
    pub fn new(mem: &mut impl PhysMemory) -> Result<Self, SvmError> {
        let capabilities = check_svm_support()?;

        // SAFETY: `check_svm_support()` verified SVM is present and unlocked.
        unsafe { enable_svm() };

        let hsave_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        let host_vmcb_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;

        // SAFETY: `EFER.SVME` is enabled and `hsave_pa` is a 4 KiB-aligned frame.
        unsafe {
            Msr::new(MSR_VM_HSAVE_PA).write(hsave_pa.as_u64());
        }

        Ok(Self {
            capabilities,
            hsave_pa,
            host_vmcb_pa,
            next_asid: 1,
        })
    }

    /// Return the hardware SVM capabilities discovered during initialization.
    pub fn capabilities(&self) -> SvmCapabilities {
        self.capabilities
    }

    /// Return the physical address programmed into `MSR VM_HSAVE_PA`.
    pub fn hsave_pa(&self) -> PhysAddr {
        self.hsave_pa
    }

    /// Return the physical address of the host `VMSAVE`/`VMLOAD` frame.
    pub fn host_vmcb_pa(&self) -> PhysAddr {
        self.host_vmcb_pa
    }

    /// Create a new 64-bit long-mode VM, enabling Nested Paging automatically
    /// when the CPU advertises NPT support.
    pub fn create_vm(&mut self, mem: &mut impl PhysMemory) -> Result<Vm, SvmError> {
        self.create_vm_with_npt(mem, self.capabilities.npt)
    }

    /// Create a new 64-bit long-mode VM with explicit Nested Paging selection.
    pub fn create_vm_with_npt(
        &mut self,
        mem: &mut impl PhysMemory,
        use_npt: bool,
    ) -> Result<Vm, SvmError> {
        let asid = self.next_asid;
        if asid >= self.capabilities.nasid {
            return Err(SvmError::InsufficientAsids);
        }
        self.next_asid += 1;

        let npt_enabled = use_npt && self.capabilities.npt;

        let guest_vmcb_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        let guest_pml4_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        let code_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        let data_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        let stack_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        let guest_xsave_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        let host_xsave_pa = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
        unsafe {
            *phys_as_mut::<XSaveArea>(mem, guest_xsave_pa) = XSaveArea::new_initial();
            *phys_as_mut::<XSaveArea>(mem, host_xsave_pa) = XSaveArea::new_initial();
        }

        // Record guest page-table frames so NPT setup can identity-map them.
        let mut guest_pt_frames = [PhysAddr::zero(); 16];
        let mut guest_pt_count = 0usize;
        let mut pt_overflow = false;
        guest_pt_frames[guest_pt_count] = guest_pml4_pa;
        guest_pt_count += 1;

        let guest_flags = PTE_PRESENT | PTE_WRITABLE;
        let guest_inter = PTE_PRESENT | PTE_WRITABLE | PTE_USER;

        let mut record_pt = |pa: PhysAddr| {
            if guest_pt_count < guest_pt_frames.len() {
                guest_pt_frames[guest_pt_count] = pa;
                guest_pt_count += 1;
            } else {
                pt_overflow = true;
            }
        };

        map_4k(
            mem,
            guest_pml4_pa,
            GUEST_CODE_VADDR,
            code_pa,
            guest_flags,
            guest_inter,
            &mut record_pt,
        )?;
        map_4k(
            mem,
            guest_pml4_pa,
            GUEST_DATA_VADDR,
            data_pa,
            guest_flags,
            guest_inter,
            &mut record_pt,
        )?;
        map_4k(
            mem,
            guest_pml4_pa,
            GUEST_STACK_VADDR,
            stack_pa,
            guest_flags,
            guest_inter,
            &mut record_pt,
        )?;

        if pt_overflow {
            return Err(SvmError::OutOfMemory);
        }

        let npt_pml4_pa = if npt_enabled {
            let npt_root = mem.allocate_zeroed_frame().ok_or(SvmError::OutOfMemory)?;
            // AMD-V walks Nested Page Tables with user-mode permissions for all
            // guest accesses, so every NPT level must set `PTE_USER`.
            let npt_flags = PTE_PRESENT | PTE_WRITABLE | PTE_USER;

            for &pt_frame in &guest_pt_frames[..guest_pt_count] {
                map_4k(
                    mem,
                    npt_root,
                    pt_frame.as_u64(),
                    pt_frame,
                    npt_flags,
                    npt_flags,
                    |_| {},
                )?;
            }
            for frame in [code_pa, data_pa, stack_pa] {
                map_4k(
                    mem,
                    npt_root,
                    frame.as_u64(),
                    frame,
                    npt_flags,
                    npt_flags,
                    |_| {},
                )?;
            }
            Some(npt_root)
        } else {
            None
        };

        // Initialize VMCB control and 64-bit long-mode guest save state.
        // SAFETY: `guest_vmcb_pa` is a freshly allocated, zeroed 4 KiB frame.
        let vmcb = unsafe { phys_as_mut::<Vmcb>(mem, guest_vmcb_pa) };
        init_long_mode_vmcb(vmcb, asid, guest_pml4_pa, npt_pml4_pa);

        Ok(Vm {
            asid,
            guest_vmcb_pa,
            guest_pml4_pa,
            npt_pml4_pa,
            code_pa,
            data_pa,
            stack_pa,
            guest_xsave_pa,
            host_xsave_pa,
            regs: GuestRegisters::default(),
            has_run: false,
        })
    }
}

/// Populate a zeroed VMCB with valid 64-bit ring-0 guest state and intercepts.
fn init_long_mode_vmcb(
    vmcb: &mut Vmcb,
    asid: u32,
    guest_pml4_pa: PhysAddr,
    npt_pml4_pa: Option<PhysAddr>,
) {
    // Control Area
    vmcb.control.intercept_exceptions = intercept_exception::UD
        | intercept_exception::DF
        | intercept_exception::GP
        | intercept_exception::PF;

    vmcb.control.intercept_misc1 =
        intercept1::INTR | intercept1::CPUID | intercept1::HLT | intercept1::SHUTDOWN;

    // `INTERCEPT_VMRUN` is mandatory in AMD-V; `INTERCEPT_VMMCALL` captures guest hypercalls.
    vmcb.control.intercept_misc2 = intercept2::VMRUN | intercept2::VMMCALL;

    vmcb.control.guest_asid = asid;
    // Flush TLB on first VMRUN to guarantee fresh guest translations.
    vmcb.control.tlb_control = 1;
    vmcb.control.vmcb_clean = 0;

    if let Some(n_cr3) = npt_pml4_pa {
        vmcb.control.np_enable = 1;
        vmcb.control.n_cr3 = n_cr3.as_u64();
    }

    // State Save Area: 64-bit long mode, ring 0
    // CS: Present, DPL=0, Code/Read/Accessed (0x9B), L=1 (bit 9), D=0 (bit 10) -> 0x029B
    vmcb.save.cs = VmcbSeg {
        selector: 0x0008,
        attrib: 0x029B,
        limit: 0xFFFF_FFFF,
        base: 0,
    };

    // Data/Stack segments: Present, DPL=0, Data/RW/Accessed (0x93), D/B=1, G=1 -> 0x0C93
    let data_seg = VmcbSeg {
        selector: 0x0010,
        attrib: 0x0C93,
        limit: 0xFFFF_FFFF,
        base: 0,
    };
    vmcb.save.ss = data_seg;
    vmcb.save.ds = data_seg;
    vmcb.save.es = data_seg;
    vmcb.save.fs = data_seg;
    vmcb.save.gs = data_seg;

    // Valid system descriptors for VMLOAD/VMSAVE consistency
    vmcb.save.tr = VmcbSeg {
        selector: 0x0000,
        attrib: 0x008B, // Present, 64-bit busy TSS
        limit: 0x0000_0067,
        base: 0,
    };
    vmcb.save.ldtr = VmcbSeg {
        selector: 0x0000,
        attrib: 0x0082, // Present, LDT
        limit: 0x0000_FFFF,
        base: 0,
    };
    vmcb.save.gdtr = VmcbSeg {
        selector: 0,
        attrib: 0,
        limit: 0x0000_FFFF,
        base: 0,
    };
    vmcb.save.idtr = VmcbSeg {
        selector: 0,
        attrib: 0,
        limit: 0x0000_FFFF,
        base: 0,
    };

    vmcb.save.cpl = 0;

    // CR0: PE | MP | ET | NE | WP | PG
    vmcb.save.cr0 = 0x8005_0033;
    // CR4: PAE (required for 64-bit long mode)
    vmcb.save.cr4 = 0x0000_0020;
    vmcb.save.cr3 = guest_pml4_pa.as_u64();

    // EFER: LME (bit 8) | LMA (bit 10) | SVME (bit 12, mandatory for VMRUN)
    vmcb.save.efer = (1 << 8) | (1 << 10) | (1 << 12);

    // Architectural reset values for DR6/DR7 (upper 32 bits must be zero)
    vmcb.save.dr6 = 0xFFFF_0FF0;
    vmcb.save.dr7 = 0x0000_0400;

    // RFLAGS: reserved bit 1 set, interrupts disabled inside guest (IF = 0)
    vmcb.save.rflags = 0x0000_0002;
    vmcb.save.rip = GUEST_CODE_VADDR;
    vmcb.save.rsp = GUEST_STACK_TOP;
    vmcb.save.rax = 0;
    vmcb.save.g_pat = DEFAULT_G_PAT;
}

/// Snapshot of metadata captured immediately after a `#VMEXIT`.
#[derive(Debug, Clone, Copy)]
pub struct VmExitInfo {
    pub exit_code: u64,
    pub exit_info_1: u64,
    pub exit_info_2: u64,
    pub exit_int_info: u64,
    pub nrip: u64,
    pub rip: u64,
    pub rax: u64,
}

/// Action that a VM-Exit handler returns to the run loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmExitAction {
    /// Resume guest execution via `VMRUN`.
    Continue,
    /// Stop the guest cleanly (for example after `VMEXIT_HLT`).
    Halt,
}

/// Execution metrics that `Vm::run` returns on completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmRunSummary {
    /// Number of guest-triggered VM-Exits passed to the handler (excluding host IRQs).
    pub handled_exits: usize,
    /// Number of transparent host physical interrupt exits (`VMEXIT_INTR`) serviced.
    pub host_intr_exits: usize,
    /// Final guest `RIP` when execution stopped.
    pub final_rip: u64,
    /// Final guest `RAX` when execution stopped.
    pub final_rax: u64,
}

/// A single-vCPU AMD-V virtual machine.
pub struct Vm {
    asid: u32,
    guest_vmcb_pa: PhysAddr,
    guest_pml4_pa: PhysAddr,
    npt_pml4_pa: Option<PhysAddr>,
    code_pa: PhysAddr,
    data_pa: PhysAddr,
    stack_pa: PhysAddr,
    guest_xsave_pa: PhysAddr,
    host_xsave_pa: PhysAddr,
    regs: GuestRegisters,
    has_run: bool,
}

impl Vm {
    pub fn asid(&self) -> u32 {
        self.asid
    }

    pub fn guest_vmcb_pa(&self) -> PhysAddr {
        self.guest_vmcb_pa
    }

    pub fn guest_pml4_pa(&self) -> PhysAddr {
        self.guest_pml4_pa
    }

    pub fn npt_pml4_pa(&self) -> Option<PhysAddr> {
        self.npt_pml4_pa
    }

    pub fn code_pa(&self) -> PhysAddr {
        self.code_pa
    }

    pub fn data_pa(&self) -> PhysAddr {
        self.data_pa
    }

    pub fn stack_pa(&self) -> PhysAddr {
        self.stack_pa
    }

    pub fn regs(&self) -> &GuestRegisters {
        &self.regs
    }

    pub fn regs_mut(&mut self) -> &mut GuestRegisters {
        &mut self.regs
    }

    pub fn guest_xsave<'a>(&self, mem: &'a impl PhysMemory) -> &'a XSaveArea {
        unsafe { phys_as_ref::<XSaveArea>(mem, self.guest_xsave_pa) }
    }

    pub fn guest_xsave_mut<'a>(&mut self, mem: &'a impl PhysMemory) -> &'a mut XSaveArea {
        unsafe { phys_as_mut::<XSaveArea>(mem, self.guest_xsave_pa) }
    }

    /// Borrow the guest VMCB immutably.
    pub fn vmcb<'a>(&self, mem: &'a impl PhysMemory) -> &'a Vmcb {
        // SAFETY: `guest_vmcb_pa` is a valid, initialized 4 KiB VMCB frame owned by `self`.
        unsafe { phys_as_ref::<Vmcb>(mem, self.guest_vmcb_pa) }
    }

    /// Borrow the guest VMCB mutably.
    pub fn vmcb_mut<'a>(&mut self, mem: &'a impl PhysMemory) -> &'a mut Vmcb {
        // SAFETY: `self` has exclusive ownership of `guest_vmcb_pa`.
        unsafe { phys_as_mut::<Vmcb>(mem, self.guest_vmcb_pa) }
    }

    /// Borrow the guest's 4 KiB data page (`GUEST_DATA_VADDR`).
    pub fn data_page<'a>(&self, mem: &'a impl PhysMemory) -> &'a [u8; 4096] {
        // SAFETY: `data_pa` is a valid 4 KiB frame owned by `self`.
        unsafe { phys_as_ref::<[u8; 4096]>(mem, self.data_pa) }
    }

    /// Borrow the guest's 4 KiB data page mutably.
    pub fn data_page_mut<'a>(&mut self, mem: &'a impl PhysMemory) -> &'a mut [u8; 4096] {
        // SAFETY: `self` has exclusive ownership of `data_pa`.
        unsafe { phys_as_mut::<[u8; 4096]>(mem, self.data_pa) }
    }

    /// Copy machine code bytes into the guest's 4 KiB code page and reset `RIP`
    /// to `GUEST_CODE_VADDR`.
    pub fn load_code(&mut self, mem: &impl PhysMemory, code: &[u8]) -> Result<(), SvmError> {
        if code.len() > 4096 {
            return Err(SvmError::CodeTooLarge {
                size: code.len(),
                max: 4096,
            });
        }

        // SAFETY: `code_pa` is a valid 4 KiB frame owned exclusively by `self`.
        let code_page = unsafe { phys_as_mut::<[u8; 4096]>(mem, self.code_pa) };
        code_page.fill(0);
        code_page[..code.len()].copy_from_slice(code);

        let vmcb = self.vmcb_mut(mem);
        vmcb.save.rip = GUEST_CODE_VADDR;
        vmcb.save.rsp = GUEST_STACK_TOP;
        Ok(())
    }

    /// Advance guest `RIP` past an intercepted instruction.
    ///
    /// Uses hardware-saved `nRIP` when the CPU supports `NRIP_SAVE` and populated
    /// `vmcb.control.nrip`; otherwise advances `RIP` by `fallback_len` bytes.
    pub fn advance_rip(&mut self, hv: &Hypervisor, mem: &impl PhysMemory, fallback_len: u64) {
        let vmcb = self.vmcb_mut(mem);
        if hv.capabilities().nrip_save && vmcb.control.nrip != 0 {
            vmcb.save.rip = vmcb.control.nrip;
        } else {
            vmcb.save.rip = vmcb.save.rip.wrapping_add(fallback_len);
        }
    }

    /// Execute the guest until the next `#VMEXIT`, preserving full FPU/SSE/AVX
    /// state across the world switch and honoring caller-set `tlb_control`
    /// (such as ASID flushes requested by `SnapshotEngine`).
    pub fn run_once_with_fpu(
        &mut self,
        hv: &Hypervisor,
        mem: &impl PhysMemory,
        use_xsave: bool,
    ) -> VmExitInfo {
        {
            let vmcb = self.vmcb_mut(mem);
            vmcb.control.vmcb_clean = 0;
            if !self.has_run && vmcb.control.tlb_control == 0 {
                vmcb.control.tlb_control = 1;
            }
        }

        let flags = if use_xsave {
            vmrun::vmrun_flags::USE_XSAVE
        } else {
            0
        };

        let guest_xsave_ptr = mem.phys_to_virt(self.guest_xsave_pa).as_mut_ptr::<XSaveArea>();
        let host_xsave_ptr = mem.phys_to_virt(self.host_xsave_pa).as_mut_ptr::<XSaveArea>();

        // SAFETY: `Hypervisor::new` enabled `EFER.SVME` and `VM_HSAVE_PA`;
        // `guest_xsave_ptr` and `host_xsave_ptr` are 4 KiB-aligned `XSaveArea` frames.
        unsafe {
            vmrun::svm_vmrun_xsave(
                self.guest_vmcb_pa.as_u64(),
                hv.host_vmcb_pa().as_u64(),
                &mut self.regs as *mut GuestRegisters,
                guest_xsave_ptr,
                host_xsave_ptr,
                flags,
            );
        }
        self.has_run = true;

        // Clear one-shot tlb_control after hardware consumed it.
        self.vmcb_mut(mem).control.tlb_control = 0;

        let vmcb = self.vmcb(mem);
        VmExitInfo {
            exit_code: vmcb.control.exit_code,
            exit_info_1: vmcb.control.exit_info_1,
            exit_info_2: vmcb.control.exit_info_2,
            exit_int_info: vmcb.control.exit_int_info,
            nrip: vmcb.control.nrip,
            rip: vmcb.save.rip,
            rax: vmcb.save.rax,
        }
    }

    /// Execute the guest until the next `#VMEXIT`.
    pub fn run_once(&mut self, hv: &Hypervisor, mem: &impl PhysMemory) -> VmExitInfo {
        {
            let vmcb = self.vmcb_mut(mem);
            vmcb.control.vmcb_clean = 0;
            // Flush TLB on the first run; preserve explicit TLB flush requests from snapshot restores.
            if !self.has_run && vmcb.control.tlb_control == 0 {
                vmcb.control.tlb_control = 1;
            }
        }

        // SAFETY: `Hypervisor::new` enabled `EFER.SVME` and configured `VM_HSAVE_PA`;
        // both VMCB physical addresses are 4 KiB-aligned and initialized.
        unsafe {
            vmrun::svm_vmrun(
                self.guest_vmcb_pa.as_u64(),
                hv.host_vmcb_pa().as_u64(),
                &mut self.regs as *mut GuestRegisters,
            );
        }
        self.has_run = true;
        self.vmcb_mut(mem).control.tlb_control = 0;

        let vmcb = self.vmcb(mem);
        VmExitInfo {
            exit_code: vmcb.control.exit_code,
            exit_info_1: vmcb.control.exit_info_1,
            exit_info_2: vmcb.control.exit_info_2,
            exit_int_info: vmcb.control.exit_int_info,
            nrip: vmcb.control.nrip,
            rip: vmcb.save.rip,
            rax: vmcb.save.rax,
        }
    }

    /// Run the guest in a VM-Exit dispatch loop with full FPU/SSE/AVX
    /// preservation and `&mut M` access (for NPT CoW snapshotting).
    pub fn run_with_fpu<M, F>(
        &mut self,
        hv: &Hypervisor,
        mem: &mut M,
        use_xsave: bool,
        max_exits: usize,
        mut on_exit: F,
    ) -> Result<VmRunSummary, SvmError>
    where
        M: PhysMemory,
        F: FnMut(&mut Vm, &Hypervisor, &mut M, VmExitInfo) -> Result<VmExitAction, SvmError>,
    {
        const MAX_HOST_INTR_EXITS: usize = 10_000;
        let mut handled_exits = 0usize;
        let mut host_intr_exits = 0usize;

        while handled_exits < max_exits {
            let exit = self.run_once_with_fpu(hv, mem, use_xsave);

            if exit.exit_code == exit_code::INVALID {
                return Err(SvmError::InvalidVmcbState);
            }

            if exit.exit_code == exit_code::INTR {
                host_intr_exits += 1;
                if host_intr_exits > MAX_HOST_INTR_EXITS {
                    return Err(SvmError::MaxExitsExceeded);
                }
                continue;
            }

            handled_exits += 1;
            match on_exit(self, hv, mem, exit)? {
                VmExitAction::Continue => continue,
                VmExitAction::Halt => {
                    let vmcb = self.vmcb(mem);
                    return Ok(VmRunSummary {
                        handled_exits,
                        host_intr_exits,
                        final_rip: vmcb.save.rip,
                        final_rax: vmcb.save.rax,
                    });
                }
            }
        }

        Err(SvmError::MaxExitsExceeded)
    }

    /// Run the guest in a VM-Exit dispatch loop until `on_exit` returns
    /// `VmExitAction::Halt` or an error occurs.
    ///
    /// Absorbs physical host interrupts (`VMEXIT_INTR`) transparently:
    /// `svm_vmrun` executes `STGI` on exit so the host IDT services the IRQ,
    /// and this loop re-enters the guest without modifying guest `RIP`.
    pub fn run<M, F>(
        &mut self,
        hv: &Hypervisor,
        mem: &M,
        max_exits: usize,
        mut on_exit: F,
    ) -> Result<VmRunSummary, SvmError>
    where
        M: PhysMemory,
        F: FnMut(&mut Vm, &Hypervisor, &M, VmExitInfo) -> Result<VmExitAction, SvmError>,
    {
        const MAX_HOST_INTR_EXITS: usize = 10_000;
        let mut handled_exits = 0usize;
        let mut host_intr_exits = 0usize;

        while handled_exits < max_exits {
            let exit = self.run_once(hv, mem);

            if exit.exit_code == exit_code::INVALID {
                return Err(SvmError::InvalidVmcbState);
            }

            if exit.exit_code == exit_code::INTR {
                host_intr_exits += 1;
                if host_intr_exits > MAX_HOST_INTR_EXITS {
                    return Err(SvmError::MaxExitsExceeded);
                }
                continue;
            }

            handled_exits += 1;
            match on_exit(self, hv, mem, exit)? {
                VmExitAction::Continue => continue,
                VmExitAction::Halt => {
                    let vmcb = self.vmcb(mem);
                    return Ok(VmRunSummary {
                        handled_exits,
                        host_intr_exits,
                        final_rip: vmcb.save.rip,
                        final_rax: vmcb.save.rax,
                    });
                }
            }
        }

        Err(SvmError::MaxExitsExceeded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_mode_vmcb_satisfies_amd_v_consistency_checks() {
        let mut vmcb = unsafe { core::mem::zeroed::<Vmcb>() };
        init_long_mode_vmcb(
            &mut vmcb,
            1,
            PhysAddr::new(0x20000),
            Some(PhysAddr::new(0x30000)),
        );

        // Mandatory AMD-V checks
        assert_ne!(vmcb.control.intercept_misc2 & intercept2::VMRUN, 0);
        assert_ne!(vmcb.control.guest_asid, 0);
        assert_ne!(vmcb.save.efer & (1 << 12), 0); // EFER.SVME
        assert_ne!(vmcb.save.efer & (1 << 8), 0); // EFER.LME
        assert_ne!(vmcb.save.efer & (1 << 10), 0); // EFER.LMA
        assert_ne!(vmcb.save.cr4 & (1 << 5), 0); // CR4.PAE
        assert_ne!(vmcb.save.cr0 & 1, 0); // CR0.PE
        assert_ne!(vmcb.save.cr0 & (1 << 31), 0); // CR0.PG
        assert_eq!(vmcb.save.cr0 >> 32, 0);
        assert_eq!(vmcb.save.dr6 >> 32, 0);
        assert_eq!(vmcb.save.dr7 >> 32, 0);
        // CS.L == 1 and CS.D == 0 in 64-bit mode
        assert_ne!(vmcb.save.cs.attrib & (1 << 9), 0);
        assert_eq!(vmcb.save.cs.attrib & (1 << 10), 0);
        // NPT fields populated
        assert_eq!(vmcb.control.np_enable, 1);
        assert_eq!(vmcb.control.n_cr3, 0x30000);
        assert_eq!(vmcb.save.g_pat, DEFAULT_G_PAT);
    }
}
