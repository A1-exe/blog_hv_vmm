//! Transparent pass-through VMCB configuration, `IA32_EFER.SVME` shadowing,
//! filtered `CPUID` pass-through, live CPU state capture, and private host
//! descriptor tables (GDT/IDT/CR3) for Type-1 UEFI hypervisor bring-up.

use core::arch::{asm, global_asm};

use x86_64::{PhysAddr, registers::control::Cr4Flags};

use super::paging::{
    PTE_PRESENT, PTE_WRITABLE, PagingError, identity_map_range,
};
use super::vmcb::{
    DEFAULT_G_PAT, GuestRegisters, MSR_CSTAR, MSR_EFER, MSR_FLUSH_CMD, MSR_FS_BASE, MSR_GS_BASE,
    MSR_KERNEL_GS_BASE, MSR_LSTAR, MSR_PAT, MSR_PRED_CMD, MSR_SFMASK, MSR_SPEC_CTRL, MSR_STAR,
    MSR_SYSENTER_CS, MSR_SYSENTER_EIP, MSR_SYSENTER_ESP, MSR_TSC, MSR_TSC_AUX, MSR_X2APIC_ICR,
    Msrpm, Vmcb, VmcbSeg, efer_bits, event_inj, intercept1, intercept2,
};
use super::vmrun::DescriptorTablePtr;
use crate::utils::{PhysMemory, phys_as_mut};

/// `CPUID Fn8000_0001_ECX` bit 2 (`SVM`). Cleared for guests so Windows
/// (Hyper-V/VBS) and Linux (KVM) do not attempt nested AMD-V inside the guest.
pub const CPUID_EXT_ECX_SVM: u32 = 1 << 2;

/// `CPUID Fn0000_0001_ECX` bit 31 (Hypervisor Present).
pub const CPUID_STD_ECX_HYPERVISOR: u32 = 1 << 31;

/// `CPUID Fn0000_0001_ECX[24]`: the local APIC timer supports TSC-deadline mode.
pub const CPUID_STD_ECX_TSC_DEADLINE: u32 = 1 << 24;
/// CPUID bit that mirrors `CR4.OSXSAVE`. Programs use AVX only if it is set.
const CPUID_STD_ECX_OSXSAVE: u32 = 1 << 27;
/// CPUID leaf 7 bit that mirrors `CR4.PKE`.
const CPUID_LEAF7_ECX_OSPKE: u32 = 1 << 4;
/// `MONITORX` and `MWAITX`.
const CPUID_EXT_ECX_MWAITX: u32 = 1 << 29;

/// `CR4.OSFXSR` (bit 9) and `CR4.OSXSAVE` (bit 18).
pub const CR4_OSFXSR: u64 = 1 << 9;
pub const CR4_OSXSAVE: u64 = 1 << 18;

/// `CR0.PG` (bit 31).
pub const CR0_PG: u64 = 1 << 31;

/// Policy controlling how pass-through `CPUID` masks host processor features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuidFilter {
    /// Clear `CPUID Fn8000_0001_ECX[SVM]` (bit 2). Always recommended.
    pub hide_svm: bool,
    /// Clear `CPUID Fn0000_0001_ECX[31]` (Hypervisor Present bit).
    /// Useful when running under QEMU/VMware to appear as bare metal.
    pub hide_hypervisor_bit: bool,
    /// Clear `CPUID Fn0000_0001_ECX[24]` (TSC-deadline timer). The hardware compares
    /// a deadline with the host TSC and ignores `tsc_offset`. After a snapshot
    /// restore turns the guest TSC back, every deadline the guest sets has already
    /// passed, and timer interrupts flood the guest. Without this bit, guests use
    /// the countdown timer, which snapshots save and restore.
    pub hide_tsc_deadline: bool,
    /// Clear `CPUID Fn8000_0001_ECX[29]` (`MWAITX`). Linux uses it for short delays,
    /// and a live snapshot ends when the guest waits for an event.
    pub hide_mwaitx: bool,
}

impl Default for CpuidFilter {
    fn default() -> Self {
        Self {
            hide_svm: true,
            hide_hypervisor_bit: true,
            hide_tsc_deadline: true,
            hide_mwaitx: true,
        }
    }
}

/// Set the `ecx` bits that mirror the guest's `CR4`. The host executes `CPUID` for the
/// guest, so the raw result reflects the host's `CR4` instead.
fn mirror_guest_cr4(leaf: u32, subleaf: u32, ecx: u32, cr4: u64) -> u32 {
    let cr4 = Cr4Flags::from_bits_retain(cr4);
    let (bit, set) = match (leaf, subleaf) {
        (1, _) => (CPUID_STD_ECX_OSXSAVE, cr4.contains(Cr4Flags::OSXSAVE)),
        (7, 0) => (CPUID_LEAF7_ECX_OSPKE, cr4.contains(Cr4Flags::PROTECTION_KEY_USER)),
        _ => return ecx,
    };
    if set { ecx | bit } else { ecx & !bit }
}

/// Filter a raw `(eax, ebx, ecx, edx)` host `CPUID` tuple according to `filter`.
#[inline]
pub fn filter_cpuid_result(
    leaf: u32,
    _subleaf: u32,
    mut eax: u32,
    mut ebx: u32,
    mut ecx: u32,
    mut edx: u32,
    filter: CpuidFilter,
) -> (u32, u32, u32, u32) {
    if leaf == 0x8000_0001 && filter.hide_svm {
        ecx &= !CPUID_EXT_ECX_SVM;
    }
    if leaf == 0x8000_0001 && filter.hide_mwaitx {
        ecx &= !CPUID_EXT_ECX_MWAITX;
    }
    if leaf == 0x8000_000A && filter.hide_svm {
        // Hide SVM revision & feature leaf when SVM is masked off.
        eax = 0;
        ebx = 0;
        ecx = 0;
        edx = 0;
    }
    if leaf == 0x0000_0001 && filter.hide_hypervisor_bit {
        ecx &= !CPUID_STD_ECX_HYPERVISOR;
    }
    if leaf == 0x0000_0001 && filter.hide_tsc_deadline {
        ecx &= !CPUID_STD_ECX_TSC_DEADLINE;
    }
    if (0x4000_0000..=0x4000_FFFF).contains(&leaf) && filter.hide_hypervisor_bit {
        // Hide outer hypervisor paravirt leaves (KVM, Hyper-V, VMware) so guest OSes
        // never issue outer-hypervisor synthetic MSRs or conflicting VMMCALLs.
        eax = 0;
        ebx = 0;
        ecx = 0;
        edx = 0;
    }
    (eax, ebx, ecx, edx)
}

/// Handle a `VMEXIT_CPUID` in transparent pass-through mode.
pub fn handle_passthrough_cpuid(
    vmcb: &mut Vmcb,
    regs: &mut GuestRegisters,
    filter: CpuidFilter,
) {
    let leaf = vmcb.save.rax as u32;
    let subleaf = regs.rcx as u32;

    let raw = core::arch::x86_64::__cpuid_count(leaf, subleaf);
    let (eax, ebx, ecx, edx) =
        filter_cpuid_result(leaf, subleaf, raw.eax, raw.ebx, raw.ecx, raw.edx, filter);
    let ecx = mirror_guest_cr4(leaf, subleaf, ecx, vmcb.save.cr4);

    vmcb.save.rax = eax as u64;
    regs.rbx = ebx as u64;
    regs.rcx = ecx as u64;
    regs.rdx = edx as u64;
}

/// Result of handling an intercepted `RDMSR` or `WRMSR` on `IA32_EFER`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsrExitResult {
    /// MSR access handled cleanly; caller should advance `RIP` by 2 bytes.
    Handled,
    /// Guest attempted to write reserved bits to `IA32_EFER`; `#GP(0)` has been
    /// queued in `vmcb.control.event_inj` and `RIP` must NOT advance.
    InjectedGp,
    /// Intercepted MSR was not `IA32_EFER`.
    Unhandled(u32),
}

/// Shadow `IA32_EFER` (`0xC000_0080`) so guest OSes never observe or clear
/// `EFER.SVME` (bit 12).
///
/// - On `RDMSR` (`exit_info_1 == 0`): returns `vmcb.save.efer` with `SVME`
///   masked out in `EDX:EAX`.
/// - On `WRMSR` (`exit_info_1 == 1`): rejects reserved bits with `#GP(0)`,
///   forces `SVME = 1` (required by AMD-V on every `VMRUN`), preserves
///   hardware-consistent `LMA` (`CR0.PG && EFER.LME`), and writes `vmcb.save.efer`.
pub fn handle_efer_msr_exit(
    vmcb: &mut Vmcb,
    regs: &mut GuestRegisters,
    is_write: bool,
) -> MsrExitResult {
    let msr = regs.rcx as u32;
    if msr != MSR_EFER {
        return MsrExitResult::Unhandled(msr);
    }

    if !is_write {
        let visible_efer = vmcb.save.efer & !efer_bits::SVME;
        vmcb.save.rax = visible_efer & 0xFFFF_FFFF;
        regs.rdx = (visible_efer >> 32) & 0xFFFF_FFFF;
        MsrExitResult::Handled
    } else {
        let written = ((regs.rdx & 0xFFFF_FFFF) << 32) | (vmcb.save.rax & 0xFFFF_FFFF);

        // Reject reserved upper/undefined bits with architectural #GP(0).
        if (written & !efer_bits::VALID_MASK) != 0 {
            vmcb.control.event_inj = event_inj::exception_with_error(13, 0);
            return MsrExitResult::InjectedGp;
        }

        // Maintain LMA consistency: hardware sets LMA iff CR0.PG == 1 && EFER.LME == 1.
        let mut new_efer = (written & !efer_bits::LMA) | efer_bits::SVME;
        if (vmcb.save.cr0 & CR0_PG) != 0 && (new_efer & efer_bits::LME) != 0 {
            new_efer |= efer_bits::LMA;
        }
        vmcb.save.efer = new_efer;
        MsrExitResult::Handled
    }
}

/// MSRs that `VMRUN`/`VMLOAD`/`VMSAVE` switch with the VMCB, so a fuzz reset
/// restores them. `PAT` is absent on purpose: bare metal redirects it to `G_PAT`,
/// but KVM shares one `PAT` between a nested guest and its hypervisor.
const VMCB_BACKED_MSRS: [u32; 10] = [
    MSR_STAR,
    MSR_LSTAR,
    MSR_CSTAR,
    MSR_SFMASK,
    MSR_FS_BASE,
    MSR_GS_BASE,
    MSR_KERNEL_GS_BASE,
    MSR_SYSENTER_CS,
    MSR_SYSENTER_ESP,
    MSR_SYSENTER_EIP,
];

/// Configure an `MSRPM` for isolated fuzzing: intercept every MSR except those
/// the VMCB switches. Any other write would change real hardware state that no
/// snapshot reset restores.
pub fn init_fuzz_msrpm(msrpm: &mut Msrpm) {
    msrpm.bitmap.fill(0xFF);
    for msr in VMCB_BACKED_MSRS {
        msrpm.set_intercept(msr, false, false);
    }
    // Hardware applies `tsc_offset` to TSC reads, and each worker loads the
    // captured `TSC_AUX`. Writes to either stay intercepted.
    msrpm.set_intercept(MSR_TSC, false, true);
    msrpm.set_intercept(MSR_TSC_AUX, false, true);
}

/// Handle `VMEXIT_MSR` during isolated fuzzing.
///
/// Emulates `EFER` and `PAT` in the VMCB and absorbs speculation-control MSRs, which do not affect
/// architectural results. The caller must abandon the run on `Unhandled`.
pub fn handle_fuzz_msr_exit(
    vmcb: &mut Vmcb,
    regs: &mut GuestRegisters,
    is_write: bool,
) -> MsrExitResult {
    match regs.rcx as u32 {
        MSR_SPEC_CTRL | MSR_PRED_CMD | MSR_FLUSH_CMD => {
            if !is_write {
                vmcb.save.rax = 0;
                regs.rdx = 0;
            }
            MsrExitResult::Handled
        }
        MSR_PAT if is_write => {
            let value = ((regs.rdx & 0xFFFF_FFFF) << 32) | (vmcb.save.rax & 0xFFFF_FFFF);
            // Memory types 2, 3, and anything above 7 are reserved.
            if value.to_le_bytes().iter().any(|t| matches!(t, 2 | 3 | 8..)) {
                vmcb.control.event_inj = event_inj::VALID
                    | event_inj::ERROR_CODE_VALID
                    | event_inj::TYPE_EXCEPTION
                    | 13;
                return MsrExitResult::InjectedGp;
            }
            vmcb.save.g_pat = value;
            MsrExitResult::Handled
        }
        MSR_PAT => {
            vmcb.save.rax = vmcb.save.g_pat & 0xFFFF_FFFF;
            regs.rdx = vmcb.save.g_pat >> 32;
            MsrExitResult::Handled
        }
        _ => handle_efer_msr_exit(vmcb, regs, is_write),
    }
}

/// Inject `#UD` (vector 6) into the guest when it attempts an SVM instruction
/// (`VMRUN`, `VMLOAD`, `VMSAVE`, `CLGI`, `STGI`, `SKINIT`) despite `CPUID` masking.
#[inline]
pub fn inject_ud(vmcb: &mut Vmcb) {
    vmcb.control.event_inj = event_inj::exception(6);
}

/// Configure an 8 KiB `MSRPM` in pass-through mode with read/write intercepts
/// enabled solely for `IA32_EFER` (`0xC000_0080`).
pub fn init_efer_shadow_msrpm(msrpm: &mut Msrpm) {
    msrpm.clear_all();
    msrpm.set_intercept(MSR_EFER, true, true);
}

/// Configure an 8 KiB `MSRPM` for multicore (SMP) pass-through mode:
/// intercepts `IA32_EFER` (read + write) and `IA32_X2APIC_ICR` (`0x830`, write-only)
/// so the hypervisor observes OS `INIT-SIPI-SIPI` sequences in x2APIC mode with
/// zero overhead on EOI, TPR, or LAPIC timer MSRs.
pub fn init_smp_msrpm(msrpm: &mut Msrpm) {
    msrpm.clear_all();
    msrpm.set_intercept(MSR_EFER, true, true);
    msrpm.set_intercept(MSR_X2APIC_ICR, false, true);
}

/// Parse an 8-byte (or 16-byte system) GDT entry into an AMD-V `VmcbSeg`.
///
/// Extracts the 12-bit packed attribute format defined in AMD64 Vol. 2
/// Table 15-1: low byte = descriptor bits `[40..47]`, high nibble = bits `[52..55]`.
pub fn parse_gdt_segment(gdt: &[u8], selector: u16) -> VmcbSeg {
    let index = (selector & !0x7) as usize;
    if index == 0 || index + 8 > gdt.len() {
        return VmcbSeg {
            selector,
            attrib: 0,
            limit: 0,
            base: 0,
        };
    }

    let raw = u64::from_le_bytes(gdt[index..index + 8].try_into().unwrap());
    let limit_low = raw & 0xFFFF;
    let limit_high = (raw >> 48) & 0x0F;
    let mut limit = ((limit_high << 16) | limit_low) as u32;

    let base_low = (raw >> 16) & 0xFF_FFFF;
    let base_mid_high = (raw >> 56) & 0xFF;
    let mut base = (base_mid_high << 24) | base_low;

    let attr_low = ((raw >> 40) & 0xFF) as u16;
    let attr_high = ((raw >> 52) & 0x0F) as u16;
    let attrib = (attr_high << 8) | attr_low;

    // Granularity bit (G = bit 11 of packed attrib, bit 55 of descriptor):
    // scale 20-bit limit to 4 KiB pages.
    if (attrib & (1 << 11)) != 0 {
        limit = (limit << 12) | 0xFFF;
    }

    // System descriptors (S = bit 4 of attrib == 0) in 64-bit mode span 16 bytes
    // with upper 32 bits of base in bytes 8..12.
    if (attr_low & (1 << 4)) == 0 && index + 16 <= gdt.len() {
        let base_upper = u32::from_le_bytes(gdt[index + 8..index + 12].try_into().unwrap()) as u64;
        base |= base_upper << 32;
    }

    VmcbSeg {
        selector,
        attrib,
        limit,
        base,
    }
}

/// Snapshot of the live host CPU's control, descriptor, and segment state used
/// to initialize a transparent pass-through VMCB (e.g., before UEFI `ExitBootServices`).
#[derive(Debug, Clone, Copy)]
pub struct LiveCpuState {
    pub cr0: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    pub g_pat: u64,
    pub cs: VmcbSeg,
    pub ds: VmcbSeg,
    pub es: VmcbSeg,
    pub ss: VmcbSeg,
    pub fs: VmcbSeg,
    pub gs: VmcbSeg,
    pub gdtr: VmcbSeg,
    pub idtr: VmcbSeg,
    pub ldtr: VmcbSeg,
    pub tr: VmcbSeg,
}

/// Read the current x86-64 processor's control registers, descriptor tables,
/// and segment descriptors from the live GDT.
///
/// # Safety
/// Must be called in 64-bit ring 0 with a valid mapped GDT.
pub unsafe fn capture_live_cpu_state() -> LiveCpuState {
    let (cr0, cr3, cr4): (u64, u64, u64);
    let (cs_sel, ds_sel, es_sel, ss_sel, fs_sel, gs_sel, tr_sel, ldtr_sel): (
        u16,
        u16,
        u16,
        u16,
        u16,
        u16,
        u16,
        u16,
    );
    let mut gdtr_raw = DescriptorTablePtr { limit: 0, base: 0 };
    let mut idtr_raw = DescriptorTablePtr { limit: 0, base: 0 };

    unsafe {
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, cs", out(reg) cs_sel, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ds", out(reg) ds_sel, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, es", out(reg) es_sel, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ss", out(reg) ss_sel, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, fs", out(reg) fs_sel, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, gs", out(reg) gs_sel, options(nomem, nostack, preserves_flags));
        asm!("str {:x}", out(reg) tr_sel, options(nomem, nostack, preserves_flags));
        asm!("sldt {:x}", out(reg) ldtr_sel, options(nomem, nostack, preserves_flags));
        asm!("sgdt [{}]", in(reg) &mut gdtr_raw, options(nostack, preserves_flags));
        asm!("sidt [{}]", in(reg) &mut idtr_raw, options(nostack, preserves_flags));
    }

    let efer = unsafe { x86_64::registers::model_specific::Msr::new(MSR_EFER).read() };
    let pat = unsafe { x86_64::registers::model_specific::Msr::new(MSR_PAT).read() };
    let g_pat = if pat == 0 { DEFAULT_G_PAT } else { pat };

    let gdt_base = gdtr_raw.base;
    let gdt_limit = gdtr_raw.limit;
    let idt_base = idtr_raw.base;
    let idt_limit = idtr_raw.limit;

    let gdt_slice: &[u8] = if gdt_base != 0 {
        unsafe { core::slice::from_raw_parts(gdt_base as *const u8, (gdt_limit as usize) + 1) }
    } else {
        &[]
    };

    let mut tr = parse_gdt_segment(gdt_slice, tr_sel);
    if tr.attrib == 0 {
        tr = VmcbSeg {
            selector: tr_sel,
            attrib: 0x008B, // Present 64-bit Busy TSS fallback for UEFI without TSS
            limit: 0x67,
            base: 0,
        };
    }

    let mut ldtr = parse_gdt_segment(gdt_slice, ldtr_sel);
    if ldtr.attrib == 0 {
        ldtr = VmcbSeg {
            selector: ldtr_sel,
            attrib: 0x0082,
            limit: 0xFFFF,
            base: 0,
        };
    }

    LiveCpuState {
        cr0,
        cr3,
        cr4,
        efer,
        g_pat,
        cs: parse_gdt_segment(gdt_slice, cs_sel),
        ds: parse_gdt_segment(gdt_slice, ds_sel),
        es: parse_gdt_segment(gdt_slice, es_sel),
        ss: parse_gdt_segment(gdt_slice, ss_sel),
        fs: parse_gdt_segment(gdt_slice, fs_sel),
        gs: parse_gdt_segment(gdt_slice, gs_sel),
        gdtr: VmcbSeg {
            selector: 0,
            attrib: 0,
            limit: gdt_limit as u32,
            base: gdt_base,
        },
        idtr: VmcbSeg {
            selector: 0,
            attrib: 0,
            limit: idt_limit as u32,
            base: idt_base,
        },
        ldtr,
        tr,
    }
}

/// Populate a VMCB for transparent pass-through execution initialized from a
/// live 64-bit CPU state (such as UEFI pre-`ExitBootServices`).
///
/// Clears exception, `INTR`, `HLT`, and `IOIO_PROT` intercepts so the guest OS
/// drives all hardware interrupts, timers, storage, display, and legacy I/O
/// natively. Keeps `CPUID`, `MSR_PROT` (for `IA32_EFER` shadowing), `SHUTDOWN`,
/// `VMRUN` (mandatory), `VMMCALL`, and SVM instruction intercepts.
pub fn init_passthrough_vmcb(
    vmcb: &mut Vmcb,
    asid: u32,
    live: &LiveCpuState,
    msrpm_pa: PhysAddr,
    iopm_pa: Option<PhysAddr>,
    npt_pml4_pa: Option<PhysAddr>,
) {
    // Control Area: transparent pass-through
    vmcb.control.intercept_cr_read = 0;
    vmcb.control.intercept_cr_write = 0;
    vmcb.control.intercept_dr_read = 0;
    vmcb.control.intercept_dr_write = 0;
    vmcb.control.intercept_exceptions = 0;

    vmcb.control.intercept_misc1 =
        intercept1::CPUID | intercept1::MSR_PROT | intercept1::SHUTDOWN | intercept1::NMI;

    // Intercept VMRUN (mandatory), VMMCALL (hypercall/snapshot channel), and
    // nested SVM instructions (rejected with #UD).
    vmcb.control.intercept_misc2 = intercept2::VMRUN
        | intercept2::VMMCALL
        | intercept2::VMLOAD
        | intercept2::VMSAVE
        | intercept2::STGI
        | intercept2::CLGI
        | intercept2::SKINIT;

    vmcb.control.msrpm_base_pa = msrpm_pa.as_u64();
    if let Some(iopm) = iopm_pa {
        vmcb.control.iopm_base_pa = iopm.as_u64();
    }

    vmcb.control.guest_asid = asid;
    vmcb.control.tlb_control = 1;
    vmcb.control.vmcb_clean = 0;

    if let Some(n_cr3) = npt_pml4_pa {
        vmcb.control.np_enable = 1;
        vmcb.control.n_cr3 = n_cr3.as_u64();
    } else {
        vmcb.control.np_enable = 0;
        vmcb.control.n_cr3 = 0;
    }

    // State Save Area: mirror live 64-bit CPU state
    vmcb.save.cs = live.cs;
    vmcb.save.ds = live.ds;
    vmcb.save.es = live.es;
    vmcb.save.ss = live.ss;
    vmcb.save.fs = live.fs;
    vmcb.save.gs = live.gs;
    vmcb.save.gdtr = live.gdtr;
    vmcb.save.idtr = live.idtr;
    vmcb.save.ldtr = live.ldtr;
    vmcb.save.tr = live.tr;

    vmcb.save.cpl = (live.cs.selector & 0x3) as u8;
    vmcb.save.cr0 = live.cr0;
    vmcb.save.cr3 = live.cr3;
    vmcb.save.cr4 = live.cr4;
    // EFER.SVME must remain 1 inside the VMCB for VMRUN; MSRPM hides it from guest RDMSR.
    vmcb.save.efer = live.efer | efer_bits::SVME;
    vmcb.save.g_pat = live.g_pat;
    vmcb.save.dr6 = 0xFFFF_0FF0;
    vmcb.save.dr7 = 0x0000_0400;
}

/// Populate a VMCB for an Application Processor (AP) starting in 16-bit real
/// mode at the exact architectural x86 SIPI entry state (`CS = sipi_vector << 8`,
/// `CS.base = sipi_vector << 12`, `RIP = 0`, `CR0.PE = 0`, `CR0.PG = 0`).
///
/// AMD-V natively supports real-mode guests (`CR0.PE = 0`) with `EFER.SVME = 1`
/// and shared 1:1 Nested Paging (`NP_ENABLE = 1`), allowing Linux and Windows
/// SMP startup trampolines to transition 16 -> 32 -> 64-bit mode completely
/// inside AMD-V guest mode.
pub fn init_real_mode_ap_vmcb(
    vmcb: &mut Vmcb,
    asid: u32,
    sipi_vector: u8,
    msrpm_pa: PhysAddr,
    iopm_pa: Option<PhysAddr>,
    npt_pml4_pa: Option<PhysAddr>,
) {
    // Control Area: pass-through + NMI (to stop other CPUs for a snapshot) + INIT
    vmcb.control.intercept_cr_read = 0;
    vmcb.control.intercept_cr_write = 0;
    vmcb.control.intercept_dr_read = 0;
    vmcb.control.intercept_dr_write = 0;
    vmcb.control.intercept_exceptions = 0;

    vmcb.control.intercept_misc1 = intercept1::CPUID
        | intercept1::MSR_PROT
        | intercept1::SHUTDOWN
        | intercept1::NMI
        | intercept1::INIT;

    vmcb.control.intercept_misc2 = intercept2::VMRUN
        | intercept2::VMMCALL
        | intercept2::VMLOAD
        | intercept2::VMSAVE
        | intercept2::STGI
        | intercept2::CLGI
        | intercept2::SKINIT;

    vmcb.control.msrpm_base_pa = msrpm_pa.as_u64();
    if let Some(iopm) = iopm_pa {
        vmcb.control.iopm_base_pa = iopm.as_u64();
    }

    vmcb.control.guest_asid = asid;
    vmcb.control.tlb_control = 1;
    vmcb.control.vmcb_clean = 0;

    if let Some(n_cr3) = npt_pml4_pa {
        vmcb.control.np_enable = 1;
        vmcb.control.n_cr3 = n_cr3.as_u64();
    } else {
        vmcb.control.np_enable = 0;
        vmcb.control.n_cr3 = 0;
    }

    // State Save Area: 16-bit real mode architectural SIPI entry state
    let cs_sel = (sipi_vector as u16) << 8;
    let cs_base = (sipi_vector as u64) << 12;
    vmcb.save.cs = VmcbSeg {
        selector: cs_sel,
        attrib: 0x009B, // Present, DPL=0, Code/Read/Accessed, 16-bit (L=0, D=0, G=0)
        limit: 0x0000_FFFF,
        base: cs_base,
    };

    let real_data = VmcbSeg {
        selector: 0x0000,
        attrib: 0x0093, // Present, DPL=0, Data/RW/Accessed, 16-bit
        limit: 0x0000_FFFF,
        base: 0,
    };
    vmcb.save.ds = real_data;
    vmcb.save.es = real_data;
    vmcb.save.ss = real_data;
    vmcb.save.fs = real_data;
    vmcb.save.gs = real_data;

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
    vmcb.save.ldtr = VmcbSeg {
        selector: 0,
        attrib: 0x0082,
        limit: 0x0000_FFFF,
        base: 0,
    };
    vmcb.save.tr = VmcbSeg {
        selector: 0,
        attrib: 0x008B,
        limit: 0x0000_FFFF,
        base: 0,
    };

    vmcb.save.cpl = 0;
    vmcb.save.cr0 = 0x0000_0010; // ET=1, PE=0, PG=0 (valid real-mode CR0)
    vmcb.save.cr3 = 0;
    vmcb.save.cr4 = 0;
    vmcb.save.efer = efer_bits::SVME; // Mandatory SVME=1, LME=0, LMA=0
    vmcb.save.rflags = 0x0000_0002;
    vmcb.save.rip = 0;
    vmcb.save.rsp = 0;
    vmcb.save.rax = 0;
    vmcb.save.g_pat = DEFAULT_G_PAT;
    vmcb.save.dr6 = 0xFFFF_0FF0;
    vmcb.save.dr7 = 0x0000_0400;
}

/// Private hypervisor host descriptor tables (GDT + IDT + pointers) stored in
/// reserved physical memory so guest OS `ExitBootServices` memory reclamation
/// can never corrupt the hypervisor's host `GDTR` or `IDTR`.
#[repr(C, align(4096))]
pub struct HostDescriptorTables {
    /// Flat 64-bit GDT:
    /// - 0x00: null
    /// - 0x08: 64-bit kernel code (L=1, D=0, P=1, DPL=0, Code/Read)
    /// - 0x10: 64-bit kernel data (P=1, DPL=0, Data/RW)
    pub gdt: [u64; 8],
    pub gdtr: DescriptorTablePtr,
    pub idtr: DescriptorTablePtr,
    /// Minimal 256-entry zeroed IDT (host runs with GIF=0 / CLI).
    pub idt: [u128; 256],
}

global_asm!(
    r#"
.global blog_hv_host_nmi_iret
blog_hv_host_nmi_iret:
    iretq
"#
);

unsafe extern "C" {
    fn blog_hv_host_nmi_iret();
}

/// Briefly open `GIF` with maskable interrupts disabled (`CLI`) so the pending
/// physical NMI that caused `VMEXIT_NMI` is delivered to and retired by
/// `HostDescriptorTables.idt[2]` (`iretq`), clearing the CPU's pending NMI
/// latch before the next `VMRUN`.
#[inline]
pub unsafe fn ack_host_nmi() {
    unsafe {
        asm!(
            "cli",
            "stgi",
            "nop",
            "clgi",
            options(nomem, nostack, preserves_flags)
        );
    }
}

impl HostDescriptorTables {
    /// Initialize flat 64-bit GDT/IDT descriptors referencing `self`'s own address,
    /// including a minimal `iretq` handler at IDT vector 2 (NMI) for `ack_host_nmi`.
    pub fn init_in_place(&mut self) {
        self.gdt = [
            0x0000_0000_0000_0000, // 0x00: null
            0x00AF_9A00_0000_FFFF, // 0x08: 64-bit code segment (CS)
            0x00CF_9200_0000_FFFF, // 0x10: flat data segment (DS/ES/SS)
            0,
            0,
            0,
            0,
            0,
        ];
        self.idt.fill(0);

        // Install 64-bit Interrupt Gate for vector 2 (NMI) -> `blog_hv_host_nmi_iret`.
        let handler = blog_hv_host_nmi_iret as *const () as usize as u64;
        let lo: u64 = (handler & 0xFFFF)
            | (0x0008u64 << 16) // Host 64-bit CS = 0x08
            | (0x8E00u64 << 32) // Present, DPL=0, 64-bit Interrupt Gate (type 0xE), IST=0
            | (((handler >> 16) & 0xFFFF) << 48);
        let hi: u64 = handler >> 32;
        self.idt[2] = (lo as u128) | ((hi as u128) << 64);

        self.gdtr = DescriptorTablePtr {
            limit: (core::mem::size_of::<[u64; 8]>() - 1) as u16,
            base: self.gdt.as_ptr() as u64,
        };
        self.idtr = DescriptorTablePtr {
            limit: (core::mem::size_of::<[u128; 256]>() - 1) as u16,
            base: self.idt.as_ptr() as u64,
        };
    }
}

/// Build a private identity-mapped 4-level host page table (`host_cr3`) covering
/// `[0, identity_end)` using 1 GiB / 2 MiB huge pages so the hypervisor remains
/// completely independent of UEFI's `EfiBootServicesData` page tables after
/// `ExitBootServices`.
pub fn build_private_host_cr3(
    mem: &mut impl PhysMemory,
    identity_end: u64,
) -> Result<PhysAddr, PagingError> {
    let pml4 = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
    let flags = PTE_PRESENT | PTE_WRITABLE;
    identity_map_range(mem, pml4, 0, identity_end, flags, flags, |_| {})?;
    // Ensure all intermediate pointers are flushed before switching CR3.
    let _ = unsafe { phys_as_mut::<super::paging::RawPageTable>(mem, pml4) };
    Ok(pml4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpuid_mirrors_the_guest_cr4() {
        let avx = Cr4Flags::OSXSAVE.bits();
        assert_eq!(mirror_guest_cr4(1, 0, 0, avx), CPUID_STD_ECX_OSXSAVE);
        assert_eq!(mirror_guest_cr4(1, 0, u32::MAX, 0), !CPUID_STD_ECX_OSXSAVE);
        let keys = Cr4Flags::PROTECTION_KEY_USER.bits();
        assert_eq!(mirror_guest_cr4(7, 0, 0, keys), CPUID_LEAF7_ECX_OSPKE);
        assert_eq!(mirror_guest_cr4(7, 1, 5, 0), 5);
    }

    #[test]
    fn cpuid_filter_masks_svm_hypervisor_and_tsc_deadline_bits() {
        let filter = CpuidFilter {
            hide_svm: true,
            hide_hypervisor_bit: true,
            hide_tsc_deadline: true,
            hide_mwaitx: true,
        };

        let (_, _, ecx, _) = filter_cpuid_result(0x8000_0001, 0, 1, 2, 0xFFFF_FFFF, 4, filter);
        assert_eq!(ecx, !(CPUID_EXT_ECX_SVM | CPUID_EXT_ECX_MWAITX));

        let (a, b, c, d) = filter_cpuid_result(0x8000_000A, 0, 1, 64, 0, 0xFF, filter);
        assert_eq!((a, b, c, d), (0, 0, 0, 0));

        let (_, _, ecx1, _) = filter_cpuid_result(0x0000_0001, 0, 0, 0, 0xFFFF_FFFF, 0, filter);
        assert_eq!(ecx1, !(CPUID_STD_ECX_HYPERVISOR | CPUID_STD_ECX_TSC_DEADLINE));
    }

    #[test]
    fn redeliver_skips_software_events() {
        let timer = event_inj::VALID | 0xEC;
        assert_eq!(event_inj::redeliver(timer), timer);
        assert_eq!(event_inj::redeliver(event_inj::NMI), event_inj::NMI);
        let page_fault = event_inj::exception_with_error(14, 2);
        assert_eq!(event_inj::redeliver(page_fault), page_fault);
        assert_eq!(event_inj::redeliver(0xEC), 0);
        assert_eq!(event_inj::redeliver(event_inj::exception(3)), 0);
        assert_eq!(event_inj::redeliver(event_inj::VALID | event_inj::TYPE_SOFTWARE | 0x80), 0);
    }

    #[test]
    fn fuzz_msrpm_passes_only_vmcb_backed_msrs() {
        let mut msrpm = Msrpm::new_passthrough();
        init_fuzz_msrpm(&mut msrpm);
        for msr in VMCB_BACKED_MSRS {
            assert_eq!(msrpm.get_intercept(msr), Some((false, false)), "{msr:#x}");
        }
        assert_eq!(msrpm.get_intercept(MSR_TSC), Some((false, true)));
        assert_eq!(msrpm.get_intercept(MSR_TSC_AUX), Some((false, true)));
        // EFER, APIC_BASE, DEBUGCTL, an MTRR, and VM_HSAVE_PA must all exit.
        for msr in [MSR_EFER, MSR_PAT, 0x1B, 0x1D9, 0x200, 0xC001_0117] {
            assert_eq!(msrpm.get_intercept(msr), Some((true, true)), "{msr:#x}");
        }
    }

    #[test]
    fn efer_msr_shadowing_hides_svme_on_read_and_forces_svme_on_write() {
        let mut vmcb = unsafe { core::mem::zeroed::<Vmcb>() };
        let mut regs = GuestRegisters::default();
        vmcb.save.cr0 = CR0_PG | 1;
        vmcb.save.efer = efer_bits::LME | efer_bits::LMA | efer_bits::NXE | efer_bits::SVME;

        // RDMSR IA32_EFER: guest must NOT see SVME (bit 12)
        regs.rcx = MSR_EFER as u64;
        assert_eq!(
            handle_efer_msr_exit(&mut vmcb, &mut regs, false),
            MsrExitResult::Handled
        );
        let read_back = (regs.rdx << 32) | (vmcb.save.rax & 0xFFFF_FFFF);
        assert_eq!(read_back & efer_bits::SVME, 0);
        assert_eq!(read_back, efer_bits::LME | efer_bits::LMA | efer_bits::NXE);

        // WRMSR IA32_EFER (like Linux/Windows writing SCE|LME|NXE with SVME=0)
        let guest_write = efer_bits::SCE | efer_bits::LME | efer_bits::NXE;
        vmcb.save.rax = guest_write & 0xFFFF_FFFF;
        regs.rdx = guest_write >> 32;
        assert_eq!(
            handle_efer_msr_exit(&mut vmcb, &mut regs, true),
            MsrExitResult::Handled
        );
        assert_ne!(vmcb.save.efer & efer_bits::SVME, 0);
        assert_ne!(vmcb.save.efer & efer_bits::LMA, 0);
        assert_ne!(vmcb.save.efer & efer_bits::SCE, 0);

        // Reserved bit write triggers #GP(0)
        vmcb.save.rax = 0;
        regs.rdx = 0x1; // bit 32 is reserved
        assert_eq!(
            handle_efer_msr_exit(&mut vmcb, &mut regs, true),
            MsrExitResult::InjectedGp
        );
        assert_eq!(
            vmcb.control.event_inj,
            event_inj::exception_with_error(13, 0)
        );
    }

    #[test]
    fn parses_64bit_gdt_code_and_data_descriptors() {
        let gdt_entries: [u64; 3] = [
            0,
            0x00AF_9A00_0000_FFFF, // 64-bit CS: G=1, L=1, D=0, P=1, S=1, Type=0xA
            0x00CF_9200_0000_FFFF, // Data:      G=1, D=1, P=1, S=1, Type=0x2
        ];
        let mut bytes = [0u8; 24];
        for (i, &e) in gdt_entries.iter().enumerate() {
            bytes[i * 8..(i + 1) * 8].copy_from_slice(&e.to_le_bytes());
        }

        let cs = parse_gdt_segment(&bytes, 0x08);
        assert_eq!(cs.selector, 0x08);
        assert_eq!(cs.base, 0);
        assert_eq!(cs.limit, 0xFFFF_FFFF);
        assert_eq!(cs.attrib, 0x0A9A); // G=1(bit11), L=1(bit9), P=1, S=1, Type=0xA

        let ds = parse_gdt_segment(&bytes, 0x10);
        assert_eq!(ds.selector, 0x10);
        assert_eq!(ds.limit, 0xFFFF_FFFF);
        assert_eq!(ds.attrib, 0x0C92); // G=1(bit11), D/B=1(bit10), P=1, S=1, Type=0x2
    }

    #[test]
    fn real_mode_ap_vmcb_satisfies_amd_v_consistency_checks() {
        let mut vmcb = unsafe { core::mem::zeroed::<Vmcb>() };
        init_real_mode_ap_vmcb(
            &mut vmcb,
            2,
            0x99,
            PhysAddr::new(0x50000),
            None,
            Some(PhysAddr::new(0x60000)),
        );
        assert_eq!(vmcb.save.cs.selector, 0x9900);
        assert_eq!(vmcb.save.cs.base, 0x99000);
        assert_eq!(vmcb.save.cs.attrib, 0x009B);
        assert_eq!(vmcb.save.cr0, 0x10);
        assert_eq!(vmcb.save.efer, efer_bits::SVME);
        assert_ne!(vmcb.control.intercept_misc2 & intercept2::VMRUN, 0);
        assert_ne!(vmcb.control.intercept_misc1 & intercept1::NMI, 0);
        assert_eq!(vmcb.control.guest_asid, 2);
        assert_eq!(vmcb.control.np_enable, 1);
    }
}
