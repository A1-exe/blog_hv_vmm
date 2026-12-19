//! AMD-V Virtual Machine Control Block (VMCB) layout and SVM constants.
//!
//! Field offsets match AMD64 Architecture Programmer's Manual Volume 2,
//! Appendix B ("Layout of VMCB") and Appendix C ("SVM Intercept Exit Codes").

use core::mem::{offset_of, size_of};

/// MSR address for `VM_CR` (controls SVM lock and disable bits).
pub const MSR_VM_CR: u32 = 0xC001_0114;
/// `VM_CR` bit 4 (`SVMDIS`): when set, software cannot enable `EFER.SVME`.
pub const VM_CR_SVMDIS: u64 = 1 << 4;

/// MSR address for `VM_HSAVE_PA` (4 KiB-aligned physical address of the host save area).
pub const MSR_VM_HSAVE_PA: u32 = 0xC001_0117;

/// Default reset value for `G_PAT` (Guest Page Attribute Table).
pub const DEFAULT_G_PAT: u64 = 0x0007_0406_0007_0406;

/// Misc intercept vector 1 flags (`VMCB` offset `0x00C`).
pub mod intercept1 {
    pub const INTR: u32 = 1 << 0;
    pub const NMI: u32 = 1 << 1;
    pub const SMI: u32 = 1 << 2;
    pub const INIT: u32 = 1 << 3;
    pub const VINTR: u32 = 1 << 4;
    pub const RDTSC: u32 = 1 << 14;
    pub const CPUID: u32 = 1 << 18;
    pub const HLT: u32 = 1 << 24;
    pub const IOIO_PROT: u32 = 1 << 27;
    pub const MSR_PROT: u32 = 1 << 28;
    pub const SHUTDOWN: u32 = 1 << 31;
}

/// Misc intercept vector 2 flags (`VMCB` offset `0x010`).
pub mod intercept2 {
    /// Mandatory intercept: AMD-V rejects `VMRUN` with `VMEXIT_INVALID` if clear.
    pub const VMRUN: u32 = 1 << 0;
    pub const VMMCALL: u32 = 1 << 1;
    pub const VMLOAD: u32 = 1 << 2;
    pub const VMSAVE: u32 = 1 << 3;
    pub const STGI: u32 = 1 << 4;
    pub const CLGI: u32 = 1 << 5;
    pub const SKINIT: u32 = 1 << 6;
    pub const RDTSCP: u32 = 1 << 7;
    pub const WBINVD: u32 = 1 << 9;
}

/// Exception intercept bits (`VMCB` offset `0x008`).
pub mod intercept_exception {
    pub const UD: u32 = 1 << 6;
    pub const DF: u32 = 1 << 8;
    pub const GP: u32 = 1 << 13;
    pub const PF: u32 = 1 << 14;
}

/// Standard SVM `#VMEXIT` codes (`VMCB` offset `0x070`).
pub mod exit_code {
    pub const EXCP_BASE: u64 = 0x040;
    pub const EXCP_UD: u64 = 0x046;
    pub const EXCP_DF: u64 = 0x048;
    pub const EXCP_GP: u64 = 0x04D;
    pub const EXCP_PF: u64 = 0x04E;
    pub const INTR: u64 = 0x060;
    pub const NMI: u64 = 0x061;
    pub const SMI: u64 = 0x062;
    pub const INIT: u64 = 0x063;
    pub const VINTR: u64 = 0x064;
    pub const RDTSC: u64 = 0x06E;
    pub const CPUID: u64 = 0x072;
    pub const HLT: u64 = 0x078;
    pub const IOIO: u64 = 0x07B;
    pub const MSR: u64 = 0x07C;
    pub const SHUTDOWN: u64 = 0x07F;
    pub const VMRUN: u64 = 0x080;
    pub const VMMCALL: u64 = 0x081;
    pub const VMLOAD: u64 = 0x082;
    pub const VMSAVE: u64 = 0x083;
    pub const NPF: u64 = 0x400;
    pub const INVALID: u64 = u64::MAX; // -1
}

/// Segment descriptor entry stored in the VMCB State Save Area.
#[derive(Debug, Default, Clone, Copy)]
#[repr(C)]
pub struct VmcbSeg {
    pub selector: u16,
    pub attrib: u16,
    pub limit: u32,
    pub base: u64,
}

/// VMCB Control Area (`0x000..0x400`, 1024 bytes).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct VmcbControlArea {
    pub intercept_cr_read: u16,        // 0x000
    pub intercept_cr_write: u16,       // 0x002
    pub intercept_dr_read: u16,        // 0x004
    pub intercept_dr_write: u16,       // 0x006
    pub intercept_exceptions: u32,     // 0x008
    pub intercept_misc1: u32,          // 0x00C
    pub intercept_misc2: u32,          // 0x010
    pub intercept_misc3: u32,          // 0x014
    pub _reserved_1: [u8; 36],         // 0x018..0x03C
    pub pause_filter_threshold: u16,   // 0x03C
    pub pause_filter_count: u16,       // 0x03E
    pub iopm_base_pa: u64,             // 0x040
    pub msrpm_base_pa: u64,            // 0x048
    pub tsc_offset: u64,               // 0x050
    pub guest_asid: u32,               // 0x058
    pub tlb_control: u8,               // 0x05C
    pub _reserved_2: [u8; 3],          // 0x05D..0x060
    pub v_intr_ctrl: u64,              // 0x060
    pub interrupt_shadow: u64,         // 0x068
    pub exit_code: u64,                // 0x070
    pub exit_info_1: u64,              // 0x078
    pub exit_info_2: u64,              // 0x080
    pub exit_int_info: u64,            // 0x088
    pub np_enable: u64,                // 0x090
    pub avic_apic_bar: u64,            // 0x098
    pub ghcb_pa: u64,                  // 0x0A0
    pub event_inj: u64,                // 0x0A8
    pub n_cr3: u64,                    // 0x0B0
    pub lbr_virt_enable: u64,          // 0x0B8
    pub vmcb_clean: u32,               // 0x0C0
    pub _reserved_3: u32,              // 0x0C4
    pub nrip: u64,                     // 0x0C8
    pub num_bytes_fetched: u8,         // 0x0D0
    pub guest_inst_bytes: [u8; 15],    // 0x0D1..0x0E0
    pub avic_backing_page_ptr: u64,    // 0x0E0
    pub _reserved_4: u64,              // 0x0E8
    pub avic_logical_table_ptr: u64,   // 0x0F0
    pub avic_physical_table_ptr: u64,  // 0x0F8
    pub _reserved_5: [u8; 768],        // 0x100..0x400
}

/// VMCB State Save Area (`0x400..0x1000`, 3072 bytes).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct VmcbStateSaveArea {
    pub es: VmcbSeg,                   // 0x000
    pub cs: VmcbSeg,                   // 0x010
    pub ss: VmcbSeg,                   // 0x020
    pub ds: VmcbSeg,                   // 0x030
    pub fs: VmcbSeg,                   // 0x040
    pub gs: VmcbSeg,                   // 0x050
    pub gdtr: VmcbSeg,                 // 0x060
    pub ldtr: VmcbSeg,                 // 0x070
    pub idtr: VmcbSeg,                 // 0x080
    pub tr: VmcbSeg,                   // 0x090
    pub _reserved_1: [u8; 43],         // 0x0A0..0x0CB
    pub cpl: u8,                       // 0x0CB
    pub _reserved_2: [u8; 4],          // 0x0CC..0x0D0
    pub efer: u64,                     // 0x0D0
    pub _reserved_3: [u8; 112],        // 0x0D8..0x148
    pub cr4: u64,                      // 0x148
    pub cr3: u64,                      // 0x150
    pub cr0: u64,                      // 0x158
    pub dr7: u64,                      // 0x160
    pub dr6: u64,                      // 0x168
    pub rflags: u64,                   // 0x170
    pub rip: u64,                      // 0x178
    pub _reserved_4: [u8; 88],         // 0x180..0x1D8
    pub rsp: u64,                      // 0x1D8
    pub _reserved_5: [u8; 24],         // 0x1E0..0x1F8
    pub rax: u64,                      // 0x1F8
    pub star: u64,                     // 0x200
    pub lstar: u64,                    // 0x208
    pub cstar: u64,                    // 0x210
    pub sfmask: u64,                   // 0x218
    pub kernel_gs_base: u64,           // 0x220
    pub sysenter_cs: u64,              // 0x228
    pub sysenter_esp: u64,             // 0x230
    pub sysenter_eip: u64,             // 0x238
    pub cr2: u64,                      // 0x240
    pub _reserved_6: [u8; 32],         // 0x248..0x268
    pub g_pat: u64,                    // 0x268
    pub dbgctl: u64,                   // 0x270
    pub br_from: u64,                  // 0x278
    pub br_to: u64,                    // 0x280
    pub last_excp_from: u64,           // 0x288
    pub last_excp_to: u64,             // 0x290
    pub _reserved_7: [u8; 2408],       // 0x298..0xC00
}

/// Complete 4 KiB-aligned Virtual Machine Control Block.
#[derive(Clone, Copy)]
#[repr(C, align(4096))]
pub struct Vmcb {
    pub control: VmcbControlArea,
    pub save: VmcbStateSaveArea,
}

/// Guest general-purpose registers not saved by hardware in the VMCB.
///
/// Hardware saves `RAX`, `RSP`, `RIP`, and `RFLAGS` inside `VmcbStateSaveArea`.
/// The `svm_vmrun` assembly routine saves and restores the remaining registers
/// using the exact offsets asserted below.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GuestRegisters {
    pub rbx: u64, // 0x00
    pub rcx: u64, // 0x08
    pub rdx: u64, // 0x10
    pub rsi: u64, // 0x18
    pub rdi: u64, // 0x20
    pub rbp: u64, // 0x28
    pub r8: u64,  // 0x30
    pub r9: u64,  // 0x38
    pub r10: u64, // 0x40
    pub r11: u64, // 0x48
    pub r12: u64, // 0x50
    pub r13: u64, // 0x58
    pub r14: u64, // 0x60
    pub r15: u64, // 0x68
}

// Compile-time layout verification against AMD64 Manual Vol. 2 Appendix B.
const _: () = {
    assert!(size_of::<VmcbSeg>() == 16);
    assert!(size_of::<VmcbControlArea>() == 0x400);
    assert!(size_of::<VmcbStateSaveArea>() == 0xC00);
    assert!(size_of::<Vmcb>() == 0x1000);

    // Control Area offsets
    assert!(offset_of!(VmcbControlArea, intercept_exceptions) == 0x008);
    assert!(offset_of!(VmcbControlArea, intercept_misc1) == 0x00C);
    assert!(offset_of!(VmcbControlArea, intercept_misc2) == 0x010);
    assert!(offset_of!(VmcbControlArea, iopm_base_pa) == 0x040);
    assert!(offset_of!(VmcbControlArea, msrpm_base_pa) == 0x048);
    assert!(offset_of!(VmcbControlArea, guest_asid) == 0x058);
    assert!(offset_of!(VmcbControlArea, tlb_control) == 0x05C);
    assert!(offset_of!(VmcbControlArea, v_intr_ctrl) == 0x060);
    assert!(offset_of!(VmcbControlArea, exit_code) == 0x070);
    assert!(offset_of!(VmcbControlArea, exit_info_1) == 0x078);
    assert!(offset_of!(VmcbControlArea, exit_info_2) == 0x080);
    assert!(offset_of!(VmcbControlArea, exit_int_info) == 0x088);
    assert!(offset_of!(VmcbControlArea, np_enable) == 0x090);
    assert!(offset_of!(VmcbControlArea, event_inj) == 0x0A8);
    assert!(offset_of!(VmcbControlArea, n_cr3) == 0x0B0);
    assert!(offset_of!(VmcbControlArea, vmcb_clean) == 0x0C0);
    assert!(offset_of!(VmcbControlArea, nrip) == 0x0C8);

    // State Save Area offsets (relative to 0x400)
    assert!(offset_of!(Vmcb, save) == 0x400);
    assert!(offset_of!(VmcbStateSaveArea, es) == 0x000);
    assert!(offset_of!(VmcbStateSaveArea, cs) == 0x010);
    assert!(offset_of!(VmcbStateSaveArea, ss) == 0x020);
    assert!(offset_of!(VmcbStateSaveArea, ds) == 0x030);
    assert!(offset_of!(VmcbStateSaveArea, gdtr) == 0x060);
    assert!(offset_of!(VmcbStateSaveArea, ldtr) == 0x070);
    assert!(offset_of!(VmcbStateSaveArea, idtr) == 0x080);
    assert!(offset_of!(VmcbStateSaveArea, tr) == 0x090);
    assert!(offset_of!(VmcbStateSaveArea, cpl) == 0x0CB);
    assert!(offset_of!(VmcbStateSaveArea, efer) == 0x0D0);
    assert!(offset_of!(VmcbStateSaveArea, cr4) == 0x148);
    assert!(offset_of!(VmcbStateSaveArea, cr3) == 0x150);
    assert!(offset_of!(VmcbStateSaveArea, cr0) == 0x158);
    assert!(offset_of!(VmcbStateSaveArea, dr7) == 0x160);
    assert!(offset_of!(VmcbStateSaveArea, dr6) == 0x168);
    assert!(offset_of!(VmcbStateSaveArea, rflags) == 0x170);
    assert!(offset_of!(VmcbStateSaveArea, rip) == 0x178);
    assert!(offset_of!(VmcbStateSaveArea, rsp) == 0x1D8);
    assert!(offset_of!(VmcbStateSaveArea, rax) == 0x1F8);
    assert!(offset_of!(VmcbStateSaveArea, star) == 0x200);
    assert!(offset_of!(VmcbStateSaveArea, cr2) == 0x240);
    assert!(offset_of!(VmcbStateSaveArea, g_pat) == 0x268);

    // GuestRegisters offsets (must match svm_vmrun assembly)
    assert!(offset_of!(GuestRegisters, rbx) == 0x00);
    assert!(offset_of!(GuestRegisters, rcx) == 0x08);
    assert!(offset_of!(GuestRegisters, rdx) == 0x10);
    assert!(offset_of!(GuestRegisters, rsi) == 0x18);
    assert!(offset_of!(GuestRegisters, rdi) == 0x20);
    assert!(offset_of!(GuestRegisters, rbp) == 0x28);
    assert!(offset_of!(GuestRegisters, r8) == 0x30);
    assert!(offset_of!(GuestRegisters, r9) == 0x38);
    assert!(offset_of!(GuestRegisters, r10) == 0x40);
    assert!(offset_of!(GuestRegisters, r11) == 0x48);
    assert!(offset_of!(GuestRegisters, r12) == 0x50);
    assert!(offset_of!(GuestRegisters, r13) == 0x58);
    assert!(offset_of!(GuestRegisters, r14) == 0x60);
    assert!(offset_of!(GuestRegisters, r15) == 0x68);
};
