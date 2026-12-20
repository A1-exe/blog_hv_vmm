//! AMD-V Virtual Machine Control Block (VMCB) layout, MSR/IO permission maps,
//! XSAVE/FXSAVE buffers, and SVM constants.
//!
//! Field offsets match AMD64 Architecture Programmer's Manual Volume 2,
//! Appendix B ("Layout of VMCB"), Section 15.11 ("MSR Intercepts"),
//! Section 15.10 ("IOIO Intercepts"), and Appendix C ("SVM Intercept Exit Codes").

use core::mem::{offset_of, size_of};

/// MSR address for `IA32_APIC_BASE`.
pub const MSR_APIC_BASE: u32 = 0x0000_001B;
/// `IA32_APIC_BASE` bit 10 (`EXTD`): x2APIC mode enabled.
pub const APIC_BASE_X2APIC: u64 = 1 << 10;
/// `IA32_APIC_BASE` bit 11 (`EN`): APIC global enable.
pub const APIC_BASE_ENABLE: u64 = 1 << 11;
/// MSR address for `IA32_X2APIC_ICR` (64-bit Interrupt Command Register in x2APIC mode).
pub const MSR_X2APIC_ICR: u32 = 0x0000_0830;
/// First x2APIC MSR. Register `offset` of the xAPIC page is MSR `base + offset / 16`.
pub const MSR_X2APIC_BASE: u32 = 0x0000_0800;
/// Default xAPIC MMIO physical base address (`0xFEE0_0000`).
pub const LAPIC_DEFAULT_BASE: u64 = 0xFEE0_0000;
/// xAPIC MMIO register offset for Local APIC ID.
pub const LAPIC_ID_OFFSET: u64 = 0x020;
/// xAPIC MMIO register offset for Interrupt Command Register (low 32 bits).
pub const LAPIC_ICR_LOW_OFFSET: u64 = 0x300;
/// xAPIC MMIO register offset for Interrupt Command Register (high 32 bits).
pub const LAPIC_ICR_HIGH_OFFSET: u64 = 0x310;
/// MSR address for `IA32_TIME_STAMP_COUNTER`.
pub const MSR_TSC: u32 = 0x0000_0010;
/// MSR address for `IA32_SPEC_CTRL` (speculation controls).
pub const MSR_SPEC_CTRL: u32 = 0x0000_0048;
/// MSR address for `IA32_PRED_CMD` (write-only prediction barrier).
pub const MSR_PRED_CMD: u32 = 0x0000_0049;
/// MSR address for `IA32_FLUSH_CMD` (write-only L1D flush).
pub const MSR_FLUSH_CMD: u32 = 0x0000_010B;
/// MSR addresses for `IA32_SYSENTER_CS`, `_ESP`, and `_EIP`.
pub const MSR_SYSENTER_CS: u32 = 0x0000_0174;
pub const MSR_SYSENTER_ESP: u32 = 0x0000_0175;
pub const MSR_SYSENTER_EIP: u32 = 0x0000_0176;
/// MSR address for `TSC_AUX` (returned by `RDTSCP` and `RDPID`).
pub const MSR_TSC_AUX: u32 = 0xC000_0103;
/// MSR address for `IA32_PAT`.
pub const MSR_PAT: u32 = 0x0000_0277;
/// MSR address for `IA32_EFER`.
pub const MSR_EFER: u32 = 0xC000_0080;
/// MSR address for `IA32_STAR`.
pub const MSR_STAR: u32 = 0xC000_0081;
/// MSR address for `IA32_LSTAR`.
pub const MSR_LSTAR: u32 = 0xC000_0082;
/// MSR address for `IA32_CSTAR`.
pub const MSR_CSTAR: u32 = 0xC000_0083;
/// MSR address for `IA32_FMASK`.
pub const MSR_SFMASK: u32 = 0xC000_0084;
/// MSR address for `IA32_FS_BASE`.
pub const MSR_FS_BASE: u32 = 0xC000_0100;
/// MSR address for `IA32_GS_BASE`.
pub const MSR_GS_BASE: u32 = 0xC000_0101;
/// MSR address for `IA32_KERNEL_GS_BASE`.
pub const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;

/// MSR address for `VM_CR` (controls SVM lock and disable bits).
pub const MSR_VM_CR: u32 = 0xC001_0114;
/// `VM_CR` bit 4 (`SVMDIS`): when set, software cannot enable `EFER.SVME`.
pub const VM_CR_SVMDIS: u64 = 1 << 4;

/// MSR address for `VM_HSAVE_PA` (4 KiB-aligned physical address of the host save area).
pub const MSR_VM_HSAVE_PA: u32 = 0xC001_0117;

/// `IA32_EFER` architectural bit flags.
pub mod efer_bits {
    pub const SCE: u64 = 1 << 0;
    pub const LME: u64 = 1 << 8;
    pub const LMA: u64 = 1 << 10;
    pub const NXE: u64 = 1 << 11;
    pub const SVME: u64 = 1 << 12;
    pub const LMSLE: u64 = 1 << 13;
    pub const FFXSR: u64 = 1 << 14;
    pub const TCE: u64 = 1 << 15;
    /// Writable architectural bits (LMA is hardware-maintained; SVME is shadowed).
    pub const VALID_MASK: u64 = SCE | LME | LMA | NXE | SVME | LMSLE | FFXSR | TCE;
}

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
    pub const RDPMC: u32 = 1 << 15;
    pub const CPUID: u32 = 1 << 18;
    pub const INVD: u32 = 1 << 22;
    pub const PAUSE: u32 = 1 << 23;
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
    pub const MONITOR: u32 = 1 << 10;
    pub const MWAIT: u32 = 1 << 11;
    pub const MWAIT_ARMED: u32 = 1 << 12;
    pub const XSETBV: u32 = 1 << 13;
}

/// Virtual interrupt control bits (`VMCB` offset `0x060`).
pub mod v_intr {
    /// Bits `3:0` of `V_TPR` hold the guest's virtual `CR8`.
    pub const TPR_MASK: u64 = 0x0F;
    /// Virtualize `CR8` and `RFLAGS.IF` so the guest cannot change the host's.
    pub const INTR_MASKING: u64 = 1 << 24;
}

/// Exception intercept bits (`VMCB` offset `0x008`).
pub mod intercept_exception {
    pub const DE: u32 = 1 << 0;
    pub const DB: u32 = 1 << 1;
    pub const BP: u32 = 1 << 3;
    pub const OF: u32 = 1 << 4;
    pub const UD: u32 = 1 << 6;
    pub const DF: u32 = 1 << 8;
    pub const SS: u32 = 1 << 12;
    pub const GP: u32 = 1 << 13;
    pub const PF: u32 = 1 << 14;
}

/// Standard SVM `#VMEXIT` codes (`VMCB` offset `0x070`).
pub mod exit_code {
    pub const EXCP_BASE: u64 = 0x040;
    pub const EXCP_DB: u64 = 0x041;
    pub const EXCP_BP: u64 = 0x043;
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
    pub const INVD: u64 = 0x076;
    pub const PAUSE: u64 = 0x077;
    pub const HLT: u64 = 0x078;
    pub const IOIO: u64 = 0x07B;
    pub const MSR: u64 = 0x07C;
    pub const SHUTDOWN: u64 = 0x07F;
    pub const VMRUN: u64 = 0x080;
    pub const VMMCALL: u64 = 0x081;
    pub const VMLOAD: u64 = 0x082;
    pub const VMSAVE: u64 = 0x083;
    pub const STGI: u64 = 0x084;
    pub const CLGI: u64 = 0x085;
    pub const SKINIT: u64 = 0x086;
    pub const WBINVD: u64 = 0x089;
    pub const MONITOR: u64 = 0x08A;
    pub const MWAIT: u64 = 0x08B;
    pub const MWAIT_ARMED: u64 = 0x08C;
    pub const NPF: u64 = 0x400;
    pub const INVALID: u64 = u64::MAX; // -1
}

/// Nested Page Fault (`#NPF`) `exit_info_1` flags (AMD64 Vol. 2 Section 15.25.6).
pub mod npf_info1 {
    pub const PRESENT: u64 = 1 << 0;
    pub const WRITE: u64 = 1 << 1;
    pub const USER: u64 = 1 << 2;
    pub const RESERVED: u64 = 1 << 3;
    pub const EXEC: u64 = 1 << 4;
    /// Fault occurred during final guest-physical address translation.
    pub const FINAL_TRANSLATION: u64 = 1 << 32;
    /// Fault occurred while hardware walked guest page tables (e.g., setting A/D bits).
    pub const PAGE_TABLE_WALK: u64 = 1 << 33;
}

/// Event injection encoding helpers for `vmcb.control.event_inj` (offset `0x0A8`).
pub mod event_inj {
    pub const VALID: u64 = 1 << 31;
    pub const ERROR_CODE_VALID: u64 = 1 << 11;
    pub const TYPE_NMI: u64 = 2 << 8;
    pub const TYPE_EXCEPTION: u64 = 3 << 8;
    pub const TYPE_SOFTWARE: u64 = 4 << 8;

    /// Inject a hardware Non-Maskable Interrupt (`NMI`, vector 2).
    pub const NMI: u64 = VALID | TYPE_NMI | 2;

    /// Inject an architectural exception without an error code (e.g., `#UD` = 6).
    pub const fn exception(vector: u8) -> u64 {
        VALID | TYPE_EXCEPTION | (vector as u64)
    }

    /// Inject an architectural exception with a 32-bit error code (e.g., `#GP` = 13).
    pub const fn exception_with_error(vector: u8, error_code: u32) -> u64 {
        VALID | ERROR_CODE_VALID | TYPE_EXCEPTION | (vector as u64) | ((error_code as u64) << 32)
    }

    /// Return the `event_inj` value that delivers an interrupted event again, or 0.
    ///
    /// An exit can interrupt event delivery, for example when the CPU pushes an
    /// interrupt frame onto a copy-on-write stack page. `exit_int_info` then holds
    /// the event, and the CPU does not retry it. Dropping an external interrupt also
    /// leaves its vector in service in the local APIC, which blocks later interrupts.
    /// `INT n`, `INT3`, and `INTO` need no injection: their instruction runs again.
    pub const fn redeliver(exit_int_info: u64) -> u64 {
        let event_type = exit_int_info & (7 << 8);
        let vector = exit_int_info & 0xFF;
        let software = event_type == TYPE_SOFTWARE
            || (event_type == TYPE_EXCEPTION && (vector == 3 || vector == 4));
        if (exit_int_info & VALID) == 0 || software {
            0
        } else {
            exit_int_info
        }
    }
}

/// Segment descriptor entry stored in the VMCB State Save Area.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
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
    pub intercept_cr_read: u16,       // 0x000
    pub intercept_cr_write: u16,      // 0x002
    pub intercept_dr_read: u16,       // 0x004
    pub intercept_dr_write: u16,      // 0x006
    pub intercept_exceptions: u32,    // 0x008
    pub intercept_misc1: u32,         // 0x00C
    pub intercept_misc2: u32,         // 0x010
    pub intercept_misc3: u32,         // 0x014
    pub _reserved_1: [u8; 36],        // 0x018..0x03C
    pub pause_filter_threshold: u16,  // 0x03C
    pub pause_filter_count: u16,      // 0x03E
    pub iopm_base_pa: u64,            // 0x040
    pub msrpm_base_pa: u64,           // 0x048
    pub tsc_offset: u64,              // 0x050
    pub guest_asid: u32,              // 0x058
    pub tlb_control: u8,              // 0x05C
    pub _reserved_2: [u8; 3],         // 0x05D..0x060
    pub v_intr_ctrl: u64,             // 0x060
    pub interrupt_shadow: u64,        // 0x068
    pub exit_code: u64,               // 0x070
    pub exit_info_1: u64,             // 0x078
    pub exit_info_2: u64,             // 0x080
    pub exit_int_info: u64,           // 0x088
    pub np_enable: u64,               // 0x090
    pub avic_apic_bar: u64,           // 0x098
    pub ghcb_pa: u64,                 // 0x0A0
    pub event_inj: u64,               // 0x0A8
    pub n_cr3: u64,                   // 0x0B0
    pub lbr_virt_enable: u64,         // 0x0B8
    pub vmcb_clean: u32,              // 0x0C0
    pub _reserved_3: u32,             // 0x0C4
    pub nrip: u64,                    // 0x0C8
    pub num_bytes_fetched: u8,        // 0x0D0
    pub guest_inst_bytes: [u8; 15],   // 0x0D1..0x0E0
    pub avic_backing_page_ptr: u64,   // 0x0E0
    pub _reserved_4: u64,             // 0x0E8
    pub avic_logical_table_ptr: u64,  // 0x0F0
    pub avic_physical_table_ptr: u64, // 0x0F8
    pub _reserved_5: [u8; 768],       // 0x100..0x400
}

/// VMCB State Save Area (`0x400..0x1000`, 3072 bytes).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct VmcbStateSaveArea {
    pub es: VmcbSeg,             // 0x000
    pub cs: VmcbSeg,             // 0x010
    pub ss: VmcbSeg,             // 0x020
    pub ds: VmcbSeg,             // 0x030
    pub fs: VmcbSeg,             // 0x040
    pub gs: VmcbSeg,             // 0x050
    pub gdtr: VmcbSeg,           // 0x060
    pub ldtr: VmcbSeg,           // 0x070
    pub idtr: VmcbSeg,           // 0x080
    pub tr: VmcbSeg,             // 0x090
    pub _reserved_1: [u8; 43],   // 0x0A0..0x0CB
    pub cpl: u8,                 // 0x0CB
    pub _reserved_2: [u8; 4],    // 0x0CC..0x0D0
    pub efer: u64,               // 0x0D0
    pub _reserved_3: [u8; 112],  // 0x0D8..0x148
    pub cr4: u64,                // 0x148
    pub cr3: u64,                // 0x150
    pub cr0: u64,                // 0x158
    pub dr7: u64,                // 0x160
    pub dr6: u64,                // 0x168
    pub rflags: u64,             // 0x170
    pub rip: u64,                // 0x178
    pub _reserved_4: [u8; 88],   // 0x180..0x1D8
    pub rsp: u64,                // 0x1D8
    pub _reserved_5: [u8; 24],   // 0x1E0..0x1F8
    pub rax: u64,                // 0x1F8
    pub star: u64,               // 0x200
    pub lstar: u64,              // 0x208
    pub cstar: u64,              // 0x210
    pub sfmask: u64,             // 0x218
    pub kernel_gs_base: u64,     // 0x220
    pub sysenter_cs: u64,        // 0x228
    pub sysenter_esp: u64,       // 0x230
    pub sysenter_eip: u64,       // 0x238
    pub cr2: u64,                // 0x240
    pub _reserved_6: [u8; 32],   // 0x248..0x268
    pub g_pat: u64,              // 0x268
    pub dbgctl: u64,             // 0x270
    pub br_from: u64,            // 0x278
    pub br_to: u64,              // 0x280
    pub last_excp_from: u64,     // 0x288
    pub last_excp_to: u64,       // 0x290
    pub _reserved_7: [u8; 2408], // 0x298..0xC00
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

/// AMD-V 8 KiB MSR Permission Map (`MSRPM`).
///
/// Must sit on two physically contiguous 4 KiB-aligned frames. Every zero bit
/// passes `RDMSR`/`WRMSR` straight through to hardware; every set bit triggers
/// `VMEXIT_MSR`.
#[derive(Clone, Copy)]
#[repr(C, align(4096))]
pub struct Msrpm {
    pub bitmap: [u8; 8192],
}

impl Msrpm {
    /// Zero-initialized MSRPM (all MSRs pass through without intercepts).
    pub const fn new_passthrough() -> Self {
        Self { bitmap: [0; 8192] }
    }

    /// Clear all intercept bits (full pass-through).
    pub fn clear_all(&mut self) {
        self.bitmap.fill(0);
    }

    /// Resolve an architectural MSR number into `(byte_index, read_bit_mask, write_bit_mask)`.
    ///
    /// Follows AMD64 Manual Vol. 2, Table 15-7:
    /// - `0x0000_0000..=0x0000_1FFF` -> bytes `0x0000..0x0800`
    /// - `0xC000_0000..=0xC000_1FFF` -> bytes `0x0800..0x1000`
    /// - `0xC001_0000..=0xC001_1FFF` -> bytes `0x1000..0x1800`
    pub const fn msr_bit_location(msr: u32) -> Option<(usize, u8, u8)> {
        let (base_byte, offset) = if msr <= 0x0000_1FFF {
            (0x0000usize, msr as usize)
        } else if msr >= 0xC000_0000 && msr <= 0xC000_1FFF {
            (0x0800usize, (msr - 0xC000_0000) as usize)
        } else if msr >= 0xC001_0000 && msr <= 0xC001_1FFF {
            (0x1000usize, (msr - 0xC001_0000) as usize)
        } else {
            return None;
        };

        let bit_index = offset * 2;
        let byte_index = base_byte + (bit_index / 8);
        let shift = (bit_index % 8) as u8;
        Some((byte_index, 1u8 << shift, 1u8 << (shift + 1)))
    }

    /// Configure read and write intercept bits for `msr`.
    /// Returns `false` if `msr` lies outside the three MSRPM ranges.
    pub fn set_intercept(&mut self, msr: u32, intercept_read: bool, intercept_write: bool) -> bool {
        let Some((byte_idx, rd_mask, wr_mask)) = Self::msr_bit_location(msr) else {
            return false;
        };
        if intercept_read {
            self.bitmap[byte_idx] |= rd_mask;
        } else {
            self.bitmap[byte_idx] &= !rd_mask;
        }
        if intercept_write {
            self.bitmap[byte_idx] |= wr_mask;
        } else {
            self.bitmap[byte_idx] &= !wr_mask;
        }
        true
    }

    /// Return `(read_intercepted, write_intercepted)` for `msr`.
    pub fn get_intercept(&self, msr: u32) -> Option<(bool, bool)> {
        let (byte_idx, rd_mask, wr_mask) = Self::msr_bit_location(msr)?;
        let byte = self.bitmap[byte_idx];
        Some(((byte & rd_mask) != 0, (byte & wr_mask) != 0))
    }
}

/// AMD-V 12 KiB I/O Permission Map (`IOPM`).
///
/// Must sit on three physically contiguous 4 KiB-aligned frames. Covers all
/// 65,536 x86 I/O ports (`0x0000..=0xFFFF`) plus a trailing guard page required
/// by hardware for 32-bit accesses at `0xFFFF`.
#[derive(Clone, Copy)]
#[repr(C, align(4096))]
pub struct Iopm {
    pub bitmap: [u8; 12288],
}

impl Iopm {
    /// Zero-initialized IOPM (all I/O ports pass through).
    pub const fn new_passthrough() -> Self {
        Self { bitmap: [0; 12288] }
    }

    /// Intercept every x86 I/O port (used during snapshot fuzzing bailout).
    pub fn intercept_all(&mut self) {
        self.bitmap.fill(0xFF);
    }

    /// Pass through every x86 I/O port.
    pub fn pass_through_all(&mut self) {
        self.bitmap.fill(0x00);
    }

    /// Intercept every I/O port from `first` up.
    pub fn intercept_from(&mut self, first: u16) {
        for port in first..=u16::MAX {
            self.set_intercept_port(port, true);
        }
        // Multi-byte accesses at 0xFFFF check the bits that follow the last port.
        self.bitmap[8192] |= 0x07;
    }

    /// Enable or disable interception for a single 16-bit I/O port.
    pub fn set_intercept_port(&mut self, port: u16, intercept: bool) {
        let byte_idx = (port as usize) / 8;
        let bit = 1u8 << ((port as usize) % 8);
        if intercept {
            self.bitmap[byte_idx] |= bit;
        } else {
            self.bitmap[byte_idx] &= !bit;
        }
    }

    /// Enable or disable interception for an inclusive port range `[start..=end]`.
    pub fn set_intercept_range(&mut self, start: u16, end_inclusive: u16, intercept: bool) {
        for port in start..=end_inclusive {
            self.set_intercept_port(port, intercept);
        }
    }

    /// Check whether `port` triggers `VMEXIT_IOIO`.
    pub fn is_intercepted(&self, port: u16) -> bool {
        let byte_idx = (port as usize) / 8;
        let bit = 1u8 << ((port as usize) % 8);
        (self.bitmap[byte_idx] & bit) != 0
    }
}

/// 4 KiB, 64-byte-aligned FPU/SSE/AVX state save buffer (`FXSAVE64` / `XSAVE64`).
///
/// The first 512 bytes hold the legacy `FXSAVE64` area (x87, MMX, XMM0..XMM15,
/// MXCSR). Bytes `512..576` hold the `XSAVE` header (`xstate_bv`, `xcomp_bv`),
/// and bytes `576..` hold extended components such as AVX `YMM` upper halves.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct XSaveArea {
    pub data: [u8; 4096],
}

impl XSaveArea {
    /// Architectural reset state valid for both `FXRSTOR64` and `XRSTOR64`.
    ///
    /// Sets `FCW = 0x037F` (offset 0), `MXCSR = 0x1F80` (offset 24), and leaves
    /// the XSAVE header (`xstate_bv` / `xcomp_bv`) zeroed so `XRSTOR64` safely
    /// initializes all enabled extended components without `#GP`.
    pub const fn new_initial() -> Self {
        let mut data = [0u8; 4096];
        // x87 FPU Control Word (FCW) = 0x037F
        data[0] = 0x7F;
        data[1] = 0x03;
        // MXCSR = 0x0000_1F80 (all SIMD exceptions masked)
        data[24] = 0x80;
        data[25] = 0x1F;
        Self { data }
    }

    /// Read an XMM register (`0..16`) from the legacy FXSAVE region (offset `160 + idx*16`).
    pub fn xmm(&self, index: usize) -> u128 {
        assert!(index < 16);
        let off = 160 + index * 16;
        u128::from_le_bytes(self.data[off..off + 16].try_into().unwrap())
    }

    /// Write an XMM register (`0..16`) in the legacy FXSAVE region and mark SSE
    /// present in `xstate_bv` (bit 1) so `XRSTOR64` loads it.
    pub fn set_xmm(&mut self, index: usize, value: u128) {
        assert!(index < 16);
        let off = 160 + index * 16;
        self.data[off..off + 16].copy_from_slice(&value.to_le_bytes());
        // Mark XSTATE_BV[1] (SSE) so XRSTOR loads the XMM state instead of zeroing it.
        let xstate_bv = u64::from_le_bytes(self.data[512..520].try_into().unwrap()) | (1 << 1);
        self.data[512..520].copy_from_slice(&xstate_bv.to_le_bytes());
    }
}

impl Default for XSaveArea {
    fn default() -> Self {
        Self::new_initial()
    }
}

// Compile-time layout verification against AMD64 Manual Vol. 2 Appendix B.
const _: () = {
    assert!(size_of::<VmcbSeg>() == 16);
    assert!(size_of::<VmcbControlArea>() == 0x400);
    assert!(size_of::<VmcbStateSaveArea>() == 0xC00);
    assert!(size_of::<Vmcb>() == 0x1000);
    assert!(size_of::<Msrpm>() == 0x2000);
    assert!(size_of::<Iopm>() == 0x3000);
    assert!(size_of::<XSaveArea>() == 0x1000);

    // Control Area offsets
    assert!(offset_of!(VmcbControlArea, intercept_exceptions) == 0x008);
    assert!(offset_of!(VmcbControlArea, intercept_misc1) == 0x00C);
    assert!(offset_of!(VmcbControlArea, intercept_misc2) == 0x010);
    assert!(offset_of!(VmcbControlArea, iopm_base_pa) == 0x040);
    assert!(offset_of!(VmcbControlArea, msrpm_base_pa) == 0x048);
    assert!(offset_of!(VmcbControlArea, tsc_offset) == 0x050);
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
    assert!(offset_of!(VmcbStateSaveArea, kernel_gs_base) == 0x220);
    assert!(offset_of!(VmcbStateSaveArea, sysenter_eip) == 0x238);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msrpm_maps_ia32_efer_and_all_three_ranges_correctly() {
        let mut msrpm = Msrpm::new_passthrough();

        // IA32_EFER (0xC000_0080): range 1 starts at 0x0800; offset 0x80 * 2 bits = 0x100 bits = 0x20 bytes.
        assert_eq!(Msrpm::msr_bit_location(MSR_EFER), Some((0x0820, 0x01, 0x02)));
        assert!(msrpm.set_intercept(MSR_EFER, true, true));
        assert_eq!(msrpm.bitmap[0x0820], 0x03);
        assert_eq!(msrpm.get_intercept(MSR_EFER), Some((true, true)));
        // Neighboring MSR 0xC000_0081 (STAR) remains pass-through.
        assert_eq!(msrpm.get_intercept(MSR_STAR), Some((false, false)));

        // Range 0: IA32_APIC_BASE (0x1B)
        assert!(msrpm.set_intercept(MSR_APIC_BASE, false, true));
        assert_eq!(msrpm.get_intercept(MSR_APIC_BASE), Some((false, true)));

        // Range 2: VM_HSAVE_PA (0xC001_0117)
        assert!(msrpm.set_intercept(MSR_VM_HSAVE_PA, true, false));
        assert_eq!(msrpm.get_intercept(MSR_VM_HSAVE_PA), Some((true, false)));

        // Out-of-range MSR rejected cleanly.
        assert_eq!(Msrpm::msr_bit_location(0x0000_2000), None);
        assert!(!msrpm.set_intercept(0xDEAD_BEEF, true, true));
    }

    #[test]
    fn iopm_toggles_individual_ports_and_ranges() {
        let mut iopm = Iopm::new_passthrough();
        assert!(!iopm.is_intercepted(0x3F8));
        iopm.set_intercept_range(0x3F8, 0x3FF, true);
        for port in 0x3F8..=0x3FF {
            assert!(iopm.is_intercepted(port));
        }
        assert!(!iopm.is_intercepted(0x3F7));
        assert!(!iopm.is_intercepted(0x400));

        iopm.intercept_all();
        assert!(iopm.is_intercepted(0x0000));
        assert!(iopm.is_intercepted(0xFFFF));
    }
}
