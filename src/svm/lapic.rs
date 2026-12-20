//! Local APIC (xAPIC MMIO & x2APIC MSR) ICR decoding, minimal x86-64 MMIO
//! instruction decoding, and host IPI/NMI helpers for multicore (SMP) AMD-V.

use x86_64::registers::model_specific::Msr;

use super::vmcb::{
    APIC_BASE_X2APIC, GuestRegisters, LAPIC_DEFAULT_BASE, LAPIC_ICR_HIGH_OFFSET,
    LAPIC_ICR_LOW_OFFSET, MSR_APIC_BASE, MSR_X2APIC_BASE, MSR_X2APIC_ICR, Vmcb,
};

/// Local APIC ICR delivery mode (`bits [10:8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcrDeliveryMode {
    Fixed,
    LowestPriority,
    Smi,
    Nmi,
    Init,
    Sipi,
    Other(u8),
}

impl IcrDeliveryMode {
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x7 {
            0 => Self::Fixed,
            1 => Self::LowestPriority,
            2 => Self::Smi,
            4 => Self::Nmi,
            5 => Self::Init,
            6 => Self::Sipi,
            other => Self::Other(other),
        }
    }
}

/// Local APIC ICR destination shorthand (`bits [19:18]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcrShorthand {
    NoShorthand,
    SelfOnly,
    AllIncludingSelf,
    AllExcludingSelf,
}

impl IcrShorthand {
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x3 {
            0 => Self::NoShorthand,
            1 => Self::SelfOnly,
            2 => Self::AllIncludingSelf,
            _ => Self::AllExcludingSelf,
        }
    }
}

/// Parsed Local APIC Interrupt Command Register write (both xAPIC and x2APIC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedIcr {
    pub vector: u8,
    pub delivery_mode: IcrDeliveryMode,
    pub level_assert: bool,
    pub shorthand: IcrShorthand,
    pub dest_apic_id: u32,
}

impl DecodedIcr {
    /// Parse xAPIC ICR (`0xFEE0_0300` low + `0xFEE0_0310` high).
    pub const fn from_xapic(icr_lo: u32, icr_hi: u32) -> Self {
        Self {
            vector: (icr_lo & 0xFF) as u8,
            delivery_mode: IcrDeliveryMode::from_bits(((icr_lo >> 8) & 0x7) as u8),
            level_assert: ((icr_lo >> 14) & 1) != 0,
            shorthand: IcrShorthand::from_bits(((icr_lo >> 18) & 0x3) as u8),
            dest_apic_id: (icr_hi >> 24) & 0xFF,
        }
    }

    /// Parse x2APIC ICR (`MSR 0x830`, 64-bit).
    pub const fn from_x2apic(icr: u64) -> Self {
        let icr_lo = icr as u32;
        Self {
            vector: (icr_lo & 0xFF) as u8,
            delivery_mode: IcrDeliveryMode::from_bits(((icr_lo >> 8) & 0x7) as u8),
            level_assert: ((icr_lo >> 14) & 1) != 0,
            shorthand: IcrShorthand::from_bits(((icr_lo >> 18) & 0x3) as u8),
            dest_apic_id: (icr >> 32) as u32,
        }
    }
}

/// Decoded 32-bit xAPIC MMIO instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LapicMmioOp {
    /// Read 32-bit LAPIC register into guest GPR `reg_idx` (zero-extended to 64-bit).
    Read { reg_idx: u8, insn_len: u8 },
    /// Write 32-bit `value` into LAPIC register.
    Write { value: u32, insn_len: u8 },
    /// Exchange (`XCHG`): write `value` into LAPIC register and store old value in `reg_idx`.
    Exchange {
        reg_idx: u8,
        value: u32,
        insn_len: u8,
    },
}

/// Read the low 32 bits of guest GPR `idx` (`0..16`, x86-64 architectural encoding).
pub fn read_guest_gpr32(vmcb: &Vmcb, regs: &GuestRegisters, idx: u8) -> u32 {
    let val = match idx & 0xF {
        0 => vmcb.save.rax,
        1 => regs.rcx,
        2 => regs.rdx,
        3 => regs.rbx,
        4 => vmcb.save.rsp,
        5 => regs.rbp,
        6 => regs.rsi,
        7 => regs.rdi,
        8 => regs.r8,
        9 => regs.r9,
        10 => regs.r10,
        11 => regs.r11,
        12 => regs.r12,
        13 => regs.r13,
        14 => regs.r14,
        _ => regs.r15,
    };
    val as u32
}

/// Write a 32-bit value to guest GPR `idx` (zero-extending to 64 bits per x86-64 rules).
pub fn write_guest_gpr32(vmcb: &mut Vmcb, regs: &mut GuestRegisters, idx: u8, val: u32) {
    let val64 = val as u64;
    match idx & 0xF {
        0 => vmcb.save.rax = val64,
        1 => regs.rcx = val64,
        2 => regs.rdx = val64,
        3 => regs.rbx = val64,
        4 => vmcb.save.rsp = val64,
        5 => regs.rbp = val64,
        6 => regs.rsi = val64,
        7 => regs.rdi = val64,
        8 => regs.r8 = val64,
        9 => regs.r9 = val64,
        10 => regs.r10 = val64,
        11 => regs.r11 = val64,
        12 => regs.r12 = val64,
        13 => regs.r13 = val64,
        14 => regs.r14 = val64,
        _ => regs.r15 = val64,
    }
}

/// Compute the byte length of ModRM + optional SIB + displacement starting at `bytes[modrm_pos]`.
fn modrm_operand_len(bytes: &[u8], modrm_pos: usize) -> Option<usize> {
    let modrm = *bytes.get(modrm_pos)?;
    let md = (modrm >> 6) & 0x3;
    let rm = modrm & 0x7;

    if md == 3 {
        return Some(1);
    }

    let mut len = 1usize; // ModRM byte itself
    if rm == 4 {
        // SIB byte follows
        let sib = *bytes.get(modrm_pos + 1)?;
        len += 1;
        let base = sib & 0x7;
        if md == 0 && base == 5 {
            len += 4; // disp32
        }
    } else if md == 0 && rm == 5 {
        len += 4; // RIP-relative disp32
    }

    match md {
        1 => len += 1, // disp8
        2 => len += 4, // disp32
        _ => {}
    }

    if modrm_pos + len <= bytes.len() {
        Some(len)
    } else {
        None
    }
}

/// Decode a 32-bit x86-64 xAPIC MMIO instruction (`MOV` or `XCHG`) from `bytes`.
///
/// Hardware already provides the exact faulting LAPIC physical address via
/// `vmcb.control.exit_info_2`, so this decoder only needs the direction,
/// register/immediate operand, and instruction length.
pub fn decode_lapic_mmio(
    bytes: &[u8],
    vmcb: &Vmcb,
    regs: &GuestRegisters,
) -> Option<LapicMmioOp> {
    let mut pos = 0usize;
    let mut rex: u8 = 0;

    // Consume legacy prefixes and optional REX prefix.
    while pos < bytes.len() {
        let b = bytes[pos];
        match b {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => {
                pos += 1;
            }
            0x40..=0x4F => {
                rex = b;
                pos += 1;
                break;
            }
            _ => break,
        }
    }

    let opcode = *bytes.get(pos)?;
    pos += 1;

    let rex_r = ((rex >> 2) & 1) << 3;

    match opcode {
        // MOV r/m32, r32 (write guest reg to LAPIC)
        0x89 => {
            let modrm = *bytes.get(pos)?;
            let reg_idx = ((modrm >> 3) & 0x7) | rex_r;
            let op_len = modrm_operand_len(bytes, pos)?;
            let value = read_guest_gpr32(vmcb, regs, reg_idx);
            Some(LapicMmioOp::Write {
                value,
                insn_len: (pos + op_len) as u8,
            })
        }
        // MOV r32, r/m32 (read LAPIC into guest reg)
        0x8B => {
            let modrm = *bytes.get(pos)?;
            let reg_idx = ((modrm >> 3) & 0x7) | rex_r;
            let op_len = modrm_operand_len(bytes, pos)?;
            Some(LapicMmioOp::Read {
                reg_idx,
                insn_len: (pos + op_len) as u8,
            })
        }
        // MOV r/m32, imm32 (C7 /0)
        0xC7 => {
            let modrm = *bytes.get(pos)?;
            if ((modrm >> 3) & 0x7) != 0 {
                return None;
            }
            let op_len = modrm_operand_len(bytes, pos)?;
            let imm_pos = pos + op_len;
            if imm_pos + 4 > bytes.len() {
                return None;
            }
            let value = u32::from_le_bytes(bytes[imm_pos..imm_pos + 4].try_into().ok()?);
            Some(LapicMmioOp::Write {
                value,
                insn_len: (imm_pos + 4) as u8,
            })
        }
        // XCHG r/m32, r32 (used by Windows HAL for serialized LAPIC writes)
        0x87 => {
            let modrm = *bytes.get(pos)?;
            let reg_idx = ((modrm >> 3) & 0x7) | rex_r;
            let op_len = modrm_operand_len(bytes, pos)?;
            let value = read_guest_gpr32(vmcb, regs, reg_idx);
            Some(LapicMmioOp::Exchange {
                reg_idx,
                value,
                insn_len: (pos + op_len) as u8,
            })
        }
        // MOV EAX, moffs32 (A1) — rare, but simple to support
        0xA1 => {
            let addr_bytes = if (rex & 0x08) != 0 { 8 } else { 8 };
            if pos + addr_bytes > bytes.len() {
                return None;
            }
            Some(LapicMmioOp::Read {
                reg_idx: 0,
                insn_len: (pos + addr_bytes) as u8,
            })
        }
        // MOV moffs32, EAX (A3)
        0xA3 => {
            let addr_bytes = 8;
            if pos + addr_bytes > bytes.len() {
                return None;
            }
            Some(LapicMmioOp::Write {
                value: vmcb.save.rax as u32,
                insn_len: (pos + addr_bytes) as u8,
            })
        }
        _ => None,
    }
}

/// Read the active host Local APIC physical base address from `IA32_APIC_BASE`.
#[inline]
pub fn host_lapic_base() -> u64 {
    let msr = unsafe { Msr::new(MSR_APIC_BASE).read() };
    let base = msr & 0xFFFF_FFFF_FFFF_F000;
    if base == 0 { LAPIC_DEFAULT_BASE } else { base }
}

/// Return `true` if the host processor currently has x2APIC mode active.
#[inline]
pub fn host_is_x2apic() -> bool {
    let msr = unsafe { Msr::new(MSR_APIC_BASE).read() };
    (msr & APIC_BASE_X2APIC) != 0
}

/// Read a 32-bit xAPIC MMIO register (requires identity-mapped physical LAPIC page).
///
/// # Safety
/// Host must be in xAPIC mode and `base + offset` must be mapped as MMIO.
#[inline]
pub unsafe fn xapic_read(base: u64, offset: u64) -> u32 {
    unsafe { core::ptr::read_volatile((base + offset) as *const u32) }
}

/// Write a 32-bit xAPIC MMIO register (requires identity-mapped physical LAPIC page).
///
/// # Safety
/// Host must be in xAPIC mode and `base + offset` must be mapped as MMIO.
#[inline]
pub unsafe fn xapic_write(base: u64, offset: u64, val: u32) {
    unsafe { core::ptr::write_volatile((base + offset) as *mut u32, val) }
}

const LAPIC_LVT_TIMER_OFFSET: u64 = 0x320;
const LAPIC_TIMER_INITIAL_OFFSET: u64 = 0x380;
const LAPIC_TIMER_CURRENT_OFFSET: u64 = 0x390;
/// `LVT Timer` bit that selects periodic mode.
const LVT_TIMER_PERIODIC: u32 = 1 << 17;
/// Read-only `LVT` bit: an interrupt waits for delivery.
const LVT_DELIVERY_STATUS: u32 = 1 << 12;
/// Shortest one-shot count a restore programs, so the guest can make progress first.
const MIN_TIMER_COUNT: u32 = 10_000;

/// Read a 32-bit local APIC register of the current core in either APIC mode.
fn lapic_read(base: u64, offset: u64) -> u32 {
    unsafe {
        if host_is_x2apic() {
            Msr::new(MSR_X2APIC_BASE + (offset >> 4) as u32).read() as u32
        } else {
            xapic_read(base, offset)
        }
    }
}

/// Write a 32-bit local APIC register of the current core in either APIC mode.
fn lapic_write(base: u64, offset: u64, value: u32) {
    unsafe {
        if host_is_x2apic() {
            Msr::new(MSR_X2APIC_BASE + (offset >> 4) as u32).write(value as u64);
        } else {
            xapic_write(base, offset, value);
        }
    }
}

/// The local APIC timer of the capturing core, saved with a live snapshot.
///
/// The hypervisor holds interrupts while the snapshot is active, so a timer that
/// expires stays pending until the release. Only one case needs work: the guest
/// programmed the timer again, and a restore made it forget that.
#[derive(Debug, Default, Clone, Copy)]
pub struct LapicTimerSnapshot {
    initial: u32,
    current: u32,
    /// `LVT Timer` register: mode, mask, and vector.
    lvt: u32,
}

impl LapicTimerSnapshot {
    /// Save the timer of the current core's local APIC at `base`.
    pub fn capture(base: u64) -> Self {
        Self {
            initial: lapic_read(base, LAPIC_TIMER_INITIAL_OFFSET),
            current: lapic_read(base, LAPIC_TIMER_CURRENT_OFFSET),
            lvt: lapic_read(base, LAPIC_LVT_TIMER_OFFSET) & !LVT_DELIVERY_STATUS,
        }
    }

    /// Program the captured timer again if the guest has changed it since.
    pub fn restore(&self, base: u64) {
        if lapic_read(base, LAPIC_LVT_TIMER_OFFSET) & !LVT_DELIVERY_STATUS != self.lvt {
            lapic_write(base, LAPIC_LVT_TIMER_OFFSET, self.lvt);
        }
        if lapic_read(base, LAPIC_TIMER_INITIAL_OFFSET) != self.initial {
            lapic_write(base, LAPIC_TIMER_INITIAL_OFFSET, self.rearm_count());
        }
    }

    fn rearm_count(&self) -> u32 {
        if self.initial == 0 || self.lvt & LVT_TIMER_PERIODIC != 0 {
            self.initial
        } else {
            self.current.max(MIN_TIMER_COUNT)
        }
    }
}

/// Wait until the local APIC accepts another interrupt command.
///
/// # Safety
/// Same requirements as [`xapic_read`].
unsafe fn wait_for_icr_idle(base: u64) {
    for _ in 0..100_000 {
        if (unsafe { xapic_read(base, LAPIC_ICR_LOW_OFFSET) } & (1 << 12)) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

/// Send a directed NMI IPI to a specific Local APIC ID from host mode
/// (used to deliver virtual `INIT` to an already-virtualized AP without
/// latching an un-clearable hardware `INIT` signal on AMD-V).
///
/// # Safety
/// Host Local APIC must be enabled and (in xAPIC mode) identity-mapped.
pub unsafe fn send_nmi_to_apic(dest_apic_id: u32) {
    // Delivery mode = NMI (4 << 8), Level = Assert (1 << 14), Shorthand = NoShorthand (0)
    const ICR_NMI_DIRECT: u32 = (4 << 8) | (1 << 14);
    if host_is_x2apic() {
        let icr = ((dest_apic_id as u64) << 32) | (ICR_NMI_DIRECT as u64);
        unsafe {
            Msr::new(MSR_X2APIC_ICR).write(icr);
        }
    } else {
        let base = host_lapic_base();
        unsafe {
            wait_for_icr_idle(base);
            // The guest may be between its own writes to the two ICR halves.
            let guest_high = xapic_read(base, LAPIC_ICR_HIGH_OFFSET);
            xapic_write(base, LAPIC_ICR_HIGH_OFFSET, (dest_apic_id & 0xFF) << 24);
            xapic_write(base, LAPIC_ICR_LOW_OFFSET, ICR_NMI_DIRECT);
            wait_for_icr_idle(base);
            xapic_write(base, LAPIC_ICR_HIGH_OFFSET, guest_high);
        }
    }
}

/// Send an NMI IPI (`All Excluding Self`) from the host processor to pause
/// sibling cores at `VMEXIT_NMI` when the hypervisor stops them for a snapshot.
///
/// # Safety
/// Host Local APIC must be enabled and (in xAPIC mode) identity-mapped.
pub unsafe fn send_nmi_all_excluding_self() {
    // Delivery mode = NMI (4 << 8), Level = Assert (1 << 14), Shorthand = All Excluding Self (3 << 18)
    const ICR_NMI_OTHERS: u32 = (4 << 8) | (1 << 14) | (3 << 18);
    if host_is_x2apic() {
        unsafe {
            Msr::new(MSR_X2APIC_ICR).write(ICR_NMI_OTHERS as u64);
        }
    } else {
        let base = host_lapic_base();
        unsafe {
            // Wait for any previous IPI delivery to settle (bit 12 = Delivery Status).
            wait_for_icr_idle(base);
            xapic_write(base, LAPIC_ICR_HIGH_OFFSET, 0);
            xapic_write(base, LAPIC_ICR_LOW_OFFSET, ICR_NMI_OTHERS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_xapic_and_x2apic_icr_fields() {
        // Directed SIPI to APIC ID 3, vector 0x99:
        // delivery_mode=6 (0x600), level=1 (0x4000), shorthand=0
        let xapic = DecodedIcr::from_xapic(0x0000_4699, 0x0300_0000);
        assert_eq!(xapic.vector, 0x99);
        assert_eq!(xapic.delivery_mode, IcrDeliveryMode::Sipi);
        assert!(xapic.level_assert);
        assert_eq!(xapic.shorthand, IcrShorthand::NoShorthand);
        assert_eq!(xapic.dest_apic_id, 3);

        // Broadcast INIT (All Excluding Self, shorthand=3 << 18 = 0xC0000) in x2APIC:
        let x2 = DecodedIcr::from_x2apic((7u64 << 32) | 0x000C_4500);
        assert_eq!(x2.delivery_mode, IcrDeliveryMode::Init);
        assert_eq!(x2.shorthand, IcrShorthand::AllExcludingSelf);
        assert_eq!(x2.dest_apic_id, 7);
    }

    #[test]
    fn decodes_common_lapic_mmio_instructions() {
        let mut vmcb = unsafe { core::mem::zeroed::<Vmcb>() };
        let mut regs = GuestRegisters::default();
        vmcb.save.rax = 0x0000_4699;
        regs.r9 = 0x1234_5678;

        // `mov dword ptr [rdx + 0x300], eax` -> 89 82 00 03 00 00
        let mov_store = [0x89, 0x82, 0x00, 0x03, 0x00, 0x00];
        assert_eq!(
            decode_lapic_mmio(&mov_store, &vmcb, &regs),
            Some(LapicMmioOp::Write {
                value: 0x0000_4699,
                insn_len: 6
            })
        );

        // `mov r9d, dword ptr [rbx + 0x20]` -> 44 8B 4B 20
        let mov_load = [0x44, 0x8B, 0x4B, 0x20];
        assert_eq!(
            decode_lapic_mmio(&mov_load, &vmcb, &regs),
            Some(LapicMmioOp::Read {
                reg_idx: 9,
                insn_len: 4
            })
        );

        // `mov dword ptr [rcx], 0x00004680` -> C7 01 80 46 00 00
        let mov_imm = [0xC7, 0x01, 0x80, 0x46, 0x00, 0x00];
        assert_eq!(
            decode_lapic_mmio(&mov_imm, &vmcb, &regs),
            Some(LapicMmioOp::Write {
                value: 0x0000_4680,
                insn_len: 6
            })
        );

        // `xchg dword ptr [rsi], r9d` -> 44 87 0E
        let xchg = [0x44, 0x87, 0x0E];
        assert_eq!(
            decode_lapic_mmio(&xchg, &vmcb, &regs),
            Some(LapicMmioOp::Exchange {
                reg_idx: 9,
                value: 0x1234_5678,
                insn_len: 3
            })
        );
    }
}
