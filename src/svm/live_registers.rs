//! Guest registers that stay in the CPU while the live hypervisor runs.
//!
//! The world switch saves x87 and SSE state, and the VMCB holds most of the rest. The
//! hypervisor never touches the registers below, so they need no work on an ordinary
//! exit. A snapshot must still save them, or a restore would leave them changed.

use core::arch::asm;
use core::arch::x86_64::__cpuid;

use x86_64::registers::control::{Cr4, Cr4Flags};

use super::vmcb::XSaveArea;

/// `XCR0` bits for x87 and SSE, which the world switch already handles.
const XCR0_X87_SSE: u64 = 0b11;
const CPUID_STD_ECX_XSAVE: u32 = 1 << 26;

/// Upper AVX halves, AVX-512 state, protection keys, and `DR0` to `DR3`.
/// `XCR0` selects which of the extended components exist.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct LiveRegisters {
    components: XSaveArea,
    xcr0: u64,
    breakpoints: [u64; 4],
}

impl LiveRegisters {
    pub const fn new() -> Self {
        Self {
            components: XSaveArea::new_initial(),
            xcr0: 0,
            breakpoints: [0; 4],
        }
    }

    /// Save the registers of the current CPU.
    ///
    /// # Safety
    /// Runs in ring 0, after a guest exit and before any code changes these registers.
    pub unsafe fn capture(&mut self) {
        *self = Self::new();
        unsafe {
            with_xsave(|| {
                self.xcr0 = xgetbv0();
                let mask = self.xcr0 & !XCR0_X87_SSE;
                asm!(
                    "xsave64 [{}]",
                    in(reg) &mut self.components,
                    in("eax") mask as u32,
                    in("edx") (mask >> 32) as u32,
                    options(nostack),
                );
            });
            let dr = &mut self.breakpoints;
            asm!("mov {}, dr0", out(reg) dr[0], options(nomem, nostack));
            asm!("mov {}, dr1", out(reg) dr[1], options(nomem, nostack));
            asm!("mov {}, dr2", out(reg) dr[2], options(nomem, nostack));
            asm!("mov {}, dr3", out(reg) dr[3], options(nomem, nostack));
        }
    }

    /// Load the captured registers into the current CPU.
    ///
    /// # Safety
    /// Runs in ring 0 on the CPU that captured `self`, before the next guest entry.
    pub unsafe fn restore(&self) {
        unsafe {
            with_xsave(|| {
                if xgetbv0() != self.xcr0 {
                    asm!(
                        "xsetbv",
                        in("ecx") 0,
                        in("eax") self.xcr0 as u32,
                        in("edx") (self.xcr0 >> 32) as u32,
                        options(nomem, nostack),
                    );
                }
                let mask = self.xcr0 & !XCR0_X87_SSE;
                asm!(
                    "xrstor64 [{}]",
                    in(reg) &self.components,
                    in("eax") mask as u32,
                    in("edx") (mask >> 32) as u32,
                    options(nostack, readonly),
                );
            });
            let dr = &self.breakpoints;
            asm!("mov dr0, {}", in(reg) dr[0], options(nomem, nostack));
            asm!("mov dr1, {}", in(reg) dr[1], options(nomem, nostack));
            asm!("mov dr2, {}", in(reg) dr[2], options(nomem, nostack));
            asm!("mov dr3, {}", in(reg) dr[3], options(nomem, nostack));
        }
    }
}

/// Run `f` with the `XSAVE` instructions enabled in the host, if the CPU has them.
unsafe fn with_xsave(f: impl FnOnce()) {
    if __cpuid(1).ecx & CPUID_STD_ECX_XSAVE == 0 {
        return;
    }
    let cr4 = Cr4::read_raw();
    unsafe {
        Cr4::write_raw(cr4 | Cr4Flags::OSXSAVE.bits());
        f();
        Cr4::write_raw(cr4);
    }
}

unsafe fn xgetbv0() -> u64 {
    let (low, high): (u32, u32);
    unsafe {
        asm!("xgetbv", in("ecx") 0, out("eax") low, out("edx") high, options(nomem, nostack));
    }
    (high as u64) << 32 | low as u64
}
