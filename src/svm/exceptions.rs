//! Hands exceptions that the fuzzer intercepts to the guest OS, as the CPU would.
//!
//! An OS handles many exceptions as part of its normal work: the first use of a page,
//! copy-on-write, a bad pointer in `copy_from_user`, or code in a `__try` block.

use super::fuzzer::CpuState;
use super::vmcb::event_inj;

const BREAKPOINT: u8 = 3;
const OVERFLOW: u8 = 4;
const DOUBLE_FAULT: u8 = 8;
const PAGE_FAULT: u8 = 14;

/// What the CPU does with an exception.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// Deliver this `event_inj` value.
    Inject(u64),
    /// A third fault in a row. The CPU shuts down.
    Shutdown,
}

/// Exceptions that turn into a double fault if a second one follows during delivery.
const fn is_contributory(vector: u8) -> bool {
    matches!(vector, 0 | 10..=13 | 21 | 29 | 30)
}

/// Work out how to deliver an intercepted exception. `interrupted` is the VMCB's
/// `exit_int_info`: the event whose delivery raised this exception, if any.
pub const fn deliver(interrupted: u64, vector: u8, error_code: u32) -> Delivery {
    let event_type = interrupted & (7 << 8);
    if interrupted & event_inj::VALID != 0 && event_type == event_inj::TYPE_EXCEPTION {
        let first = interrupted as u8;
        let second_is_fault = is_contributory(vector) || vector == PAGE_FAULT;
        if first == DOUBLE_FAULT && second_is_fault {
            return Delivery::Shutdown;
        }
        if (is_contributory(first) && is_contributory(vector))
            || (first == PAGE_FAULT && second_is_fault)
        {
            return Delivery::Inject(event_inj::exception_with_error(DOUBLE_FAULT, 0));
        }
        // Any other pair is delivered one after the other. The first exception comes
        // back when its instruction runs again.
    }
    Delivery::Inject(match vector {
        DOUBLE_FAULT => event_inj::exception_with_error(vector, 0),
        10..=14 | 17 | 21 | 29 | 30 => event_inj::exception_with_error(vector, error_code),
        _ => event_inj::exception(vector),
    })
}

/// Return whether the CPU reports this exception after its instruction, so the handler
/// returns to the next one. The instructions are `INT3` and `INTO`, both one byte long.
pub const fn is_trap(vector: u8) -> bool {
    matches!(vector, BREAKPOINT | OVERFLOW)
}

/// Return whether `exit_int_info` holds an `INT3` or `INTO` exception.
pub const fn is_trap_event(exit_int_info: u64) -> bool {
    exit_int_info & event_inj::VALID != 0
        && exit_int_info & (7 << 8) == event_inj::TYPE_EXCEPTION
        && is_trap(exit_int_info as u8)
}

/// One exception that the guest OS received.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Fault {
    pub vector: u8,
    pub rip: u64,
    /// Faulting address of a page fault. Otherwise the last value of `CR2`.
    pub cr2: u64,
    pub error_code: u64,
    pub cpu: CpuState,
}

const KEPT_FAULTS: usize = 8;

/// The latest exceptions of a run.
#[derive(Debug, Clone, Copy, Default)]
pub struct FaultLog {
    faults: [Fault; KEPT_FAULTS],
    count: usize,
}

impl FaultLog {
    pub fn clear(&mut self) {
        self.count = 0;
    }

    pub fn push(&mut self, fault: Fault) {
        self.faults[self.count % KEPT_FAULTS] = fault;
        self.count += 1;
    }

    /// Iterate from the latest exception to the oldest one that is still known.
    pub fn newest_first(&self) -> impl Iterator<Item = &Fault> + '_ {
        let known = self.count.min(KEPT_FAULTS);
        (1..=known).map(move |back| &self.faults[(self.count - back) % KEPT_FAULTS])
    }

    /// Find the exception that made the guest give up.
    ///
    /// Handling one exception can raise others, so the latest is not always the right
    /// one. `hints` holds values that the OS passed along, among them the address of the
    /// failed instruction. A trap's handler sees the address of the next instruction.
    pub fn original(&self, user: bool, hints: &[u64]) -> Option<&Fault> {
        let same_mode = || self.newest_first().filter(|f| (f.cpu.cpl == 3) == user);
        let named = same_mode().find(|f| {
            hints.contains(&f.rip) || (is_trap(f.vector) && hints.contains(&(f.rip + 1)))
        });
        // The kernel reports its own exceptions at once, but a program may fail for
        // another reason long after it recovered from one.
        named.or_else(|| same_mode().next().filter(|_| !user))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pending(vector: u8) -> u64 {
        event_inj::exception_with_error(vector, 0)
    }

    const DOUBLE: Delivery = Delivery::Inject(event_inj::exception_with_error(8, 0));

    #[test]
    fn single_exceptions_keep_their_error_code() {
        let inject = |vector, error| deliver(0, vector, error);
        assert_eq!(inject(14, 6), Delivery::Inject(event_inj::exception_with_error(14, 6)));
        assert_eq!(inject(13, 0x18), Delivery::Inject(event_inj::exception_with_error(13, 0x18)));
        assert_eq!(inject(12, 0), Delivery::Inject(event_inj::exception_with_error(12, 0)));
        assert_eq!(inject(8, 0), DOUBLE);
        // These have none, and the VMCB field may hold leftovers.
        for vector in [0, 3, 4, 6] {
            assert_eq!(inject(vector, 7), Delivery::Inject(event_inj::exception(vector)));
        }
    }

    #[test]
    fn faults_during_delivery_follow_the_cpu_s_table() {
        for (first, second) in [(14, 14), (14, 13), (13, 13), (0, 12), (12, 0)] {
            assert_eq!(deliver(pending(first), second, 2), DOUBLE, "{first} then {second}");
        }
        // Not a double fault: the CPU delivers the second one.
        for (first, second) in [(13, 14), (6, 14), (3, 14), (14, 6), (14, 3), (1, 13)] {
            assert_eq!(
                deliver(pending(first), second, 2),
                deliver(0, second, 2),
                "{first} then {second}"
            );
        }
        for second in [0, 12, 13, 14] {
            assert_eq!(deliver(pending(8), second, 0), Delivery::Shutdown);
        }
        // An interrupt or a software interrupt never takes part in a double fault.
        let interrupt = event_inj::VALID | 0xEC;
        let software = event_inj::VALID | event_inj::TYPE_SOFTWARE | 0x80;
        for event in [interrupt, software, event_inj::NMI, 14 | event_inj::TYPE_EXCEPTION] {
            assert_eq!(deliver(event, 14, 2), deliver(0, 14, 2), "{event:#x}");
        }
    }

    #[test]
    fn traps_are_breakpoint_and_overflow() {
        assert!(is_trap_event(event_inj::exception(3)) && is_trap_event(event_inj::exception(4)));
        assert!(!is_trap_event(event_inj::exception(6)));
        assert!(!is_trap_event(event_inj::VALID | event_inj::TYPE_SOFTWARE | 3));
        assert!(!is_trap_event(3 | event_inj::TYPE_EXCEPTION));
    }

    #[test]
    fn log_finds_the_exception_behind_a_failure() {
        let fault = |vector, rip, cpl| Fault {
            vector,
            rip,
            cpu: CpuState { cpl, ..Default::default() },
            ..Default::default()
        };
        let mut log = FaultLog::default();
        assert_eq!(log.original(true, &[0x10]), None);
        log.push(fault(14, 0x10, 3));
        log.push(fault(14, 0x9000, 0));
        log.push(fault(14, 0x20, 3)); // handled
        log.push(fault(14, 0xA000, 0)); // while the kernel looked for a handler
        assert_eq!(log.original(true, &[0x10]).unwrap().rip, 0x10);
        assert_eq!(log.original(true, &[0x30]), None);
        assert_eq!(log.original(false, &[0x9000]).unwrap().rip, 0x9000);
        assert_eq!(log.original(false, &[]).unwrap().rip, 0xA000);
        log.push(fault(3, 0x40, 3));
        assert_eq!(log.original(true, &[0x41]).unwrap().vector, 3);
        for rip in 0..20 {
            log.push(fault(14, 0x100 + rip, 3));
        }
        assert_eq!(log.newest_first().count(), KEPT_FAULTS);
        assert_eq!(log.newest_first().next().unwrap().rip, 0x113);
        log.clear();
        assert_eq!(log.newest_first().count(), 0);
    }
}
