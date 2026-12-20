//! Failures that end a program or an OS without an exception the fuzzer intercepts,
//! such as `abort()`, `panic()`, `KeBugCheckEx()`, and `__fastfail()`.
//!
//! The capture records addresses that the guest reaches only after such a failure. The
//! fuzzing OS plants an `int3` at each one, and this module finds out who failed.

use core::fmt;

use super::fuzzer::CpuState;
use super::vmcb::GuestRegisters;

/// Addresses a worker can watch.
pub const MAX_FATAL: usize = 16;

/// What reaching an address means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum FatalKind {
    /// Entry of the C library's `abort`.
    Abort = 1,
    /// Entry of Linux's `vfs_coredump` or `do_coredump`: a signal is ending the process.
    Signal = 2,
    /// Entry of Linux's `panic` or `vpanic`.
    Panic = 3,
    /// Entry of Linux's `oops_begin`: the kernel cannot handle its own exception.
    Oops = 4,
    /// Entry of Windows' `KeBugCheckEx` or `KeBugCheck`.
    BugCheck = 5,
    /// Entry of Windows' handler for `int 0x29`, which `__fastfail` executes.
    FastFail = 6,
    /// Entry of Windows' `UnhandledExceptionFilter`: no handler took an exception.
    Unhandled = 7,
    /// No address: the CPU shut down after a triple fault.
    Shutdown = 8,
    /// Entry of `bloghv_sanitizer_stop` in a harness: ASan or UBSan found a bug.
    Sanitizer = 9,
}

impl FatalKind {
    pub const ALL: [Self; 9] = [
        Self::Abort,
        Self::Signal,
        Self::Panic,
        Self::Oops,
        Self::BugCheck,
        Self::FastFail,
        Self::Unhandled,
        Self::Shutdown,
        Self::Sanitizer,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Abort => "abort",
            Self::Signal => "signal",
            Self::Panic => "panic",
            Self::Oops => "oops",
            Self::BugCheck => "bugcheck",
            Self::FastFail => "fastfail",
            Self::Unhandled => "unhandled",
            Self::Shutdown => "shutdown",
            Self::Sanitizer => "sanitizer",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

/// Entry of the `RecordKind::FatalAddresses` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FatalAddress {
    pub rip: u64,
    pub kind: FatalKind,
}

impl FatalAddress {
    const SIZE: usize = 16;

    pub fn encode(self) -> [u8; Self::SIZE] {
        (self.rip as u128 | (self.kind as u128) << 64).to_le_bytes()
    }

    /// Read a table. Skips kinds that a newer tool added.
    pub fn decode(table: &[u8]) -> impl Iterator<Item = Self> + '_ {
        let (entries, _) = table.as_chunks::<{ Self::SIZE }>();
        entries.iter().filter_map(|entry| {
            let raw = u128::from_le_bytes(*entry);
            let kind = FatalKind::ALL
                .into_iter()
                .find(|&kind| kind as u32 == (raw >> 64) as u32)?;
            Some(Self { rip: raw as u64, kind })
        })
    }
}

/// Deepest call chain that a crash report holds.
pub const MAX_CALLERS: usize = 8;

/// Return addresses, innermost first. Prints as `0x1 0x2 ...`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Callers {
    chain: [u64; MAX_CALLERS],
    len: usize,
}

impl Callers {
    pub fn as_slice(&self) -> &[u64] {
        &self.chain[..self.len]
    }

    fn push(&mut self, address: u64) {
        if self.len < MAX_CALLERS {
            self.chain[self.len] = address;
            self.len += 1;
        }
    }

    /// A number that differs between different chains.
    pub fn hash(&self) -> u64 {
        self.as_slice().iter().fold(0xCBF2_9CE4_8422_2325, |hash, &address| {
            (hash ^ address).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23)
        })
    }
}

impl fmt::Display for Callers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, address) in self.as_slice().iter().enumerate() {
            let space = if i == 0 { "" } else { " " };
            write!(f, "{space}{address:#x}")?;
        }
        Ok(())
    }
}

/// Reads guest virtual memory. Returns `false` if part of the range has no mapping.
pub trait ReadGuest {
    fn read(&self, va: u64, buf: &mut [u8]) -> bool;

    fn word(&self, va: u64) -> Option<u64> {
        let mut bytes = [0; 8];
        self.read(va, &mut bytes).then(|| u64::from_le_bytes(bytes))
    }
}

/// Why a program or OS gave up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fatal {
    pub kind: FatalKind,
    /// The watched address that the guest reached.
    pub address: u64,
    /// Number that the OS or program gave: a signal, bug check, fast-fail, or exception
    /// code. 0 if there is none.
    pub code: u64,
    pub callers: Callers,
}

/// An exception that led to a fatal failure, as the OS describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsFault {
    pub vector: u8,
    pub cr2: u64,
}

/// Everything the guest's state tells about a fatal failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Diagnosis {
    pub fatal: Fatal,
    /// Where the code failed: the instruction itself, or the return address of the call
    /// that gave up.
    pub rip: u64,
    /// State of the code that failed.
    pub cpu: CpuState,
    /// Whether a CPU exception caused the failure.
    pub from_exception: bool,
    /// Values among which the OS names the failed instruction. See `FaultLog::original`.
    pub hints: [u64; 4],
    /// That exception, if the OS passes its details along.
    pub fault: Option<OsFault>,
}

/// Bug checks that Windows raises for a CPU exception.
const EXCEPTION_BUG_CHECKS: [u32; 12] = [
    0x0A, 0x1E, 0x3B, 0x50, 0x7E, 0x7F, 0x8E, 0xBE, 0xC5, 0xD1, 0xD5, 0xFC,
];

/// Return the exception vector behind a Windows status code.
pub fn vector_of_status(status: u32) -> Option<u8> {
    Some(match status {
        0xC000_0005 | 0xC000_0006 => 14, // access violation, in-page error
        0xC000_0094 => 0,                // integer division by zero
        0xC000_0095 => 4,                // integer overflow
        0xC000_001D => 6,                // illegal instruction
        0xC000_0096 => 13,               // privileged instruction
        0x8000_0003 => 3,                // breakpoint
        _ => return None,
    })
}

/// Work out what failed, from the state at the watched address `address`.
pub fn diagnose(
    guest: &impl ReadGuest,
    address: u64,
    kind: FatalKind,
    cpu: &CpuState,
) -> Diagnosis {
    let mut cpu = *cpu;
    let mut code = 0;
    let mut from_exception = false;
    let mut fault = None;
    // Every address is a function's entry, so RSP points at the return address.
    let mut rip = guest.word(cpu.rsp).unwrap_or(0);
    let mut callers = None;
    let mut hints = [0; 4];

    match kind {
        FatalKind::Abort | FatalKind::Panic => {}
        // Only the exceptions before it tell anything about a shutdown.
        FatalKind::Shutdown => {
            from_exception = true;
            rip = address;
            callers = Some(Callers::default());
        }
        // RCX holds where the bug is, or 0.
        FatalKind::Sanitizer if cpu.regs.rcx != 0 => rip = cpu.regs.rcx,
        FatalKind::Sanitizer => {}
        FatalKind::Oops => from_exception = true,
        FatalKind::BugCheck => {
            code = cpu.regs.rcx & 0xFFFF_FFFF;
            // Some codes have a variant with this bit for less important threads.
            from_exception = EXCEPTION_BUG_CHECKS.contains(&(code as u32 & !0x1000_0000));
            // The position of the address among the parameters depends on the code.
            let fourth = guest.word(cpu.rsp + 0x28).unwrap_or(0);
            hints = [cpu.regs.rdx, cpu.regs.r8, cpu.regs.r9, fourth];
        }
        FatalKind::Signal => {
            // `siginfo_t`: signal, errno, code. Only the kernel uses positive codes.
            if let Some(info) = guest.word(cpu.regs.rdi) {
                code = info & 0xFFFF_FFFF;
                let si_code = guest.word(cpu.regs.rdi + 8).unwrap_or(0) as i32;
                from_exception = si_code > 0;
            }
            if let Some((user_rip, user)) = linux_user_state(guest, cpu.rsp) {
                (rip, cpu) = (user_rip, CpuState { cr3: cpu.cr3, ..user });
                callers = Some(call_chain(guest, rip, cpu.rsp));
            }
        }
        FatalKind::FastFail => {
            code = cpu.regs.rcx & 0xFFFF_FFFF;
            // The CPU pushed RIP, CS, RFLAGS, RSP, and SS.
            let frame = [0, 8, 16, 24].map(|at| guest.word(cpu.rsp + at));
            if let [Some(next), Some(cs), Some(rflags), Some(rsp)] = frame {
                rip = next.wrapping_sub(2); // length of `int 0x29`
                cpu.rflags = rflags;
                cpu.rsp = rsp;
                cpu.cpl = cs as u8 & 3;
                callers = Some(call_chain(guest, rip, rsp));
            }
        }
        FatalKind::Unhandled => {
            // `EXCEPTION_POINTERS` holds an `EXCEPTION_RECORD` and a `CONTEXT`.
            let pointers = cpu.regs.rcx;
            if let (Some(record), Some(context)) = (guest.word(pointers), guest.word(pointers + 8)) {
                code = guest.word(record).unwrap_or(0) & 0xFFFF_FFFF;
                if let Some((failed, state)) = windows_context(guest, context) {
                    (rip, cpu) = (failed, CpuState { cr3: cpu.cr3, cpl: cpu.cpl, ..state });
                    callers = Some(call_chain(guest, rip, cpu.rsp));
                }
                let parameter = |i: u64| guest.word(record + 32 + i * 8).unwrap_or(0);
                // A program can raise these codes itself, but then without parameters.
                let parameters = guest.word(record + 24).unwrap_or(0) as u32;
                if let Some(vector) = vector_of_status(code as u32) {
                    from_exception = vector != 14 || parameters >= 2;
                    let cr2 = if vector == 14 { parameter(1) } else { 0 };
                    fault = from_exception.then_some(OsFault { vector, cr2 });
                }
            }
        }
    }

    let callers = callers.unwrap_or_else(|| {
        let mut callers = Callers::default();
        let caller = guest.word(cpu.rsp).unwrap_or(0);
        if caller != 0 {
            callers.push(caller);
            extend_chain(guest, &mut callers, caller, cpu.rsp + 8);
        }
        callers
    });
    if cpu.cpl == 3 {
        hints[0] = rip;
    }
    Diagnosis {
        fatal: Fatal { kind, address, code, callers },
        rip,
        cpu,
        from_exception,
        hints,
        fault,
    }
}

/// Return the user-mode `RIP` and registers that Linux saved when the program entered
/// the kernel. `rsp` is the current kernel stack pointer.
fn linux_user_state(guest: &impl ReadGuest, rsp: u64) -> Option<(u64, CpuState)> {
    const WORDS: usize = 21;
    const USER_CS: u64 = 0x33;
    const USER_SS: u64 = 0x2B;
    // Linux puts `pt_regs` at the top of the kernel stack. The size of the stack and
    // the padding above `pt_regs` depend on the kernel's configuration.
    for size in [16 << 10, 32 << 10, 64 << 10u64] {
        for padding in [0, 16u64] {
            let top = (rsp & !(size - 1)) + size;
            let at = top - padding - WORDS as u64 * 8;
            let mut r = [0u64; WORDS];
            if at < rsp || !r.iter_mut().zip(0..).all(|(word, i)| {
                guest.word(at + i * 8).is_some_and(|value| { *word = value; true })
            }) {
                continue;
            }
            if r[17] & 0xFFFF != USER_CS || r[20] & 0xFFFF != USER_SS {
                continue;
            }
            let regs = GuestRegisters {
                r15: r[0], r14: r[1], r13: r[2], r12: r[3], rbp: r[4], rbx: r[5],
                r11: r[6], r10: r[7], r9: r[8], r8: r[9],
                rcx: r[11], rdx: r[12], rsi: r[13], rdi: r[14],
            };
            let cpu = CpuState { regs, rax: r[10], rsp: r[19], rflags: r[18], cr3: 0, cpl: 3 };
            return Some((r[16], cpu));
        }
    }
    None
}

/// Return the `RIP` and registers from a Windows `CONTEXT` structure.
fn windows_context(guest: &impl ReadGuest, at: u64) -> Option<(u64, CpuState)> {
    let word = |offset: u64| guest.word(at + offset);
    let regs = GuestRegisters {
        rcx: word(0x80)?, rdx: word(0x88)?, rbx: word(0x90)?, rbp: word(0xA0)?,
        rsi: word(0xA8)?, rdi: word(0xB0)?, r8: word(0xB8)?, r9: word(0xC0)?,
        r10: word(0xC8)?, r11: word(0xD0)?, r12: word(0xD8)?, r13: word(0xE0)?,
        r14: word(0xE8)?, r15: word(0xF0)?,
    };
    let rflags = word(0x40)? >> 32;
    let cpu = CpuState { regs, rax: word(0x78)?, rsp: word(0x98)?, rflags, cr3: 0, cpl: 3 };
    Some((word(0xF8)?, cpu))
}

/// Stack words to search for each caller. A frame may hold a large buffer.
const FRAME_WORDS: u64 = 1024;
/// Largest distance between a function's start and a call inside it.
const MAX_FUNCTION: u64 = 64 << 10;
/// Callers to accept without proof that the chain is right.
const MAX_GUESSES: usize = 2;

/// Return the chain of callers of the code at `rip`, whose stack starts at `rsp`.
fn call_chain(guest: &impl ReadGuest, rip: u64, rsp: u64) -> Callers {
    let mut callers = Callers::default();
    extend_chain(guest, &mut callers, rip, rsp);
    callers
}

/// Append the callers of the function that contains `inside`.
///
/// Optimized code keeps no frame pointers, so this searches the stack for return
/// addresses. Old frames leave stale ones behind. The right one follows a call to the
/// function that contains `inside`, which the call instruction itself proves. Where no
/// address passes that test, such as after a call through a register, the nearest
/// return address has to do.
fn extend_chain(guest: &impl ReadGuest, callers: &mut Callers, mut inside: u64, mut rsp: u64) {
    let mut guesses = 0;
    while callers.len < MAX_CALLERS {
        let mut guess = None;
        let mut proven = None;
        for at in (0..FRAME_WORDS).map(|i| rsp + i * 8) {
            let Some(value) = guest.word(at) else { break };
            // Kernel and user code never call each other directly.
            if value < 0x1000 || (value ^ inside) >> 47 != 0 || callers.as_slice().contains(&value)
            {
                continue;
            }
            match call_before(guest, value) {
                Some(Some(target)) if inside.wrapping_sub(target) < MAX_FUNCTION => {
                    proven = Some((value, at));
                    break;
                }
                Some(_) if guess.is_none() => guess = Some((value, at)),
                _ => {}
            }
        }
        if proven.is_none() {
            guesses += 1;
        }
        let Some((address, at)) = proven.or(guess.filter(|_| guesses <= MAX_GUESSES)) else {
            return;
        };
        callers.push(address);
        (inside, rsp) = (address, at + 8);
    }
}

/// Check whether a call instruction ends right before `address`. Returns its target,
/// or `Some(None)` if the target depends on a register.
fn call_before(guest: &impl ReadGuest, address: u64) -> Option<Option<u64>> {
    let mut code = [0u8; 7];
    if !guest.read(address - 7, &mut code) {
        return None;
    }
    let disp = || i32::from_le_bytes([code[3], code[4], code[5], code[6]]) as i64 as u64;
    if code[2] == 0xE8 {
        // Linux fills the CPU's return stack with calls that skip only a few bytes. Their
        // return addresses stay on the stack and belong to no function call.
        if disp() < 16 {
            return None;
        }
        return Some(Some(follow_jump(guest, address.wrapping_add(disp()))));
    }
    if code[1..3] == [0xFF, 0x15] {
        return Some(guest.word(address.wrapping_add(disp())));
    }
    // `FF /2` with each length that its operand can have.
    let indirect = [2, 3, 4, 6, 7]
        .into_iter()
        .any(|len| code[7 - len] == 0xFF && code[8 - len] >> 3 & 7 == 2);
    indirect.then_some(None)
}

/// Return where a call to `target` ends up, if a jump such as an import stub is there.
fn follow_jump(guest: &impl ReadGuest, target: u64) -> u64 {
    let mut code = [0u8; 12];
    if !guest.read(target, &mut code) {
        return target;
    }
    // Skip `endbr64` and the `bnd` prefix.
    let start = if code.starts_with(&[0xF3, 0x0F, 0x1E, 0xFA]) { 4 } else { 0 };
    let start = start + usize::from(code[start] == 0xF2);
    let disp = |at: usize| {
        let bytes = [code[at], code[at + 1], code[at + 2], code[at + 3]];
        i32::from_le_bytes(bytes) as i64 as u64
    };
    let after = |len: usize| target.wrapping_add((start + len) as u64);
    match code[start..] {
        [0xFF, 0x25, ..] => guest.word(after(6).wrapping_add(disp(start + 2))).unwrap_or(target),
        [0xE9, ..] => after(5).wrapping_add(disp(start + 1)),
        _ => target,
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::{format, vec, vec::Vec};

    use super::*;

    /// Guest memory made of a few mapped ranges.
    struct Memory(Vec<(u64, Vec<u8>)>);

    impl Memory {
        fn write(&mut self, va: u64, bytes: &[u8]) {
            let (base, data) = self
                .0
                .iter_mut()
                .find(|(base, data)| (*base..*base + data.len() as u64).contains(&va))
                .unwrap();
            let at = (va - *base) as usize;
            data[at..at + bytes.len()].copy_from_slice(bytes);
        }

        fn write_word(&mut self, va: u64, value: u64) {
            self.write(va, &value.to_le_bytes());
        }

        /// Place `call target` so that it returns to `next`.
        fn call(&mut self, next: u64, target: u64) {
            let mut code = vec![0xE8];
            code.extend((target.wrapping_sub(next) as i32).to_le_bytes());
            self.write(next - 5, &code);
        }
    }

    impl ReadGuest for Memory {
        fn read(&self, va: u64, buf: &mut [u8]) -> bool {
            self.0.iter().any(|(base, data)| {
                let Some(at) = va.checked_sub(*base) else { return false };
                let Some(bytes) = data.get(at as usize..at as usize + buf.len()) else {
                    return false;
                };
                buf.copy_from_slice(bytes);
                true
            })
        }
    }

    const CODE: u64 = 0x40_0000;
    const STACK: u64 = 0x7FFF_0000;
    const ABORT: u64 = CODE + 0x1000;

    fn memory() -> Memory {
        Memory(vec![(CODE, vec![0x90; 0x20000]), (STACK, vec![0; 0x4000])])
    }

    fn state(rsp: u64) -> CpuState {
        CpuState { rsp, cpl: 3, ..Default::default() }
    }

    #[test]
    fn chain_skips_stale_return_addresses() {
        let mut m = memory();
        // main -> parse -> check -> abort, where `check` has a large frame.
        let (parse, check) = (CODE + 0x2000, CODE + 0x3000);
        let (in_check, in_parse, in_main) = (check + 0x40, parse + 0x80, CODE + 0x4010);
        m.call(in_check, ABORT);
        m.call(in_parse, check);
        m.call(in_main, parse);
        // A stale address after a call to an unrelated, distant function.
        let stale = CODE + 0x5020;
        m.call(stale, CODE + 0x1_5000);
        m.write_word(STACK, in_check);
        m.write_word(STACK + 0x100, stale);
        m.write_word(STACK + 0x1200, in_parse);
        m.write_word(STACK + 0x1240, in_main);
        let found = diagnose(&m, ABORT, FatalKind::Abort, &state(STACK));
        assert_eq!(found.rip, in_check);
        assert!(!found.from_exception);
        // Nothing proves a caller of `main`, and no address is left to guess.
        assert_eq!(found.fatal.callers.as_slice(), [in_check, in_parse, in_main]);
        assert_eq!(
            format!("{}", found.fatal.callers),
            format!("{in_check:#x} {in_parse:#x} {in_main:#x}")
        );
        // The same helper, called from elsewhere, makes another crash.
        let other = parse + 0x200;
        m.call(other, check);
        m.write_word(STACK + 0x1200, other);
        let second = diagnose(&m, ABORT, FatalKind::Abort, &state(STACK));
        assert_eq!(second.rip, in_check);
        assert_ne!(second.fatal.callers.hash(), found.fatal.callers.hash());
    }

    #[test]
    fn chain_follows_import_stubs_and_indirect_calls() {
        let mut m = memory();
        let (stub, slot, real) = (CODE + 0x6000, CODE + 0x7000, CODE + 0x1_0000);
        // endbr64; jmp [rip+disp]
        m.write(stub, &[0xF3, 0x0F, 0x1E, 0xFA, 0xFF, 0x25]);
        m.write(stub + 6, &((slot - (stub + 10)) as i32).to_le_bytes());
        m.write_word(slot, real);
        let (through_stub, through_slot, through_rax) = (CODE + 0x100, CODE + 0x200, CODE + 0x300);
        m.call(through_stub, stub);
        m.write(through_slot - 6, &[0xFF, 0x15]);
        m.write(through_slot - 4, &((slot as i64 - through_slot as i64) as i32).to_le_bytes());
        m.write(through_rax - 2, &[0xFF, 0xD0]);
        assert_eq!(call_before(&m, through_stub), Some(Some(real)));
        assert_eq!(call_before(&m, through_slot), Some(Some(real)));
        assert_eq!(call_before(&m, through_rax), Some(None));
        assert_eq!(call_before(&m, CODE + 0x400), None);
        assert_eq!(call_before(&m, 0x9000), None);
        m.call(CODE + 0x600, CODE + 0x601);
        assert_eq!(call_before(&m, CODE + 0x600), None);
    }

    #[test]
    fn fast_fail_reports_the_interrupted_code() {
        let mut m = memory();
        m.write(CODE + 0x500, &[0xCD, 0x29]);
        let frame = [CODE + 0x502, 0x33, 0x246, STACK + 0x2000, 0x2B];
        for (at, word) in (STACK..).step_by(8).zip(frame) {
            m.write_word(at, word);
        }
        let mut cpu = CpuState { rsp: STACK, ..Default::default() };
        cpu.regs.rcx = 7;
        let found = diagnose(&m, ABORT, FatalKind::FastFail, &cpu);
        assert_eq!((found.rip, found.fatal.code, found.cpu.cpl), (CODE + 0x500, 7, 3));
        assert_eq!(found.cpu.rsp, STACK + 0x2000);
    }

    #[test]
    fn signal_reports_the_user_state() {
        let mut m = memory();
        // The kernel stack covers `STACK..STACK + 16 KiB`.
        let regs = STACK + 0x4000 - 16 - 21 * 8;
        for (i, word) in [(10, 0x1234), (16, 0x40_0777), (17, 0x33), (19, STACK), (20, 0x2B)] {
            m.write_word(regs + i * 8, word);
        }
        let info = STACK + 0x100;
        m.write(info, &11u32.to_le_bytes());
        m.write(info + 8, &1u32.to_le_bytes());
        let mut cpu = CpuState { rsp: STACK + 0x3000, ..Default::default() };
        cpu.regs.rdi = info;
        let found = diagnose(&m, ABORT, FatalKind::Signal, &cpu);
        assert_eq!((found.rip, found.cpu.rax, found.cpu.cpl), (0x40_0777, 0x1234, 3));
        assert!(found.from_exception);
        assert_eq!(found.fatal.code, 11);
        // raise() and abort() send SIGABRT with a code below 1.
        m.write(info + 8, &(-6i32).to_le_bytes());
        assert!(!diagnose(&m, ABORT, FatalKind::Signal, &cpu).from_exception);
    }

    #[test]
    fn unhandled_exception_names_the_fault() {
        let mut m = memory();
        let (pointers, record, context) = (STACK + 0x10, STACK + 0x100, STACK + 0x200);
        m.write_word(pointers, record);
        m.write_word(pointers + 8, context);
        m.write_word(record, 0xC000_0005);
        m.write_word(record + 24, 2);
        m.write_word(record + 32, 1);
        m.write_word(record + 40, 0xDEAD_C0DE);
        m.write_word(context + 0xF8, CODE + 0x123);
        m.write_word(context + 0x98, STACK + 0x3000);
        let mut cpu = state(STACK);
        cpu.regs.rcx = pointers;
        let found = diagnose(&m, ABORT, FatalKind::Unhandled, &cpu);
        assert_eq!(found.fault, Some(OsFault { vector: 14, cr2: 0xDEAD_C0DE }));
        assert_eq!((found.rip, found.cpu.rsp), (CODE + 0x123, STACK + 0x3000));
        // A C++ exception comes from no CPU exception.
        m.write_word(record, 0xE06D_7363);
        let found = diagnose(&m, ABORT, FatalKind::Unhandled, &cpu);
        assert_eq!((found.from_exception, found.fault), (false, None));
    }

    #[test]
    fn bug_checks_tell_whether_an_exception_came_first() {
        let m = memory();
        let mut cpu = state(STACK);
        for (code, expected) in [(0xD1, true), (0x1000_007E, true), (0xE2, false), (0xB10C, false)] {
            cpu.regs.rcx = code;
            let found = diagnose(&m, ABORT, FatalKind::BugCheck, &cpu);
            assert_eq!(found.from_exception, expected, "{code:#x}");
        }
    }

    #[test]
    fn table_survives_a_round_trip() {
        let entries = [
            FatalAddress { rip: 0xFFFF_FFFF_8100_0000, kind: FatalKind::Panic },
            FatalAddress { rip: 0x40_1000, kind: FatalKind::Abort },
        ];
        let mut table: Vec<u8> = entries.iter().flat_map(|e| e.encode()).collect();
        table.extend((99u128 << 64).to_le_bytes()); // a kind from a newer tool
        assert_eq!(FatalAddress::decode(&table).collect::<Vec<_>>(), entries);
        for kind in FatalKind::ALL {
            assert_eq!(FatalKind::parse(kind.name()), Some(kind));
        }
    }
}
