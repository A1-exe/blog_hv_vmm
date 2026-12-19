//! Low-level AMD-V `VMRUN` world-switch assembly routine.

use core::arch::global_asm;

use super::vmcb::GuestRegisters;

global_asm!(
    r#"
.global svm_vmrun
svm_vmrun:
    // Preserve host callee-saved registers (System V AMD64 ABI).
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    // Save function arguments on the host stack; VMRUN preserves host RSP.
    //   [rsp + 16] = guest_vmcb_pa (rdi)
    //   [rsp +  8] = host_vmcb_pa  (rsi)
    //   [rsp +  0] = guest_regs    (rdx)
    push rdi
    push rsi
    push rdx

    // Block physical interrupts, NMIs, and SMIs during the world switch.
    clgi

    // Save non-VMRUN host state (FS, GS, TR, LDTR, SYSCALL MSRs) and load guest state.
    mov rax, [rsp + 8]
    vmsave rax

    mov rax, [rsp + 16]
    vmload rax

    // Load guest GPRs from GuestRegisters (rdx holds the base pointer).
    mov rbx, [rdx + 0x00]
    mov rcx, [rdx + 0x08]
    mov rsi, [rdx + 0x18]
    mov rdi, [rdx + 0x20]
    mov rbp, [rdx + 0x28]
    mov r8,  [rdx + 0x30]
    mov r9,  [rdx + 0x38]
    mov r10, [rdx + 0x40]
    mov r11, [rdx + 0x48]
    mov r12, [rdx + 0x50]
    mov r13, [rdx + 0x58]
    mov r14, [rdx + 0x60]
    mov r15, [rdx + 0x68]
    mov rdx, [rdx + 0x10]

    // Enter guest mode. Hardware saves host state to VM_HSAVE_PA, loads guest
    // state from guest_vmcb_pa, and sets GIF = 1 atomically.
    mov rax, [rsp + 16]
    vmrun rax

    // #VMEXIT returns here with host RSP, RIP, RFLAGS, CR0/3/4, EFER, and
    // core segment registers restored, guest RAX/RSP/RIP/RFLAGS saved in the
    // guest VMCB, and GIF = 0. All other GPRs still hold guest values.
    mov rax, [rsp + 0]
    mov [rax + 0x00], rbx
    mov [rax + 0x08], rcx
    mov [rax + 0x10], rdx
    mov [rax + 0x18], rsi
    mov [rax + 0x20], rdi
    mov [rax + 0x28], rbp
    mov [rax + 0x30], r8
    mov [rax + 0x38], r9
    mov [rax + 0x40], r10
    mov [rax + 0x48], r11
    mov [rax + 0x50], r12
    mov [rax + 0x58], r13
    mov [rax + 0x60], r14
    mov [rax + 0x68], r15

    // Save additional guest state and restore host FS, GS, TR, LDTR, SYSCALL MSRs.
    mov rax, [rsp + 16]
    vmsave rax

    mov rax, [rsp + 8]
    vmload rax

    // Re-enable global interrupts so the host CPU can service pending IRQs.
    stgi

    // Discard saved arguments and restore host callee-saved registers.
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
"#
);

unsafe extern "C" {
    /// Execute one guest run slice via AMD-V `VMRUN`, returning on `#VMEXIT`.
    ///
    /// # Safety
    /// - `EFER.SVME` must be enabled and `MSR VM_HSAVE_PA` must point to a valid,
    ///   4 KiB-aligned host save area.
    /// - `guest_vmcb_pa` and `host_vmcb_pa` must be valid 4 KiB-aligned physical
    ///   addresses of initialized 4 KiB VMCB frames.
    /// - `guest_regs` must point to a valid, exclusively accessible `GuestRegisters`.
    pub fn svm_vmrun(guest_vmcb_pa: u64, host_vmcb_pa: u64, guest_regs: *mut GuestRegisters);
}
