//! Low-level AMD-V `VMRUN` world-switch and transparent live-launch assembly routines.
//!
//! All entry points use `extern "sysv64"` so register assignments remain identical
//! across `x86_64-unknown-none`, `x86_64-unknown-linux-gnu`, and `x86_64-unknown-uefi`.

use core::arch::global_asm;

use super::vmcb::{GuestRegisters, XSaveArea};

/// Pointer layout consumed by `lgdt` / `lidt`.
#[derive(Debug, Clone, Copy)]
#[repr(C, packed)]
pub struct DescriptorTablePtr {
    pub limit: u16,
    pub base: u64,
}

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

// Execute VMRUN while preserving full FPU/SSE/AVX state across the world switch.
//
// sysv64 signature:
//   rdi = guest_vmcb_pa
//   rsi = host_vmcb_pa
//   rdx = guest_regs  (*mut GuestRegisters)
//   rcx = guest_xsave (*mut XSaveArea, 64-byte aligned)
//   r8  = host_xsave  (*mut XSaveArea, 64-byte aligned)
//   r9  = flags (bit 0 = use_xsave, bit 1 = keep_gif_clear_on_return,
//                bit 2 = host_intr_exits)
.global svm_vmrun_xsave
svm_vmrun_xsave:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    // Stack layout after 6 pushes below:
    //   [rsp + 40] = guest_vmcb_pa (rdi)
    //   [rsp + 32] = host_vmcb_pa  (rsi)
    //   [rsp + 24] = guest_regs    (rdx)
    //   [rsp + 16] = guest_xsave   (rcx)
    //   [rsp +  8] = host_xsave    (r8)
    //   [rsp +  0] = flags         (r9)
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    push r9

    clgi

    // With V_INTR_MASKING, VMRUN consults the HOST's RFLAGS.IF to decide whether a
    // physical interrupt causes VMEXIT_INTR. GIF = 0 holds interrupts off here.
    test r9, 4
    jz .Lhost_if_ready
    sti
.Lhost_if_ready:

    // Save host FPU/SSE/AVX and load guest FPU/SSE/AVX before entering guest.
    test r9, 1
    jnz .Lenter_xsave
    fxsave64 [r8]
    fxrstor64 [rcx]
    jmp .Lfpu_loaded
.Lenter_xsave:
    mov eax, 0xFFFFFFFF
    mov edx, 0xFFFFFFFF
    xsave64 [r8]
    xrstor64 [rcx]
.Lfpu_loaded:

    mov rax, [rsp + 32]
    vmsave rax

    mov rax, [rsp + 40]
    vmload rax

    // Load guest GPRs from GuestRegisters.
    mov rdx, [rsp + 24]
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

    mov rax, [rsp + 40]
    vmrun rax

    // Immediately capture guest GPRs before touching anything else.
    mov rax, [rsp + 24]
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

    // Save guest FPU/SSE/AVX immediately before returning to Rust code.
    mov rcx, [rsp + 16]
    mov r8,  [rsp + 8]
    mov r9,  [rsp + 0]
    test r9, 1
    jnz .Lexit_xsave
    fxsave64 [rcx]
    fxrstor64 [r8]
    jmp .Lfpu_restored
.Lexit_xsave:
    mov eax, 0xFFFFFFFF
    mov edx, 0xFFFFFFFF
    xsave64 [rcx]
    xrstor64 [r8]
.Lfpu_restored:

    mov rax, [rsp + 40]
    vmsave rax

    mov rax, [rsp + 32]
    vmload rax

    // Drop host RFLAGS.IF again before GIF opens; the caller acknowledges IRQs.
    test r9, 4
    jz .Lhost_if_cleared
    cli
.Lhost_if_cleared:

    // In pass-through mode (bit 1 set), keep GIF=0 so host does not steal guest IRQs.
    test r9, 2
    jnz .Lskip_stgi
    stgi
.Lskip_stgi:

    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

// Save the current CPU's FPU/SSE/AVX state into `area` (`rdi`), using XSAVE64 if `rsi != 0`.
.global svm_save_fpu_state
svm_save_fpu_state:
    test rsi, rsi
    jnz .Lsave_x
    fxsave64 [rdi]
    ret
.Lsave_x:
    mov eax, 0xFFFFFFFF
    mov edx, 0xFFFFFFFF
    xsave64 [rdi]
    ret

// Capture the live caller CPU state into `guest_vmcb` and pivot onto the
// private hypervisor world (`host_cr3`, `host_gdtr`, `host_idtr`, `host_rsp`)
// to start the `#VMEXIT` loop at `host_entry(ctx)`.
//
// When `host_entry` runs the first `VMRUN`, the guest resumes right at
// `.Lguest_resume` and returns `0` to the caller transparently inside AMD-V!
//
// sysv64 signature:
//   rdi = guest_vmcb_va (*mut Vmcb; also identity-mapped PA in UEFI)
//   rsi = guest_regs    (*mut GuestRegisters)
//   rdx = guest_xsave   (*mut XSaveArea)
//   rcx = launch_params (*const HostPivotParams)
//
// HostPivotParams layout:
//   0x00: guest_vmcb_pa (u64)
//   0x08: host_cr3      (u64)
//   0x10: host_gdtr_ptr (u64 -> *const DescriptorTablePtr)
//   0x18: host_idtr_ptr (u64 -> *const DescriptorTablePtr)
//   0x20: host_rsp      (u64, 16-byte aligned top of private host stack)
//   0x28: host_entry    (u64 -> extern "sysv64" fn(*mut u8) -> !)
//   0x30: host_ctx      (u64 -> *mut u8)
//   0x38: use_xsave     (u64, 0 = fxsave, 1 = xsave)
.global svm_capture_and_launch
svm_capture_and_launch:
    // Preserve caller callee-saved registers on the GUEST (UEFI) stack.
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    // Record callee-saved GPRs in GuestRegisters (not strictly needed since
    // they live on the guest stack, but keeps initial register state clean).
    mov [rsi + 0x00], rbx
    mov [rsi + 0x28], rbp
    mov [rsi + 0x50], r12
    mov [rsi + 0x58], r13
    mov [rsi + 0x60], r14
    mov [rsi + 0x68], r15

    // Capture live FPU/SSE/AVX state into guest_xsave (preserve rdx in r11 first).
    mov r11, rdx
    mov r10, [rcx + 0x38]
    test r10, r10
    jnz .Llaunch_xsave
    fxsave64 [r11]
    jmp .Llaunch_fpu_done
.Llaunch_xsave:
    mov eax, 0xFFFFFFFF
    mov edx, 0xFFFFFFFF
    xsave64 [r11]
.Llaunch_fpu_done:

    // Populate guest VMCB RSP, RIP (resume label), RFLAGS, and RAX=0.
    // Offsets into Vmcb:
    //   save.rflags = 0x400 + 0x170 = 0x570
    //   save.rip    = 0x400 + 0x178 = 0x578
    //   save.rsp    = 0x400 + 0x1D8 = 0x5D8
    //   save.rax    = 0x400 + 0x1F8 = 0x5F8
    pushfq
    pop rax
    mov [rdi + 0x570], rax
    lea rax, [rip + .Lguest_resume]
    mov [rdi + 0x578], rax
    mov [rdi + 0x5D8], rsp
    xor eax, eax
    mov [rdi + 0x5F8], rax

    // Block interrupts and capture hidden segment/MSR state (FS, GS, TR, LDTR,
    // KERNEL_GS_BASE, STAR, LSTAR, CSTAR, SFMASK, SYSENTER_*) into guest VMCB.
    cli
    clgi
    mov rax, [rcx + 0x00]
    vmsave rax

    // Keep launch_params pointer in r12 while switching host world.
    mov r12, rcx

    // Switch to private hypervisor CR3 (identity-maps all RAM & hypervisor).
    mov rax, [r12 + 0x08]
    mov cr3, rax

    // Switch to private hypervisor GDT and reload CS=0x08, DS/ES/SS=0x10.
    mov rax, [r12 + 0x10]
    lgdt [rax]

    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor eax, eax
    mov fs, ax
    mov gs, ax

    // Load private hypervisor IDT.
    mov rax, [r12 + 0x18]
    lidt [rax]

    // Switch to private hypervisor stack (16-byte aligned before call).
    mov rsp, [r12 + 0x20]

    // Far-return to reload CS = 0x08 with our private GDT.
    lea rax, [rip + .Lhost_cs_loaded]
    push 0x08
    push rax
    retfq

.Lhost_cs_loaded:
    // Call host_entry(host_ctx) -> ! using System V AMD64 ABI.
    mov rdi, [r12 + 0x30]
    mov rax, [r12 + 0x28]
    call rax

    // Unreachable: halt if host_entry ever returns.
.Lhost_halt:
    hlt
    jmp .Lhost_halt

// Guest execution begins right here on the first VMRUN!
.Lguest_resume:
    xor eax, eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
"#
);

/// Parameters describing the private hypervisor host world jumped to by
/// `svm_capture_and_launch`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct HostPivotParams {
    pub guest_vmcb_pa: u64,
    pub host_cr3: u64,
    pub host_gdtr_ptr: u64,
    pub host_idtr_ptr: u64,
    pub host_rsp: u64,
    pub host_entry: u64,
    pub host_ctx: u64,
    pub use_xsave: u64,
}

const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(HostPivotParams, guest_vmcb_pa) == 0x00);
    assert!(offset_of!(HostPivotParams, host_cr3) == 0x08);
    assert!(offset_of!(HostPivotParams, host_gdtr_ptr) == 0x10);
    assert!(offset_of!(HostPivotParams, host_idtr_ptr) == 0x18);
    assert!(offset_of!(HostPivotParams, host_rsp) == 0x20);
    assert!(offset_of!(HostPivotParams, host_entry) == 0x28);
    assert!(offset_of!(HostPivotParams, host_ctx) == 0x30);
    assert!(offset_of!(HostPivotParams, use_xsave) == 0x38);
};

/// Flags passed to `svm_vmrun_xsave`.
pub mod vmrun_flags {
    /// Use `XSAVE64`/`XRSTOR64` instead of `FXSAVE64`/`FXRSTOR64`.
    pub const USE_XSAVE: u64 = 1 << 0;
    /// Leave `GIF = 0` on return from `svm_vmrun_xsave` (for pass-through mode
    /// where the guest owns all physical interrupts).
    pub const KEEP_GIF_CLEAR: u64 = 1 << 1;
    /// Let physical interrupts cause `VMEXIT_INTR` while the guest runs.
    /// Requires `V_INTR_MASKING` and the `INTR` intercept in the guest VMCB.
    /// Returns with host `RFLAGS.IF = 0`.
    pub const HOST_INTR_EXITS: u64 = 1 << 2;
}

unsafe extern "sysv64" {
    /// Execute one guest run slice via AMD-V `VMRUN`, returning on `#VMEXIT`.
    ///
    /// # Safety
    /// - `EFER.SVME` must be enabled and `MSR VM_HSAVE_PA` must point to a valid,
    ///   4 KiB-aligned host save area.
    /// - `guest_vmcb_pa` and `host_vmcb_pa` must be valid 4 KiB-aligned physical
    ///   addresses of initialized 4 KiB VMCB frames.
    /// - `guest_regs` must point to a valid, exclusively accessible `GuestRegisters`.
    pub fn svm_vmrun(guest_vmcb_pa: u64, host_vmcb_pa: u64, guest_regs: *mut GuestRegisters);

    /// Execute one guest run slice via AMD-V `VMRUN` while atomically saving
    /// and restoring FPU/SSE/AVX state across the world switch.
    ///
    /// # Safety
    /// Same preconditions as `svm_vmrun`, plus `guest_xsave` and `host_xsave`
    /// must point to valid 64-byte-aligned `XSaveArea` buffers, and `CR4.OSFXSR`
    /// (and `CR4.OSXSAVE` if `USE_XSAVE` is set) must be enabled on the host.
    pub fn svm_vmrun_xsave(
        guest_vmcb_pa: u64,
        host_vmcb_pa: u64,
        guest_regs: *mut GuestRegisters,
        guest_xsave: *mut XSaveArea,
        host_xsave: *mut XSaveArea,
        flags: u64,
    );

    /// Save the current CPU's FPU/SSE/AVX state into `area`.
    ///
    /// # Safety
    /// `area` must be 64-byte aligned and writable; if `use_xsave != 0`,
    /// `CR4.OSXSAVE` must be enabled.
    pub fn svm_save_fpu_state(area: *mut XSaveArea, use_xsave: u64);

    /// Capture live CPU execution state into `guest_vmcb_va`, pivot to the
    /// private hypervisor host world specified in `params`, and run `host_entry`.
    ///
    /// Returns `0` when the hypervisor launches `VMRUN` and resumes execution
    /// transparently inside AMD-V guest mode.
    ///
    /// # Safety
    /// `EFER.SVME` must be enabled, `VM_HSAVE_PA` must be programmed, and every
    /// pointer and table in `params` must remain permanently valid in reserved
    /// physical memory.
    pub fn svm_capture_and_launch(
        guest_vmcb_va: *mut super::vmcb::Vmcb,
        guest_regs: *mut GuestRegisters,
        guest_xsave: *mut XSaveArea,
        params: *const HostPivotParams,
    ) -> u64;
}
