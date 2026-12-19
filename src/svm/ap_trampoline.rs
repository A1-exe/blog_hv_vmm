//! Position-independent 16-bit -> 32-bit -> 64-bit Application Processor (AP)
//! startup trampoline for multicore (SMP) AMD-V bring-up.
//!
//! Installed into a single 4 KiB `EfiReservedMemoryType` physical page below
//! 1 MiB (`self_pa < 0xA0000`, 4 KiB-aligned -> SIPI vector `self_pa >> 12`).
//! When the guest OS sends `SIPI(VV)` to an offline AP, the BSP's LAPIC
//! interceptor records `VV` and redirects the hardware `SIPI` to this page.
//! The AP transitions straight into 64-bit host mode (`host_cr3`, `host_gdt`,
//! `host_idt`, `EFER.SVME = 1`), loads its per-AP 64 KiB host stack from the
//! embedded `ap_stacks[apic_id]` table, and jumps into Rust `ap_rust_entry`
//! to launch the OS's real-mode AP code (`VV:0000`) inside AMD-V guest mode.

use core::arch::global_asm;
use core::mem::offset_of;

/// Byte offset of `ApTrampolineData` inside the 4 KiB trampoline page.
pub const TRAMP_DATA_OFFSET: usize = 0x200;
/// Byte offset of the 256-entry `ap_stacks: [u64; 256]` table inside the page.
pub const TRAMP_STACKS_OFFSET: usize = 0x400;

/// Metadata block placed at `tramp_pa + 0x200` and read by the 16/32/64-bit trampoline.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ApTrampolineData {
    pub self_pa: u64,        // 0x200
    pub host_cr3: u64,       // 0x208
    pub host_gdtr_ptr: u64,  // 0x210
    pub host_idtr_ptr: u64,  // 0x218
    pub ap_rust_entry: u64,  // 0x220: extern "sysv64" fn(shared_ctx: *mut u8, apic_id: u32) -> !
    pub shared_ctx: u64,     // 0x228
    pub temp_gdtr_limit: u16,// 0x230
    pub temp_gdtr_base_lo: u16, // 0x232 (unaligned u32 split for strict C repr)
    pub temp_gdtr_base_hi: u16, // 0x234
    pub _pad0: u16,          // 0x236
    pub _pad1: u64,          // 0x238
    pub temp_gdt: [u64; 4],  // 0x240: null, 32-bit code (0x08), 32-bit data (0x10), 64-bit code (0x18)
    pub pm32_offset: u32,    // 0x260: far ptr offset to 32-bit entry
    pub pm32_seg: u16,       // 0x264: 0x08
    pub _pad2: u16,          // 0x266
    pub lm64_offset: u32,    // 0x268: far ptr offset to 64-bit entry
    pub lm64_seg: u16,       // 0x26C: 0x18
    pub _pad3: u16,          // 0x26E
}

const _: () = {
    assert!(offset_of!(ApTrampolineData, self_pa) == 0x00);
    assert!(offset_of!(ApTrampolineData, host_cr3) == 0x08);
    assert!(offset_of!(ApTrampolineData, host_gdtr_ptr) == 0x10);
    assert!(offset_of!(ApTrampolineData, host_idtr_ptr) == 0x18);
    assert!(offset_of!(ApTrampolineData, ap_rust_entry) == 0x20);
    assert!(offset_of!(ApTrampolineData, shared_ctx) == 0x28);
    assert!(offset_of!(ApTrampolineData, temp_gdtr_limit) == 0x30);
    assert!(offset_of!(ApTrampolineData, temp_gdt) == 0x40);
    assert!(offset_of!(ApTrampolineData, pm32_offset) == 0x60);
    assert!(offset_of!(ApTrampolineData, lm64_offset) == 0x68);
};

global_asm!(
    r#"
.section .rodata
.balign 16
.global blog_hv_ap_trampoline_start
.global blog_hv_ap_trampoline_pm32
.global blog_hv_ap_trampoline_lm64
.global blog_hv_ap_trampoline_end

.code16
blog_hv_ap_trampoline_start:
    cli
    cld
    mov ax, cs
    mov ds, ax
    mov es, ax
    mov ss, ax

    // Compute runtime physical base `self_pa = (CS << 4)` in EBX without using a stack.
    xor ebx, ebx
    mov bx, ax
    shl ebx, 4

    // Load temporary GDT with 32-bit base (descriptor at DS:0x230 = self_pa + 0x230).
    .byte 0x66
    lgdt [0x230]

    // Enable Protected Mode (CR0.PE = 1).
    mov eax, cr0
    or eax, 1
    mov cr0, eax

    // 32-bit far jump through [DS:0x260] -> 0x08:(self_pa + pm32_offset).
    .byte 0x66, 0xFF, 0x2E
    .word 0x0260

.code32
.balign 8
blog_hv_ap_trampoline_pm32:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov fs, ax
    mov gs, ax

    // EBX already holds `self_pa` (computed from CS << 4 in real mode).
    // Enable PAE (bit 5), OSFXSR (bit 9), OSXMMEXCPT (bit 10).
    mov eax, cr4
    or eax, 0x00000620
    mov cr4, eax

    // Load private hypervisor host CR3 (identity-maps low memory & reserved arena < 4 GiB).
    mov eax, [ebx + 0x208]
    mov cr3, eax

    // Enable Long Mode (LME=bit 8), No-Execute (NXE=bit 11), and AMD-V (SVME=bit 12).
    mov ecx, 0xC0000080
    rdmsr
    or eax, 0x00001900
    wrmsr

    // Enable Paging (PG=bit 31), WP (bit 16), NE (bit 5), ET (bit 4), MP (bit 1), PE (bit 0);
    // clear EM (bit 2) and TS (bit 3) so FXSAVE64 works immediately.
    mov eax, cr0
    and eax, 0xFFFFFFF3
    or eax, 0x80010033
    mov cr0, eax

    // Far jump to 64-bit long mode through [ebx + 0x268] -> 0x18:(self_pa + lm64_offset).
    jmp fword ptr [ebx + 0x268]

.code64
.balign 8
blog_hv_ap_trampoline_lm64:
    // Clear GIF immediately now that EFER.SVME = 1 so no external NMI/INTR can preempt host setup.
    clgi

    // Zero-extend rbx (holds self_pa < 1 MiB) and preserve in r12.
    mov r12d, ebx

    // Read initial 8-bit APIC ID from CPUID leaf 1 (EBX[31:24]) before touching the stack.
    mov eax, 1
    xor ecx, ecx
    cpuid
    shr ebx, 24
    mov r13d, ebx

    // Load this AP's exclusive pre-allocated 64 KiB host stack top from [self_pa + 0x400 + apic_id*8].
    mov rsp, [r12 + 0x400 + r13 * 8]
    test rsp, rsp
    jz 3f

    // Switch to private hypervisor GDT and IDT.
    mov rax, [r12 + 0x210]
    lgdt [rax]

    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor eax, eax
    mov fs, ax
    mov gs, ax

    mov rax, [r12 + 0x218]
    lidt [rax]

    // Reload CS = 0x08 from private host GDT using our exclusive host stack.
    lea rax, [rip + 2f]
    push 0x08
    push rax
    retfq

2:
    // Call ap_rust_entry(shared_ctx: *mut u8, apic_id: u32) -> ! (System V AMD64 ABI).
    mov rdi, [r12 + 0x228]
    mov esi, r13d
    mov rax, [r12 + 0x220]
    call rax

3:
    cli
    hlt
    jmp 3b

blog_hv_ap_trampoline_end:
.text
"#
);

unsafe extern "C" {
    static blog_hv_ap_trampoline_start: u8;
    static blog_hv_ap_trampoline_pm32: u8;
    static blog_hv_ap_trampoline_lm64: u8;
    static blog_hv_ap_trampoline_end: u8;
}

/// Return the assembled trampoline bytes along with the byte offsets of the
/// 32-bit and 64-bit entry points.
pub fn trampoline_code() -> (&'static [u8], usize, usize) {
    unsafe {
        let start = &blog_hv_ap_trampoline_start as *const u8;
        let pm32 = &blog_hv_ap_trampoline_pm32 as *const u8;
        let lm64 = &blog_hv_ap_trampoline_lm64 as *const u8;
        let end = &blog_hv_ap_trampoline_end as *const u8;
        let len = end.offset_from(start) as usize;
        let pm32_off = pm32.offset_from(start) as usize;
        let lm64_off = lm64.offset_from(start) as usize;
        (core::slice::from_raw_parts(start, len), pm32_off, lm64_off)
    }
}

/// Populate a 4 KiB low-memory page (`self_pa < 0xA0000`, 4 KiB-aligned) with
/// the AP startup trampoline, descriptor tables, and per-AP stack pointer array.
///
/// # Safety
/// `page_va` must point to a writable, zeroed 4 KiB frame whose physical
/// address is `self_pa` (identity-mapped in `host_cr3`), and `self_pa` must be
/// 4 KiB-aligned and `< 0x10_0000`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn install_ap_trampoline(
    page_va: *mut u8,
    self_pa: u64,
    host_cr3: u64,
    host_gdtr_ptr: u64,
    host_idtr_ptr: u64,
    ap_rust_entry: u64,
    shared_ctx: u64,
) -> u8 {
    assert!(self_pa < 0x10_0000 && (self_pa & 0xFFF) == 0);

    let (code, pm32_off, lm64_off) = trampoline_code();
    assert!(code.len() <= TRAMP_DATA_OFFSET);

    unsafe {
        core::ptr::write_bytes(page_va, 0, 4096);
        core::ptr::copy_nonoverlapping(code.as_ptr(), page_va, code.len());

        let temp_gdt_pa = (self_pa + (TRAMP_DATA_OFFSET + 0x40) as u64) as u32;
        let data = ApTrampolineData {
            self_pa,
            host_cr3,
            host_gdtr_ptr,
            host_idtr_ptr,
            ap_rust_entry,
            shared_ctx,
            temp_gdtr_limit: (4 * 8 - 1) as u16,
            temp_gdtr_base_lo: (temp_gdt_pa & 0xFFFF) as u16,
            temp_gdtr_base_hi: (temp_gdt_pa >> 16) as u16,
            _pad0: 0,
            _pad1: 0,
            temp_gdt: [
                0x0000_0000_0000_0000, // 0x00: null
                0x00CF_9A00_0000_FFFF, // 0x08: 32-bit flat code
                0x00CF_9200_0000_FFFF, // 0x10: 32-bit flat data
                0x00AF_9A00_0000_FFFF, // 0x18: 64-bit flat code
            ],
            pm32_offset: (self_pa as u32) + (pm32_off as u32),
            pm32_seg: 0x08,
            _pad2: 0,
            lm64_offset: (self_pa as u32) + (lm64_off as u32),
            lm64_seg: 0x18,
            _pad3: 0,
        };
        core::ptr::write(page_va.add(TRAMP_DATA_OFFSET) as *mut ApTrampolineData, data);
    }

    (self_pa >> 12) as u8
}

/// Register the private 64 KiB host stack top for an AP with initial APIC ID `apic_id`.
///
/// # Safety
/// `page_va` must point to a trampoline page initialized by `install_ap_trampoline`.
pub unsafe fn set_ap_trampoline_stack(page_va: *mut u8, apic_id: u8, host_rsp: u64) {
    unsafe {
        let table = page_va.add(TRAMP_STACKS_OFFSET) as *mut u64;
        core::ptr::write_volatile(table.add(apic_id as usize), host_rsp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trampoline_fits_before_data_offset_and_installs_cleanly() {
        let (code, pm32, lm64) = trampoline_code();
        assert!(code.len() > 32 && code.len() <= TRAMP_DATA_OFFSET);
        assert!(pm32 > 0 && pm32 < lm64 && lm64 < code.len());

        #[repr(C, align(4096))]
        struct AlignedPage([u8; 4096]);
        let mut page = AlignedPage([0u8; 4096]);
        let vec = unsafe {
            install_ap_trampoline(
                page.0.as_mut_ptr(),
                0x0008_0000,
                0x0020_0000,
                0x0021_0000,
                0x0021_0010,
                0x0030_1234,
                0x0040_0000,
            )
        };
        assert_eq!(vec, 0x80);

        unsafe {
            set_ap_trampoline_stack(page.0.as_mut_ptr(), 3, 0x0050_0000);
            let data = &*(page.0.as_ptr().add(TRAMP_DATA_OFFSET) as *const ApTrampolineData);
            assert_eq!(data.self_pa, 0x0008_0000);
            assert_eq!(data.host_cr3, 0x0020_0000);
            assert_eq!(data.pm32_offset, 0x0008_0000 + pm32 as u32);
            assert_eq!(data.lm64_offset, 0x0008_0000 + lm64 as u32);
            let stack3 = *(page.0.as_ptr().add(TRAMP_STACKS_OFFSET) as *const u64).add(3);
            assert_eq!(stack3, 0x0050_0000);
        }
    }
}
