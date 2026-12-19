use x86_64::{PhysAddr, VirtAddr};

/// Physical memory allocation and translation interface that the host kernel implements.
///
/// The hypervisor crate stays independent of the kernel's concrete allocator and
/// page-table layout by requesting zeroed 4 KiB frames and translating physical
/// addresses through this trait.
pub trait PhysMemory {
    /// Allocate a single 4 KiB-aligned, zero-initialized physical frame.
    ///
    /// Implementations should never return physical address `0x0`.
    fn allocate_zeroed_frame(&mut self) -> Option<PhysAddr>;

    /// Translate a host physical address into a mapped host virtual address.
    fn phys_to_virt(&self, phys: PhysAddr) -> VirtAddr;
}

/// Convert a physical address to a shared reference of type `T`.
///
/// # Safety
/// The caller must ensure `phys` points to a valid, properly aligned `T`
/// within mapped physical memory and that no mutable aliases exist.
pub unsafe fn phys_as_ref<'a, T>(mem: &impl PhysMemory, phys: PhysAddr) -> &'a T {
    let ptr = mem.phys_to_virt(phys).as_ptr::<T>();
    unsafe { &*ptr }
}

/// Convert a physical address to a mutable reference of type `T`.
///
/// # Safety
/// The caller must ensure `phys` points to a valid, properly aligned `T`
/// within mapped physical memory and that no other references exist.
pub unsafe fn phys_as_mut<'a, T>(mem: &impl PhysMemory, phys: PhysAddr) -> &'a mut T {
    let ptr = mem.phys_to_virt(phys).as_mut_ptr::<T>();
    unsafe { &mut *ptr }
}
