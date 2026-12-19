use x86_64::{PhysAddr, VirtAddr};

/// Standard x86-64 4 KiB page size in bytes.
pub const PAGE_SIZE: usize = 4096;

/// Physical memory allocation and translation interface that the host kernel or
/// UEFI loader implements.
///
/// The hypervisor crate stays independent of the host's concrete allocator and
/// page-table layout by requesting physical frames and translating physical
/// addresses through this trait.
pub trait PhysMemory {
    /// Allocate a single 4 KiB-aligned, zero-initialized physical frame.
    ///
    /// Implementations should never return physical address `0x0`.
    fn allocate_zeroed_frame(&mut self) -> Option<PhysAddr>;

    /// Return a previously allocated 4 KiB frame back to the host allocator.
    ///
    /// Bump allocators may keep the default no-op implementation.
    fn deallocate_frame(&mut self, _phys: PhysAddr) {}

    /// Allocate `count` physically contiguous, zero-initialized 4 KiB frames.
    ///
    /// Required for hardware tables that span multiple contiguous pages such as
    /// AMD-V's 8 KiB `MSRPM` (2 frames) and 12 KiB `IOPM` (3 frames).
    fn allocate_contiguous_zeroed_frames(&mut self, count: usize) -> Option<PhysAddr> {
        if count == 1 {
            return self.allocate_zeroed_frame();
        }
        None
    }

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

/// Copy 4 KiB from `src_pa` to `dst_pa` through `mem`.
///
/// # Safety
/// Both `src_pa` and `dst_pa` must be valid, distinct, 4 KiB-aligned frames
/// accessible via `mem.phys_to_virt`.
pub unsafe fn copy_frame(mem: &impl PhysMemory, dst_pa: PhysAddr, src_pa: PhysAddr) {
    let src = mem.phys_to_virt(src_pa).as_ptr::<u8>();
    let dst = mem.phys_to_virt(dst_pa).as_mut_ptr::<u8>();
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, PAGE_SIZE);
    }
}

/// Zero a 4 KiB frame at `phys` through `mem`.
///
/// # Safety
/// `phys` must be a valid, exclusively accessible 4 KiB frame.
pub unsafe fn zero_frame(mem: &impl PhysMemory, phys: PhysAddr) {
    let dst = mem.phys_to_virt(phys).as_mut_ptr::<u8>();
    unsafe {
        core::ptr::write_bytes(dst, 0, PAGE_SIZE);
    }
}

/// Fixed-capacity pool of pre-allocated 4 KiB scratch physical frames.
///
/// The single-core snapshot engine pops frames from this pool on `#NPF`
/// Copy-on-Write faults and returns them during fast resets without invoking a
/// heap or general-purpose allocator in the hot path.
pub struct ScratchFramePool<const CAP: usize> {
    frames: [PhysAddr; CAP],
    len: usize,
}

impl<const CAP: usize> ScratchFramePool<CAP> {
    /// Create an empty scratch frame pool.
    pub const fn new() -> Self {
        Self {
            frames: [PhysAddr::zero(); CAP],
            len: 0,
        }
    }

    /// Populate up to `count` frames (clamped to `CAP`) from `mem`.
    pub fn preallocate(mem: &mut impl PhysMemory, count: usize) -> Option<Self> {
        let target = count.min(CAP);
        let mut pool = Self::new();
        for _ in 0..target {
            let frame = mem.allocate_zeroed_frame()?;
            pool.frames[pool.len] = frame;
            pool.len += 1;
        }
        Some(pool)
    }

    /// Populate `count` frames starting at a physically contiguous `base_pa`.
    pub fn from_contiguous(base_pa: PhysAddr, count: usize) -> Self {
        let target = count.min(CAP);
        let mut pool = Self::new();
        for i in 0..target {
            pool.frames[i] = PhysAddr::new(base_pa.as_u64() + (i as u64) * (PAGE_SIZE as u64));
        }
        pool.len = target;
        pool
    }

    /// Pop one 4 KiB frame from the pool.
    pub fn pop(&mut self) -> Option<PhysAddr> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.frames[self.len])
    }

    /// Return one 4 KiB frame back to the pool.
    pub fn push(&mut self, frame: PhysAddr) -> Result<(), PhysAddr> {
        if self.len >= CAP {
            return Err(frame);
        }
        self.frames[self.len] = frame;
        self.len += 1;
        Ok(())
    }

    /// Return the number of frames currently available in the pool.
    pub fn available(&self) -> usize {
        self.len
    }

    /// Return the maximum capacity of this pool.
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Return `true` when no scratch frames remain.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<const CAP: usize> Default for ScratchFramePool<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_pool_pushes_and_pops_lifo() {
        let mut pool = ScratchFramePool::<4>::from_contiguous(PhysAddr::new(0x10_0000), 3);
        assert_eq!(pool.available(), 3);
        assert_eq!(pool.capacity(), 4);

        let f3 = pool.pop().unwrap();
        let f2 = pool.pop().unwrap();
        let f1 = pool.pop().unwrap();
        assert_eq!(f3.as_u64(), 0x10_2000);
        assert_eq!(f2.as_u64(), 0x10_1000);
        assert_eq!(f1.as_u64(), 0x10_0000);
        assert!(pool.is_empty());
        assert_eq!(pool.pop(), None);

        pool.push(f1).unwrap();
        pool.push(f2).unwrap();
        assert_eq!(pool.available(), 2);
        assert_eq!(pool.pop(), Some(f2));
    }
}
