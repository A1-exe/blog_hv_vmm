//! 4-level x86-64 page table builder and manipulator for guest paging and NPT.
//!
//! Supports 4 KiB, 2 MiB, and 1 GiB pages, on-demand huge-page splitting,
//! identity mapping, permission toggling (`set_writable`, `write_protect_*`),
//! unmapping, remapping (for `#NPF` Copy-on-Write), and guest virtual-to-physical
//! address translation across guest `CR3` and Nested Page Tables.

use x86_64::PhysAddr;

use crate::utils::{PhysMemory, phys_as_mut, phys_as_ref};

/// Page table entry flags.
pub const PTE_PRESENT: u64 = 1 << 0;
pub const PTE_WRITABLE: u64 = 1 << 1;
/// Required on every level of AMD-V Nested Page Tables because hardware walks
/// NPT entries with user-mode permission checks for all guest memory accesses.
pub const PTE_USER: u64 = 1 << 2;
pub const PTE_WRITE_THROUGH: u64 = 1 << 3;
pub const PTE_CACHE_DISABLE: u64 = 1 << 4;
pub const PTE_ACCESSED: u64 = 1 << 5;
pub const PTE_DIRTY: u64 = 1 << 6;
/// Page Size (`PS`) bit: marks a 1 GiB leaf in a PDPT or a 2 MiB leaf in a PD.
pub const PTE_HUGE: u64 = 1 << 7;
pub const PTE_NO_EXEC: u64 = 1 << 63;

pub const PAGE_SIZE_4K: u64 = 4096;
pub const PAGE_SIZE_2M: u64 = 2 * 1024 * 1024;
pub const PAGE_SIZE_1G: u64 = 1024 * 1024 * 1024;

/// Default leaf and intermediate flags for AMD-V Nested Page Tables.
pub const NPT_RW_FLAGS: u64 = PTE_PRESENT | PTE_WRITABLE | PTE_USER;
/// Read-only NPT leaf flags (used for golden snapshot pages).
pub const NPT_RO_FLAGS: u64 = PTE_PRESENT | PTE_USER;

const ADDR_MASK_4K: u64 = 0x000F_FFFF_FFFF_F000;
const ADDR_MASK_2M: u64 = 0x000F_FFFF_FFE0_0000;
const ADDR_MASK_1G: u64 = 0x000F_FFFF_C000_0000;
/// Flags preserved when splitting huge pages into smaller leaf pages (excludes PS bit).
const LEAF_FLAGS_MASK: u64 = 0xFFF0_0000_0000_0F7F;

/// Granularity of a mapped leaf page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageSizeLevel {
    Size4K,
    Size2M,
    Size1G,
}

impl PageSizeLevel {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Size4K => PAGE_SIZE_4K,
            Self::Size2M => PAGE_SIZE_2M,
            Self::Size1G => PAGE_SIZE_1G,
        }
    }
}

/// Result of looking up a mapped address in a 4-level page table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageLookup {
    /// Physical address of the mapped frame (base of 4K/2M/1G page plus page offset).
    pub phys_addr: PhysAddr,
    /// Raw leaf entry value.
    pub entry: u64,
    /// Page size of the leaf entry.
    pub level: PageSizeLevel,
}

/// Raw 4 KiB page table (512 64-bit entries).
#[repr(C, align(4096))]
pub struct RawPageTable {
    pub entries: [u64; 512],
}

/// Error returned when constructing or modifying guest or nested page tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagingError {
    OutOfMemory,
    UnalignedAddress,
    NotMapped,
    HugePageConflict,
}

#[inline]
const fn pml4_index(addr: u64) -> usize {
    ((addr >> 39) & 0x1FF) as usize
}

#[inline]
const fn pdpt_index(addr: u64) -> usize {
    ((addr >> 30) & 0x1FF) as usize
}

#[inline]
const fn pd_index(addr: u64) -> usize {
    ((addr >> 21) & 0x1FF) as usize
}

#[inline]
const fn pt_index(addr: u64) -> usize {
    ((addr >> 12) & 0x1FF) as usize
}

/// Split a 1 GiB PDPT entry at `pdpt_pa[idx]` into 512 2 MiB PD entries.
fn split_pdpt_entry<M, F>(
    mem: &mut M,
    pdpt_pa: PhysAddr,
    idx: usize,
    inter_flags: u64,
    on_table_alloc: &mut F,
) -> Result<PhysAddr, PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    let entry = unsafe { phys_as_ref::<RawPageTable>(mem, pdpt_pa).entries[idx] };
    if (entry & PTE_PRESENT) == 0 || (entry & PTE_HUGE) == 0 {
        return Err(PagingError::NotMapped);
    }

    let base_pa = entry & ADDR_MASK_1G;
    let leaf_flags = (entry & LEAF_FLAGS_MASK) | PTE_HUGE | PTE_PRESENT;
    let new_pd_pa = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
    on_table_alloc(new_pd_pa);

    // SAFETY: `new_pd_pa` is a freshly allocated, exclusively owned 4 KiB frame.
    let new_pd = unsafe { phys_as_mut::<RawPageTable>(mem, new_pd_pa) };
    for i in 0..512 {
        let child_pa = base_pa + (i as u64) * PAGE_SIZE_2M;
        new_pd.entries[i] = (child_pa & ADDR_MASK_2M) | leaf_flags;
    }

    let new_pdpt_entry = (new_pd_pa.as_u64() & ADDR_MASK_4K) | inter_flags | PTE_PRESENT;
    // SAFETY: Exclusive mutable access to the parent PDPT frame.
    unsafe {
        phys_as_mut::<RawPageTable>(mem, pdpt_pa).entries[idx] = new_pdpt_entry;
    }

    Ok(new_pd_pa)
}

/// Split a 2 MiB PD entry at `pd_pa[idx]` into 512 4 KiB PT entries.
fn split_pd_entry<M, F>(
    mem: &mut M,
    pd_pa: PhysAddr,
    idx: usize,
    inter_flags: u64,
    on_table_alloc: &mut F,
) -> Result<PhysAddr, PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    let entry = unsafe { phys_as_ref::<RawPageTable>(mem, pd_pa).entries[idx] };
    if (entry & PTE_PRESENT) == 0 || (entry & PTE_HUGE) == 0 {
        return Err(PagingError::NotMapped);
    }

    let base_pa = entry & ADDR_MASK_2M;
    let leaf_flags = (entry & LEAF_FLAGS_MASK) | PTE_PRESENT;
    let new_pt_pa = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
    on_table_alloc(new_pt_pa);

    // SAFETY: `new_pt_pa` is a freshly allocated, exclusively owned 4 KiB frame.
    let new_pt = unsafe { phys_as_mut::<RawPageTable>(mem, new_pt_pa) };
    for i in 0..512 {
        let child_pa = base_pa + (i as u64) * PAGE_SIZE_4K;
        new_pt.entries[i] = (child_pa & ADDR_MASK_4K) | leaf_flags;
    }

    let new_pd_entry = (new_pt_pa.as_u64() & ADDR_MASK_4K) | inter_flags | PTE_PRESENT;
    // SAFETY: Exclusive mutable access to the parent PD frame.
    unsafe {
        phys_as_mut::<RawPageTable>(mem, pd_pa).entries[idx] = new_pd_entry;
    }

    Ok(new_pt_pa)
}

/// Ensure a table child exists at `parent_pa[idx]`, allocating a zeroed frame if absent.
fn ensure_next_table<M, F>(
    mem: &mut M,
    parent_pa: PhysAddr,
    idx: usize,
    inter_flags: u64,
    on_table_alloc: &mut F,
) -> Result<PhysAddr, PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    let entry = unsafe { phys_as_ref::<RawPageTable>(mem, parent_pa).entries[idx] };
    if (entry & PTE_PRESENT) != 0 {
        return Ok(PhysAddr::new(entry & ADDR_MASK_4K));
    }

    let next_pa = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
    on_table_alloc(next_pa);
    let new_entry = (next_pa.as_u64() & ADDR_MASK_4K) | inter_flags | PTE_PRESENT;
    unsafe {
        phys_as_mut::<RawPageTable>(mem, parent_pa).entries[idx] = new_entry;
    }
    Ok(next_pa)
}

/// Map a single 4 KiB page (`virt_or_gpa -> phys_or_hpa`) into a 4-level page
/// table rooted at `pml4_pa`, allocating intermediate table frames and splitting
/// any overlapping 1 GiB or 2 MiB huge pages as needed.
pub fn map_4k<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    virt_or_gpa: u64,
    phys_or_hpa: PhysAddr,
    leaf_flags: u64,
    inter_flags: u64,
    mut on_table_alloc: F,
) -> Result<(), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (virt_or_gpa & (PAGE_SIZE_4K - 1)) != 0 || (phys_or_hpa.as_u64() & (PAGE_SIZE_4K - 1)) != 0 {
        return Err(PagingError::UnalignedAddress);
    }

    let pdpt_pa = ensure_next_table(
        mem,
        pml4_pa,
        pml4_index(virt_or_gpa),
        inter_flags,
        &mut on_table_alloc,
    )?;

    let pdpt_i = pdpt_index(virt_or_gpa);
    let pdpt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pdpt_pa).entries[pdpt_i] };
    let pd_pa = if (pdpt_e & PTE_PRESENT) != 0 && (pdpt_e & PTE_HUGE) != 0 {
        split_pdpt_entry(mem, pdpt_pa, pdpt_i, inter_flags, &mut on_table_alloc)?
    } else {
        ensure_next_table(mem, pdpt_pa, pdpt_i, inter_flags, &mut on_table_alloc)?
    };

    let pd_i = pd_index(virt_or_gpa);
    let pd_e = unsafe { phys_as_ref::<RawPageTable>(mem, pd_pa).entries[pd_i] };
    let pt_pa = if (pd_e & PTE_PRESENT) != 0 && (pd_e & PTE_HUGE) != 0 {
        split_pd_entry(mem, pd_pa, pd_i, inter_flags, &mut on_table_alloc)?
    } else {
        ensure_next_table(mem, pd_pa, pd_i, inter_flags, &mut on_table_alloc)?
    };

    let leaf_entry = (phys_or_hpa.as_u64() & ADDR_MASK_4K) | leaf_flags | PTE_PRESENT;
    unsafe {
        phys_as_mut::<RawPageTable>(mem, pt_pa).entries[pt_index(virt_or_gpa)] = leaf_entry;
    }

    Ok(())
}

/// Map a single 2 MiB huge page (`virt_or_gpa -> phys_or_hpa`) into `pml4_pa`.
///
/// Splits an existing 1 GiB entry if one already covers `virt_or_gpa`.
pub fn map_2m<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    virt_or_gpa: u64,
    phys_or_hpa: PhysAddr,
    leaf_flags: u64,
    inter_flags: u64,
    mut on_table_alloc: F,
) -> Result<(), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (virt_or_gpa & (PAGE_SIZE_2M - 1)) != 0 || (phys_or_hpa.as_u64() & (PAGE_SIZE_2M - 1)) != 0 {
        return Err(PagingError::UnalignedAddress);
    }

    let pdpt_pa = ensure_next_table(
        mem,
        pml4_pa,
        pml4_index(virt_or_gpa),
        inter_flags,
        &mut on_table_alloc,
    )?;

    let pdpt_i = pdpt_index(virt_or_gpa);
    let pdpt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pdpt_pa).entries[pdpt_i] };
    let pd_pa = if (pdpt_e & PTE_PRESENT) != 0 && (pdpt_e & PTE_HUGE) != 0 {
        split_pdpt_entry(mem, pdpt_pa, pdpt_i, inter_flags, &mut on_table_alloc)?
    } else {
        ensure_next_table(mem, pdpt_pa, pdpt_i, inter_flags, &mut on_table_alloc)?
    };

    let pd_i = pd_index(virt_or_gpa);
    let leaf_entry = (phys_or_hpa.as_u64() & ADDR_MASK_2M) | leaf_flags | PTE_HUGE | PTE_PRESENT;
    unsafe {
        phys_as_mut::<RawPageTable>(mem, pd_pa).entries[pd_i] = leaf_entry;
    }
    Ok(())
}

/// Map a single 1 GiB huge page (`virt_or_gpa -> phys_or_hpa`) into `pml4_pa`.
pub fn map_1g<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    virt_or_gpa: u64,
    phys_or_hpa: PhysAddr,
    leaf_flags: u64,
    inter_flags: u64,
    mut on_table_alloc: F,
) -> Result<(), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (virt_or_gpa & (PAGE_SIZE_1G - 1)) != 0 || (phys_or_hpa.as_u64() & (PAGE_SIZE_1G - 1)) != 0 {
        return Err(PagingError::UnalignedAddress);
    }

    let pdpt_pa = ensure_next_table(
        mem,
        pml4_pa,
        pml4_index(virt_or_gpa),
        inter_flags,
        &mut on_table_alloc,
    )?;

    let pdpt_i = pdpt_index(virt_or_gpa);
    let leaf_entry = (phys_or_hpa.as_u64() & ADDR_MASK_1G) | leaf_flags | PTE_HUGE | PTE_PRESENT;
    unsafe {
        phys_as_mut::<RawPageTable>(mem, pdpt_pa).entries[pdpt_i] = leaf_entry;
    }
    Ok(())
}

/// Identity-map `[start, end)` (`addr -> addr`) using 1 GiB, 2 MiB, and 4 KiB
/// pages greedily to minimize page-table frame overhead.
///
/// Both `start` and `end` must be 4 KiB-aligned (`start <= end`).
pub fn identity_map_range<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    start: u64,
    end: u64,
    leaf_flags: u64,
    inter_flags: u64,
    mut on_table_alloc: F,
) -> Result<(), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (start & (PAGE_SIZE_4K - 1)) != 0 || (end & (PAGE_SIZE_4K - 1)) != 0 || start > end {
        return Err(PagingError::UnalignedAddress);
    }

    let mut addr = start;
    while addr < end {
        let remaining = end - addr;
        if (addr & (PAGE_SIZE_1G - 1)) == 0 && remaining >= PAGE_SIZE_1G {
            map_1g(
                mem,
                pml4_pa,
                addr,
                PhysAddr::new(addr),
                leaf_flags,
                inter_flags,
                &mut on_table_alloc,
            )?;
            addr += PAGE_SIZE_1G;
        } else if (addr & (PAGE_SIZE_2M - 1)) == 0 && remaining >= PAGE_SIZE_2M {
            map_2m(
                mem,
                pml4_pa,
                addr,
                PhysAddr::new(addr),
                leaf_flags,
                inter_flags,
                &mut on_table_alloc,
            )?;
            addr += PAGE_SIZE_2M;
        } else {
            map_4k(
                mem,
                pml4_pa,
                addr,
                PhysAddr::new(addr),
                leaf_flags,
                inter_flags,
                &mut on_table_alloc,
            )?;
            addr += PAGE_SIZE_4K;
        }
    }

    Ok(())
}

/// Identity-map `[start, end)` (`addr -> addr`) using only 2 MiB and 4 KiB
/// pages (never 1 GiB pages).
///
/// Safe on all x86-64 CPUs including QEMU TCG `-cpu qemu64,+npt` when `pdpe1gb`
/// is absent.
pub fn identity_map_range_2m<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    start: u64,
    end: u64,
    leaf_flags: u64,
    inter_flags: u64,
    mut on_table_alloc: F,
) -> Result<(), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (start & (PAGE_SIZE_4K - 1)) != 0 || (end & (PAGE_SIZE_4K - 1)) != 0 || start > end {
        return Err(PagingError::UnalignedAddress);
    }

    let mut addr = start;
    while addr < end {
        let remaining = end - addr;
        if (addr & (PAGE_SIZE_2M - 1)) == 0 && remaining >= PAGE_SIZE_2M {
            map_2m(
                mem,
                pml4_pa,
                addr,
                PhysAddr::new(addr),
                leaf_flags,
                inter_flags,
                &mut on_table_alloc,
            )?;
            addr += PAGE_SIZE_2M;
        } else {
            map_4k(
                mem,
                pml4_pa,
                addr,
                PhysAddr::new(addr),
                leaf_flags,
                inter_flags,
                &mut on_table_alloc,
            )?;
            addr += PAGE_SIZE_4K;
        }
    }

    Ok(())
}

/// Walk down to the 4 KiB leaf PT entry for `addr`, splitting any enclosing
/// 1 GiB or 2 MiB huge page along the way.
///
/// Returns `Ok((pt_frame_pa, pt_idx))` if `addr` is currently mapped.
pub fn ensure_4k_leaf<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    addr: u64,
    inter_flags: u64,
    mut on_table_alloc: F,
) -> Result<(PhysAddr, usize), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    let pml4_e = unsafe { phys_as_ref::<RawPageTable>(mem, pml4_pa).entries[pml4_index(addr)] };
    if (pml4_e & PTE_PRESENT) == 0 {
        return Err(PagingError::NotMapped);
    }
    let pdpt_pa = PhysAddr::new(pml4_e & ADDR_MASK_4K);

    let pdpt_i = pdpt_index(addr);
    let pdpt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pdpt_pa).entries[pdpt_i] };
    if (pdpt_e & PTE_PRESENT) == 0 {
        return Err(PagingError::NotMapped);
    }
    let pd_pa = if (pdpt_e & PTE_HUGE) != 0 {
        split_pdpt_entry(mem, pdpt_pa, pdpt_i, inter_flags, &mut on_table_alloc)?
    } else {
        PhysAddr::new(pdpt_e & ADDR_MASK_4K)
    };

    let pd_i = pd_index(addr);
    let pd_e = unsafe { phys_as_ref::<RawPageTable>(mem, pd_pa).entries[pd_i] };
    if (pd_e & PTE_PRESENT) == 0 {
        return Err(PagingError::NotMapped);
    }
    let pt_pa = if (pd_e & PTE_HUGE) != 0 {
        split_pd_entry(mem, pd_pa, pd_i, inter_flags, &mut on_table_alloc)?
    } else {
        PhysAddr::new(pd_e & ADDR_MASK_4K)
    };

    let pt_i = pt_index(addr);
    let pt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pt_pa).entries[pt_i] };
    if (pt_e & PTE_PRESENT) == 0 {
        return Err(PagingError::NotMapped);
    }

    Ok((pt_pa, pt_i))
}

/// Set or clear `PTE_WRITABLE` on the 4 KiB page containing `addr`.
///
/// Automatically splits enclosing 1 GiB or 2 MiB huge pages so only the target
/// 4 KiB page changes permissions.
pub fn set_writable<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    addr: u64,
    writable: bool,
    inter_flags: u64,
    on_table_alloc: F,
) -> Result<(), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    let (pt_pa, pt_i) = ensure_4k_leaf(mem, pml4_pa, addr, inter_flags, on_table_alloc)?;
    let entry = unsafe { &mut phys_as_mut::<RawPageTable>(mem, pt_pa).entries[pt_i] };
    if writable {
        *entry |= PTE_WRITABLE;
    } else {
        *entry &= !PTE_WRITABLE;
    }
    Ok(())
}

/// Remap the 4 KiB page containing `gpa` to `new_hpa` with `new_leaf_flags`
/// (splitting any enclosing huge page first) and return the previous physical
/// frame address.
pub fn remap_4k<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    gpa: u64,
    new_hpa: PhysAddr,
    new_leaf_flags: u64,
    inter_flags: u64,
    on_table_alloc: F,
) -> Result<PhysAddr, PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (new_hpa.as_u64() & (PAGE_SIZE_4K - 1)) != 0 {
        return Err(PagingError::UnalignedAddress);
    }
    let (pt_pa, pt_i) = ensure_4k_leaf(mem, pml4_pa, gpa, inter_flags, on_table_alloc)?;
    let entry = unsafe { &mut phys_as_mut::<RawPageTable>(mem, pt_pa).entries[pt_i] };
    let old_hpa = PhysAddr::new(*entry & ADDR_MASK_4K);
    *entry = (new_hpa.as_u64() & ADDR_MASK_4K) | new_leaf_flags | PTE_PRESENT;
    Ok(old_hpa)
}

/// Unmap a single 4 KiB page at `addr`, splitting an enclosing huge page if
/// necessary. Returns the previously mapped physical address if it was present.
pub fn unmap_4k<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    addr: u64,
    inter_flags: u64,
    on_table_alloc: F,
) -> Result<Option<PhysAddr>, PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (addr & (PAGE_SIZE_4K - 1)) != 0 {
        return Err(PagingError::UnalignedAddress);
    }
    match ensure_4k_leaf(mem, pml4_pa, addr, inter_flags, on_table_alloc) {
        Ok((pt_pa, pt_i)) => {
            let entry = unsafe { &mut phys_as_mut::<RawPageTable>(mem, pt_pa).entries[pt_i] };
            let old = PhysAddr::new(*entry & ADDR_MASK_4K);
            *entry = 0;
            Ok(Some(old))
        }
        Err(PagingError::NotMapped) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Unmap every 4 KiB page in `[start, end)`.
pub fn unmap_range<M, F>(
    mem: &mut M,
    pml4_pa: PhysAddr,
    start: u64,
    end: u64,
    inter_flags: u64,
    mut on_table_alloc: F,
) -> Result<(), PagingError>
where
    M: PhysMemory,
    F: FnMut(PhysAddr),
{
    if (start & (PAGE_SIZE_4K - 1)) != 0 || (end & (PAGE_SIZE_4K - 1)) != 0 || start > end {
        return Err(PagingError::UnalignedAddress);
    }
    let mut addr = start;
    while addr < end {
        unmap_4k(mem, pml4_pa, addr, inter_flags, &mut on_table_alloc)?;
        addr += PAGE_SIZE_4K;
    }
    Ok(())
}

/// Clear `PTE_WRITABLE` on every mapped leaf entry (1 GiB, 2 MiB, or 4 KiB) in
/// `pml4_pa`.
///
/// Leaving huge pages intact during capture keeps snapshot creation fast even
/// for multi-gigabyte guests; `#NPF` Copy-on-Write splits huge pages on demand
/// down to 4 KiB when a write actually touches them.
pub fn write_protect_all_leaves(mem: &impl PhysMemory, pml4_pa: PhysAddr) -> usize {
    let mut count = 0usize;
    let pml4 = unsafe { phys_as_ref::<RawPageTable>(mem, pml4_pa) };
    for &pml4_e in &pml4.entries {
        if (pml4_e & PTE_PRESENT) == 0 {
            continue;
        }
        let pdpt_pa = PhysAddr::new(pml4_e & ADDR_MASK_4K);
        let pdpt = unsafe { phys_as_mut::<RawPageTable>(mem, pdpt_pa) };
        for pdpt_e in &mut pdpt.entries {
            if (*pdpt_e & PTE_PRESENT) == 0 {
                continue;
            }
            if (*pdpt_e & PTE_HUGE) != 0 {
                if (*pdpt_e & PTE_WRITABLE) != 0 {
                    *pdpt_e &= !PTE_WRITABLE;
                    count += 1;
                }
                continue;
            }
            let pd_pa = PhysAddr::new(*pdpt_e & ADDR_MASK_4K);
            let pd = unsafe { phys_as_mut::<RawPageTable>(mem, pd_pa) };
            for pd_e in &mut pd.entries {
                if (*pd_e & PTE_PRESENT) == 0 {
                    continue;
                }
                if (*pd_e & PTE_HUGE) != 0 {
                    if (*pd_e & PTE_WRITABLE) != 0 {
                        *pd_e &= !PTE_WRITABLE;
                        count += 1;
                    }
                    continue;
                }
                let pt_pa = PhysAddr::new(*pd_e & ADDR_MASK_4K);
                let pt = unsafe { phys_as_mut::<RawPageTable>(mem, pt_pa) };
                for pt_e in &mut pt.entries {
                    if (*pt_e & PTE_PRESENT) != 0 && (*pt_e & PTE_WRITABLE) != 0 {
                        *pt_e &= !PTE_WRITABLE;
                        count += 1;
                    }
                }
            }
        }
    }
    count
}

/// Restore `PTE_WRITABLE` on every mapped leaf entry inside the 1 GiB-aligned
/// physical address range `[start_gb * 1GiB .. end_gb * 1GiB)` (for example,
/// keeping the 32-bit PCI/APIC/VGA/HPET MMIO hole `[2 GiB .. 4 GiB)` directly
/// writable during live OS Copy-on-Write snapshots so LAPIC EOI/timer writes
/// are never redirected to RAM scratch frames).
pub fn make_gb_range_writable(
    mem: &impl PhysMemory,
    pml4_pa: PhysAddr,
    start_gb: usize,
    end_gb: usize,
) {
    let pml4 = unsafe { phys_as_ref::<RawPageTable>(mem, pml4_pa) };
    let pml4_e = pml4.entries[0];
    if (pml4_e & PTE_PRESENT) == 0 {
        return;
    }
    let pdpt_pa = PhysAddr::new(pml4_e & ADDR_MASK_4K);
    let pdpt = unsafe { phys_as_mut::<RawPageTable>(mem, pdpt_pa) };
    for pdpt_idx in start_gb..end_gb.min(512) {
        let pdpt_e = &mut pdpt.entries[pdpt_idx];
        if (*pdpt_e & PTE_PRESENT) == 0 {
            continue;
        }
        if (*pdpt_e & PTE_HUGE) != 0 {
            *pdpt_e |= PTE_WRITABLE;
            continue;
        }
        let pd_pa = PhysAddr::new(*pdpt_e & ADDR_MASK_4K);
        let pd = unsafe { phys_as_mut::<RawPageTable>(mem, pd_pa) };
        for pd_e in &mut pd.entries {
            if (*pd_e & PTE_PRESENT) == 0 {
                continue;
            }
            if (*pd_e & PTE_HUGE) != 0 {
                *pd_e |= PTE_WRITABLE;
                continue;
            }
            let pt_pa = PhysAddr::new(*pd_e & ADDR_MASK_4K);
            let pt = unsafe { phys_as_mut::<RawPageTable>(mem, pt_pa) };
            for pt_e in &mut pt.entries {
                if (*pt_e & PTE_PRESENT) != 0 {
                    *pt_e |= PTE_WRITABLE;
                }
            }
        }
    }
}

/// Look up an address in a single 4-level page table (either guest paging or NPT).
pub fn lookup_page(mem: &impl PhysMemory, pml4_pa: PhysAddr, addr: u64) -> Option<PageLookup> {
    let pml4_e = unsafe { phys_as_ref::<RawPageTable>(mem, pml4_pa).entries[pml4_index(addr)] };
    if (pml4_e & PTE_PRESENT) == 0 {
        return None;
    }

    let pdpt_pa = PhysAddr::new(pml4_e & ADDR_MASK_4K);
    let pdpt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pdpt_pa).entries[pdpt_index(addr)] };
    if (pdpt_e & PTE_PRESENT) == 0 {
        return None;
    }
    if (pdpt_e & PTE_HUGE) != 0 {
        let phys = (pdpt_e & ADDR_MASK_1G) | (addr & (PAGE_SIZE_1G - 1));
        return Some(PageLookup {
            phys_addr: PhysAddr::new(phys),
            entry: pdpt_e,
            level: PageSizeLevel::Size1G,
        });
    }

    let pd_pa = PhysAddr::new(pdpt_e & ADDR_MASK_4K);
    let pd_e = unsafe { phys_as_ref::<RawPageTable>(mem, pd_pa).entries[pd_index(addr)] };
    if (pd_e & PTE_PRESENT) == 0 {
        return None;
    }
    if (pd_e & PTE_HUGE) != 0 {
        let phys = (pd_e & ADDR_MASK_2M) | (addr & (PAGE_SIZE_2M - 1));
        return Some(PageLookup {
            phys_addr: PhysAddr::new(phys),
            entry: pd_e,
            level: PageSizeLevel::Size2M,
        });
    }

    let pt_pa = PhysAddr::new(pd_e & ADDR_MASK_4K);
    let pt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pt_pa).entries[pt_index(addr)] };
    if (pt_e & PTE_PRESENT) == 0 {
        return None;
    }
    let phys = (pt_e & ADDR_MASK_4K) | (addr & (PAGE_SIZE_4K - 1));
    Some(PageLookup {
        phys_addr: PhysAddr::new(phys),
        entry: pt_e,
        level: PageSizeLevel::Size4K,
    })
}

/// Translate a guest physical address (`gpa`) to a host physical address (`hpa`)
/// using `npt_root` when Nested Paging is active, or identity when `None`.
#[inline]
pub fn translate_gpa_to_hpa(
    mem: &impl PhysMemory,
    npt_root: Option<PhysAddr>,
    gpa: u64,
) -> Option<PhysAddr> {
    match npt_root {
        Some(root) => lookup_page(mem, root, gpa).map(|l| l.phys_addr),
        None => Some(PhysAddr::new(gpa)),
    }
}

/// Translate a guest virtual address (`gva`) into a guest physical address
/// (`gpa`) by walking the guest's 4-level page tables rooted at `guest_cr3`.
///
/// When `npt_root` is `Some`, each guest page-table frame address is translated
/// through the Nested Page Table before being read by the host.
pub fn translate_gva_to_gpa(
    mem: &impl PhysMemory,
    guest_cr3: u64,
    npt_root: Option<PhysAddr>,
    gva: u64,
) -> Option<u64> {
    let pml4_gpa = guest_cr3 & ADDR_MASK_4K;
    let pml4_hpa = translate_gpa_to_hpa(mem, npt_root, pml4_gpa)?;
    let pml4_e = unsafe { phys_as_ref::<RawPageTable>(mem, pml4_hpa).entries[pml4_index(gva)] };
    if (pml4_e & PTE_PRESENT) == 0 {
        return None;
    }

    let pdpt_gpa = pml4_e & ADDR_MASK_4K;
    let pdpt_hpa = translate_gpa_to_hpa(mem, npt_root, pdpt_gpa)?;
    let pdpt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pdpt_hpa).entries[pdpt_index(gva)] };
    if (pdpt_e & PTE_PRESENT) == 0 {
        return None;
    }
    if (pdpt_e & PTE_HUGE) != 0 {
        return Some((pdpt_e & ADDR_MASK_1G) | (gva & (PAGE_SIZE_1G - 1)));
    }

    let pd_gpa = pdpt_e & ADDR_MASK_4K;
    let pd_hpa = translate_gpa_to_hpa(mem, npt_root, pd_gpa)?;
    let pd_e = unsafe { phys_as_ref::<RawPageTable>(mem, pd_hpa).entries[pd_index(gva)] };
    if (pd_e & PTE_PRESENT) == 0 {
        return None;
    }
    if (pd_e & PTE_HUGE) != 0 {
        return Some((pd_e & ADDR_MASK_2M) | (gva & (PAGE_SIZE_2M - 1)));
    }

    let pt_gpa = pd_e & ADDR_MASK_4K;
    let pt_hpa = translate_gpa_to_hpa(mem, npt_root, pt_gpa)?;
    let pt_e = unsafe { phys_as_ref::<RawPageTable>(mem, pt_hpa).entries[pt_index(gva)] };
    if (pt_e & PTE_PRESENT) == 0 {
        return None;
    }
    Some((pt_e & ADDR_MASK_4K) | (gva & (PAGE_SIZE_4K - 1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use x86_64::VirtAddr;

    #[repr(C, align(4096))]
    struct MockRam([[u8; 4096]; 64]);

    struct MockPhysMemory {
        ram: MockRam,
        next_frame: usize,
    }

    impl MockPhysMemory {
        fn new() -> Self {
            Self {
                ram: MockRam([[0; 4096]; 64]),
                next_frame: 1, // skip frame 0
            }
        }
    }

    impl PhysMemory for MockPhysMemory {
        fn allocate_zeroed_frame(&mut self) -> Option<PhysAddr> {
            if self.next_frame >= self.ram.0.len() {
                return None;
            }
            let idx = self.next_frame;
            self.next_frame += 1;
            self.ram.0[idx].fill(0);
            Some(PhysAddr::new((idx * 4096) as u64))
        }

        fn phys_to_virt(&self, phys: PhysAddr) -> VirtAddr {
            let base = self.ram.0.as_ptr() as u64;
            VirtAddr::new(base + phys.as_u64())
        }
    }

    #[test]
    fn maps_4k_pages_and_reuses_intermediate_tables() {
        let mut mem = MockPhysMemory::new();
        let pml4 = mem.allocate_zeroed_frame().unwrap();
        let page_a = mem.allocate_zeroed_frame().unwrap();
        let page_b = mem.allocate_zeroed_frame().unwrap();

        let mut alloc_count = 0usize;
        let flags = NPT_RW_FLAGS;

        map_4k(&mut mem, pml4, 0x1000, page_a, flags, flags, |_| {
            alloc_count += 1;
        })
        .unwrap();
        assert_eq!(alloc_count, 3); // PDPT, PD, PT

        map_4k(&mut mem, pml4, 0x2000, page_b, flags, flags, |_| {
            alloc_count += 1;
        })
        .unwrap();
        assert_eq!(alloc_count, 3); // reuses PDPT, PD, PT

        let lookup_a = lookup_page(&mem, pml4, 0x1234).unwrap();
        assert_eq!(lookup_a.phys_addr.as_u64(), page_a.as_u64() + 0x234);
        assert_eq!(lookup_a.level, PageSizeLevel::Size4K);

        let lookup_b = lookup_page(&mem, pml4, 0x2000).unwrap();
        assert_eq!(lookup_b.phys_addr, page_b);
    }

    #[test]
    fn rejects_unaligned_addresses() {
        let mut mem = MockPhysMemory::new();
        let pml4 = mem.allocate_zeroed_frame().unwrap();
        let page = mem.allocate_zeroed_frame().unwrap();
        assert_eq!(
            map_4k(&mut mem, pml4, 0x1001, page, PTE_PRESENT, PTE_PRESENT, |_| {}),
            Err(PagingError::UnalignedAddress)
        );
        assert_eq!(
            map_2m(&mut mem, pml4, 0x1000, PhysAddr::new(0), PTE_PRESENT, PTE_PRESENT, |_| {}),
            Err(PagingError::UnalignedAddress)
        );
        assert_eq!(
            map_1g(&mut mem, pml4, PAGE_SIZE_2M, PhysAddr::new(0), PTE_PRESENT, PTE_PRESENT, |_| {}),
            Err(PagingError::UnalignedAddress)
        );
    }

    #[test]
    fn splits_1g_and_2m_pages_for_set_writable_remap_and_unmap() {
        let mut mem = MockPhysMemory::new();
        let npt = mem.allocate_zeroed_frame().unwrap();

        // Identity-map 0..4 GiB using 1 GiB huge pages (only 1 PDPT frame allocated).
        let mut allocs = 0usize;
        identity_map_range(
            &mut mem,
            npt,
            0,
            4 * PAGE_SIZE_1G,
            NPT_RW_FLAGS,
            NPT_RW_FLAGS,
            |_| allocs += 1,
        )
        .unwrap();
        assert_eq!(allocs, 1);

        let before = lookup_page(&mem, npt, 0x0020_5123).unwrap();
        assert_eq!(before.level, PageSizeLevel::Size1G);
        assert_eq!(before.phys_addr.as_u64(), 0x0020_5123);

        // Write-protect all leaves at 1 GiB granularity.
        let protected = write_protect_all_leaves(&mem, npt);
        assert_eq!(protected, 4);
        assert_eq!(lookup_page(&mem, npt, 0x0020_5000).unwrap().entry & PTE_WRITABLE, 0);

        // Remap one 4 KiB page inside the first 1 GiB range: triggers 1G->2M->4K split.
        let scratch = PhysAddr::new(0x0001_0000);
        let old = remap_4k(
            &mut mem,
            npt,
            0x0020_5000,
            scratch,
            NPT_RW_FLAGS,
            NPT_RW_FLAGS,
            |_| allocs += 1,
        )
        .unwrap();
        assert_eq!(old.as_u64(), 0x0020_5000);
        assert_eq!(allocs, 3); // +1 PD, +1 PT

        let remapped = lookup_page(&mem, npt, 0x0020_5456).unwrap();
        assert_eq!(remapped.level, PageSizeLevel::Size4K);
        assert_eq!(remapped.phys_addr.as_u64(), 0x0001_0456);
        assert_ne!(remapped.entry & PTE_WRITABLE, 0);

        // Sibling 4 KiB page stayed read-only and identity-mapped!
        let sibling = lookup_page(&mem, npt, 0x0020_6000).unwrap();
        assert_eq!(sibling.level, PageSizeLevel::Size4K);
        assert_eq!(sibling.phys_addr.as_u64(), 0x0020_6000);
        assert_eq!(sibling.entry & PTE_WRITABLE, 0);

        // Unmap a 4 KiB page to protect hypervisor memory.
        let removed = unmap_4k(&mut mem, npt, 0x0020_6000, NPT_RW_FLAGS, |_| {}).unwrap();
        assert_eq!(removed, Some(PhysAddr::new(0x0020_6000)));
        assert_eq!(lookup_page(&mem, npt, 0x0020_6000), None);
    }

    #[test]
    fn translates_gva_through_guest_cr3_and_npt() {
        let mut mem = MockPhysMemory::new();
        let guest_pml4 = mem.allocate_zeroed_frame().unwrap();
        let npt_pml4 = mem.allocate_zeroed_frame().unwrap();
        let target_hpa = mem.allocate_zeroed_frame().unwrap();

        // Guest maps GVA 0xDEAD_0000 -> GPA 0x0005_0000
        let mut guest_pts = [PhysAddr::zero(); 8];
        let mut n = 0;
        guest_pts[n] = guest_pml4;
        n += 1;
        map_4k(
            &mut mem,
            guest_pml4,
            0x0000_0000_DEAD_0000,
            PhysAddr::new(0x0005_0000),
            PTE_PRESENT | PTE_WRITABLE,
            PTE_PRESENT | PTE_WRITABLE | PTE_USER,
            |pa| {
                guest_pts[n] = pa;
                n += 1;
            },
        )
        .unwrap();

        // NPT identity-maps guest PT frames and maps GPA 0x0005_0000 -> target_hpa
        for &pt in &guest_pts[..n] {
            map_4k(&mut mem, npt_pml4, pt.as_u64(), pt, NPT_RW_FLAGS, NPT_RW_FLAGS, |_| {}).unwrap();
        }
        map_4k(
            &mut mem,
            npt_pml4,
            0x0005_0000,
            target_hpa,
            NPT_RW_FLAGS,
            NPT_RW_FLAGS,
            |_| {},
        )
        .unwrap();

        let gpa = translate_gva_to_gpa(&mem, guest_pml4.as_u64(), Some(npt_pml4), 0xDEAD_0ABC).unwrap();
        assert_eq!(gpa, 0x0005_0ABC);
        let hpa = translate_gpa_to_hpa(&mem, Some(npt_pml4), gpa).unwrap();
        assert_eq!(hpa.as_u64(), target_hpa.as_u64() + 0xABC);
    }
}
