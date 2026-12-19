//! Minimal 4-level x86-64 page table builder for guest paging and optional NPT.

use x86_64::PhysAddr;

use crate::utils::{PhysMemory, phys_as_mut};

/// Page table entry flags used for 4 KiB mappings.
pub const PTE_PRESENT: u64 = 1 << 0;
pub const PTE_WRITABLE: u64 = 1 << 1;
/// Required on every level of AMD-V Nested Page Tables because hardware walks
/// NPT entries with user-mode permission checks for all guest memory accesses.
pub const PTE_USER: u64 = 1 << 2;

const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

/// Raw 4 KiB page table (512 64-bit entries).
#[repr(C, align(4096))]
pub struct RawPageTable {
    pub entries: [u64; 512],
}

/// Error returned when constructing guest or nested page tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagingError {
    OutOfMemory,
    UnalignedAddress,
}

/// Map a single 4 KiB page (`virt_or_gpa -> phys_or_hpa`) into a 4-level page
/// table rooted at `pml4_pa`, allocating intermediate table frames as needed.
///
/// Calls `on_table_alloc` for each newly allocated intermediate table frame so
/// callers can track page-table frames (for example, to identity-map guest page
/// tables inside a Nested Page Table).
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
    if (virt_or_gpa & 0xFFF) != 0 || (phys_or_hpa.as_u64() & 0xFFF) != 0 {
        return Err(PagingError::UnalignedAddress);
    }

    let indices = [
        ((virt_or_gpa >> 39) & 0x1FF) as usize, // PML4
        ((virt_or_gpa >> 30) & 0x1FF) as usize, // PDPT
        ((virt_or_gpa >> 21) & 0x1FF) as usize, // PD
        ((virt_or_gpa >> 12) & 0x1FF) as usize, // PT
    ];

    let mut table_pa = pml4_pa;
    for &idx in &indices[..3] {
        // SAFETY: `table_pa` is a 4 KiB-aligned page table allocated via `PhysMemory`.
        let entry = unsafe { phys_as_mut::<RawPageTable>(mem, table_pa).entries[idx] };
        if (entry & PTE_PRESENT) != 0 {
            table_pa = PhysAddr::new(entry & ADDR_MASK);
        } else {
            let next_pa = mem.allocate_zeroed_frame().ok_or(PagingError::OutOfMemory)?;
            on_table_alloc(next_pa);
            let new_entry = (next_pa.as_u64() & ADDR_MASK) | inter_flags | PTE_PRESENT;
            // SAFETY: Exclusive mutable access to the table entry during setup.
            unsafe {
                phys_as_mut::<RawPageTable>(mem, table_pa).entries[idx] = new_entry;
            }
            table_pa = next_pa;
        }
    }

    let leaf_entry = (phys_or_hpa.as_u64() & ADDR_MASK) | leaf_flags | PTE_PRESENT;
    // SAFETY: `table_pa` is the leaf PT frame allocated via `PhysMemory`.
    unsafe {
        phys_as_mut::<RawPageTable>(mem, table_pa).entries[indices[3]] = leaf_entry;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use x86_64::VirtAddr;

    #[repr(C, align(4096))]
    struct MockRam([[u8; 4096]; 16]);

    struct MockPhysMemory {
        ram: MockRam,
        next_frame: usize,
    }

    impl MockPhysMemory {
        fn new() -> Self {
            Self {
                ram: MockRam([[0; 4096]; 16]),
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
        let flags = PTE_PRESENT | PTE_WRITABLE | PTE_USER;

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

        // Walk the tables back to verify leaf entries.
        let pml4_e = unsafe { phys_as_mut::<RawPageTable>(&mem, pml4).entries[0] };
        assert_ne!(pml4_e & PTE_PRESENT, 0);
        assert_ne!(pml4_e & PTE_USER, 0);
        let pdpt = PhysAddr::new(pml4_e & ADDR_MASK);
        let pd = PhysAddr::new(unsafe { phys_as_mut::<RawPageTable>(&mem, pdpt).entries[0] } & ADDR_MASK);
        let pt = PhysAddr::new(unsafe { phys_as_mut::<RawPageTable>(&mem, pd).entries[0] } & ADDR_MASK);
        let pt_table = unsafe { phys_as_mut::<RawPageTable>(&mem, pt) };
        assert_eq!(pt_table.entries[1] & ADDR_MASK, page_a.as_u64());
        assert_eq!(pt_table.entries[2] & ADDR_MASK, page_b.as_u64());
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
    }
}
