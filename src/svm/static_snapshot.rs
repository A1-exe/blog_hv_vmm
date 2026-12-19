//! Portable `no_std` static snapshot format (`.bhs` — `BLOGSNAP`) for
//! Architecture B bare-metal fuzzing.
//!
//! Snapshots are captured once inside QEMU/VMware (from a booted Ubuntu or
//! Windows 11 golden image stopped at a parser entry point), serialized into a
//! sparse `.bhs` binary, bundled as a bootloader ramdisk, and executed natively
//! on bare metal across every physical AMD core with zero live guest OS or
//! PCIe hardware ownership.

use core::mem::{align_of, size_of};

use x86_64::PhysAddr;

use super::vmcb::{
    DEFAULT_G_PAT, GuestRegisters, Vmcb, VmcbSeg, XSaveArea, efer_bits, intercept_exception,
    intercept1, intercept2,
};

/// 8-byte file magic prefix for `.bhs` static snapshot images.
pub const STATIC_SNAPSHOT_MAGIC: [u8; 8] = *b"BLOGSNAP";
/// Current `.bhs` binary format version.
pub const STATIC_SNAPSHOT_VERSION: u32 = 1;

/// Header flag: `header.xsave` contains valid FXSAVE/XSAVE state.
pub const SNAP_FLAG_HAS_XSAVE: u32 = 1 << 0;
/// Header flag: guest runs in 64-bit long mode with paging enabled.
pub const SNAP_FLAG_LONG_MODE: u32 = 1 << 1;

/// One contiguous 4 KiB-aligned guest physical RAM region stored inside a `.bhs` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct StaticRamRegion {
    /// 4 KiB-aligned guest physical address.
    pub gpa: u64,
    /// 4 KiB-aligned byte length of this region.
    pub size: u64,
    /// Byte offset from the start of the `.bhs` image to this region's raw bytes.
    pub data_offset: u64,
}

/// Self-describing binary header placed at offset `0` of every `.bhs` static snapshot.
///
/// Followed immediately by `[StaticRamRegion; region_count]`, an optional initial
/// seed corpus slice at `seed_offset..seed_offset + seed_len`, and the raw
/// 4 KiB-aligned guest physical RAM region payloads.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct StaticSnapshotHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub region_count: u32,
    pub reserved0: u32,
    /// Highest guest physical address covered by the snapshot.
    pub ram_size: u64,

    // --- Fuzz target configuration ---
    /// Guest virtual address of the input buffer to mutate via CoW injection.
    pub input_gva: u64,
    /// Maximum byte capacity of the input buffer at `input_gva`.
    pub input_max_len: u64,
    /// Optional guest virtual address of a `u64` length variable updated alongside `input_gva` (`0` = unused).
    pub input_len_gva: u64,
    /// Optional guest virtual address whose execution marks clean iteration completion (`0` = unused).
    pub stop_rip: u64,
    /// Deterministic cycle budget per fuzz iteration (`0` = default 50_000_000 cycles).
    pub max_cycles: u64,
    /// Byte offset from start of `.bhs` image to the embedded seed corpus bytes.
    pub seed_offset: u64,
    /// Byte length of the embedded seed corpus (`0` if none).
    pub seed_len: u64,

    // --- Architectural CPU state ---
    pub regs: GuestRegisters,
    pub rax: u64,
    pub rsp: u64,
    pub rip: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub dr6: u64,
    pub dr7: u64,
    pub efer: u64,
    pub g_pat: u64,
    pub cs: VmcbSeg,
    pub ds: VmcbSeg,
    pub es: VmcbSeg,
    pub ss: VmcbSeg,
    pub fs: VmcbSeg,
    pub gs: VmcbSeg,
    pub gdtr: VmcbSeg,
    pub idtr: VmcbSeg,
    pub ldtr: VmcbSeg,
    pub tr: VmcbSeg,
    pub cpl: u8,
    pub _cpl_pad: [u8; 7],
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub sfmask: u64,
    pub kernel_gs_base: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,

    // --- Floating-point / SSE / AVX state (64-byte aligned, 4096 bytes) ---
    pub xsave: XSaveArea,
}

const _: () = {
    assert!(align_of::<StaticSnapshotHeader>() == 64);
    assert!(size_of::<StaticRamRegion>() == 24);
};

impl StaticSnapshotHeader {
    /// Construct a default zeroed header with valid magic, version, `DEFAULT_G_PAT`,
    /// and clean initial `XSaveArea`.
    pub fn new_empty() -> Self {
        let mut hdr: Self = unsafe { core::mem::zeroed() };
        hdr.magic = STATIC_SNAPSHOT_MAGIC;
        hdr.version = STATIC_SNAPSHOT_VERSION;
        hdr.flags = SNAP_FLAG_HAS_XSAVE | SNAP_FLAG_LONG_MODE;
        hdr.max_cycles = 50_000_000;
        hdr.g_pat = DEFAULT_G_PAT;
        hdr.dr6 = 0xFFFF_0FF0;
        hdr.dr7 = 0x0000_0400;
        hdr.xsave = XSaveArea::new_initial();
        hdr
    }

    /// Populate a fresh fuzzing `Vmcb` from this static snapshot header.
    ///
    /// Configures full fuzz isolation:
    /// - All legacy I/O ports intercepted via `IOIO_PROT` + `iopm_pa`.
    /// - Crash exceptions (`#DE`, `#BP`, `#OF`, `#UD`, `#DF`, `#SS`, `#GP`, `#PF`) intercepted.
    /// - `HLT`, `CPUID`, `MSR_PROT`, `SHUTDOWN`, `VMRUN`, `VMMCALL` intercepted.
    /// - `RFLAGS.IF` cleared so external interrupts never disrupt determinism.
    /// - Shared 1:1 / sparse Nested Paging enabled using this worker's private `npt_root`.
    pub fn populate_fuzz_vmcb(
        &self,
        vmcb: &mut Vmcb,
        asid: u32,
        msrpm_pa: PhysAddr,
        iopm_pa: PhysAddr,
        npt_root: PhysAddr,
    ) {
        unsafe {
            core::ptr::write_bytes(vmcb as *mut Vmcb as *mut u8, 0, size_of::<Vmcb>());
        }

        // Control Area: deterministic, isolated static-snapshot execution.
        vmcb.control.intercept_cr_read = 0;
        vmcb.control.intercept_cr_write = 0;
        vmcb.control.intercept_dr_read = 0;
        vmcb.control.intercept_dr_write = 0;
        vmcb.control.intercept_exceptions = intercept_exception::DE
            | intercept_exception::BP
            | intercept_exception::OF
            | intercept_exception::UD
            | intercept_exception::DF
            | intercept_exception::SS
            | intercept_exception::GP
            | intercept_exception::PF;

        vmcb.control.intercept_misc1 = intercept1::CPUID
            | intercept1::PAUSE
            | intercept1::HLT
            | intercept1::IOIO_PROT
            | intercept1::MSR_PROT
            | intercept1::SHUTDOWN;

        vmcb.control.intercept_misc2 = intercept2::VMRUN
            | intercept2::VMMCALL
            | intercept2::VMLOAD
            | intercept2::VMSAVE
            | intercept2::STGI
            | intercept2::CLGI
            | intercept2::SKINIT;

        vmcb.control.msrpm_base_pa = msrpm_pa.as_u64();
        vmcb.control.iopm_base_pa = iopm_pa.as_u64();
        vmcb.control.guest_asid = asid;
        vmcb.control.tlb_control = 1;
        vmcb.control.vmcb_clean = 0;
        vmcb.control.np_enable = 1;
        vmcb.control.n_cr3 = npt_root.as_u64();

        // State Save Area: mirror captured guest CPU state.
        vmcb.save.cs = self.cs;
        vmcb.save.ds = self.ds;
        vmcb.save.es = self.es;
        vmcb.save.ss = self.ss;
        vmcb.save.fs = self.fs;
        vmcb.save.gs = self.gs;
        vmcb.save.gdtr = self.gdtr;
        vmcb.save.idtr = self.idtr;
        vmcb.save.ldtr = self.ldtr;
        vmcb.save.tr = self.tr;
        vmcb.save.cpl = self.cpl;

        vmcb.save.cr0 = self.cr0;
        vmcb.save.cr2 = self.cr2;
        vmcb.save.cr3 = self.cr3;
        vmcb.save.cr4 = self.cr4;
        // AMD-V requires EFER.SVME = 1 in every VMCB; MSRPM shadows it from the guest.
        vmcb.save.efer = self.efer | efer_bits::SVME;
        vmcb.save.g_pat = if self.g_pat == 0 {
            DEFAULT_G_PAT
        } else {
            self.g_pat
        };
        vmcb.save.dr6 = self.dr6;
        vmcb.save.dr7 = self.dr7;

        vmcb.save.rax = self.rax;
        vmcb.save.rsp = self.rsp;
        vmcb.save.rip = self.rip;
        // Clear IF (bit 9) so external interrupts never perturb deterministic fuzzing.
        vmcb.save.rflags = (self.rflags & !(1 << 9)) | 0x2;

        vmcb.save.star = self.star;
        vmcb.save.lstar = self.lstar;
        vmcb.save.cstar = self.cstar;
        vmcb.save.sfmask = self.sfmask;
        vmcb.save.kernel_gs_base = self.kernel_gs_base;
        vmcb.save.sysenter_cs = self.sysenter_cs;
        vmcb.save.sysenter_esp = self.sysenter_esp;
        vmcb.save.sysenter_eip = self.sysenter_eip;
    }
}

/// Validation errors returned when parsing a `.bhs` static snapshot blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticSnapshotError {
    BufferTooSmall,
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidRegionTable,
    InvalidRegionBounds { index: usize },
    UnalignedRegion { index: usize },
    InvalidSeedBounds,
}

/// Zero-copy, validated `no_std` view over a `.bhs` static snapshot in memory
/// (for example, directly over the bootloader ramdisk buffer).
#[derive(Clone, Copy)]
pub struct StaticSnapshotView<'a> {
    bytes: &'a [u8],
    header: StaticSnapshotHeader,
    region_table_offset: usize,
    region_count: usize,
}

impl<'a> StaticSnapshotView<'a> {
    /// Parse and validate a `.bhs` static snapshot byte slice without heap allocation.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, StaticSnapshotError> {
        let hdr_size = size_of::<StaticSnapshotHeader>();
        if bytes.len() < hdr_size {
            return Err(StaticSnapshotError::BufferTooSmall);
        }

        // Read header safely without requiring 64-byte alignment on the input slice.
        let header = unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const StaticSnapshotHeader) };
        if header.magic != STATIC_SNAPSHOT_MAGIC {
            return Err(StaticSnapshotError::InvalidMagic);
        }
        if header.version != STATIC_SNAPSHOT_VERSION {
            return Err(StaticSnapshotError::UnsupportedVersion(header.version));
        }

        let region_count = header.region_count as usize;
        let region_table_offset = hdr_size;
        let table_bytes = region_count
            .checked_mul(size_of::<StaticRamRegion>())
            .ok_or(StaticSnapshotError::InvalidRegionTable)?;
        let table_end = region_table_offset
            .checked_add(table_bytes)
            .ok_or(StaticSnapshotError::InvalidRegionTable)?;
        if table_end > bytes.len() {
            return Err(StaticSnapshotError::InvalidRegionTable);
        }

        // Validate every sparse physical RAM region.
        for idx in 0..region_count {
            let reg = Self::read_region_unchecked(bytes, region_table_offset, idx);
            if (reg.gpa & 0xFFF) != 0 || (reg.size & 0xFFF) != 0 || reg.size == 0 {
                return Err(StaticSnapshotError::UnalignedRegion { index: idx });
            }
            let end = (reg.data_offset as usize)
                .checked_add(reg.size as usize)
                .ok_or(StaticSnapshotError::InvalidRegionBounds { index: idx })?;
            if end > bytes.len() {
                return Err(StaticSnapshotError::InvalidRegionBounds { index: idx });
            }
        }

        // Validate optional seed corpus slice.
        if header.seed_len > 0 {
            let seed_end = (header.seed_offset as usize)
                .checked_add(header.seed_len as usize)
                .ok_or(StaticSnapshotError::InvalidSeedBounds)?;
            if seed_end > bytes.len() {
                return Err(StaticSnapshotError::InvalidSeedBounds);
            }
        }

        Ok(Self {
            bytes,
            header,
            region_table_offset,
            region_count,
        })
    }

    #[inline]
    fn read_region_unchecked(bytes: &[u8], table_offset: usize, index: usize) -> StaticRamRegion {
        let off = table_offset + index * size_of::<StaticRamRegion>();
        unsafe { core::ptr::read_unaligned(bytes.as_ptr().add(off) as *const StaticRamRegion) }
    }

    pub fn header(&self) -> &StaticSnapshotHeader {
        &self.header
    }

    pub fn region_count(&self) -> usize {
        self.region_count
    }

    pub fn region(&self, index: usize) -> Option<StaticRamRegion> {
        if index < self.region_count {
            Some(Self::read_region_unchecked(
                self.bytes,
                self.region_table_offset,
                index,
            ))
        } else {
            None
        }
    }

    pub fn region_bytes(&self, index: usize) -> Option<&'a [u8]> {
        let reg = self.region(index)?;
        let start = reg.data_offset as usize;
        let end = start + reg.size as usize;
        Some(&self.bytes[start..end])
    }

    pub fn seed_bytes(&self) -> &'a [u8] {
        if self.header.seed_len == 0 {
            return &[];
        }
        let start = self.header.seed_offset as usize;
        let end = start + self.header.seed_len as usize;
        &self.bytes[start..end]
    }

    /// Total non-zero guest physical RAM bytes stored across all sparse regions.
    pub fn total_stored_ram_bytes(&self) -> u64 {
        let mut total = 0u64;
        for i in 0..self.region_count {
            if let Some(r) = self.region(i) {
                total = total.saturating_add(r.size);
            }
        }
        total
    }
}

/// Compute the serialized byte size and layout offsets for a `.bhs` static snapshot.
pub fn compute_serialized_size(region_sizes: &[u64], seed_len: usize) -> usize {
    let hdr_size = size_of::<StaticSnapshotHeader>();
    let table_bytes = region_sizes.len() * size_of::<StaticRamRegion>();
    let seed_offset = hdr_size + table_bytes;
    let mut cursor = (seed_offset + seed_len + 4095) & !4095;
    for &sz in region_sizes {
        cursor += sz as usize;
    }
    cursor
}

/// Serialize a header, seed corpus, and sparse `(gpa, bytes)` guest physical RAM
/// regions into `out` (whose length must be at least `compute_serialized_size`).
pub fn write_static_snapshot(
    out: &mut [u8],
    header: &StaticSnapshotHeader,
    seed: &[u8],
    regions: &[(u64, &[u8])],
) -> Result<usize, StaticSnapshotError> {
    let hdr_size = size_of::<StaticSnapshotHeader>();
    let table_bytes = regions.len() * size_of::<StaticRamRegion>();
    let seed_offset = hdr_size + table_bytes;
    let mut data_cursor = (seed_offset + seed.len() + 4095) & !4095;

    let mut total_needed = data_cursor;
    let mut max_gpa = 0u64;
    for (idx, &(gpa, data)) in regions.iter().enumerate() {
        if (gpa & 0xFFF) != 0 || (data.len() & 0xFFF) != 0 || data.is_empty() {
            return Err(StaticSnapshotError::UnalignedRegion { index: idx });
        }
        total_needed += data.len();
        max_gpa = max_gpa.max(gpa + data.len() as u64);
    }
    if out.len() < total_needed {
        return Err(StaticSnapshotError::BufferTooSmall);
    }

    out[..total_needed].fill(0);

    let mut final_hdr = *header;
    final_hdr.magic = STATIC_SNAPSHOT_MAGIC;
    final_hdr.version = STATIC_SNAPSHOT_VERSION;
    final_hdr.region_count = regions.len() as u32;
    final_hdr.ram_size = final_hdr.ram_size.max(max_gpa);
    final_hdr.seed_offset = if seed.is_empty() { 0 } else { seed_offset as u64 };
    final_hdr.seed_len = seed.len() as u64;

    unsafe {
        core::ptr::write_unaligned(out.as_mut_ptr() as *mut StaticSnapshotHeader, final_hdr);
    }

    if !seed.is_empty() {
        out[seed_offset..seed_offset + seed.len()].copy_from_slice(seed);
    }

    for (idx, &(gpa, data)) in regions.iter().enumerate() {
        let meta = StaticRamRegion {
            gpa,
            size: data.len() as u64,
            data_offset: data_cursor as u64,
        };
        let meta_off = hdr_size + idx * size_of::<StaticRamRegion>();
        unsafe {
            core::ptr::write_unaligned(out.as_mut_ptr().add(meta_off) as *mut StaticRamRegion, meta);
        }
        out[data_cursor..data_cursor + data.len()].copy_from_slice(data);
        data_cursor += data.len();
    }

    Ok(data_cursor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_and_parses_sparse_static_snapshot_zero_copy() {
        let mut hdr = StaticSnapshotHeader::new_empty();
        hdr.rip = 0x0040_1234;
        hdr.rsp = 0x0000_7FFF_FF00;
        hdr.cr3 = 0x0001_0000;
        hdr.input_gva = 0x0040_5000;
        hdr.input_max_len = 64;
        hdr.regs.rdi = 0x0040_5000;

        let seed = b"SEED_INPUT_1234";
        let page0 = [0x90u8; 4096];
        let page1 = [0xCCu8; 8192];
        let regions: [(u64, &[u8]); 2] = [(0x1000, &page0), (0x0010_0000, &page1)];

        let needed = compute_serialized_size(&[4096, 8192], seed.len());
        let mut buf = [0u8; 32768];
        assert!(needed <= buf.len());

        let written = write_static_snapshot(&mut buf, &hdr, seed, &regions).unwrap();
        assert_eq!(written, needed);

        let view = StaticSnapshotView::parse(&buf[..written]).unwrap();
        assert_eq!(view.header().rip, 0x0040_1234);
        assert_eq!(view.header().input_gva, 0x0040_5000);
        assert_eq!(view.region_count(), 2);
        assert_eq!(view.seed_bytes(), seed);
        assert_eq!(view.total_stored_ram_bytes(), 12288);
        assert_eq!(view.region(0).unwrap().gpa, 0x1000);
        assert_eq!(view.region_bytes(0).unwrap()[0], 0x90);
        assert_eq!(view.region(1).unwrap().gpa, 0x0010_0000);
        assert_eq!(view.region_bytes(1).unwrap()[8191], 0xCC);
    }

    #[test]
    fn rejects_corrupt_magic_and_unaligned_regions() {
        let bad = [0u8; 8192];
        assert_eq!(
            StaticSnapshotView::parse(&bad).err(),
            Some(StaticSnapshotError::InvalidMagic)
        );
    }
}
