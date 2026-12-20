//! Portable `no_std` static snapshot format (`.bhs` — `BLOGSNAP`) for
//! Architecture B bare-metal fuzzing.
//!
//! Snapshots are captured once inside QEMU/VMware (from a booted Ubuntu or
//! Windows 11 golden image stopped at a parser entry point), serialized into a
//! sparse `.bhs` binary, bundled as a bootloader ramdisk, and executed natively
//! on bare metal across every physical AMD core with zero live guest OS or
//! PCIe hardware ownership.

use core::arch::x86_64::CpuidResult;
use core::mem::{align_of, offset_of, size_of};

use x86_64::PhysAddr;

use super::records::Records;
use super::vmcb::{
    DEFAULT_G_PAT, GuestRegisters, Vmcb, VmcbSeg, XSaveArea, efer_bits, intercept_exception,
    intercept1, intercept2, v_intr,
};

/// 8-byte file magic prefix for `.bhs` static snapshot images.
pub const STATIC_SNAPSHOT_MAGIC: [u8; 8] = *b"BLOGSNAP";
/// Current `.bhs` binary format version. Version 2 adds zero-filled regions and
/// the extended CPU state behind `SNAP_FLAG_FULL_CPU`.
pub const STATIC_SNAPSHOT_VERSION: u32 = 2;
/// Oldest version `StaticSnapshotView::parse` still accepts.
pub const STATIC_SNAPSHOT_MIN_VERSION: u32 = 1;
/// `StaticRamRegion::data_offset` value marking a region of zero-filled pages
/// that occupies no file space. Offset 0 always holds the header.
pub const ZERO_REGION_OFFSET: u64 = 0;
/// Alignment of the extra section.
const EXTRA_ALIGN: u64 = 8;
/// End of guest physical memory: four-level nested page tables map 48 bits.
const MAX_GUEST_PA: u64 = 1 << 48;

/// Header flag: `header.xsave` contains valid FXSAVE/XSAVE state.
pub const SNAP_FLAG_HAS_XSAVE: u32 = 1 << 0;
/// Header flag: guest runs in 64-bit long mode with paging enabled.
pub const SNAP_FLAG_LONG_MODE: u32 = 1 << 1;
/// Header flag: system-call MSRs, `KERNEL_GS_BASE`, `PAT`, debug registers,
/// `CR8`, `XCR0`, `TSC`, `TSC_AUX`, and live FPU state come from the guest.
pub const SNAP_FLAG_FULL_CPU: u32 = 1 << 2;
/// Header flag: regions cover all guest RAM, including zero-filled pages.
pub const SNAP_FLAG_FULL_RAM: u32 = 1 << 3;

/// One contiguous 4 KiB-aligned guest physical RAM region stored inside a `.bhs` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct StaticRamRegion {
    /// 4 KiB-aligned guest physical address.
    pub gpa: u64,
    /// 4 KiB-aligned byte length of this region.
    pub size: u64,
    /// Byte offset from the start of the `.bhs` image to this region's raw bytes.
    /// `ZERO_REGION_OFFSET` marks zero-filled pages with no stored bytes.
    pub data_offset: u64,
}

impl StaticRamRegion {
    pub const fn is_zero_filled(&self) -> bool {
        self.data_offset == ZERO_REGION_OFFSET
    }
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
    /// Bytes of the length variable at `input_len_gva`: 4 or 8. Older files hold 0,
    /// which means 8. Use `input_len_bytes`.
    pub input_len_size: u32,
    /// Highest guest physical address covered by the snapshot.
    pub ram_size: u64,

    // --- Fuzz target configuration ---
    /// Guest virtual address of the input buffer to mutate via CoW injection.
    pub input_gva: u64,
    /// Maximum byte capacity of the input buffer at `input_gva`.
    pub input_max_len: u64,
    /// Optional guest virtual address of a length variable updated alongside `input_gva` (`0` = unused).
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
    /// Guest `CR8` (task priority). Valid with `SNAP_FLAG_FULL_CPU`.
    pub cr8: u8,
    pub _cpl_pad: [u8; 6],
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub sfmask: u64,
    pub kernel_gs_base: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    // The next three fields use what was alignment padding in version 1.
    // All are valid only with `SNAP_FLAG_FULL_CPU`.
    pub xcr0: u64,
    pub tsc: u64,
    pub tsc_aux: u64,
    /// Byte offset of the extra section: `records` about the guest, right after the seed.
    /// Older files hold 0 in both fields.
    pub extra_offset: u64,
    pub extra_len: u64,
    pub _reserved1: u64,

    // --- Floating-point / SSE / AVX state (64-byte aligned, 4096 bytes) ---
    pub xsave: XSaveArea,
}

const _: () = {
    assert!(align_of::<StaticSnapshotHeader>() == 64);
    assert!(size_of::<StaticRamRegion>() == 24);
    // Version 1 files depend on these offsets.
    assert!(offset_of!(StaticSnapshotHeader, sysenter_eip) == 520);
    assert!(offset_of!(StaticSnapshotHeader, xsave) == 576);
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
    /// - `XSETBV`, `INVD`, `WBINVD`, `RDPMC`, `MONITOR`, `MWAIT`, and `DR0..DR3`
    ///   intercepted, because they reach hardware state the VMCB does not switch.
    /// - `CR8` virtualized, and physical interrupts exit so a watchdog can stop
    ///   a guest that never exits on its own.
    /// - `RFLAGS.IF` keeps its captured value. With `V_INTR_MASKING`, it only gates
    ///   virtual interrupts, and the fuzzer never raises one.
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
        vmcb.control.intercept_dr_read = 0x000F;
        vmcb.control.intercept_dr_write = 0x000F;
        vmcb.control.intercept_exceptions = intercept_exception::DE
            | intercept_exception::BP
            | intercept_exception::OF
            | intercept_exception::UD
            | intercept_exception::DF
            | intercept_exception::SS
            | intercept_exception::GP
            | intercept_exception::PF;

        vmcb.control.intercept_misc1 = intercept1::INTR
            | intercept1::NMI
            | intercept1::RDPMC
            | intercept1::INVD
            | intercept1::CPUID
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
            | intercept2::SKINIT
            | intercept2::WBINVD
            | intercept2::MONITOR
            | intercept2::MWAIT
            | intercept2::MWAIT_ARMED
            | intercept2::XSETBV;
        vmcb.control.v_intr_ctrl = v_intr::INTR_MASKING | (self.cr8 as u64 & v_intr::TPR_MASK);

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
        // DR0..DR3 stay intercepted and unloaded, so disarm their breakpoints.
        vmcb.save.dr7 = (self.dr7 & !0xFF) | 0x400;

        vmcb.save.rax = self.rax;
        vmcb.save.rsp = self.rsp;
        vmcb.save.rip = self.rip;
        // Bit 1 always reads as 1.
        vmcb.save.rflags = self.rflags | 0x2;

        vmcb.save.star = self.star;
        vmcb.save.lstar = self.lstar;
        vmcb.save.cstar = self.cstar;
        vmcb.save.sfmask = self.sfmask;
        vmcb.save.kernel_gs_base = self.kernel_gs_base;
        vmcb.save.sysenter_cs = self.sysenter_cs;
        vmcb.save.sysenter_esp = self.sysenter_esp;
        vmcb.save.sysenter_eip = self.sysenter_eip;
    }

    /// Byte length of everything before the region data, or `None` if it overflows.
    pub fn prefix_size(&self) -> Option<u64> {
        (size_of::<StaticSnapshotHeader>() as u64)
            .checked_add(self.region_count as u64 * size_of::<StaticRamRegion>() as u64)?
            .checked_add(self.seed_len)?
            .checked_next_multiple_of(EXTRA_ALIGN)?
            .checked_add(self.extra_len)?
            .checked_next_multiple_of(4096)
    }

    /// Byte length of the guest's input length variable.
    pub fn input_len_bytes(&self) -> usize {
        if self.input_len_size == 4 { 4 } else { 8 }
    }

    /// Return the `CR4` and `EFER` bits that the CPU described by `cpuid` does not
    /// support. `VMRUN` rejects a guest that sets any of them.
    pub fn unsupported_control_bits(&self, cpuid: impl Fn(u32) -> CpuidResult) -> (u64, u64) {
        let [l1, l7, ext1, ext8, ext21] =
            [1, 7, 0x8000_0001, 0x8000_0008, 0x8000_0021].map(cpuid);
        // Control register bit `to` exists if CPUID register `reg` has bit `from`.
        let bit = |to: u32, reg: u32, from: u32| ((reg >> from & 1) as u64) << to;

        // Every CPU with AMD-V and nested paging has the first 11 features.
        let cr4 = 0x7FF
            | bit(11, l7.ecx, 2) // UMIP
            | bit(12, l7.ecx, 16) // LA57
            | bit(16, l7.ebx, 0) // FSGSBASE
            | bit(17, l1.ecx, 17) // PCIDE
            | bit(18, l1.ecx, 26) // OSXSAVE
            | bit(20, l7.ebx, 7) // SMEP
            | bit(21, l7.ebx, 20) // SMAP
            | bit(22, l7.ecx, 3) // PKE
            | bit(23, l7.ecx, 7); // CET
        let efer = efer_bits::SCE
            | efer_bits::LME
            | efer_bits::LMA
            | efer_bits::NXE
            | efer_bits::SVME
            | bit(13, !ext8.ebx, 20) // LMSLE: CPUID reports its absence
            | bit(14, ext1.edx, 25) // FFXSR
            | bit(15, ext1.ecx, 17) // TCE
            | bit(17, ext8.ebx, 8) // MCOMMIT
            | bit(18, ext8.ebx, 13) // INTWB
            | bit(20, ext21.eax, 7) // UAIE
            | bit(21, ext21.eax, 8); // AIBRSE
        (self.cr4 & !cr4, self.efer & !efer)
    }
}

/// Make a captured image safe to load with `XRSTOR64` or `FXRSTOR64`.
///
/// Both raise `#GP` in the host if the image holds state the CPU does not expect:
/// a component outside `xcr0`, the compacted format, or an unknown `MXCSR` bit.
pub fn sanitize_xsave(area: &mut XSaveArea, xcr0: u64, mxcsr_mask: u32) {
    let data = &mut area.data;
    for (byte, mask) in data[24..28].iter_mut().zip(mxcsr_mask.to_le_bytes()) {
        *byte &= mask;
    }
    for (byte, mask) in data[512..520].iter_mut().zip(xcr0.to_le_bytes()) {
        *byte &= mask;
    }
    // `xcomp_bv` and the reserved rest of the 64-byte XSAVE header.
    data[520..576].fill(0);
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
    /// The region starts before the previous one ends.
    UnorderedRegion { index: usize },
    InvalidSeedBounds,
    InvalidExtraSection,
    InvalidInputLenSize(u32),
}

/// Check the guest addresses of region `index`. Returns the region's end, which the
/// next call takes as `previous_end`.
fn check_guest_range(
    index: usize,
    gpa: u64,
    size: u64,
    previous_end: u64,
) -> Result<u64, StaticSnapshotError> {
    if (gpa & 0xFFF) != 0 || (size & 0xFFF) != 0 || size == 0 {
        return Err(StaticSnapshotError::UnalignedRegion { index });
    }
    if gpa < previous_end {
        return Err(StaticSnapshotError::UnorderedRegion { index });
    }
    gpa.checked_add(size)
        .filter(|&end| end <= MAX_GUEST_PA)
        .ok_or(StaticSnapshotError::InvalidRegionBounds { index })
}

/// Zero-copy, validated `no_std` view over a `.bhs` static snapshot in memory
/// (for example, directly over the bootloader ramdisk buffer).
#[derive(Clone, Copy)]
pub struct StaticSnapshotView<'a> {
    bytes: &'a [u8],
    header: StaticSnapshotHeader,
    region_table_offset: usize,
    region_count: usize,
    extra: Records<'a>,
}

impl<'a> StaticSnapshotView<'a> {
    /// Parse and validate a `.bhs` static snapshot byte slice without heap allocation.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, StaticSnapshotError> {
        Self::parse_prefix(bytes, bytes.len() as u64)
    }

    /// Parse a snapshot of `file_len` bytes from a slice that holds at least its
    /// header, region table, and seed. Callers that keep region data elsewhere
    /// must use `StaticRamRegion::data_offset` instead of `region_bytes`.
    pub fn parse_prefix(bytes: &'a [u8], file_len: u64) -> Result<Self, StaticSnapshotError> {
        let hdr_size = size_of::<StaticSnapshotHeader>();
        if bytes.len() < hdr_size {
            return Err(StaticSnapshotError::BufferTooSmall);
        }

        // Read header safely without requiring 64-byte alignment on the input slice.
        let header = unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const StaticSnapshotHeader) };
        if header.magic != STATIC_SNAPSHOT_MAGIC {
            return Err(StaticSnapshotError::InvalidMagic);
        }
        if !(STATIC_SNAPSHOT_MIN_VERSION..=STATIC_SNAPSHOT_VERSION).contains(&header.version) {
            return Err(StaticSnapshotError::UnsupportedVersion(header.version));
        }
        if !matches!(header.input_len_size, 0 | 4 | 8) {
            return Err(StaticSnapshotError::InvalidInputLenSize(header.input_len_size));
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
        let mut previous_end = 0;
        for idx in 0..region_count {
            let reg = Self::read_region_unchecked(bytes, region_table_offset, idx);
            previous_end = check_guest_range(idx, reg.gpa, reg.size, previous_end)?;
            if reg.is_zero_filled() && header.version >= 2 {
                continue;
            }
            if (reg.data_offset & 0xFFF) != 0 {
                return Err(StaticSnapshotError::UnalignedRegion { index: idx });
            }
            let end = reg
                .data_offset
                .checked_add(reg.size)
                .ok_or(StaticSnapshotError::InvalidRegionBounds { index: idx })?;
            if end > file_len {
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

        let extra = if header.extra_len == 0 {
            Records::default()
        } else {
            usize::try_from(header.extra_offset)
                .ok()
                .zip(usize::try_from(header.extra_len).ok())
                .and_then(|(start, len)| bytes.get(start..start.checked_add(len)?))
                .and_then(|bytes| Records::parse(bytes).ok())
                .ok_or(StaticSnapshotError::InvalidExtraSection)?
        };

        Ok(Self {
            bytes,
            header,
            region_table_offset,
            region_count,
            extra,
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

    /// Stored bytes of region `index`, or `None` for a zero-filled region.
    pub fn region_bytes(&self, index: usize) -> Option<&'a [u8]> {
        let reg = self.region(index)?;
        if reg.is_zero_filled() {
            return None;
        }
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

    /// Facts about the guest from the extra section.
    pub fn extra(&self) -> Records<'a> {
        self.extra
    }

    /// Total guest physical RAM bytes stored in the file across all regions.
    pub fn total_stored_ram_bytes(&self) -> u64 {
        self.sum_region_bytes(false)
    }

    /// Total guest physical RAM bytes described by zero-filled regions.
    pub fn total_zero_ram_bytes(&self) -> u64 {
        self.sum_region_bytes(true)
    }

    fn sum_region_bytes(&self, zero_filled: bool) -> u64 {
        (0..self.region_count)
            .filter_map(|i| self.region(i))
            .filter(|r| r.is_zero_filled() == zero_filled)
            .fold(0u64, |total, r| total.saturating_add(r.size))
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

/// Placement of one RAM region for `write_snapshot_prefix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionLayout {
    pub gpa: u64,
    pub size: u64,
    /// Zero-filled regions occupy no file space.
    pub zero_filled: bool,
}

/// Byte length of the header, region table, seed, and extra section, rounded up to 4 KiB.
/// Stored region data follows immediately, in region order.
pub fn snapshot_prefix_size(region_count: usize, seed_len: usize, extra_len: usize) -> usize {
    let mut header = StaticSnapshotHeader::new_empty();
    header.region_count = region_count as u32;
    header.seed_len = seed_len as u64;
    header.extra_len = extra_len as u64;
    header.prefix_size().expect("snapshot sizes fit in 64 bits") as usize
}

/// Serialize everything except region data into `out`, which lets a caller
/// stream multi-gigabyte regions to disk. Returns the prefix length.
///
/// `extra` holds valid `records`, or nothing.
pub fn write_snapshot_prefix(
    out: &mut [u8],
    header: &StaticSnapshotHeader,
    seed: &[u8],
    extra: &[u8],
    regions: impl ExactSizeIterator<Item = RegionLayout>,
) -> Result<usize, StaticSnapshotError> {
    let hdr_size = size_of::<StaticSnapshotHeader>();
    let region_count = regions.len();
    let seed_offset = hdr_size + region_count * size_of::<StaticRamRegion>();
    let prefix_len = snapshot_prefix_size(region_count, seed.len(), extra.len());
    let extra_offset = (seed_offset + seed.len()).next_multiple_of(EXTRA_ALIGN as usize);
    if out.len() < prefix_len {
        return Err(StaticSnapshotError::BufferTooSmall);
    }
    out[..prefix_len].fill(0);

    let mut previous_end = 0u64;
    let mut data_cursor = prefix_len as u64;
    for (index, r) in regions.enumerate() {
        previous_end = check_guest_range(index, r.gpa, r.size, previous_end)?;
        let meta = StaticRamRegion {
            gpa: r.gpa,
            size: r.size,
            data_offset: if r.zero_filled {
                ZERO_REGION_OFFSET
            } else {
                data_cursor
            },
        };
        if !r.zero_filled {
            data_cursor += r.size;
        }
        let meta_off = hdr_size + index * size_of::<StaticRamRegion>();
        // SAFETY: `meta_off + size_of::<StaticRamRegion>() <= prefix_len <= out.len()`.
        unsafe {
            core::ptr::write_unaligned(
                out.as_mut_ptr().add(meta_off) as *mut StaticRamRegion,
                meta,
            );
        }
    }

    let mut final_hdr = *header;
    final_hdr.magic = STATIC_SNAPSHOT_MAGIC;
    final_hdr.version = STATIC_SNAPSHOT_VERSION;
    final_hdr.region_count = region_count as u32;
    final_hdr.ram_size = final_hdr.ram_size.max(previous_end);
    final_hdr.seed_offset = if seed.is_empty() { 0 } else { seed_offset as u64 };
    final_hdr.seed_len = seed.len() as u64;
    final_hdr.extra_offset = if extra.is_empty() { 0 } else { extra_offset as u64 };
    final_hdr.extra_len = extra.len() as u64;
    // SAFETY: `hdr_size <= prefix_len <= out.len()`.
    unsafe {
        core::ptr::write_unaligned(out.as_mut_ptr() as *mut StaticSnapshotHeader, final_hdr);
    }
    out[seed_offset..seed_offset + seed.len()].copy_from_slice(seed);
    out[extra_offset..extra_offset + extra.len()].copy_from_slice(extra);
    Ok(prefix_len)
}

/// Serialize a header, seed corpus, and sparse `(gpa, bytes)` guest physical RAM
/// regions into `out` (whose length must be at least `compute_serialized_size`).
pub fn write_static_snapshot(
    out: &mut [u8],
    header: &StaticSnapshotHeader,
    seed: &[u8],
    regions: &[(u64, &[u8])],
) -> Result<usize, StaticSnapshotError> {
    let layout = regions.iter().map(|&(gpa, data)| RegionLayout {
        gpa,
        size: data.len() as u64,
        zero_filled: false,
    });
    let mut cursor = write_snapshot_prefix(out, header, seed, &[], layout)?;
    for &(_, data) in regions {
        let end = cursor + data.len();
        out.get_mut(cursor..end)
            .ok_or(StaticSnapshotError::BufferTooSmall)?
            .copy_from_slice(data);
        cursor = end;
    }
    Ok(cursor)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::svm::records::{RECORDS_MAGIC, RecordKind, write_record};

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
    fn zero_filled_regions_take_no_file_space() {
        let hdr = StaticSnapshotHeader::new_empty();
        let layout = [
            RegionLayout { gpa: 0x1000, size: 4096, zero_filled: false },
            RegionLayout { gpa: 0x2000, size: 0x10_0000, zero_filled: true },
            RegionLayout { gpa: 0x1_0000_0000, size: 4096, zero_filled: false },
        ];
        let mut buf = [0u8; 32768];
        let mut extra = RECORDS_MAGIC.to_vec();
        write_record(|b| extra.extend_from_slice(b), RecordKind::FatalAddresses, b"table");
        let prefix = write_snapshot_prefix(&mut buf, &hdr, b"s", &extra, layout.into_iter()).unwrap();
        let file = &mut buf[..prefix + 8192];
        file[prefix..prefix + 4096].fill(0xAA);
        file[prefix + 4096..].fill(0xBB);

        let view = StaticSnapshotView::parse(&*file).unwrap();
        assert_eq!(view.region_bytes(0).unwrap()[0], 0xAA);
        assert!(view.region(1).unwrap().is_zero_filled());
        assert!(view.region_bytes(1).is_none());
        assert_eq!(view.region_bytes(2).unwrap()[0], 0xBB);
        assert_eq!(view.total_stored_ram_bytes(), 8192);
        assert_eq!(view.total_zero_ram_bytes(), 0x10_0000);
        assert_eq!(view.header().ram_size, 0x1_0000_1000);
        assert_eq!(view.seed_bytes(), b"s");
        assert_eq!(view.extra().get(RecordKind::FatalAddresses), Some(b"table".as_slice()));
        assert_eq!(view.header().prefix_size(), Some(prefix as u64));
        let mut damaged = [0u8; 32768];
        damaged[..file.len()].copy_from_slice(file);
        damaged[view.header().extra_offset as usize] = 0;
        assert_eq!(
            StaticSnapshotView::parse(&damaged).err(),
            Some(StaticSnapshotError::InvalidExtraSection)
        );

        // Reject versions newer than this parser understands.
        let mut v3 = [0u8; 32768];
        v3.copy_from_slice(&buf);
        v3[8] = 3;
        assert_eq!(
            StaticSnapshotView::parse(&v3).err(),
            Some(StaticSnapshotError::UnsupportedVersion(3))
        );
    }

    #[test]
    fn rejects_corrupt_magic_and_bad_regions() {
        let bad = [0u8; 8192];
        assert_eq!(
            StaticSnapshotView::parse(&bad).err(),
            Some(StaticSnapshotError::InvalidMagic)
        );

        let hdr = StaticSnapshotHeader::new_empty();
        let pages = [0u8; 8192];
        let regions: [(u64, &[u8]); 2] = [(0x1000, &pages), (0x3000, &pages)];
        let mut good = [0u8; 32768];
        let len = write_static_snapshot(&mut good, &hdr, &[], &regions).unwrap();
        // Parse the image after replacing word `field` of the second region.
        let parse_with = |version: u8, field: usize, value: u64| {
            let mut image = good;
            image[8] = version;
            let at = size_of::<StaticSnapshotHeader>() + size_of::<StaticRamRegion>() + field * 8;
            image[at..at + 8].copy_from_slice(&value.to_le_bytes());
            StaticSnapshotView::parse(&image[..len]).err()
        };
        let top = 1u64 << 48;
        assert_eq!(parse_with(1, 0, 0x3000), None);
        assert_eq!(parse_with(2, 0, top - 8192), None);
        let unordered = Some(StaticSnapshotError::UnorderedRegion { index: 1 });
        assert_eq!(parse_with(2, 0, 0x2000), unordered); // overlaps the first region
        assert_eq!(parse_with(2, 0, 0), unordered);
        let bounds = Some(StaticSnapshotError::InvalidRegionBounds { index: 1 });
        assert_eq!(parse_with(2, 0, top - 4096), bounds);
        assert_eq!(parse_with(2, 0, top), bounds);
        assert_eq!(parse_with(2, 0, !0xFFF), bounds);
        let unaligned = Some(StaticSnapshotError::UnalignedRegion { index: 1 });
        assert_eq!(parse_with(2, 2, 0x2008), unaligned);
        assert_eq!(parse_with(1, 2, 0x2008), unaligned);

        // The writer refuses what the parser would reject.
        let swapped = [regions[1], regions[0]];
        assert_eq!(
            write_static_snapshot(&mut [0u8; 32768], &hdr, &[], &swapped).err(),
            unordered
        );
    }

    #[test]
    fn input_length_size_defaults_to_eight_bytes() {
        let page = [0u8; 4096];
        let parse_size = |size: u32| {
            let mut hdr = StaticSnapshotHeader::new_empty();
            hdr.input_len_size = size;
            let mut image = [0u8; 16384];
            let len = write_static_snapshot(&mut image, &hdr, &[], &[(0, &page)]).unwrap();
            StaticSnapshotView::parse(&image[..len]).map(|v| v.header().input_len_bytes())
        };
        assert_eq!(parse_size(0), Ok(8));
        assert_eq!(parse_size(4), Ok(4));
        assert_eq!(parse_size(8), Ok(8));
        assert_eq!(parse_size(2), Err(StaticSnapshotError::InvalidInputLenSize(2)));
    }

    #[test]
    fn sanitized_xsave_keeps_only_loadable_state() {
        let mut area = XSaveArea { data: [0xFF; 4096] };
        sanitize_xsave(&mut area, 0x207, 0x0002_FFFF);
        assert_eq!(area.data[24..28], 0x0002_FFFFu32.to_le_bytes());
        assert_eq!(area.data[512..520], 0x207u64.to_le_bytes());
        assert_eq!(area.data[520..576], [0; 56]);
        // Register contents stay as captured.
        assert!(area.data[160..416].iter().chain(&area.data[576..]).all(|&b| b == 0xFF));
    }

    #[test]
    fn control_bits_need_cpu_features() {
        let none = |_| CpuidResult { eax: 0, ebx: 0, ecx: 0, edx: 0 };
        let mut hdr = StaticSnapshotHeader::new_empty();
        hdr.cr4 = 0x6F0;
        hdr.efer = 0xD01;
        assert_eq!(hdr.unsupported_control_bits(none), (0, 0));
        hdr.cr4 |= 1 << 22 | 1 << 13; // PKE, and VMXE, which no AMD CPU has
        hdr.efer |= 1 << 21; // automatic IBRS
        assert_eq!(hdr.unsupported_control_bits(none), (1 << 22 | 1 << 13, 1 << 21));
        let newer = |leaf| CpuidResult {
            eax: if leaf == 0x8000_0021 { 1 << 8 } else { 0 },
            ebx: 0,
            ecx: if leaf == 7 { 1 << 3 } else { 0 },
            edx: 0,
        };
        assert_eq!(hdr.unsupported_control_bits(newer), (1 << 13, 0));
    }

    #[test]
    fn guest_keeps_its_interrupt_flag() {
        let mut vmcb: Vmcb = unsafe { core::mem::zeroed() };
        let mut hdr = StaticSnapshotHeader::new_empty();
        let zero = PhysAddr::zero();
        for (captured, loaded) in [(0x246, 0x246), (0x46, 0x46), (0, 2)] {
            hdr.rflags = captured;
            hdr.populate_fuzz_vmcb(&mut vmcb, 1, zero, zero, zero);
            assert_eq!(vmcb.save.rflags, loaded);
            // These two keep physical interrupts away from a guest with IF set.
            assert_ne!(vmcb.control.intercept_misc1 & intercept1::INTR, 0);
            assert_ne!(vmcb.control.v_intr_ctrl & v_intr::INTR_MASKING, 0);
        }
    }
}
