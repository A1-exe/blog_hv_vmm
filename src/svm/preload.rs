//! Hand-off format between `snapshot-loader.efi` and the fuzzing OS.
//!
//! The bootloader passes one ramdisk that must sit in a single physical run and
//! in a single FAT32 file (4 GiB at most). `snapshot-loader.efi` avoids both
//! limits: it reads a raw `.bhs` image from a disk or GPT partition into several
//! physical chunks, records them in a manifest, and marks both with the UEFI
//! memory types below. Those types survive into the kernel's memory map, which
//! keeps the frames out of the allocator and lets the kernel find the manifest.

/// UEFI memory type (OS-loader range) of snapshot data chunks.
pub const PRELOAD_DATA_TYPE: u32 = 0x8B48_5601;
/// UEFI memory type of the manifest.
pub const PRELOAD_MANIFEST_TYPE: u32 = 0x8B48_5602;
pub const PRELOAD_MAGIC: u64 = u64::from_le_bytes(*b"BHSCHUNK");
/// 4 KiB pages the manifest occupies.
pub const PRELOAD_MANIFEST_PAGES: usize = 16;
pub const MAX_PRELOAD_CHUNKS: usize = 2727;

/// Bytes `[file_offset, file_offset + len)` of the image at physical `hpa`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PreloadChunk {
    pub file_offset: u64,
    pub hpa: u64,
    pub len: u64,
}

/// Chunks in ascending file order without gaps.
#[repr(C)]
pub struct PreloadManifest {
    pub magic: u64,
    pub total_len: u64,
    pub chunk_count: u64,
    /// Physical address and length of the run configuration. A length of 0 means none.
    pub config_hpa: u64,
    pub config_len: u64,
    /// IPv4 address that this computer got for a network boot, or zero.
    pub own_address: [u8; 4],
    pub _reserved: [u8; 4],
    pub chunks: [PreloadChunk; MAX_PRELOAD_CHUNKS],
}

const _: () = assert!(size_of::<PreloadManifest>() <= PRELOAD_MANIFEST_PAGES * 4096);

impl PreloadManifest {
    pub fn chunks(&self) -> &[PreloadChunk] {
        &self.chunks[..(self.chunk_count as usize).min(MAX_PRELOAD_CHUNKS)]
    }

    /// Append a chunk. Returns `false` when the table is full.
    pub fn push(&mut self, hpa: u64, len: u64) -> bool {
        let i = self.chunk_count as usize;
        if i >= MAX_PRELOAD_CHUNKS {
            return false;
        }
        self.chunks[i] = PreloadChunk {
            file_offset: self.total_len,
            hpa,
            len,
        };
        self.chunk_count += 1;
        self.total_len += len;
        true
    }

    /// Physical address of image byte `offset` and the bytes that follow it
    /// in the same chunk.
    pub fn locate(&self, offset: u64) -> Option<(u64, u64)> {
        let chunks = self.chunks();
        let i = chunks
            .partition_point(|c| c.file_offset <= offset)
            .checked_sub(1)?;
        let within = offset - chunks[i].file_offset;
        (within < chunks[i].len).then(|| (chunks[i].hpa + within, chunks[i].len - within))
    }
}

/// Marks where `snapshot-loader.efi` keeps the address of its web server. The address
/// follows, filled up with zeros. No address means a boot from a disk.
pub const NETBOOT_SERVER_MARKER: &[u8; 16] = b"BLOGHV-WEBSERVER";
pub const NETBOOT_SERVER_LEN: usize = 64;
/// File on the web server that lists the others. Each line names one file, its size, and
/// its SHA-256 checksum: first the boot disk, and then the snapshot.
pub const NETBOOT_LIST: &str = "files.txt";

/// A file of a network boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetbootFile<'a> {
    pub name: &'a str,
    pub len: u64,
    pub sha256: [u8; 32],
}

impl<'a> NetbootFile<'a> {
    fn parse(line: &'a str) -> Option<Self> {
        let mut fields = line.split_ascii_whitespace();
        let (name, len, hex) = (fields.next()?, fields.next()?.parse().ok()?, fields.next()?);
        if len == 0 || len % 4096 != 0 || hex.len() != 64 || !hex.is_ascii() {
            return None;
        }
        let mut sha256 = [0; 32];
        for (i, byte) in sha256.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
        }
        fields.next().is_none().then_some(Self { name, len, sha256 })
    }

    /// Read the boot disk and the snapshot from the server's list.
    pub fn parse_list(text: &'a [u8]) -> Option<(Self, Self)> {
        let mut lines = core::str::from_utf8(text).ok()?.lines();
        Some((Self::parse(lines.next()?)?, Self::parse(lines.next()?)?))
    }
}

impl core::fmt::Display for NetbootFile<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {} ", self.name, self.len)?;
        self.sha256.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use super::*;

    #[test]
    fn netboot_lists_survive_a_round_trip() {
        let file = |name, len| NetbootFile { name, len, sha256: [0xA5; 32] };
        let (disk, snapshot) = (file("boot.img", 4096), file("snapshot.bhs", 8192));
        let text = alloc::format!("{disk}\n{snapshot}\n");
        assert_eq!(NetbootFile::parse_list(text.as_bytes()), Some((disk, snapshot)));
        for bad in [
            "".into(),
            alloc::format!("{disk}\n"),
            text.replace("4096", "4095"),
            text.replace("8192", "0"),
            text.replace("a5a5\n", "a5\n"),
            text.replace("a5", "x5"),
        ] {
            assert_eq!(NetbootFile::parse_list(bad.as_bytes()), None, "{bad}");
        }
    }

    #[test]
    fn locates_offsets_across_chunks() {
        let mut m = PreloadManifest {
            magic: PRELOAD_MAGIC,
            total_len: 0,
            chunk_count: 0,
            config_hpa: 0,
            config_len: 0,
            own_address: [0; 4],
            _reserved: [0; 4],
            chunks: [PreloadChunk { file_offset: 0, hpa: 0, len: 0 }; MAX_PRELOAD_CHUNKS],
        };
        assert_eq!(m.locate(0), None);
        assert!(m.push(0x10_0000, 0x2000));
        assert!(m.push(0x1_0000_0000, 0x1000));
        assert_eq!(m.locate(0), Some((0x10_0000, 0x2000)));
        assert_eq!(m.locate(0x1FFF), Some((0x10_1FFF, 1)));
        assert_eq!(m.locate(0x2000), Some((0x1_0000_0000, 0x1000)));
        assert_eq!(m.locate(0x3000), None);
        assert_eq!(m.total_len, 0x3000);
    }
}
