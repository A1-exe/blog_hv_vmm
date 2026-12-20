//! Typed records that the host tools pass to the fuzzing OS.
//!
//! Two places hold them. `run.cfg` on the boot volume has the instructions for one run:
//! `qemu-fuzz` and `mk-fuzz-disk` write it, and `snapshot-loader.efi` passes it on.
//! Without that file, the fuzzing OS mutates the snapshot's own seed. The extra section
//! of a snapshot holds facts about the captured guest.
//!
//! `RECORDS_MAGIC` comes first. Records follow, each with a 4-byte kind, a 4-byte length,
//! and the data, padded with zeros to a multiple of 8 bytes. All numbers are
//! little-endian.

pub const RECORDS_MAGIC: [u8; 8] = *b"BLOGREC1";
/// Name of the run configuration on the boot volume.
pub const RUN_CONFIG_FILE: &str = "run.cfg";
/// Largest run configuration that `snapshot-loader.efi` accepts.
pub const RUN_CONFIG_MAX: usize = 64 * 1024 * 1024;

/// Meaning of a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RecordKind {
    /// Run this input exactly, without mutation, instead of fuzzing.
    ReplayInput = 1,
    /// How often to run `ReplayInput`, as a `u32`.
    ReplayRuns = 2,
    /// Snapshot: a `FatalAddress` table.
    FatalAddresses = 3,
    /// Run configuration or snapshot: hand exceptions to the guest OS. No data.
    PassExceptions = 4,
    /// Snapshot: address and size of a text buffer, as two `u64`. The guest fills it with
    /// a zero-terminated report before it gives up.
    ReportBuffer = 5,
    /// Snapshot: a program or driver in the guest. Its address in guest memory as a `u64`,
    /// then its file with symbols.
    Module = 6,
    /// Snapshot: address and size of the target's coverage map, as two `u64`.
    CoverageMap = 7,
    /// Run configuration: an input to start from, instead of the snapshot's seed.
    Seed = 8,
    /// Run configuration: a byte string that the input format uses.
    Token = 9,
    /// Run configuration: ignore the snapshot's coverage map. No data.
    NoCoverage = 10,
    /// Run configuration: where to send reports, as `net::uplink::Addresses`.
    Network = 11,
    /// Run configuration: name of the snapshot, for those reports.
    SnapshotName = 12,
}

impl RecordKind {
    fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            1 => Self::ReplayInput,
            2 => Self::ReplayRuns,
            3 => Self::FatalAddresses,
            4 => Self::PassExceptions,
            5 => Self::ReportBuffer,
            6 => Self::Module,
            7 => Self::CoverageMap,
            8 => Self::Seed,
            9 => Self::Token,
            10 => Self::NoCoverage,
            11 => Self::Network,
            12 => Self::SnapshotName,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordsError {
    InvalidMagic,
    /// A record of this kind came from a newer tool.
    UnknownKind(u32),
    Truncated,
}

/// View of valid records.
#[derive(Debug, Clone, Copy, Default)]
pub struct Records<'a> {
    records: &'a [u8],
}

impl<'a> Records<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, RecordsError> {
        let records = bytes
            .strip_prefix(&RECORDS_MAGIC)
            .ok_or(RecordsError::InvalidMagic)?;
        let mut rest = records;
        while !rest.is_empty() {
            (_, rest) = split_record(rest)?;
        }
        Ok(Self { records })
    }

    /// Data of every record of `kind`, in file order.
    pub fn all(&self, kind: RecordKind) -> impl Iterator<Item = &'a [u8]> + use<'a> {
        let mut rest = self.records;
        core::iter::from_fn(move || {
            let (record, next) = split_record(rest).ok()?;
            rest = next;
            Some(record)
        })
        .filter(move |(k, _)| *k == kind)
        .map(|(_, data)| data)
    }

    pub fn get(&self, kind: RecordKind) -> Option<&'a [u8]> {
        self.all(kind).next()
    }

    pub fn get_u32(&self, kind: RecordKind) -> Option<u32> {
        Some(u32::from_le_bytes(self.get(kind)?.try_into().ok()?))
    }
}

/// Split off the first record. An empty slice counts as truncated.
fn split_record(bytes: &[u8]) -> Result<((RecordKind, &[u8]), &[u8]), RecordsError> {
    let (head, rest) = bytes
        .split_first_chunk::<8>()
        .ok_or(RecordsError::Truncated)?;
    let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    let kind = RecordKind::from_raw(word(0)).ok_or(RecordsError::UnknownKind(word(0)))?;
    let len = word(4) as usize;
    let padded = len.next_multiple_of(8);
    if rest.len() < padded {
        return Err(RecordsError::Truncated);
    }
    Ok(((kind, &rest[..len]), &rest[padded..]))
}

/// Append one record through `write`. The caller writes `RECORDS_MAGIC` first.
pub fn write_record(mut write: impl FnMut(&[u8]), kind: RecordKind, data: &[u8]) {
    write(&(kind as u32).to_le_bytes());
    write(&(data.len() as u32).to_le_bytes());
    write(data);
    write(&[0; 8][..data.len().next_multiple_of(8) - data.len()]);
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec::Vec;

    use super::*;

    fn sample() -> Vec<u8> {
        let mut file = RECORDS_MAGIC.to_vec();
        let mut add = |kind, data: &[u8]| {
            write_record(|bytes| file.extend_from_slice(bytes), kind, data);
        };
        add(RecordKind::ReplayInput, b"nine byte");
        add(RecordKind::ReplayRuns, &5u32.to_le_bytes());
        add(RecordKind::ReplayInput, b"");
        file
    }

    #[test]
    fn records_survive_a_round_trip() {
        let file = sample();
        let records = Records::parse(&file).unwrap();
        assert_eq!(records.get_u32(RecordKind::ReplayRuns), Some(5));
        let inputs: Vec<_> = records.all(RecordKind::ReplayInput).collect();
        assert_eq!(inputs, [b"nine byte".as_slice(), b""]);
        assert_eq!(Records::default().get(RecordKind::ReplayInput), None);
    }

    #[test]
    fn rejects_damaged_files() {
        let file = sample();
        assert_eq!(Records::parse(b"other").unwrap_err(), RecordsError::InvalidMagic);
        // Only a cut between two records leaves a valid, shorter file.
        for cut in 8..file.len() {
            let valid = matches!(cut, 8 | 32 | 48);
            assert_eq!(Records::parse(&file[..cut]).is_ok(), valid, "cut at {cut}");
        }
        let mut unknown = file;
        unknown[8] = 0xEE;
        assert_eq!(Records::parse(&unknown).unwrap_err(), RecordsError::UnknownKind(0xEE));
    }
}
