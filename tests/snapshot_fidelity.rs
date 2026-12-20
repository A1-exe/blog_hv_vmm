//! Host-only checks. No guest execution or writes to snapshot files.
use hypervisor::svm::static_snapshot::{
    StaticSnapshotHeader, StaticSnapshotView, compute_serialized_size, write_static_snapshot,
};
use std::{io::Read, mem::offset_of, path::Path};

fn round_trip(original: &[u8]) {
    let before = StaticSnapshotView::parse(original).unwrap();
    // The file omits the bytes of zero-filled regions.
    let contents: Vec<_> = (0..before.region_count())
        .map(|i| {
            let region = before.region(i).unwrap();
            let bytes = match before.region_bytes(i) {
                Some(bytes) => bytes.to_vec(),
                None => vec![0; region.size as usize],
            };
            (region.gpa, bytes)
        })
        .collect();
    let regions: Vec<_> = contents
        .iter()
        .map(|(gpa, bytes)| (*gpa, bytes.as_slice()))
        .collect();
    let sizes: Vec<_> = regions
        .iter()
        .map(|(_, bytes)| bytes.len() as u64)
        .collect();
    let seed = before.seed_bytes();
    let mut encoded = vec![0; compute_serialized_size(&sizes, seed.len())];
    let written = write_static_snapshot(&mut encoded, before.header(), seed, &regions).unwrap();
    assert_eq!(written, encoded.len());
    let after = StaticSnapshotView::parse(&encoded).unwrap();

    // Ignore file offsets and the alignment gap before XSAVE.
    let cpu = offset_of!(StaticSnapshotHeader, regs);
    let cpu_end = offset_of!(StaticSnapshotHeader, sysenter_eip) + size_of::<u64>();
    assert!(
        original[cpu..cpu_end] == encoded[cpu..cpu_end],
        "CPU state changed"
    );
    assert!(
        before.header().xsave.data == after.header().xsave.data,
        "XSAVE changed"
    );
    assert_eq!(before.header().flags, after.header().flags);
    assert_eq!(before.header().ram_size, after.header().ram_size);
    assert!(seed == after.seed_bytes(), "embedded data changed");
    assert_eq!(regions.len(), after.region_count());
    for (i, (gpa, bytes)) in regions.iter().enumerate() {
        assert_eq!(*gpa, after.region(i).unwrap().gpa);
        assert!(
            *bytes == after.region_bytes(i).unwrap(),
            "RAM region {i} changed"
        );
    }
}

#[test]
fn fixed_sparse_image() {
    let mut header = StaticSnapshotHeader::new_empty();
    header.rip = 0x1234;
    header.regs.r12 = 0x4567;
    header.xsave.data[160] = 0xab;
    let mut image = vec![0; compute_serialized_size(&[4096, 8192], 5)];
    let regions = [(0x1000, &[0x55; 4096][..]), (0x9000, &[0xaa; 8192][..])];
    write_static_snapshot(&mut image, &header, b"fixed", &regions).unwrap();
    round_trip(&image);
    assert!(StaticSnapshotView::parse(&image[..image.len() - 1]).is_err());
}

#[test]
#[ignore = "requires local Linux and Windows snapshots"]
fn local_kernel_images() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../snapshots");
    for (name, ring) in [
        ("ubuntu_target.bhs", 3),
        ("linux_kernel_target.bhs", 0),
        ("win11_user_target.bhs", 3),
        ("win11_kernel_target.bhs", 0),
    ] {
        eprintln!("Checking {name}");
        let image = std::fs::read(dir.join(name)).unwrap();
        let view = StaticSnapshotView::parse(&image).unwrap();
        assert_eq!(view.header().version, 2, "recapture {name}");
        assert_eq!(view.header().cpl, ring);
        assert!(view.region_count() > 0);
        round_trip(&image);
    }
}

#[test]
#[ignore = "requires local snapshots"]
fn every_local_snapshot_parses() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../snapshots");
    let mut checked = 0;
    for entry in dir.read_dir().unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "bhs") {
            continue;
        }
        eprintln!("Checking {}", path.display());
        let file = std::fs::File::open(&path).unwrap();
        let len = file.metadata().unwrap().len();
        // A full capture may exceed RAM, but the parser needs only its first part.
        let mut prefix = Vec::new();
        file.take(4 << 20).read_to_end(&mut prefix).unwrap();
        StaticSnapshotView::parse_prefix(&prefix, len).unwrap();
        checked += 1;
    }
    assert!(checked > 0);
}
