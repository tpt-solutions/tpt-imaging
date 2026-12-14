//! Streaming round trip on a volume far larger than a slab.
//!
//! Ignored by default: it writes and reads a 4 GiB NIfTI file under `test-data/large/`
//! (git-ignored), which takes minutes. Run it in release mode:
//!
//! ```text
//! cargo test --release -p tpt-imaging-io --test streaming_large -- --ignored --nocapture
//! ```
//!
//! The test never holds the whole volume: it writes 16 slices at a time and reads them
//! back the same way, and checks a running checksum of the values. To check the memory
//! budget, measure the peak working set of the test process (see the scripts note in
//! `docs/test-data.md`); the test itself does not measure memory.

use std::fs;
use std::path::PathBuf;

use tpt_imaging_core::{Geometry, Image};
use tpt_imaging_io::{DataType, NiftiWriter, SlabReader};

/// 1024 x 1024 x 2048 unsigned 16-bit voxels: 4 GiB of data.
const SHAPE: [usize; 3] = [1024, 1024, 2048];
/// Slices per slab: 16 x 1024 x 1024 x 2 bytes, 32 MiB per slab.
const SLAB: usize = 16;

/// A deterministic pattern that varies along every axis.
fn value(x: usize, y: usize, z: usize) -> u16 {
    ((x * 31 + y * 17 + z * 7) % 65_536) as u16
}

fn large_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test-data/large")
}

#[test]
#[ignore = "writes 4 GiB; run with --ignored in release mode"]
fn four_gib_volume_streams_out_and_back() {
    let dir = large_dir();
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stream_4gib.nii");
    let geometry = Geometry::identity(3).unwrap();

    let mut written_sum: u64 = 0;
    {
        let mut writer = NiftiWriter::create(&path, &SHAPE, &geometry, DataType::U16).unwrap();
        for z0 in (0..SHAPE[2]).step_by(SLAB) {
            let k = SLAB.min(SHAPE[2] - z0);
            let mut data = Vec::with_capacity(SHAPE[0] * SHAPE[1] * k);
            for zl in 0..k {
                for y in 0..SHAPE[1] {
                    for x in 0..SHAPE[0] {
                        let v = value(x, y, z0 + zl);
                        written_sum += u64::from(v);
                        data.push(v);
                    }
                }
            }
            let slab = Image::from_vec(&[SHAPE[0], SHAPE[1], k], data).unwrap();
            writer.write_slab(&slab).unwrap();
        }
        writer.finish().unwrap();
    }
    let on_disk = fs::metadata(&path).unwrap().len();
    assert!(on_disk >= (SHAPE.iter().product::<usize>() * 2) as u64);

    let mut reader = SlabReader::open(&path).unwrap();
    assert_eq!(reader.shape(), &SHAPE[..]);
    let mut read_sum: u64 = 0;
    for z0 in (0..SHAPE[2]).step_by(SLAB) {
        let k = SLAB.min(SHAPE[2] - z0);
        let slab: Image<u16> = reader.read_slab(z0, k).unwrap();
        read_sum += slab.data().iter().map(|&v| u64::from(v)).sum::<u64>();
    }
    assert_eq!(
        read_sum, written_sum,
        "checksums differ after the round trip"
    );

    // Spot checks at the corners and at the last slice.
    for &(x, y, z) in &[(0, 0, 0), (1023, 1023, 2047), (500, 7, 1234)] {
        let slab: Image<u16> = reader.read_slab(z, 1).unwrap();
        assert_eq!(
            slab.get(&[x, y, 0]).unwrap(),
            value(x, y, z),
            "at ({x}, {y}, {z})"
        );
    }
    drop(reader);
    fs::remove_file(&path).ok();
}
