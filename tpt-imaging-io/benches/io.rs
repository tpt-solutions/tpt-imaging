//! Criterion benchmarks for NIfTI reading and writing.
//!
//! Run with `cargo bench -p tpt-imaging-io`. Build only with
//! `cargo bench -p tpt-imaging-io --no-run`.

use std::hint::black_box;
use std::path::PathBuf;

use criterion::{criterion_group, criterion_main, Criterion};
use tpt_imaging_core::{Coords, Image};
use tpt_imaging_io::{read_image, write_image, DataType};

fn volume(n: usize) -> Image<f32> {
    let shape = [n, n, n];
    let data: Vec<f32> = Coords::new(&shape)
        .map(|i| (i[0] + 2 * i[1] + 3 * i[2]) as f32 * 0.001)
        .collect();
    Image::from_vec(&shape, data).expect("shape matches data")
}

fn bench_nifti_round_trip(c: &mut Criterion) {
    let img = volume(128);
    let path: PathBuf = std::env::temp_dir().join(format!("tpt-bench-{}.nii", std::process::id()));
    let mut group = c.benchmark_group("nifti");
    group.sample_size(10);
    group.bench_function("round_trip_128^3_f32", |b| {
        b.iter(|| {
            write_image(&path, black_box(&img), DataType::F32).unwrap();
            let back: Image<f32> = read_image(&path).unwrap();
            black_box(back)
        });
    });
    group.finish();
    let _ = std::fs::remove_file(&path);
}

criterion_group!(benches, bench_nifti_round_trip);
criterion_main!(benches);
