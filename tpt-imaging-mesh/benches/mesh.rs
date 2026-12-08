//! Criterion benchmarks for isosurface extraction.
//!
//! Run with `cargo bench -p tpt-imaging-mesh`. Build only with
//! `cargo bench -p tpt-imaging-mesh --no-run`.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use tpt_imaging_core::{Coords, Image};
use tpt_imaging_mesh::marching_cubes;

/// Signed distance to a sphere of `radius` centred in a cubic grid of side `n`.
/// The zero level set is the sphere.
fn sphere(n: usize, radius: f64) -> Image<f32> {
    let shape = [n, n, n];
    let c = (n as f64 - 1.0) / 2.0;
    let data: Vec<f32> = Coords::new(&shape)
        .map(|i| {
            let r = i
                .iter()
                .map(|&v| (v as f64 - c).powi(2))
                .sum::<f64>()
                .sqrt();
            (r - radius) as f32
        })
        .collect();
    Image::from_vec(&shape, data).expect("shape matches data")
}

fn bench_marching_cubes(c: &mut Criterion) {
    let img = sphere(64, 20.0);
    let mut group = c.benchmark_group("marching_cubes");
    group.sample_size(20);
    group.bench_function("sphere_64^3", |b| {
        b.iter(|| marching_cubes(black_box(&img), 0.0).unwrap());
    });
    group.finish();
}

criterion_group!(benches, bench_marching_cubes);
criterion_main!(benches);
