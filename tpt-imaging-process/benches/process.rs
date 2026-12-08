//! Criterion benchmarks for the filtering and registration hot paths.
//!
//! Run with `cargo bench -p tpt-imaging-process`. Build only with
//! `cargo bench -p tpt-imaging-process --no-run`.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use tpt_imaging_core::{BorderPolicy, Coords, Image};
use tpt_imaging_process::{
    gaussian_smooth, median_filter, register, RegistrationOptions, TransformKind,
};

/// A Gaussian blob centred at `centre` with width `sigma`, on a cubic grid of side `n`.
fn blob(n: usize, centre: [f64; 3], sigma: f64) -> Image<f32> {
    let shape = [n, n, n];
    let data: Vec<f32> = Coords::new(&shape)
        .map(|i| {
            let d2: f64 = i
                .iter()
                .zip(&centre)
                .map(|(&a, &c)| (a as f64 - c).powi(2))
                .sum();
            (-d2 / (2.0 * sigma * sigma)).exp() as f32
        })
        .collect();
    Image::from_vec(&shape, data).expect("shape matches data")
}

fn bench_gaussian_smooth(c: &mut Criterion) {
    let n = 128;
    let img = blob(n, [64.0, 64.0, 64.0], 20.0);
    let mut group = c.benchmark_group("gaussian_smooth");
    group.sample_size(10);
    group.bench_function("128^3_f32_sigma2", |b| {
        b.iter(|| gaussian_smooth(black_box(&img), &[2.0; 3], BorderPolicy::Clamp).unwrap());
    });
    group.finish();
}

fn bench_median_filter(c: &mut Criterion) {
    let img = blob(64, [32.0, 32.0, 32.0], 10.0);
    let mut group = c.benchmark_group("median_filter");
    group.sample_size(10);
    group.bench_function("64^3_f32_radius1", |b| {
        b.iter(|| median_filter(black_box(&img), 1, BorderPolicy::Clamp).unwrap());
    });
    group.finish();
}

fn bench_register_translation(c: &mut Criterion) {
    let fixed = blob(64, [30.0, 32.0, 31.0], 6.0);
    let moving = blob(64, [33.0, 29.0, 32.0], 6.0);
    let options = RegistrationOptions {
        transform: TransformKind::Translation,
        ..Default::default()
    };
    let mut group = c.benchmark_group("register");
    group.sample_size(10);
    group.bench_function("translation_64^3_blobs", |b| {
        b.iter(|| register(black_box(&fixed), black_box(&moving), &options).unwrap());
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_gaussian_smooth,
    bench_median_filter,
    bench_register_translation
);
criterion_main!(benches);
