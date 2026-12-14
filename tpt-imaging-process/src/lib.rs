//! Volumetric processing for tpt-imaging: filtering, morphology, labelling,
//! distance transforms and intensity operations.
//!
//! Every filter takes an [`Image`] of any [`Pixel`] type and returns a new
//! image. Calculations run in `f64`. Results keep the input geometry, except
//! where the shape changes (as in [`pad`], which moves the origin instead).
//!
//! Registration supports translation, rigid, similarity and affine transforms,
//! with saved transforms in a plain-text format (see [`save_transform`]).
//! The optional `rayon` feature parallelises the per-voxel loops; results are
//! identical with and without it. SIMD kernels are not implemented yet.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use tpt_imaging_core::{Image, Pixel, Result};

mod bias;
mod brain_mask;
mod demons;
mod distance;
mod edge;
mod intensity;
mod label;
mod linear;
mod morph;
mod nlm;
mod normalize;
mod overlap;
mod phantom_pair;
mod rank;
mod region;
mod register;
mod shape;
mod tissue;
mod topology;
mod transform_io;

pub use bias::{n4_bias_correct, N4Options, N4Result};
pub use brain_mask::{
    atlas_brain_mask, brain_mask, AtlasTransform, BrainMaskOptions, MaskThreshold,
};
pub use demons::{diffeomorphic_demons, warp_image, DemonsOptions, DemonsResult};
pub use distance::distance_transform;
pub use edge::{anisotropic_diffusion, bilateral_filter, curvature_flow};
pub use intensity::{histogram_equalize, otsu_threshold, rescale, threshold};
pub use label::{fill_holes, label_components};
pub use linear::{
    gaussian_derivative, gaussian_smooth, gradient_magnitude, laplacian, mean_filter,
};
pub use morph::{close, dilate, erode, open};
pub use nlm::non_local_means;
pub use normalize::{histogram_match, wm_peak_match, PeakMatch};
pub use overlap::{dice, dice_label};
pub use phantom_pair::{deformed_pair, rigid_pair};
pub use rank::median_filter;
pub use region::{confidence_connected, connected_threshold};
pub use register::{
    apply_registration, register, Metric, Registration, RegistrationOptions, Sampling,
    TransformKind,
};
pub use shape::pad;
pub use tissue::{classify_tissue, TissueOptions, TissueResult};
pub use topology::{
    correct_mask_topology, mask_euler_characteristics, CorrectedMask, TopologyError,
};
pub use transform_io::{load_transform, save_transform, SavedTransform};

/// Copies an image's voxels into `f64`.
pub(crate) fn to_f64s<T: Pixel>(img: &Image<T>) -> Vec<f64> {
    img.data().iter().map(|v| v.to_f64()).collect()
}

/// Builds an image of type `U` from `f64` values on the geometry of `like`.
pub(crate) fn from_f64s<T: Pixel, U: Pixel>(
    like: &Image<T>,
    shape: &[usize],
    values: Vec<f64>,
) -> Result<Image<U>> {
    let data: Vec<U> = values.into_iter().map(U::from_f64).collect();
    let mut out = Image::from_vec(shape, data)?;
    if shape == like.shape() {
        out.set_geometry(like.geometry().clone())?;
    }
    Ok(out)
}

/// Voxels per work item below which splitting across threads does not pay.
#[allow(dead_code)]
const PAR_MIN_LEN: usize = 4096;

/// Fills `out[i]` with `f(&mut state, i)`, creating one `state` per worker.
///
/// With the `rayon` feature the indices are split across threads. Each output
/// depends only on its own index and on state that `f` resets, so the values
/// do not depend on the thread layout.
#[cfg(feature = "rayon")]
pub(crate) fn fill_indexed<S, I, F>(out: &mut [f64], init: I, f: F)
where
    S: Send,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize) -> f64 + Sync + Send,
{
    use rayon::prelude::*;
    out.par_iter_mut()
        .enumerate()
        .with_min_len(PAR_MIN_LEN)
        .for_each_init(init, |state, (i, slot)| *slot = f(state, i));
}

/// Serial version of [`fill_indexed`] for builds without the `rayon` feature.
#[cfg(not(feature = "rayon"))]
pub(crate) fn fill_indexed<S, I, F>(out: &mut [f64], init: I, f: F)
where
    S: Send,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize) -> f64 + Sync + Send,
{
    let mut state = init();
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = f(&mut state, i);
    }
}

/// Collects `f(0), f(1), ..., f(n - 1)` in index order.
///
/// Uses the `rayon` feature when enabled. The order of the output does not
/// depend on how the work is split.
#[cfg(feature = "rayon")]
pub(crate) fn map_indexed<R, F>(n: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync + Send,
{
    use rayon::prelude::*;
    (0..n)
        .into_par_iter()
        .with_min_len(PAR_MIN_LEN)
        .map(f)
        .collect()
}

/// Serial version of [`map_indexed`] for builds without the `rayon` feature.
#[cfg(not(feature = "rayon"))]
pub(crate) fn map_indexed<R, F>(n: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync + Send,
{
    (0..n).map(f).collect()
}

/// Linear index of `coords` given `strides`.
pub(crate) fn linear(coords: &[usize], strides: &[usize]) -> usize {
    coords.iter().zip(strides).map(|(c, s)| c * s).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_helpers_match_a_plain_loop() {
        let n = 3 * PAR_MIN_LEN + 17;
        let mut out = vec![0.0; n];
        fill_indexed(
            &mut out,
            || 0usize,
            |calls, i| {
                *calls += 1;
                (i as f64).sqrt()
            },
        );
        assert!(out.iter().enumerate().all(|(i, &v)| v == (i as f64).sqrt()));
        let mapped = map_indexed(n, |i| 2 * i);
        assert!(mapped.iter().enumerate().all(|(i, &v)| v == 2 * i));
    }

    #[test]
    fn helpers_round_trip_values() {
        let img = Image::from_vec(&[2, 2], vec![1u8, 2, 3, 4]).unwrap();
        let v = to_f64s(&img);
        let back: Image<u8> = from_f64s(&img, &[2, 2], v).unwrap();
        assert_eq!(back.data(), img.data());
        assert_eq!(linear(&[1, 1], &[1, 2]), 3);
    }

    /// Direct reference implementations, checked against the filters on a volume
    /// large enough to be split into several parallel chunks.
    #[test]
    fn filters_match_direct_reference_on_a_large_volume() {
        use tpt_imaging_core::BorderPolicy;
        let shape = [40usize, 40, 8];
        let n: usize = shape.iter().product();
        let data: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
        let img = Image::from_vec(&shape, data.clone()).unwrap();
        let at = |x: isize, y: isize, z: isize| -> f64 {
            let c = |v: isize, m: usize| v.clamp(0, m as isize - 1) as usize;
            data[c(x, 40) + 40 * (c(y, 40) + 40 * c(z, 8))]
        };
        let coords = |lin: usize| {
            (
                (lin % 40) as isize,
                ((lin / 40) % 40) as isize,
                (lin / 1600) as isize,
            )
        };

        // Median over a 3x3x3 window with clamped borders (exact).
        let med = crate::median_filter(&img, 1, BorderPolicy::Clamp).unwrap();
        for lin in 0..n {
            let (x, y, z) = coords(lin);
            let mut w: Vec<f64> = Vec::with_capacity(27);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        w.push(at(x + dx, y + dy, z + dz));
                    }
                }
            }
            w.sort_by(f64::total_cmp);
            assert_eq!(med.data()[lin], w[13], "median at {lin}");
        }

        // Grey-scale dilation over the in-image 3x3x3 neighbourhood (exact).
        let dil = crate::dilate(&img, 1, false).unwrap();
        for lin in 0..n {
            let (x, y, z) = coords(lin);
            let mut best = f64::NEG_INFINITY;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (px, py, pz) = (x + dx, y + dy, z + dz);
                        if (0..40).contains(&px) && (0..40).contains(&py) && (0..8).contains(&pz) {
                            best = best.max(at(px, py, pz));
                        }
                    }
                }
            }
            assert_eq!(dil.data()[lin], best, "dilate at {lin}");
        }

        // Gaussian (sigma 1, radius 3): direct 3-D sum with the product kernel.
        let g: Vec<f64> = {
            let raw: Vec<f64> = (-3..=3isize)
                .map(|x| libm::exp(-(x * x) as f64 / 2.0))
                .collect();
            let s: f64 = raw.iter().sum();
            raw.into_iter().map(|v| v / s).collect()
        };
        let smooth = crate::gaussian_smooth(&img, &[1.0, 1.0, 1.0], BorderPolicy::Clamp).unwrap();
        for lin in 0..n {
            let (x, y, z) = coords(lin);
            let mut acc = 0.0;
            for (k, &wz) in g.iter().enumerate() {
                for (j, &wy) in g.iter().enumerate() {
                    for (i, &wx) in g.iter().enumerate() {
                        let (dx, dy, dz) = (i as isize - 3, j as isize - 3, k as isize - 3);
                        acc += wx * wy * wz * at(x + dx, y + dy, z + dz);
                    }
                }
            }
            assert!(
                (smooth.data()[lin] - acc).abs() < 1e-9,
                "gaussian at {lin}: {} vs {acc}",
                smooth.data()[lin]
            );
        }
    }
}
