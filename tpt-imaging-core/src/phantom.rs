//! Synthetic test phantoms with known geometry.
//!
//! These generators need no external data, so they can drive unit tests and
//! accuracy checks for filters, registration, and meshing.

use alloc::vec::Vec;

use crate::coords::Coords;
use crate::error::{Error, Result};
use crate::image::Image;
use crate::pixel::Pixel;
use crate::rng::Rng;

/// Fills a ball of `radius` voxels centred at `center` (voxel coordinates).
///
/// Voxels inside the ball (boundary included) get `value`; the rest are zero.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::sphere::<f32>(&[9, 9, 9], &[4.0, 4.0, 4.0], 2.0, 1.0).unwrap();
/// assert_eq!(img.get(&[4, 4, 4]).unwrap(), 1.0);
/// assert_eq!(img.get(&[0, 0, 0]).unwrap(), 0.0);
/// ```
pub fn sphere<T: Pixel>(
    shape: &[usize],
    center: &[f64],
    radius: f64,
    value: f64,
) -> Result<Image<T>> {
    check_center(shape, center)?;
    let r2 = radius * radius;
    fill_by(shape, value, |p| {
        let mut d2 = 0.0;
        for k in 0..p.len() {
            let d = p[k] - center[k];
            d2 += d * d;
        }
        d2 <= r2
    })
}

/// Fills an axis-aligned box with half-extents `half_size` (voxels) at `center`.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::cuboid::<u8>(&[5, 5, 5], &[2.0, 2.0, 2.0], &[1.0, 1.0, 1.0], 1.0).unwrap();
/// assert_eq!(img.get(&[2, 2, 2]).unwrap(), 1);
/// assert_eq!(img.get(&[0, 0, 0]).unwrap(), 0);
/// ```
pub fn cuboid<T: Pixel>(
    shape: &[usize],
    center: &[f64],
    half_size: &[f64],
    value: f64,
) -> Result<Image<T>> {
    check_center(shape, center)?;
    if half_size.len() != shape.len() {
        return Err(Error::RankMismatch {
            expected: shape.len(),
            actual: half_size.len(),
        });
    }
    fill_by(shape, value, |p| {
        (0..p.len()).all(|k| libm::fabs(p[k] - center[k]) <= half_size[k])
    })
}

/// Fills a solid torus whose symmetry axis is z (3-D shapes only).
///
/// `major` is the distance from the z axis to the tube centre, and `minor` is
/// the tube radius. Both are in voxels.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::torus::<f32>(&[21, 21, 9], &[10.0, 10.0, 4.0], 6.0, 2.0, 1.0).unwrap();
/// assert_eq!(img.get(&[16, 10, 4]).unwrap(), 1.0); // on the tube
/// assert_eq!(img.get(&[10, 10, 4]).unwrap(), 0.0); // in the hole
/// ```
pub fn torus<T: Pixel>(
    shape: &[usize],
    center: &[f64],
    major: f64,
    minor: f64,
    value: f64,
) -> Result<Image<T>> {
    if shape.len() != 3 {
        return Err(Error::RankMismatch {
            expected: 3,
            actual: shape.len(),
        });
    }
    check_center(shape, center)?;
    fill_by(shape, value, |p| {
        let x = p[0] - center[0];
        let y = p[1] - center[1];
        let z = p[2] - center[2];
        let rho = libm::sqrt(x * x + y * y);
        let q = rho - major;
        q * q + z * z <= minor * minor
    })
}

/// The Shepp-Logan head phantom (modified intensities), `n x n` pixels.
///
/// Ten ellipses are added together. The image covers `[-1, 1]^2` in
/// physical units, with the first axis as x.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::shepp_logan::<f32>(64).unwrap();
/// assert_eq!(img.shape(), &[64, 64]);
/// ```
pub fn shepp_logan<T: Pixel>(n: usize) -> Result<Image<T>> {
    // (intensity, semi-axis a, semi-axis b, x0, y0, rotation in degrees)
    const ELLIPSES: [(f64, f64, f64, f64, f64, f64); 10] = [
        (1.0, 0.69, 0.92, 0.0, 0.0, 0.0),
        (-0.8, 0.6624, 0.874, 0.0, -0.0184, 0.0),
        (-0.2, 0.11, 0.31, 0.22, 0.0, -18.0),
        (-0.2, 0.16, 0.41, -0.22, 0.0, 18.0),
        (0.1, 0.21, 0.25, 0.0, 0.35, 0.0),
        (0.1, 0.046, 0.046, 0.0, 0.1, 0.0),
        (0.1, 0.046, 0.046, 0.0, -0.1, 0.0),
        (0.1, 0.046, 0.023, -0.08, -0.605, 0.0),
        (0.1, 0.023, 0.023, 0.0, -0.606, 0.0),
        (0.1, 0.023, 0.046, 0.06, -0.605, 0.0),
    ];
    if n == 0 {
        return Err(Error::EmptyShape);
    }
    let mut data: Vec<f64> = alloc::vec![0.0; n * n];
    for j in 0..n {
        // Row j runs from the top (y = 1) to the bottom (y = -1).
        let y = 1.0 - (j as f64 + 0.5) * 2.0 / n as f64;
        for i in 0..n {
            let x = -1.0 + (i as f64 + 0.5) * 2.0 / n as f64;
            let mut v = 0.0;
            for &(a_val, a, b, x0, y0, deg) in &ELLIPSES {
                let phi = deg * core::f64::consts::PI / 180.0;
                let (s, c) = (libm::sin(phi), libm::cos(phi));
                let dx = x - x0;
                let dy = y - y0;
                let xr = dx * c + dy * s;
                let yr = -dx * s + dy * c;
                if (xr / a) * (xr / a) + (yr / b) * (yr / b) <= 1.0 {
                    v += a_val;
                }
            }
            data[j * n + i] = v;
        }
    }
    let values: Vec<T> = data.into_iter().map(T::from_f64).collect();
    Image::from_vec(&[n, n], values)
}

/// Parameters for the synthetic tissue phantom made by [`tissue`].
///
/// The defaults give a T1-like contrast: WM brightest, then GM, then CSF.
///
/// ```
/// use tpt_imaging_core::phantom::TissueOptions;
/// let opts = TissueOptions { noise_sigma: 10.0, ..TissueOptions::default() };
/// assert_eq!(opts.wm_mean, 1000.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TissueOptions {
    /// Mean intensity of cerebrospinal fluid (label 1).
    pub csf_mean: f64,
    /// Mean intensity of grey matter (label 2).
    pub gm_mean: f64,
    /// Mean intensity of white matter (label 3).
    pub wm_mean: f64,
    /// Strength `s` of the multiplicative bias field `exp(s * g(x))`, where `g`
    /// is a quadratic in normalised coordinates in `[-1, 1]^3`. Zero disables it.
    pub bias_strength: f64,
    /// Standard deviation of additive Gaussian noise. It is applied to every
    /// voxel, including the background. Zero disables it.
    pub noise_sigma: f64,
    /// Seed for the noise generator. The same seed gives the same image.
    pub seed: u64,
}

impl Default for TissueOptions {
    fn default() -> Self {
        TissueOptions {
            csf_mean: 250.0,
            gm_mean: 600.0,
            wm_mean: 1000.0,
            bias_strength: 0.3,
            noise_sigma: 0.0,
            seed: 1,
        }
    }
}

/// Output of [`tissue`].
#[derive(Debug, Clone, PartialEq)]
pub struct TissuePhantom<T: Pixel> {
    /// Observed intensities: tissue mean times bias, plus noise.
    pub intensity: Image<T>,
    /// Ground-truth labels: 0 background, 1 CSF, 2 grey matter, 3 white matter.
    pub labels: Image<u8>,
    /// The multiplicative bias field that was applied (noise-free, ground truth).
    pub bias: Image<f64>,
}

/// Generates a 3-D T1-like brain phantom with ground-truth labels.
///
/// The head is an ellipsoid made of nested shells: white matter in the core,
/// a folded grey-matter band, a thin CSF layer, then background. The folds are
/// a fixed sinusoidal function, so the output is deterministic apart from the
/// noise, which is driven by `options.seed`.
///
/// Shell boundaries are given in normalised radius `r` (the head surface is
/// near `r = 0.93`):
///
/// - WM where `r < 0.70 + 0.03 f`
/// - GM where `r < 0.84 + 0.035 f`
/// - CSF where `r < 0.93 + 0.02 f`
///
/// with `f` a fold function in `[-1, 1]`. The bias field and noise are added
/// on top of the tissue means.
///
/// Returns [`Error::RankMismatch`] unless `shape` has rank 3.
///
/// ```
/// use tpt_imaging_core::phantom::{tissue, TissueOptions};
/// let p = tissue::<f32>(&[24, 24, 24], &TissueOptions::default()).unwrap();
/// // Centre voxel is white matter, a corner is background.
/// assert_eq!(p.labels.get(&[12, 12, 12]).unwrap(), 3);
/// assert_eq!(p.labels.get(&[0, 0, 0]).unwrap(), 0);
/// assert_eq!(p.intensity.shape(), &[24, 24, 24]);
/// ```
pub fn tissue<T: Pixel>(shape: &[usize], options: &TissueOptions) -> Result<TissuePhantom<T>> {
    if shape.len() != 3 {
        return Err(Error::RankMismatch {
            expected: 3,
            actual: shape.len(),
        });
    }
    let means = [0.0, options.csf_mean, options.gm_mean, options.wm_mean];
    let mut rng = Rng::new(options.seed);
    let total: usize = shape.iter().product();
    let mut intensity = Vec::with_capacity(total);
    let mut labels = Vec::with_capacity(total);
    let mut bias = Vec::with_capacity(total);
    for idx in Coords::new(shape) {
        let p: Vec<f64> = (0..3)
            .map(|k| 2.0 * (idx[k] as f64 + 0.5) / shape[k] as f64 - 1.0)
            .collect();
        let (x, y, z) = (p[0], p[1], p[2]);
        let r = libm::sqrt((x / 0.9) * (x / 0.9) + (y / 0.9) * (y / 0.9) + (z / 0.8) * (z / 0.8));
        let fold = libm::sin(11.0 * x + 1.0) * libm::cos(9.0 * y) * libm::sin(10.0 * z + 0.5);
        let label: u8 = if r < 0.70 + 0.03 * fold {
            3
        } else if r < 0.84 + 0.035 * fold {
            2
        } else {
            u8::from(r < 0.93 + 0.02 * fold)
        };
        let g = 0.7 * x * x - 0.5 * y + 0.4 * x * z;
        let b = libm::exp(options.bias_strength * g);
        let mut value = means[usize::from(label)] * b;
        if options.noise_sigma > 0.0 {
            value += options.noise_sigma * rng.next_normal();
        }
        labels.push(label);
        bias.push(b);
        intensity.push(T::from_f64(value));
    }
    Ok(TissuePhantom {
        intensity: Image::from_vec(shape, intensity)?,
        labels: Image::from_vec(shape, labels)?,
        bias: Image::from_vec(shape, bias)?,
    })
}

fn check_center(shape: &[usize], center: &[f64]) -> Result<()> {
    if center.len() != shape.len() {
        return Err(Error::RankMismatch {
            expected: shape.len(),
            actual: center.len(),
        });
    }
    Ok(())
}

/// Sets voxels for which `inside(voxel_coords)` holds to `value`.
fn fill_by<T: Pixel>(
    shape: &[usize],
    value: f64,
    inside: impl Fn(&[f64]) -> bool,
) -> Result<Image<T>> {
    let total: usize = shape.iter().product();
    let mut data = Vec::with_capacity(total);
    let inside_value = T::from_f64(value);
    for idx in Coords::new(shape) {
        let p: Vec<f64> = idx.iter().map(|&i| i as f64).collect();
        data.push(if inside(&p) {
            inside_value
        } else {
            T::default()
        });
    }
    Image::from_vec(shape, data)
}

#[cfg(test)]
#[allow(
    clippy::cast_lossless,
    clippy::unreadable_literal,
    clippy::naive_bytecount,
    clippy::cloned_instead_of_copied
)]
mod tests {
    use super::*;

    #[test]
    fn sphere_volume_is_close_to_analytic() {
        let r = 6.0;
        let img = sphere::<u8>(&[20, 20, 20], &[10.0, 10.0, 10.0], r, 1.0).unwrap();
        let count = img.data().iter().filter(|&&v| v == 1).count() as f64;
        let analytic = 4.0 / 3.0 * core::f64::consts::PI * libm::pow(r, 3.0);
        assert!(libm::fabs(count - analytic) / analytic < 0.05);
    }

    #[test]
    fn torus_has_hole_on_axis() {
        let img = torus::<u8>(&[21, 21, 9], &[10.0, 10.0, 4.0], 6.0, 2.0, 1.0).unwrap();
        assert_eq!(img.get(&[10, 10, 4]).unwrap(), 0);
        assert_eq!(img.get(&[16, 10, 4]).unwrap(), 1);
    }

    #[test]
    fn shepp_logan_has_expected_extremes() {
        let img = shepp_logan::<f64>(128).unwrap();
        // Skull ring is near 1.0 inside the outer ellipse but outside the brain.
        let max = img.data().iter().cloned().fold(f64::MIN, f64::max);
        assert!((max - 1.0).abs() < 1e-9);
        // Outside the head everything is zero.
        assert_eq!(img.get(&[0, 0]).unwrap(), 0.0);
    }

    #[test]
    fn tissue_labels_nest_in_order_with_contrast() {
        let p = tissue::<f64>(&[32, 32, 32], &TissueOptions::default()).unwrap();
        let count = |l: u8| p.labels.data().iter().filter(|&&v| v == l).count();
        // WM is the largest tissue (so its histogram mode is the WM peak).
        assert!(count(3) > count(2) && count(2) > count(1) && count(1) > 0);
        // Without bias or noise, every voxel equals its tissue mean.
        let flat = TissueOptions {
            bias_strength: 0.0,
            ..TissueOptions::default()
        };
        let q = tissue::<f64>(&[32, 32, 32], &flat).unwrap();
        for (&l, &v) in q.labels.data().iter().zip(q.intensity.data()) {
            let want = [0.0, 250.0, 600.0, 1000.0][usize::from(l)];
            assert_eq!(v, want);
        }
        assert!(q.bias.data().iter().all(|&b| b == 1.0));
    }

    #[test]
    fn tissue_bias_field_is_multiplicative_ground_truth() {
        let p = tissue::<f64>(&[16, 16, 16], &TissueOptions::default()).unwrap();
        for ((&v, &l), &b) in p
            .intensity
            .data()
            .iter()
            .zip(p.labels.data())
            .zip(p.bias.data())
        {
            if l == 3 {
                assert!((v - 1000.0 * b).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn tissue_noise_is_seeded_and_reproducible() {
        let opts = TissueOptions {
            noise_sigma: 20.0,
            seed: 5,
            ..TissueOptions::default()
        };
        let a = tissue::<f32>(&[12, 12, 12], &opts).unwrap();
        let b = tissue::<f32>(&[12, 12, 12], &opts).unwrap();
        assert_eq!(a, b);
        let c = tissue::<f32>(&[12, 12, 12], &TissueOptions { seed: 6, ..opts }).unwrap();
        assert_ne!(a.intensity, c.intensity);
    }

    #[test]
    fn tissue_requires_rank_three() {
        assert_eq!(
            tissue::<u8>(&[8, 8], &TissueOptions::default()).err(),
            Some(Error::RankMismatch {
                expected: 3,
                actual: 2
            })
        );
    }

    #[test]
    fn cuboid_mismatched_rank_is_rejected() {
        assert!(cuboid::<u8>(&[4, 4], &[2.0, 2.0], &[1.0], 1.0).is_err());
    }
}
