//! Separable linear filters: Gaussian, box mean, gradients and Laplacian.

use tpt_imaging_core::{BorderPolicy, Image, Pixel, Result};

use crate::{fill_indexed, from_f64s, to_f64s};

/// Convolves `src` along one axis with an odd-length kernel centred on each voxel.
///
/// Out-of-range neighbours follow `border`.
pub(crate) fn convolve_axis(
    src: &[f64],
    shape: &[usize],
    strides: &[usize],
    axis: usize,
    kernel: &[f64],
    border: BorderPolicy,
) -> Vec<f64> {
    let n = shape[axis];
    let stride = strides[axis];
    let r = (kernel.len() / 2) as isize;
    let fill = border.fill_value();
    let mut out = vec![0.0; src.len()];
    fill_indexed(
        &mut out,
        || (),
        |(), lin| {
            let c = (lin / stride) % n;
            let base = lin - c * stride;
            let mut acc = 0.0;
            for (j, &w) in kernel.iter().enumerate() {
                let pos = c as isize + j as isize - r;
                let v = match border.resolve(pos, n) {
                    Some(p) => src[base + p * stride],
                    None => fill,
                };
                acc += w * v;
            }
            acc
        },
    );
    out
}

/// Applies a separable filter: one 1-D kernel per axis (`None` skips the axis).
pub(crate) fn separable(
    src: Vec<f64>,
    shape: &[usize],
    strides: &[usize],
    kernels: &[Option<Vec<f64>>],
    border: BorderPolicy,
) -> Vec<f64> {
    let mut buf = src;
    for (axis, k) in kernels.iter().enumerate() {
        if let Some(k) = k {
            buf = convolve_axis(&buf, shape, strides, axis, k, border);
        }
    }
    buf
}

/// Normalised 1-D Gaussian kernel with radius `ceil(3 sigma)`.
fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let r = libm::ceil(3.0 * sigma) as isize;
    let mut k: Vec<f64> = (-r..=r)
        .map(|x| {
            let x = x as f64;
            libm::exp(-x * x / (2.0 * sigma * sigma))
        })
        .collect();
    let s: f64 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    k
}

/// Gaussian smoothing with per-axis standard deviations in voxel units.
///
/// An axis with `sigma <= 0` is left unchanged. Returns an error if `sigma`
/// does not match the image rank.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::gaussian_smooth;
/// let img = Image::from_vec(&[5], vec![0.0f64, 0.0, 10.0, 0.0, 0.0]).unwrap();
/// let out = gaussian_smooth(&img, &[1.0], BorderPolicy::Zero).unwrap();
/// assert!(out.data()[2] < 10.0 && out.data()[1] > 0.0);
/// ```
pub fn gaussian_smooth<T: Pixel>(
    img: &Image<T>,
    sigma: &[f64],
    border: BorderPolicy,
) -> Result<Image<T>> {
    check_rank(img, sigma.len())?;
    let kernels: Vec<Option<Vec<f64>>> = sigma
        .iter()
        .map(|&s| {
            if s > 0.0 {
                Some(gaussian_kernel(s))
            } else {
                None
            }
        })
        .collect();
    let out = separable(to_f64s(img), img.shape(), img.strides(), &kernels, border);
    from_f64s(img, img.shape(), out)
}

/// Box (mean) filter with the given radius on every axis.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::mean_filter;
/// let img = Image::from_vec(&[3], vec![0.0f64, 3.0, 0.0]).unwrap();
/// let out = mean_filter(&img, 1, BorderPolicy::Zero).unwrap();
/// assert_eq!(out.data(), &[1.0, 1.0, 1.0]);
/// ```
pub fn mean_filter<T: Pixel>(
    img: &Image<T>,
    radius: usize,
    border: BorderPolicy,
) -> Result<Image<T>> {
    let w = 2 * radius + 1;
    let k = vec![1.0 / w as f64; w];
    let kernels: Vec<Option<Vec<f64>>> = (0..img.rank()).map(|_| Some(k.clone())).collect();
    let out = separable(to_f64s(img), img.shape(), img.strides(), &kernels, border);
    from_f64s(img, img.shape(), out)
}

/// First derivative along `axis`, from a Gaussian with standard deviation `sigma`.
///
/// The other axes are smoothed with the same sigma. Units are intensity per voxel.
/// The kernel is scaled so that a linear ramp `v = a * x` gives `a` in the interior.
/// Returns an error if `axis` is out of range or `sigma` is not positive.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::gaussian_derivative;
/// let ramp: Vec<f64> = (0..11).map(|x| 2.0 * x as f64).collect();
/// let img = Image::from_vec(&[11], ramp).unwrap();
/// let d = gaussian_derivative(&img, 0, 1.0, BorderPolicy::Clamp).unwrap();
/// assert!((d.data()[5] - 2.0).abs() < 1e-9);
/// ```
pub fn gaussian_derivative<T: Pixel>(
    img: &Image<T>,
    axis: usize,
    sigma: f64,
    border: BorderPolicy,
) -> Result<Image<f64>> {
    if axis >= img.rank() {
        return Err(tpt_imaging_core::Error::RankMismatch {
            expected: img.rank(),
            actual: axis + 1,
        });
    }
    if sigma.is_nan() || sigma <= 0.0 {
        return Err(tpt_imaging_core::Error::InvalidSpacing { axis });
    }
    let r = libm::ceil(3.0 * sigma) as isize;
    let g = gaussian_kernel(sigma);
    // Correlation with `x / sigma^2 * g(x)` gives the derivative. Rescale so that
    // sum(k * x) = 1, which makes a ramp of slope `a` come out as `a`.
    let mut d: Vec<f64> = (-r..=r)
        .zip(&g)
        .map(|(x, &w)| x as f64 / (sigma * sigma) * w)
        .collect();
    let slope: f64 = (-r..=r).zip(&d).map(|(x, &w)| x as f64 * w).sum();
    for v in &mut d {
        *v /= slope;
    }
    let kernels: Vec<Option<Vec<f64>>> = (0..img.rank())
        .map(|k| Some(if k == axis { d.clone() } else { g.clone() }))
        .collect();
    let out = separable(to_f64s(img), img.shape(), img.strides(), &kernels, border);
    from_f64s(img, img.shape(), out)
}

/// Central-difference gradient magnitude in voxel units.
///
/// Returns `f64` values because gradients can be negative and fractional.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::gradient_magnitude;
/// let ramp = Image::from_vec(&[5], vec![0.0f64, 2.0, 4.0, 6.0, 8.0]).unwrap();
/// let g = gradient_magnitude(&ramp, BorderPolicy::Clamp).unwrap();
/// assert!((g.data()[2] - 2.0).abs() < 1e-12);
/// ```
pub fn gradient_magnitude<T: Pixel>(img: &Image<T>, border: BorderPolicy) -> Result<Image<f64>> {
    let src = to_f64s(img);
    let d = [-0.5, 0.0, 0.5];
    let mut sum_sq = vec![0.0; src.len()];
    for axis in 0..img.rank() {
        let mut k: Vec<Option<Vec<f64>>> = vec![None; img.rank()];
        k[axis] = Some(d.to_vec());
        let g = separable(src.clone(), img.shape(), img.strides(), &k, border);
        for (s, v) in sum_sq.iter_mut().zip(g) {
            *s += v * v;
        }
    }
    let mag: Vec<f64> = sum_sq.into_iter().map(libm::sqrt).collect();
    from_f64s(img, img.shape(), mag)
}

/// Discrete Laplacian (sum of second differences) in voxel units.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::laplacian;
/// // Second difference of x^2 is 2 everywhere.
/// let parab = Image::from_vec(&[5], vec![0.0f64, 1.0, 4.0, 9.0, 16.0]).unwrap();
/// let l = laplacian(&parab, BorderPolicy::Clamp).unwrap();
/// assert!((l.data()[2] - 2.0).abs() < 1e-12);
/// ```
pub fn laplacian<T: Pixel>(img: &Image<T>, border: BorderPolicy) -> Result<Image<f64>> {
    let src = to_f64s(img);
    let d2 = [1.0, -2.0, 1.0];
    let mut acc = vec![0.0; src.len()];
    for axis in 0..img.rank() {
        let mut k: Vec<Option<Vec<f64>>> = vec![None; img.rank()];
        k[axis] = Some(d2.to_vec());
        let g = separable(src.clone(), img.shape(), img.strides(), &k, border);
        for (a, v) in acc.iter_mut().zip(g) {
            *a += v;
        }
    }
    from_f64s(img, img.shape(), acc)
}

pub(crate) fn check_rank<T: Pixel>(img: &Image<T>, expected: usize) -> Result<()> {
    if img.rank() != expected {
        return Err(tpt_imaging_core::Error::RankMismatch {
            expected: img.rank(),
            actual: expected,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivative_of_ramp_is_its_slope_and_respects_bad_input() {
        let img = Image::from_vec(
            &[9, 2],
            (0..18)
                .map(|i| f64::from(i % 9) * 3.0)
                .collect::<Vec<f64>>(),
        )
        .unwrap();
        let d = gaussian_derivative(&img, 0, 1.0, BorderPolicy::Clamp).unwrap();
        assert!((d.data()[4] - 3.0).abs() < 1e-9);
        assert!(gaussian_derivative(&img, 2, 1.0, BorderPolicy::Clamp).is_err());
        assert!(gaussian_derivative(&img, 0, 0.0, BorderPolicy::Clamp).is_err());
    }

    #[test]
    fn gaussian_preserves_total_mass_away_from_edges() {
        let mut v = vec![0.0f64; 21];
        v[10] = 1.0;
        let img = Image::from_vec(&[21], v).unwrap();
        let out = gaussian_smooth(&img, &[2.0], BorderPolicy::Zero).unwrap();
        let total: f64 = out.data().iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
        assert!(out.data()[10] > out.data()[12]);
    }

    #[test]
    fn mean_of_constant_is_constant() {
        let img = Image::from_vec(&[4, 4], vec![3.0f32; 16]).unwrap();
        let out = mean_filter(&img, 1, BorderPolicy::Clamp).unwrap();
        assert!(out.data().iter().all(|&v| (v - 3.0).abs() < 1e-6));
    }

    #[test]
    fn gradient_of_ramp_is_one() {
        let img = Image::from_vec(&[6], (0..6).map(|v| 2.0 * f64::from(v)).collect()).unwrap();
        let g = gradient_magnitude(&img, BorderPolicy::Clamp).unwrap();
        for &v in &g.data()[1..5] {
            assert!((v - 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn laplacian_of_linear_is_zero_inside() {
        let img = Image::from_vec(&[7], (0..7).map(f64::from).collect()).unwrap();
        let l = laplacian(&img, BorderPolicy::Clamp).unwrap();
        for &v in &l.data()[1..6] {
            assert!(v.abs() < 1e-12);
        }
    }

    #[test]
    fn sigma_rank_mismatch_is_rejected() {
        let img = Image::new(&[3, 3], 0u8).unwrap();
        assert!(gaussian_smooth(&img, &[1.0], BorderPolicy::Zero).is_err());
    }
}
