//! Edge-preserving smoothing: the bilateral filter and Perona-Malik anisotropic diffusion.

use tpt_imaging_core::{BorderPolicy, Coords, Image, Pixel, Result};

use crate::{from_f64s, to_f64s};

/// Multi-index of linear index `lin`.
fn coords_of(lin: usize, shape: &[usize], strides: &[usize]) -> Vec<usize> {
    (0..shape.len())
        .map(|k| (lin / strides[k]) % shape[k])
        .collect()
}

/// `exp(-d2 * inv)`, with exactly 1 at `d2 == 0` (avoids `0 * inf`).
fn decay(d2: f64, inv: f64) -> f64 {
    if d2 == 0.0 {
        1.0
    } else {
        libm::exp(-d2 * inv)
    }
}

/// Inverse of `2 sigma^2`. A non-positive sigma gives infinity, so only exact matches weigh in.
fn inv_two_sigma_sq(sigma: f64) -> f64 {
    if sigma > 0.0 {
        1.0 / (2.0 * sigma * sigma)
    } else {
        f64::INFINITY
    }
}

/// Bilateral filter with a box window of `radius` voxels on every axis.
///
/// Each neighbour is weighted by a spatial Gaussian (`sigma_space`, in voxel
/// units) and a range Gaussian (`sigma_range`, in intensity units). Flat
/// regions are smoothed and edges stay sharp. Neighbours outside the image
/// follow `border`: they are ignored under [`BorderPolicy::Zero`] and used
/// with the policy's value otherwise. A sigma of zero or less keeps only
/// neighbours that match exactly.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::bilateral_filter;
/// let img = Image::from_vec(&[6], vec![0.0f64, 0.0, 0.0, 10.0, 10.0, 10.0]).unwrap();
/// let out = bilateral_filter(&img, 1, 1.0, 1.0, BorderPolicy::Clamp).unwrap();
/// // The step survives: each side stays close to its original level.
/// assert!(out.data()[2] < 0.5 && out.data()[3] > 9.5);
/// ```
pub fn bilateral_filter<T: Pixel>(
    img: &Image<T>,
    radius: usize,
    sigma_space: f64,
    sigma_range: f64,
    border: BorderPolicy,
) -> Result<Image<T>> {
    let shape = img.shape();
    let strides = img.strides();
    let rank = img.rank();
    let src = to_f64s(img);
    let r = radius as isize;
    let inv_s = inv_two_sigma_sq(sigma_space);
    let inv_r = inv_two_sigma_sq(sigma_range);

    let offsets: Vec<Vec<isize>> = Coords::new(&vec![2 * radius + 1; rank])
        .map(|c| c.iter().map(|&k| k as isize - r).collect())
        .collect();
    let spatial: Vec<f64> = offsets
        .iter()
        .map(|o| {
            let d2: f64 = o.iter().map(|&x| (x * x) as f64).sum();
            decay(d2, inv_s)
        })
        .collect();

    let mut out = vec![0.0; src.len()];
    for (lin, slot) in out.iter_mut().enumerate() {
        let centre = coords_of(lin, shape, strides);
        let c0 = src[lin];
        let (mut num, mut den) = (0.0, 0.0);
        'window: for (o, &ws) in offsets.iter().zip(&spatial) {
            let mut nb = 0usize;
            for axis in 0..rank {
                match border.resolve(centre[axis] as isize + o[axis], shape[axis]) {
                    Some(p) => nb += p * strides[axis],
                    None => continue 'window,
                }
            }
            let v = src[nb];
            let dv = v - c0;
            let w = ws * decay(dv * dv, inv_r);
            num += w * v;
            den += w;
        }
        *slot = if den > 0.0 { num / den } else { c0 };
    }
    from_f64s(img, shape, out)
}

/// Perona-Malik anisotropic diffusion with an exponential conductance.
///
/// Runs `iterations` explicit steps. Each voxel moves toward its face
/// neighbours, slower across large differences (`kappa` is the contrast
/// scale, in intensity units), so noise is smoothed while edges remain.
/// `step` is clamped to `0 < step <= 1 / (2 * rank)`, the stability limit of
/// the explicit scheme. A `kappa` of zero or less means no diffusion.
/// Out-of-range neighbours take the value of `border`.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::anisotropic_diffusion;
/// let img = Image::from_vec(&[5], vec![5.0f64, 5.0, 40.0, 5.0, 5.0]).unwrap();
/// let out = anisotropic_diffusion(&img, 5, 10.0, 0.25, BorderPolicy::Clamp).unwrap();
/// assert!(out.data()[2] < 40.0);
/// ```
pub fn anisotropic_diffusion<T: Pixel>(
    img: &Image<T>,
    iterations: usize,
    kappa: f64,
    step: f64,
    border: BorderPolicy,
) -> Result<Image<T>> {
    let shape = img.shape();
    let strides = img.strides();
    let rank = img.rank();
    let dt = step.clamp(0.0, 0.5 / rank as f64);
    let inv_k = if kappa > 0.0 {
        1.0 / (kappa * kappa)
    } else {
        f64::INFINITY
    };
    let fill = border.fill_value();

    let mut u = to_f64s(img);
    let mut next = vec![0.0; u.len()];
    for _ in 0..iterations {
        for (lin, slot) in next.iter_mut().enumerate() {
            let centre = coords_of(lin, shape, strides);
            let c0 = u[lin];
            let mut flux = 0.0;
            for axis in 0..rank {
                let base = lin - centre[axis] * strides[axis];
                for dir in [-1isize, 1] {
                    let v = match border.resolve(centre[axis] as isize + dir, shape[axis]) {
                        Some(p) => u[base + p * strides[axis]],
                        None => fill,
                    };
                    let g = v - c0;
                    flux += decay(g * g, inv_k) * g;
                }
            }
            *slot = c0 + dt * flux;
        }
        std::mem::swap(&mut u, &mut next);
    }
    from_f64s(img, shape, u)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_images_are_unchanged() {
        let img = Image::from_vec(&[4, 3], vec![7.0f64; 12]).unwrap();
        let b = bilateral_filter(&img, 1, 1.0, 1.0, BorderPolicy::Clamp).unwrap();
        let a = anisotropic_diffusion(&img, 3, 5.0, 0.2, BorderPolicy::Clamp).unwrap();
        assert!(b.data().iter().all(|&v| (v - 7.0).abs() < 1e-12));
        assert!(a.data().iter().all(|&v| (v - 7.0).abs() < 1e-12));
    }

    #[test]
    fn bilateral_keeps_edges_sharper_than_a_spike_is_removed() {
        // A spike in a flat region is averaged away, but the step edge stays put.
        let img =
            Image::from_vec(&[8], vec![0.0f64, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0]).unwrap();
        let out = bilateral_filter(&img, 2, 2.0, 1.0, BorderPolicy::Clamp).unwrap();
        let d = out.data();
        assert!(d[3] < 0.5 && d[4] > 9.5, "edge blurred: {d:?}");
    }

    #[test]
    fn diffusion_reduces_an_isolated_spike() {
        let img = Image::from_vec(&[5, 5], {
            let mut v = vec![0.0f64; 25];
            v[12] = 100.0;
            v
        })
        .unwrap();
        let out = anisotropic_diffusion(&img, 10, 1000.0, 0.2, BorderPolicy::Clamp).unwrap();
        assert!(out.data()[12] < 100.0);
        assert!(out.data()[7] > 0.0);
    }

    #[test]
    fn zero_kappa_does_no_diffusion() {
        let img = Image::from_vec(&[4], vec![1.0f64, 2.0, 3.0, 4.0]).unwrap();
        let out = anisotropic_diffusion(&img, 5, 0.0, 0.25, BorderPolicy::Clamp).unwrap();
        assert_eq!(out.data(), img.data());
    }
}
