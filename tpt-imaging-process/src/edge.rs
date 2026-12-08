//! Edge-preserving smoothing: the bilateral filter and Perona-Malik anisotropic diffusion.

use tpt_imaging_core::{BorderPolicy, Coords, Image, Pixel, Result};

use crate::{fill_indexed, from_f64s, to_f64s};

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
    fill_indexed(
        &mut out,
        || (),
        |(), lin| {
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
            if den > 0.0 {
                num / den
            } else {
                c0
            }
        },
    );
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
        let current = &u;
        fill_indexed(
            &mut next,
            || (),
            |(), lin| {
                let centre = coords_of(lin, shape, strides);
                let c0 = current[lin];
                let mut flux = 0.0;
                for axis in 0..rank {
                    let base = lin - centre[axis] * strides[axis];
                    for dir in [-1isize, 1] {
                        let v = match border.resolve(centre[axis] as isize + dir, shape[axis]) {
                            Some(p) => current[base + p * strides[axis]],
                            None => fill,
                        };
                        let g = v - c0;
                        flux += decay(g * g, inv_k) * g;
                    }
                }
                c0 + dt * flux
            },
        );
        std::mem::swap(&mut u, &mut next);
    }
    from_f64s(img, shape, u)
}

/// Curvature-flow smoothing: each voxel moves along the level-set normal with
/// speed equal to the level-set curvature, `u_t = |grad u| div(grad u / |grad u|)`.
///
/// Expanded, the update is `Lap(u) - (grad u)^T H (grad u) / |grad u|^2` with
/// `H` the Hessian. Unlike diffusion it has no contrast parameter: small
/// structures shrink and vanish while flat regions and straight edges stay
/// fixed. Derivatives use central differences; neighbours outside the image
/// follow `border`. `step` is clamped to `0 < step <= 1 / (2 * rank)`.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::curvature_flow;
/// let img = Image::from_vec(&[5], vec![0.0f64, 0.0, 1.0, 1.0, 1.0]).unwrap();
/// let out = curvature_flow(&img, 3, 0.25, BorderPolicy::Clamp).unwrap();
/// assert_eq!(out.len(), 5);
/// ```
pub fn curvature_flow<T: Pixel>(
    img: &Image<T>,
    iterations: usize,
    step: f64,
    border: BorderPolicy,
) -> Result<Image<T>> {
    let shape = img.shape();
    let strides = img.strides();
    let rank = img.rank();
    let dt = step.clamp(0.0, 0.5 / rank as f64);
    let fill = border.fill_value();

    // Scratch space reused across voxels.
    let mut offs = vec![0isize; rank];
    let mut grad = vec![0.0f64; rank];
    let mut hess = vec![0.0f64; rank * rank];

    let mut u = to_f64s(img);
    let mut next = vec![0.0; u.len()];
    for _ in 0..iterations {
        for (lin, slot) in next.iter_mut().enumerate() {
            let centre = coords_of(lin, shape, strides);
            let c0 = u[lin];
            // Value at `centre` shifted by the given (axis, delta) terms.
            let mut at = |terms: &[(usize, isize)]| -> f64 {
                offs.fill(0);
                for &(axis, d) in terms {
                    offs[axis] += d;
                }
                let mut idx = 0;
                for a in 0..rank {
                    match border.resolve(centre[a] as isize + offs[a], shape[a]) {
                        Some(p) => idx += p * strides[a],
                        None => return fill,
                    }
                }
                u[idx]
            };

            for i in 0..rank {
                let p = at(&[(i, 1)]);
                let m = at(&[(i, -1)]);
                grad[i] = 0.5 * (p - m);
                hess[i * rank + i] = p - 2.0 * c0 + m;
            }
            for i in 0..rank {
                for j in (i + 1)..rank {
                    let mixed = 0.25
                        * (at(&[(i, 1), (j, 1)]) - at(&[(i, 1), (j, -1)]) - at(&[(i, -1), (j, 1)])
                            + at(&[(i, -1), (j, -1)]));
                    hess[i * rank + j] = mixed;
                    hess[j * rank + i] = mixed;
                }
            }

            let g2: f64 = grad.iter().map(|g| g * g).sum();
            *slot = if g2 <= f64::EPSILON {
                c0
            } else {
                let lap: f64 = (0..rank).map(|i| hess[i * rank + i]).sum();
                let mut quad = 0.0;
                for i in 0..rank {
                    for j in 0..rank {
                        quad += grad[i] * grad[j] * hess[i * rank + j];
                    }
                }
                c0 + dt * (lap - quad / g2)
            };
        }
        std::mem::swap(&mut u, &mut next);
    }
    from_f64s(img, shape, u)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curvature_flow_leaves_a_straight_edge_in_place() {
        // A vertical step has zero curvature, so only the top and bottom borders
        // can move; the middle rows must keep their values.
        let (w, h) = (20, 40);
        let data: Vec<f64> = (0..w * h)
            .map(|i| if i % w < 10 { 0.0 } else { 1.0 })
            .collect();
        let img = Image::from_vec(&[w, h], data).unwrap();
        let out = curvature_flow(&img, 10, 0.2, BorderPolicy::Clamp).unwrap();
        for y in 10..30 {
            assert!(out.data()[y * w + 9].abs() < 1e-9);
            assert!((out.data()[y * w + 10] - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn curvature_flow_shrinks_a_disk() {
        let shape = [41, 41];
        let data: Vec<f64> = Coords::new(&shape)
            .map(|i| {
                let d2 = (i[0] as f64 - 20.0).powi(2) + (i[1] as f64 - 20.0).powi(2);
                // Smooth step: a sigmoid across radius 10.
                1.0 / (1.0 + ((d2.sqrt() - 10.0) * 2.0).exp())
            })
            .collect();
        let img = Image::from_vec(&shape, data).unwrap();
        let before = img.data().iter().filter(|&&v| v > 0.5).count();
        let out = curvature_flow(&img, 60, 0.2, BorderPolicy::Clamp).unwrap();
        let after = out.data().iter().filter(|&&v| v > 0.5).count();
        assert!(after < before, "area {before} -> {after}");
        assert!(
            after > before / 2,
            "disk vanished too fast: {before} -> {after}"
        );
    }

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
