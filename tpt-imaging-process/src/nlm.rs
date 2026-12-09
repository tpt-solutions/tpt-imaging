//! Non-local means denoising (Buades, Coll and Morel, 2005).

use tpt_imaging_core::{Coords, Image, Pixel, Result};

use crate::{fill_indexed, from_f64s, linear, to_f64s};

/// Denoises an image by averaging voxels with similar neighbourhoods.
///
/// For each voxel `x`, every voxel `y` within `search_radius` (per axis) is a
/// candidate. The weight of `y` is `exp(-d / h^2)`, where `d` is the mean
/// squared difference between the `(2 * patch_radius + 1)^rank` patches
/// around `x` and `y`. The output is the weighted mean of the candidates. Patch
/// samples outside the image are clamped to the nearest edge voxel.
///
/// `h` controls the smoothing and is in intensity units. A common choice is
/// about the noise standard deviation. The work is `O(N * (2s+1)^rank *
/// (2p+1)^rank)`. With the `rayon` feature, voxels are processed in parallel
/// and the result is identical.
///
/// Returns the denoised image in `f64` with the input geometry.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::non_local_means;
/// let flat = Image::new(&[6, 6], 7.0f64).unwrap();
/// let out = non_local_means(&flat, 1, 2, 1.0).unwrap();
/// assert!(out.data().iter().all(|&v| (v - 7.0).abs() < 1e-12));
/// ```
pub fn non_local_means<T: Pixel>(
    img: &Image<T>,
    patch_radius: usize,
    search_radius: usize,
    h: f64,
) -> Result<Image<f64>> {
    let shape = img.shape().to_vec();
    let strides = img.strides().to_vec();
    let rank = shape.len();
    let src = to_f64s(img);
    let offsets = |radius: usize| -> Vec<Vec<isize>> {
        Coords::new(&vec![2 * radius + 1; rank])
            .map(|c| c.iter().map(|&i| i as isize - radius as isize).collect())
            .collect()
    };
    let patch = offsets(patch_radius);
    let search = offsets(search_radius);
    let inv_h2 = 1.0 / (h * h).max(f64::MIN_POSITIVE);
    let patch_len = patch.len() as f64;

    // Linear index of `coords + delta` with each axis clamped to the grid.
    let clamped = |coords: &[usize], delta: &[isize]| -> usize {
        let mut off = 0;
        for k in 0..rank {
            let p = (coords[k] as isize + delta[k]).clamp(0, shape[k] as isize - 1) as usize;
            off += p * strides[k];
        }
        off
    };

    let mut out = vec![0.0; src.len()];
    fill_indexed(
        &mut out,
        || (),
        |(), lin| {
            let coords: Vec<usize> = (0..rank).map(|k| (lin / strides[k]) % shape[k]).collect();
            let mut num = 0.0;
            let mut den = 0.0;
            for d in &search {
                // Candidate centre must lie inside the image.
                let inside = (0..rank).all(|k| {
                    let p = coords[k] as isize + d[k];
                    p >= 0 && p < shape[k] as isize
                });
                if !inside {
                    continue;
                }
                let cand: Vec<usize> = (0..rank)
                    .map(|k| (coords[k] as isize + d[k]) as usize)
                    .collect();
                let mut ssd = 0.0;
                for o in &patch {
                    let a = src[clamped(&coords, o)];
                    let b = src[clamped(&cand, o)];
                    ssd += (a - b) * (a - b);
                }
                let w = libm::exp(-(ssd / patch_len) * inv_h2);
                num += w * src[linear(&cand, &strides)];
                den += w;
            }
            num / den
        },
    );
    from_f64s(img, &shape, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_imaging_core::Rng;

    fn std_dev(values: &[f64]) -> f64 {
        let m = values.iter().sum::<f64>() / values.len() as f64;
        libm::sqrt(values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / values.len() as f64)
    }

    /// 3-D step edge at x = 8 (100 on the left, 200 on the right) with Gaussian noise.
    fn noisy_step(sigma: f64, seed: u64) -> (Image<f64>, Vec<f64>) {
        let shape = [16usize, 16, 16];
        let mut rng = Rng::new(seed);
        let mut clean = Vec::new();
        let mut noisy = Vec::new();
        for lin in 0..shape.iter().product::<usize>() {
            let x = lin % 16;
            let base = if x < 8 { 100.0 } else { 200.0 };
            clean.push(base);
            noisy.push(base + sigma * rng.next_normal());
        }
        (Image::from_vec(&shape, noisy).unwrap(), clean)
    }

    #[test]
    fn denoising_reduces_noise_in_homogeneous_regions() {
        let sigma = 10.0;
        let (img, _) = noisy_step(sigma, 21);
        let out = non_local_means(&img, 1, 3, sigma).unwrap();
        // Interior of the left block (x in 2..6), away from the edge and the boundary.
        let region = |data: &[f64]| -> Vec<f64> {
            (0..data.len())
                .filter(|&lin| (2..6).contains(&(lin % 16)))
                .map(|lin| data[lin])
                .collect()
        };
        let before = std_dev(&region(img.data()));
        let after = std_dev(&region(out.data()));
        assert!(
            after < 0.5 * before,
            "std before {before:.2}, after {after:.2}"
        );
    }

    #[test]
    fn denoising_preserves_step_edge_contrast() {
        let sigma = 10.0;
        let (img, _) = noisy_step(sigma, 22);
        let out = non_local_means(&img, 1, 3, sigma).unwrap();
        let mean_at = |data: &[f64], x_range: core::ops::Range<usize>| {
            let vals: Vec<f64> = (0..data.len())
                .filter(|&lin| x_range.contains(&(lin % 16)))
                .map(|lin| data[lin])
                .collect();
            vals.iter().sum::<f64>() / vals.len() as f64
        };
        let contrast = mean_at(out.data(), 9..14) - mean_at(out.data(), 2..7);
        // Tolerance: the true contrast is 100; allow 5 per cent.
        assert!((contrast - 100.0).abs() < 5.0, "contrast {contrast:.2}");
    }

    #[test]
    fn denoising_leaves_clean_input_nearly_unchanged() {
        let (img, clean) = noisy_step(0.0, 1);
        let out = non_local_means(&img, 1, 2, 5.0).unwrap();
        for (a, b) in out.data().iter().zip(&clean) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}
