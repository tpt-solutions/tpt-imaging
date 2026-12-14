//! Synthetic registration pairs with a known deformation.
//!
//! Each function returns a moving image and the displacement field that produced it,
//! so an algorithm's output can be scored against the truth. The convention is the one
//! used by [`warp_image`]:
//!
//! `moving(x) = fixed(x + truth(x))`, with displacements in voxels.
//!
//! Warping the moving image by `-truth` approximately gives the fixed image back. The
//! approximation is exact to first order in `truth`.

use tpt_imaging_core::{
    BorderPolicy, DisplacementField, Error, Image, Interpolator, Pixel, Result,
};

use crate::{gaussian_smooth, warp_image};

/// Number of scaling-and-squaring steps used to exponentiate a velocity field.
const EXP_SQUARINGS: u32 = 6;

/// Deterministic generator for the random velocity fields. SplitMix64 with a
/// Box-Muller transform.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `(0, 1]`, so the logarithm below is finite.
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(core::f64::consts::TAU * u2)
    }
}

/// Makes a smooth, random, diffeomorphic deformation of `fixed` and returns the warped
/// copy with its displacement.
///
/// The deformation is the exponential of a random velocity field. Each velocity
/// component is white Gaussian noise smoothed by `smoothness` voxels (sigma per axis),
/// then scaled so that its own largest absolute value equals `max_displacement`. Because
/// the result is an exponential, it is invertible, and its Jacobian determinant is
/// positive wherever the velocity is moderate. The peak displacement magnitude is close
/// to, but not exactly, `max_displacement`: the components peak at different places,
/// and the exponential changes the result.
///
/// - `max_displacement` is in voxels. Its sign is ignored.
/// - `smoothness` is in voxels. A value of zero or less leaves the noise unsmoothed.
/// - The same inputs always give the same output.
///
/// Works in any rank. Returns the moving image and the displacement `truth` with
/// `moving(x) = fixed(x + truth(x))`.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::deformed_pair;
/// let fixed = Image::from_vec(&[16, 16], vec![1.0f64; 256]).unwrap();
/// let (moving, truth) = deformed_pair(&fixed, 1.0, 3.0, 7).unwrap();
/// assert_eq!(moving.shape(), fixed.shape());
/// assert_eq!(truth.shape(), fixed.shape());
/// ```
pub fn deformed_pair<T: Pixel>(
    fixed: &Image<T>,
    max_displacement: f64,
    smoothness: f64,
    seed: u64,
) -> Result<(Image<T>, DisplacementField)> {
    let shape = fixed.shape().to_vec();
    let rank = shape.len();
    let total: usize = shape.iter().product();
    let amplitude = max_displacement.abs();
    let sigma = vec![smoothness; rank];
    let mut rng = SplitMix64(seed);
    let mut components = Vec::with_capacity(rank);
    for _ in 0..rank {
        let noise: Vec<f64> = (0..total).map(|_| rng.normal()).collect();
        let raw = Image::from_vec(&shape, noise)?;
        let smooth = gaussian_smooth(&raw, &sigma, BorderPolicy::Clamp)?;
        let values = smooth.data();
        let peak = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = if peak > 0.0 { amplitude / peak } else { 0.0 };
        components.push(values.iter().map(|v| v * scale).collect::<Vec<f64>>());
    }
    let velocity = DisplacementField::from_components(&shape, &components)?;
    let truth = velocity.exp(EXP_SQUARINGS)?;
    let moving = warp_image(fixed, &truth, Interpolator::Linear, BorderPolicy::Clamp)?;
    Ok((moving, truth))
}

/// Applies a rigid motion to a 3-D image and returns the moved copy with its
/// displacement.
///
/// The motion is `x -> R (x - c) + c + t` about the grid centre `c`. `R` is
/// `Rz * Ry * Rx` for the Euler angles `rotation = [rx, ry, rz]` in radians, and `t` is
/// `translation` in voxels. The displacement `truth` is `R (x - c) + c + t - x`, so
/// `moving(x) = fixed(x + truth(x))`.
///
/// Returns [`Error::RankMismatch`] unless `fixed` is 3-D.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::rigid_pair;
/// let fixed = Image::from_vec(&[8, 8, 8], vec![1.0f64; 512]).unwrap();
/// let (moving, truth) = rigid_pair(&fixed, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
/// assert_eq!(moving.shape(), fixed.shape());
/// assert!((truth.vector(&[3, 3, 3]).unwrap()[0] - 1.0).abs() < 1e-12);
/// ```
pub fn rigid_pair<T: Pixel>(
    fixed: &Image<T>,
    translation: [f64; 3],
    rotation: [f64; 3],
) -> Result<(Image<T>, DisplacementField)> {
    let shape = fixed.shape().to_vec();
    if shape.len() != 3 {
        return Err(Error::RankMismatch {
            expected: 3,
            actual: shape.len(),
        });
    }
    let r = rotation_matrix(rotation);
    let centre: [f64; 3] = core::array::from_fn(|a| (shape[a] as f64 - 1.0) / 2.0);
    let total: usize = shape.iter().product();
    let mut components: Vec<Vec<f64>> = (0..3).map(|_| Vec::with_capacity(total)).collect();
    for lin in 0..total {
        let idx = unravel(lin, &shape);
        let p: [f64; 3] = core::array::from_fn(|a| idx[a] as f64 - centre[a]);
        for (a, component) in components.iter_mut().enumerate() {
            let mapped =
                r[a][0] * p[0] + r[a][1] * p[1] + r[a][2] * p[2] + centre[a] + translation[a];
            component.push(mapped - idx[a] as f64);
        }
    }
    let truth = DisplacementField::from_components(&shape, &components)?;
    let moving = warp_image(fixed, &truth, Interpolator::Linear, BorderPolicy::Clamp)?;
    Ok((moving, truth))
}

/// Index of linear position `lin` for a grid whose first axis varies fastest.
fn unravel(mut lin: usize, shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .map(|&n| {
            let i = lin % n;
            lin /= n;
            i
        })
        .collect()
}

/// `Rz * Ry * Rx` for Euler angles `[rx, ry, rz]` in radians.
fn rotation_matrix(angles: [f64; 3]) -> [[f64; 3]; 3] {
    let (sx, cx) = (libm::sin(angles[0]), libm::cos(angles[0]));
    let (sy, cy) = (libm::sin(angles[1]), libm::cos(angles[1]));
    let (sz, cz) = (libm::sin(angles[2]), libm::cos(angles[2]));
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    matmul(&matmul(&rz, &ry), &rx)
}

fn matmul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Gaussian blob with peak 100, centred on the grid, on an `n^2` image.
    fn blob2(n: usize, sigma: f64) -> Image<f64> {
        let c = (n as f64 - 1.0) / 2.0;
        let mut data = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                let d2 = (x as f64 - c).powi(2) + (y as f64 - c).powi(2);
                data.push(100.0 * libm::exp(-d2 / (2.0 * sigma * sigma)));
            }
        }
        Image::from_vec(&[n, n], data).unwrap()
    }

    fn max_magnitude(field: &DisplacementField) -> f64 {
        let shape = field.shape().to_vec();
        let total: usize = shape.iter().product();
        (0..total)
            .map(|lin| {
                let idx = unravel(lin, &shape);
                field
                    .vector(&idx)
                    .unwrap()
                    .iter()
                    .fold(0.0f64, |m, v| m.max(v.abs()))
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn same_seed_gives_the_same_pair() {
        let fixed = blob2(24, 4.0);
        let a = deformed_pair(&fixed, 1.5, 3.0, 11).unwrap();
        let b = deformed_pair(&fixed, 1.5, 3.0, 11).unwrap();
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
    }

    #[test]
    fn different_seeds_give_different_pairs() {
        let fixed = blob2(24, 4.0);
        let a = deformed_pair(&fixed, 1.5, 3.0, 1).unwrap();
        let b = deformed_pair(&fixed, 1.5, 3.0, 2).unwrap();
        assert_ne!(a.1, b.1);
    }

    #[test]
    fn displacement_magnitude_follows_the_request() {
        // The exponential of a velocity with peak M has a peak displacement of
        // roughly M. Check the order of magnitude, not the exact value.
        let fixed = blob2(32, 5.0);
        let (_, truth) = deformed_pair(&fixed, 2.0, 4.0, 5).unwrap();
        let peak = max_magnitude(&truth);
        assert!(peak > 0.5 && peak < 4.0, "peak displacement {peak}");
    }

    #[test]
    fn deformation_is_invertible_everywhere() {
        // Positive Jacobian determinant at every voxel means no folds.
        let fixed = blob2(32, 5.0);
        let (_, truth) = deformed_pair(&fixed, 1.5, 4.0, 9).unwrap();
        let j = truth.jacobian_determinant();
        let min = j.data().iter().copied().fold(f64::INFINITY, f64::min);
        assert!(min > 0.0, "smallest Jacobian determinant {min}");
    }

    #[test]
    fn warping_back_approximately_restores_the_fixed_image() {
        // Tolerance chosen before the run: the mean absolute error inside the
        // image border must be at most 2% of the intensity range (100).
        let fixed = blob2(40, 6.0);
        let (moving, truth) = deformed_pair(&fixed, 1.5, 4.0, 3).unwrap();
        let back_field = truth.scale(-1.0);
        let back = warp_image(
            &moving,
            &back_field,
            Interpolator::Linear,
            BorderPolicy::Clamp,
        )
        .unwrap();
        let margin = 6;
        let (mut err, mut count) = (0.0, 0usize);
        for y in margin..40 - margin {
            for x in margin..40 - margin {
                err += (back.get(&[x, y]).unwrap() - fixed.get(&[x, y]).unwrap()).abs();
                count += 1;
            }
        }
        let mean_err = err / count as f64;
        assert!(mean_err <= 2.0, "mean absolute error {mean_err}");

        // Control: warping by +truth instead must do clearly worse, so the test
        // would notice a sign error in the convention.
        let wrong = warp_image(&moving, &truth, Interpolator::Linear, BorderPolicy::Clamp).unwrap();
        let mut wrong_err = 0.0;
        for y in margin..40 - margin {
            for x in margin..40 - margin {
                wrong_err += (wrong.get(&[x, y]).unwrap() - fixed.get(&[x, y]).unwrap()).abs();
            }
        }
        let wrong_mean = wrong_err / count as f64;
        assert!(
            wrong_mean > 4.0 * mean_err,
            "sign control: correct {mean_err}, wrong {wrong_mean}"
        );
    }

    #[test]
    fn rigid_translation_shifts_a_ramp_exactly() {
        // A ramp along x, so linear interpolation is exact. With a shift of +1 voxel,
        // moving(x) = fixed(x + 1) at every interior voxel.
        let n = 12;
        let ramp: Vec<f64> = (0..n * n * n)
            .map(|lin| unravel(lin, &[n, n, n])[0] as f64)
            .collect();
        let vol = Image::from_vec(&[n, n, n], ramp).unwrap();
        let (moving, truth) = rigid_pair(&vol, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
        for lin in 0..n * n * n {
            let idx = unravel(lin, &[n, n, n]);
            let v = truth.vector(&idx).unwrap();
            assert!((v[0] - 1.0).abs() < 1e-12 && v[1].abs() < 1e-12 && v[2].abs() < 1e-12);
        }
        for z in 0..n {
            for y in 0..n {
                for x in 1..n - 1 {
                    let got = moving.get(&[x, y, z]).unwrap();
                    assert!(
                        (got - (x as f64 + 1.0)).abs() < 1e-9,
                        "at {x},{y},{z}: {got}"
                    );
                }
            }
        }
    }

    #[test]
    fn rigid_identity_gives_identity() {
        let vol = Image::from_vec(&[10, 10, 10], (0..1000).map(f64::from).collect()).unwrap();
        let (moving, truth) = rigid_pair(&vol, [0.0; 3], [0.0; 3]).unwrap();
        assert_eq!(moving, vol);
        assert!(max_magnitude(&truth) < 1e-12);
    }

    #[test]
    fn rigid_requires_three_dimensions() {
        let fixed = blob2(8, 2.0);
        assert!(matches!(
            rigid_pair(&fixed, [0.0; 3], [0.0; 3]),
            Err(Error::RankMismatch { .. })
        ));
    }
}
