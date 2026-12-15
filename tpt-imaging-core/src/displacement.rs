//! Dense displacement fields for non-rigid transforms.
//!
//! A [`DisplacementField`] stores one displacement vector per voxel. The
//! transform it describes maps a voxel index `x` to `x + u(x)`. All vectors
//! are in **voxel units** of the field's own grid, so the field is independent
//! of spacing. Off-grid points are sampled with multilinear interpolation, and
//! coordinates outside the grid are clamped to the nearest edge voxel.

use alloc::vec;
use alloc::vec::Vec;

use crate::coords::Coords;
use crate::error::{Error, Result};
use crate::image::Image;

/// A dense vector field with one displacement per voxel, in voxel units.
///
/// ```
/// use tpt_imaging_core::DisplacementField;
/// // A constant shift of +1 voxel along x on a 4x3 grid.
/// let f = DisplacementField::from_components(&[4, 3], &[vec![1.0; 12], vec![0.0; 12]]).unwrap();
/// assert_eq!(f.sample(&[1.5, 1.0]), vec![1.0, 0.0]);
/// assert_eq!(f.warp_point(&[1.5, 1.0]), vec![2.5, 1.0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DisplacementField {
    shape: Vec<usize>,
    strides: Vec<usize>,
    /// Interleaved vectors: the component `k` of voxel `lin` is `data[lin * rank + k]`.
    data: Vec<f64>,
}

impl DisplacementField {
    /// A field with zero displacement everywhere (the identity transform).
    ///
    /// ```
    /// use tpt_imaging_core::DisplacementField;
    /// let f = DisplacementField::zeros(&[3, 3, 3]).unwrap();
    /// assert_eq!(f.warp_point(&[1.2, 0.5, 2.0]), vec![1.2, 0.5, 2.0]);
    /// ```
    pub fn zeros(shape: &[usize]) -> Result<Self> {
        let n = validate_shape(shape)?;
        Ok(Self::with_data(shape, vec![0.0; n * shape.len()]))
    }

    /// Builds a field from one scalar image per axis.
    ///
    /// `components[k]` holds the displacement along axis `k` for every voxel, in
    /// first-axis-fastest order. Returns an error if the number of components
    /// differs from the rank or any component has the wrong length.
    pub fn from_components(shape: &[usize], components: &[Vec<f64>]) -> Result<Self> {
        let n = validate_shape(shape)?;
        let rank = shape.len();
        if components.len() != rank {
            return Err(Error::RankMismatch {
                expected: rank,
                actual: components.len(),
            });
        }
        for c in components {
            if c.len() != n {
                return Err(Error::LengthMismatch {
                    expected: n,
                    actual: c.len(),
                });
            }
        }
        let mut data = vec![0.0; n * rank];
        for (k, c) in components.iter().enumerate() {
            for (lin, &v) in c.iter().enumerate() {
                data[lin * rank + k] = v;
            }
        }
        Ok(Self::with_data(shape, data))
    }

    /// Builds a field from interleaved vectors (`rank` values per voxel, voxel
    /// order first-axis-fastest).
    pub fn from_interleaved(shape: &[usize], data: Vec<f64>) -> Result<Self> {
        let n = validate_shape(shape)?;
        let expected = n * shape.len();
        if data.len() != expected {
            return Err(Error::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self::with_data(shape, data))
    }

    fn with_data(shape: &[usize], data: Vec<f64>) -> Self {
        let mut strides = Vec::with_capacity(shape.len());
        let mut acc = 1;
        for &n in shape {
            strides.push(acc);
            acc *= n;
        }
        DisplacementField {
            shape: shape.to_vec(),
            strides,
            data,
        }
    }

    /// Grid shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of dimensions, which is also the vector length.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Number of voxels.
    pub fn len(&self) -> usize {
        self.data.len() / self.rank()
    }

    /// Whether the field has no voxels. Always `false` for a valid field.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Displacement component `k` for every voxel, as a flat vector.
    ///
    /// Returns [`Error::RankMismatch`] if `k >= rank`.
    pub fn component(&self, k: usize) -> Result<Vec<f64>> {
        if k >= self.rank() {
            return Err(Error::RankMismatch {
                expected: self.rank(),
                actual: k + 1,
            });
        }
        let r = self.rank();
        Ok((0..self.len()).map(|lin| self.data[lin * r + k]).collect())
    }

    /// The displacement vector at a voxel index.
    pub fn vector(&self, index: &[usize]) -> Result<Vec<f64>> {
        if index.len() != self.rank() {
            return Err(Error::RankMismatch {
                expected: self.rank(),
                actual: index.len(),
            });
        }
        let mut lin = 0;
        for (axis, (&i, &n)) in index.iter().zip(&self.shape).enumerate() {
            if i >= n {
                return Err(Error::IndexOutOfBounds {
                    axis,
                    index: i as isize,
                    size: n,
                });
            }
            lin += i * self.strides[axis];
        }
        let r = self.rank();
        Ok(self.data[lin * r..lin * r + r].to_vec())
    }

    /// Displacement at a continuous voxel index, by multilinear interpolation.
    ///
    /// Coordinates outside the grid are clamped to the edge before
    /// interpolation.
    ///
    /// # Panics
    ///
    /// Panics if `point.len() != rank`.
    pub fn sample(&self, point: &[f64]) -> Vec<f64> {
        let r = self.rank();
        assert_eq!(point.len(), r, "point rank must match field rank");
        let mut base = Vec::with_capacity(r);
        let mut frac = Vec::with_capacity(r);
        for k in 0..r {
            let hi = (self.shape[k] - 1) as f64;
            let x = point[k].clamp(0.0, hi);
            let f = libm::floor(x);
            let i0 = f as usize;
            base.push(i0.min(self.shape[k] - 1));
            frac.push(x - f);
        }
        let mut out = vec![0.0; r];
        for corner in 0..(1usize << r) {
            let mut w = 1.0;
            let mut lin = 0;
            for k in 0..r {
                let up = (corner >> k) & 1 == 1;
                let i = if up && base[k] + 1 < self.shape[k] {
                    base[k] + 1
                } else {
                    base[k]
                };
                let t = if up { frac[k] } else { 1.0 - frac[k] };
                w *= t;
                lin += i * self.strides[k];
            }
            if w != 0.0 {
                for (k, o) in out.iter_mut().enumerate() {
                    *o += w * self.data[lin * r + k];
                }
            }
        }
        out
    }

    /// Maps a continuous point with the transform `x -> x + u(x)`.
    ///
    /// # Panics
    ///
    /// Panics if `point.len() != rank`.
    pub fn warp_point(&self, point: &[f64]) -> Vec<f64> {
        let u = self.sample(point);
        point.iter().zip(u).map(|(p, d)| p + d).collect()
    }

    /// Multiplies every displacement by `s`.
    #[must_use]
    pub fn scale(&self, s: f64) -> Self {
        Self::with_data(&self.shape, self.data.iter().map(|v| v * s).collect())
    }

    /// Composition of transforms: the result `w` satisfies
    /// `x -> x + w(x) = (x + other(x)) + self(x + other(x))`.
    ///
    /// Applying `other` first, then `self`, is the same as applying the result.
    /// Composition is associative, up to interpolation error.
    ///
    /// Returns [`Error::LengthMismatch`] if the two shapes differ.
    pub fn compose(&self, other: &Self) -> Result<Self> {
        if self.shape != other.shape {
            return Err(Error::LengthMismatch {
                expected: self.len(),
                actual: other.len(),
            });
        }
        let r = self.rank();
        let mut data = vec![0.0; self.data.len()];
        for (lin, idx) in Coords::new(&self.shape).enumerate() {
            let v = &other.data[lin * r..lin * r + r];
            let point: Vec<f64> = idx.iter().zip(v).map(|(&i, &d)| i as f64 + d).collect();
            let u = self.sample(&point);
            for k in 0..r {
                data[lin * r + k] = v[k] + u[k];
            }
        }
        Ok(Self::with_data(&self.shape, data))
    }

    /// Exponential of a stationary velocity field by scaling and squaring.
    ///
    /// The field is divided by `2^squarings`, then composed with itself
    /// `squarings` times. A velocity field `v` gives the one-parameter group
    /// `exp(v)`, which is the usual way to get a diffeomorphism from a smooth
    /// velocity (used by diffeomorphic registration). The result is exact for
    /// constant fields, because a constant composed with itself is unchanged.
    ///
    /// ```
    /// use tpt_imaging_core::DisplacementField;
    /// let v = DisplacementField::from_components(&[5, 5], &[vec![0.5; 25], vec![-0.25; 25]]).unwrap();
    /// let e = v.exp(4).unwrap();
    /// assert!((e.vector(&[2, 2]).unwrap()[0] - 0.5).abs() < 1e-12);
    /// ```
    pub fn exp(&self, squarings: u32) -> Result<Self> {
        let n = libm::pow(2.0, f64::from(squarings));
        let mut u = self.scale(1.0 / n);
        for _ in 0..squarings {
            u = u.compose(&u)?;
        }
        Ok(u)
    }

    /// Jacobian determinant of the transform `x -> x + u(x)`, per voxel.
    ///
    /// The Jacobian is `I + Du`, where `Du` uses central differences in the
    /// interior and one-sided differences on the grid boundary. Along an axis
    /// of length one the derivative is zero. Values below zero mean the map
    /// folds the grid at that voxel. The output has the field's shape.
    ///
    /// ```
    /// use tpt_imaging_core::DisplacementField;
    /// // u(x) = (s - 1) x gives the map x -> s x, with determinant s^rank.
    /// let s = 1.5;
    /// let mut comps = vec![vec![0.0; 16], vec![0.0; 16]];
    /// for lin in 0..16 {
    ///     comps[0][lin] = (s - 1.0) * (lin % 4) as f64;
    ///     comps[1][lin] = (s - 1.0) * (lin / 4) as f64;
    /// }
    /// let f = DisplacementField::from_components(&[4, 4], &comps).unwrap();
    /// let j = f.jacobian_determinant();
    /// assert!((j.get(&[1, 2]).unwrap() - s * s).abs() < 1e-12);
    /// ```
    pub fn jacobian_determinant(&self) -> Image<f64> {
        let r = self.rank();
        let mut out = Vec::with_capacity(self.len());
        let mut jac = vec![0.0; r * r];
        for (lin, idx) in Coords::new(&self.shape).enumerate() {
            for i in 0..r {
                for j in 0..r {
                    let d = self.partial(lin, &idx, i, j);
                    jac[i * r + j] = if i == j { 1.0 + d } else { d };
                }
            }
            out.push(determinant(&mut jac, r));
        }
        Image::from_vec(&self.shape, out).expect("shape was validated at construction")
    }

    /// `d u_i / d x_j` at voxel `lin` (index `idx`), by central or one-sided differences.
    fn partial(&self, lin: usize, idx: &[usize], i: usize, j: usize) -> f64 {
        let r = self.rank();
        let n = self.shape[j];
        if n == 1 {
            return 0.0;
        }
        let at = |pos: usize| self.data[pos * r + i];
        let here = idx[j];
        let stride = self.strides[j];
        if here == 0 {
            at(lin + stride) - at(lin)
        } else if here == n - 1 {
            at(lin) - at(lin - stride)
        } else {
            (at(lin + stride) - at(lin - stride)) / 2.0
        }
    }
}

fn validate_shape(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(Error::EmptyShape);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &n| acc.checked_mul(n))
        .ok_or(Error::EmptyShape)
}

/// Determinant of a row-major `n x n` matrix by Gaussian elimination with
/// partial pivoting. The matrix is overwritten.
fn determinant(m: &mut [f64], n: usize) -> f64 {
    let mut det = 1.0;
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if libm::fabs(m[row * n + col]) > libm::fabs(m[pivot * n + col]) {
                pivot = row;
            }
        }
        if m[pivot * n + col] == 0.0 {
            return 0.0;
        }
        if pivot != col {
            for k in 0..n {
                m.swap(col * n + k, pivot * n + k);
            }
            det = -det;
        }
        let p = m[col * n + col];
        det *= p;
        for row in col + 1..n {
            let factor = m[row * n + col] / p;
            for k in col..n {
                m[row * n + k] -= factor * m[col * n + k];
            }
        }
    }
    det
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Smooth random field: a few low-frequency sinusoids with random phases,
    /// scaled so the largest displacement is about `amp` voxels.
    fn smooth_field(shape: &[usize], seed: u64, amp: f64) -> DisplacementField {
        let mut rng = Rng::new(seed);
        let n: usize = shape.iter().product();
        let mut comps = Vec::new();
        for _ in 0..shape.len() {
            let mut c = vec![0.0; n];
            for _ in 0..3 {
                let kx = 0.2 + 0.3 * rng.next_f64();
                let ky = 0.2 + 0.3 * rng.next_f64();
                let px = core::f64::consts::TAU * rng.next_f64();
                let py = core::f64::consts::TAU * rng.next_f64();
                let a = amp * (2.0 * rng.next_f64() - 1.0) / 3.0;
                for (lin, v) in c.iter_mut().enumerate() {
                    let x = (lin % shape[0]) as f64;
                    let y = ((lin / shape[0]) % shape[1]) as f64;
                    *v += a * libm::sin(kx * x + px) * libm::cos(ky * y + py);
                }
            }
            comps.push(c);
        }
        DisplacementField::from_components(shape, &comps).unwrap()
    }

    fn max_diff(a: &DisplacementField, b: &DisplacementField, margin: usize) -> f64 {
        let r = a.rank();
        let shape = a.shape().to_vec();
        let mut worst: f64 = 0.0;
        for (lin, idx) in Coords::new(&shape).enumerate() {
            let interior = idx
                .iter()
                .zip(&shape)
                .all(|(&i, &n)| i >= margin && i + margin < n);
            if !interior {
                continue;
            }
            for k in 0..r {
                worst = worst.max(libm::fabs(a.data[lin * r + k] - b.data[lin * r + k]));
            }
        }
        worst
    }

    #[test]
    fn zero_field_is_identity() {
        let f = DisplacementField::zeros(&[6, 5, 4]).unwrap();
        let p = [2.3, 1.7, 0.4];
        assert_eq!(f.warp_point(&p), p.to_vec());
        let j = f.jacobian_determinant();
        assert!(j.data().iter().all(|&v| (v - 1.0).abs() < 1e-12));
        let e = f.exp(5).unwrap();
        assert_eq!(e, f);
    }

    #[test]
    fn exp_of_constant_field_is_that_constant() {
        let c = [0.75, -1.25, 0.5];
        let comps: Vec<Vec<f64>> = c.iter().map(|&v| vec![v; 4 * 4 * 4]).collect();
        let v = DisplacementField::from_components(&[4, 4, 4], &comps).unwrap();
        for squarings in [1, 3, 6] {
            let e = v.exp(squarings).unwrap();
            let w = e.vector(&[1, 2, 3]).unwrap();
            for k in 0..3 {
                assert!((w[k] - c[k]).abs() < 1e-12, "squarings {squarings}, k {k}");
            }
        }
    }

    #[test]
    fn exp_of_small_field_is_close_to_field_itself() {
        let v = smooth_field(&[16, 16], 3, 0.05);
        let e = v.exp(6).unwrap();
        assert!(max_diff(&e, &v, 2) < 0.01);
    }

    #[test]
    fn composition_with_zero_is_identity_on_both_sides() {
        let u = smooth_field(&[12, 12], 11, 0.5);
        let zero = DisplacementField::zeros(&[12, 12]).unwrap();
        assert!(max_diff(&u.compose(&zero).unwrap(), &u, 0) < 1e-12);
        assert!(max_diff(&zero.compose(&u).unwrap(), &u, 0) < 1e-12);
    }

    #[test]
    fn composition_is_associative_on_small_random_fields() {
        // One seed under Miri: interpreting `libm` trig per voxel is slow.
        let seeds = if cfg!(miri) { 1..=1 } else { 1..=4 };
        for seed in seeds {
            let a = smooth_field(&[14, 12, 10], seed, 0.4);
            let b = smooth_field(&[14, 12, 10], seed + 100, 0.4);
            let c = smooth_field(&[14, 12, 10], seed + 200, 0.4);
            let left = a.compose(&b).unwrap().compose(&c).unwrap();
            let right = a.compose(&b.compose(&c).unwrap()).unwrap();
            let err = max_diff(&left, &right, 4);
            assert!(err < 0.02, "seed {seed}: associativity error {err}");
        }
    }

    #[test]
    fn jacobian_of_uniform_scale_is_power_of_scale() {
        let s: f64 = 1.25;
        let shape = [5usize, 4, 3];
        let n: usize = shape.iter().product();
        let mut comps = vec![vec![0.0; n]; 3];
        for (lin, idx) in Coords::new(&shape).enumerate() {
            for k in 0..3 {
                comps[k][lin] = (s - 1.0) * idx[k] as f64;
            }
        }
        let f = DisplacementField::from_components(&shape, &comps).unwrap();
        let j = f.jacobian_determinant();
        let want = s.powi(3);
        for (lin, &v) in j.data().iter().enumerate() {
            assert!((v - want).abs() < 1e-12, "voxel {lin}: {v} vs {want}");
        }
    }

    #[test]
    fn jacobian_detects_folding() {
        // u(x) = -2x gives x -> -x (a reflection), so the determinant is -1.
        let u: Vec<f64> = (0..6).map(|i| -2.0 * i as f64).collect();
        let f = DisplacementField::from_components(&[6], &[u]).unwrap();
        let j = f.jacobian_determinant();
        assert!(j.data().iter().all(|&v| (v - (-1.0)).abs() < 1e-12));
    }

    #[test]
    fn sample_is_linear_between_voxels_and_clamps_outside() {
        let f = DisplacementField::from_components(&[3], &[vec![0.0, 2.0, 4.0]]).unwrap();
        assert!((f.sample(&[0.5])[0] - 1.0).abs() < 1e-12);
        assert!((f.sample(&[1.5])[0] - 3.0).abs() < 1e-12);
        assert_eq!(f.sample(&[-3.0])[0], 0.0);
        assert_eq!(f.sample(&[9.0])[0], 4.0);
    }

    #[test]
    fn construction_rejects_bad_inputs() {
        assert_eq!(
            DisplacementField::from_components(&[2, 2], &[vec![0.0; 4]]),
            Err(Error::RankMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            DisplacementField::from_components(&[2, 2], &[vec![0.0; 4], vec![0.0; 3]]),
            Err(Error::LengthMismatch {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(DisplacementField::zeros(&[2, 0]), Err(Error::EmptyShape));
        let a = DisplacementField::zeros(&[2, 2]).unwrap();
        let b = DisplacementField::zeros(&[3, 2]).unwrap();
        assert!(a.compose(&b).is_err());
    }
}
