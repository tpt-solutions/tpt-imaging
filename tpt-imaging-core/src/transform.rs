//! N-dimensional affine transforms.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::{Error, Result};

/// An affine transform `x -> M x + t` over `rank` dimensions.
///
/// ```
/// use tpt_imaging_core::Affine;
/// let shift = Affine::new(1, vec![2.0], vec![1.0]).unwrap();
/// assert_eq!(shift.inverse().unwrap().apply(&[5.0]), vec![2.0]);
/// ```
///
/// The linear part `M` is stored row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Affine {
    rank: usize,
    matrix: Vec<f64>,
    translation: Vec<f64>,
}

impl Affine {
    /// Creates a transform from a row-major `rank x rank` matrix and a translation.
    ///
    /// ```
    /// use tpt_imaging_core::Affine;
    /// // 90-degree rotation in 2-D, then a shift by (1, 0).
    /// let t = Affine::new(2, vec![0.0, -1.0, 1.0, 0.0], vec![1.0, 0.0]).unwrap();
    /// assert_eq!(t.apply(&[1.0, 0.0]), vec![1.0, 1.0]);
    /// assert!(Affine::new(2, vec![1.0; 3], vec![0.0; 2]).is_err());
    /// ```
    pub fn new(rank: usize, matrix: Vec<f64>, translation: Vec<f64>) -> Result<Self> {
        if rank == 0 {
            return Err(Error::EmptyShape);
        }
        if matrix.len() != rank * rank {
            return Err(Error::LengthMismatch {
                expected: rank * rank,
                actual: matrix.len(),
            });
        }
        if translation.len() != rank {
            return Err(Error::RankMismatch {
                expected: rank,
                actual: translation.len(),
            });
        }
        if matrix
            .iter()
            .chain(translation.iter())
            .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidDirection);
        }
        Ok(Affine {
            rank,
            matrix,
            translation,
        })
    }

    /// The identity transform over `rank` dimensions.
    ///
    /// ```
    /// use tpt_imaging_core::Affine;
    /// let id = Affine::identity(3).unwrap();
    /// assert_eq!(id.apply(&[1.0, 2.0, 3.0]), vec![1.0, 2.0, 3.0]);
    /// ```
    pub fn identity(rank: usize) -> Result<Self> {
        Self::new(rank, identity_matrix(rank), vec![0.0; rank])
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Row-major linear part.
    pub fn matrix(&self) -> &[f64] {
        &self.matrix
    }

    /// Translation part.
    pub fn translation(&self) -> &[f64] {
        &self.translation
    }

    /// Applies the transform to a point.
    ///
    /// # Panics
    ///
    /// Panics if `point.len() != self.rank()`.
    ///
    /// ```
    /// use tpt_imaging_core::Affine;
    /// let scale = Affine::new(2, vec![2.0, 0.0, 0.0, 3.0], vec![0.0, 1.0]).unwrap();
    /// assert_eq!(scale.apply(&[1.0, 1.0]), vec![2.0, 4.0]);
    /// ```
    pub fn apply(&self, point: &[f64]) -> Vec<f64> {
        assert_eq!(
            point.len(),
            self.rank,
            "point rank must match transform rank"
        );
        let n = self.rank;
        (0..n)
            .map(|r| {
                let mut acc = self.translation[r];
                for c in 0..n {
                    acc += self.matrix[r * n + c] * point[c];
                }
                acc
            })
            .collect()
    }

    /// Returns the transform `self after other`, i.e. `x -> self(other(x))`.
    ///
    /// # Panics
    ///
    /// Panics if the two transforms have different ranks.
    ///
    /// ```
    /// use tpt_imaging_core::Affine;
    /// let shift = Affine::new(1, vec![1.0], vec![2.0]).unwrap();
    /// let double = Affine::new(1, vec![2.0], vec![0.0]).unwrap();
    /// // shift(double(x)) = 2x + 2
    /// assert_eq!(shift.compose(&double).apply(&[3.0]), vec![8.0]);
    /// ```
    #[must_use]
    pub fn compose(&self, other: &Affine) -> Affine {
        assert_eq!(self.rank, other.rank, "transforms must have equal rank");
        let n = self.rank;
        let mut matrix = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += self.matrix[r * n + k] * other.matrix[k * n + c];
                }
                matrix[r * n + c] = acc;
            }
        }
        let translation = self.apply(&other.translation);
        Affine {
            rank: n,
            matrix,
            translation,
        }
    }

    /// Returns the inverse transform.
    ///
    /// Returns [`Error::Singular`] if the linear part is not invertible.
    ///
    /// ```
    /// use tpt_imaging_core::{Affine, Error};
    /// let t = Affine::new(1, vec![4.0], vec![2.0]).unwrap();
    /// assert_eq!(t.inverse().unwrap().apply(&[10.0]), vec![2.0]);
    /// let flat = Affine::new(1, vec![0.0], vec![0.0]).unwrap();
    /// assert_eq!(flat.inverse(), Err(Error::Singular));
    /// ```
    pub fn inverse(&self) -> Result<Affine> {
        let n = self.rank;
        let inv = invert_matrix(n, &self.matrix)?;
        let mut translation = vec![0.0; n];
        for r in 0..n {
            let mut acc = 0.0;
            for c in 0..n {
                acc += inv[r * n + c] * self.translation[c];
            }
            translation[r] = -acc;
        }
        Ok(Affine {
            rank: n,
            matrix: inv,
            translation,
        })
    }
}

/// Returns the `n x n` identity matrix, row-major.
pub(crate) fn identity_matrix(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

/// Inverts a row-major `n x n` matrix with Gauss-Jordan elimination and
/// partial pivoting.
pub(crate) fn invert_matrix(n: usize, m: &[f64]) -> Result<Vec<f64>> {
    let w = 2 * n;
    // Augmented matrix [M | I].
    let mut a = vec![0.0; n * w];
    for r in 0..n {
        for c in 0..n {
            a[r * w + c] = m[r * n + c];
        }
        a[r * w + n + r] = 1.0;
    }
    let scale = m
        .iter()
        .fold(0.0_f64, |acc, v| libm::fmax(acc, libm::fabs(*v)));
    let tol = 1e-12 * if scale > 0.0 { scale } else { 1.0 };

    for col in 0..n {
        // Pick the largest pivot in this column.
        let mut pivot = col;
        for r in col + 1..n {
            if libm::fabs(a[r * w + col]) > libm::fabs(a[pivot * w + col]) {
                pivot = r;
            }
        }
        if libm::fabs(a[pivot * w + col]) <= tol {
            return Err(Error::Singular);
        }
        if pivot != col {
            for c in 0..w {
                a.swap(col * w + c, pivot * w + c);
            }
        }
        let p = a[col * w + col];
        for c in 0..w {
            a[col * w + c] /= p;
        }
        for r in 0..n {
            if r != col {
                let factor = a[r * w + col];
                if factor != 0.0 {
                    for c in 0..w {
                        a[r * w + c] -= factor * a[col * w + c];
                    }
                }
            }
        }
    }

    let mut inv = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            inv[r * n + c] = a[r * w + n + c];
        }
    }
    Ok(inv)
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;

    #[test]
    fn apply_and_identity() {
        let t = Affine::new(2, vec![0.0, -1.0, 1.0, 0.0], vec![10.0, 20.0]).unwrap();
        // 90 degree rotation, then translation.
        assert_eq!(t.apply(&[1.0, 0.0]), vec![10.0, 21.0]);
        let id = Affine::identity(3).unwrap();
        assert_eq!(id.apply(&[1.0, 2.0, 3.0]), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn inverse_round_trips() {
        let t = Affine::new(
            3,
            vec![2.0, 0.5, 0.0, 0.0, 1.5, 0.2, 0.1, 0.0, 1.0],
            vec![-4.0, 3.0, 7.0],
        )
        .unwrap();
        let inv = t.inverse().unwrap();
        let p = [1.25, -2.0, 0.5];
        let q = inv.apply(&t.apply(&p));
        for (a, b) in p.iter().zip(q.iter()) {
            assert!(libm::fabs(a - b) < 1e-12);
        }
    }

    #[test]
    fn compose_matches_sequential_application() {
        let a = Affine::new(2, vec![2.0, 0.0, 0.0, 3.0], vec![1.0, 0.0]).unwrap();
        let b = Affine::new(2, vec![1.0, 1.0, 0.0, 1.0], vec![0.0, 5.0]).unwrap();
        let p = [0.3, 0.7];
        let direct = a.apply(&b.apply(&p));
        let composed = a.compose(&b).apply(&p);
        for (x, y) in direct.iter().zip(composed.iter()) {
            assert!(libm::fabs(x - y) < 1e-12);
        }
    }

    #[test]
    fn singular_matrix_is_rejected() {
        let t = Affine::new(2, vec![1.0, 2.0, 2.0, 4.0], vec![0.0, 0.0]).unwrap();
        assert_eq!(t.inverse(), Err(Error::Singular));
    }

    proptest::proptest! {
        // See border.rs: file-based failure persistence is rejected under Miri.
        #![proptest_config(proptest::prelude::ProptestConfig {
            failure_persistence: None,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn inverse_round_trip_for_well_conditioned_matrices(
            d0 in 0.5f64..3.0, d1 in 0.5f64..3.0, d2 in 0.5f64..3.0,
            off in -0.2f64..0.2,
            tx in -50.0f64..50.0, ty in -50.0f64..50.0, tz in -50.0f64..50.0,
            px in -100.0f64..100.0, py in -100.0f64..100.0, pz in -100.0f64..100.0,
        ) {
            // Diagonal plus a small shear keeps the matrix well conditioned.
            let m = vec![d0, off, 0.0, 0.0, d1, off, off, 0.0, d2];
            let t = Affine::new(3, m, vec![tx, ty, tz]).unwrap();
            let inv = t.inverse().unwrap();
            let p = [px, py, pz];
            let q = inv.apply(&t.apply(&p));
            for k in 0..3 {
                proptest::prop_assert!((q[k] - p[k]).abs() < 1e-9);
            }
        }
    }
}
