//! Physical space description of a voxel grid.

use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::transform::{identity_matrix, Affine};

/// Spacing, origin and direction of a voxel grid in physical space.
///
/// ```
/// use tpt_imaging_core::Geometry;
/// let g = Geometry::new(vec![2.0, 2.0], vec![10.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
/// assert_eq!(g.voxel_to_physical().apply(&[1.0, 1.0]), vec![12.0, 2.0]);
/// ```
///
/// A voxel index `i` maps to the physical point
/// `origin + direction * diag(spacing) * i`. Voxel indices refer to voxel
/// centres. Physical coordinates use the RAS+ convention (x towards the
/// subject's right, y anterior, z superior), matching NIfTI.
///
/// `direction` is a row-major `rank x rank` matrix. Column `k` is the physical
/// direction of voxel axis `k`.
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    spacing: Vec<f64>,
    origin: Vec<f64>,
    direction: Vec<f64>,
}

impl Geometry {
    /// Creates a geometry after validating every component.
    ///
    /// ```
    /// use tpt_imaging_core::Geometry;
    /// let ok = Geometry::new(vec![1.0, 2.0], vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]);
    /// assert!(ok.is_ok());
    /// let bad = Geometry::new(vec![1.0, -2.0], vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]);
    /// assert!(bad.is_err()); // negative spacing on axis 1
    /// ```
    pub fn new(spacing: Vec<f64>, origin: Vec<f64>, direction: Vec<f64>) -> Result<Self> {
        let rank = spacing.len();
        if rank == 0 {
            return Err(Error::EmptyShape);
        }
        if origin.len() != rank {
            return Err(Error::RankMismatch {
                expected: rank,
                actual: origin.len(),
            });
        }
        if direction.len() != rank * rank {
            return Err(Error::LengthMismatch {
                expected: rank * rank,
                actual: direction.len(),
            });
        }
        for (axis, s) in spacing.iter().enumerate() {
            if !(s.is_finite() && *s > 0.0) {
                return Err(Error::InvalidSpacing { axis });
            }
        }
        if origin
            .iter()
            .chain(direction.iter())
            .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidDirection);
        }
        Ok(Geometry {
            spacing,
            origin,
            direction,
        })
    }

    /// Unit spacing, zero origin, identity direction.
    ///
    /// ```
    /// use tpt_imaging_core::Geometry;
    /// let g = Geometry::identity(3).unwrap();
    /// assert_eq!(g.spacing(), &[1.0, 1.0, 1.0]);
    /// assert_eq!(g.origin(), &[0.0, 0.0, 0.0]);
    /// ```
    pub fn identity(rank: usize) -> Result<Self> {
        Self::new(
            alloc::vec![1.0; rank],
            alloc::vec![0.0; rank],
            identity_matrix(rank),
        )
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.spacing.len()
    }

    /// Voxel spacing per axis.
    pub fn spacing(&self) -> &[f64] {
        &self.spacing
    }

    /// Physical position of the centre of voxel `(0, 0, ...)`.
    pub fn origin(&self) -> &[f64] {
        &self.origin
    }

    /// Row-major direction matrix (columns are axis directions).
    pub fn direction(&self) -> &[f64] {
        &self.direction
    }

    /// Affine map from voxel indices to physical coordinates.
    ///
    /// ```
    /// use tpt_imaging_core::Geometry;
    /// let g = Geometry::new(vec![0.5, 0.5], vec![1.0, 2.0], vec![0.0, 1.0, 1.0, 0.0]).unwrap();
    /// // Voxel (4, 2) lies at origin + swapped, scaled axes.
    /// assert_eq!(g.voxel_to_physical().apply(&[4.0, 2.0]), vec![2.0, 4.0]);
    /// ```
    pub fn voxel_to_physical(&self) -> Affine {
        let n = self.rank();
        let mut m = Vec::with_capacity(n * n);
        for r in 0..n {
            for c in 0..n {
                m.push(self.direction[r * n + c] * self.spacing[c]);
            }
        }
        Affine::new(n, m, self.origin.clone()).expect("validated geometry")
    }

    /// Affine map from physical coordinates to voxel indices.
    ///
    /// Returns [`Error::Singular`] only if the direction matrix is degenerate.
    ///
    /// ```
    /// use tpt_imaging_core::Geometry;
    /// let g = Geometry::new(vec![2.0], vec![10.0], vec![1.0]).unwrap();
    /// assert_eq!(g.physical_to_voxel().unwrap().apply(&[14.0]), vec![2.0]);
    /// ```
    pub fn physical_to_voxel(&self) -> Result<Affine> {
        self.voxel_to_physical().inverse()
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;

    #[test]
    fn voxel_to_physical_applies_spacing_and_origin() {
        let g = Geometry::new(
            alloc::vec![2.0, 0.5],
            alloc::vec![10.0, -3.0],
            identity_matrix(2),
        )
        .unwrap();
        assert_eq!(
            g.voxel_to_physical().apply(&[4.0, 2.0]),
            alloc::vec![18.0, -2.0]
        );
        let back = g.physical_to_voxel().unwrap().apply(&[18.0, -2.0]);
        assert!(libm::fabs(back[0] - 4.0) < 1e-12 && libm::fabs(back[1] - 2.0) < 1e-12);
    }

    #[test]
    fn invalid_spacing_is_rejected() {
        let err = Geometry::new(
            alloc::vec![1.0, 0.0],
            alloc::vec![0.0, 0.0],
            identity_matrix(2),
        );
        assert_eq!(err, Err(Error::InvalidSpacing { axis: 1 }));
    }
}
