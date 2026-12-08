//! Spatial indexing: axis-aligned boxes and a uniform grid index over points.

use alloc::vec;
use alloc::vec::Vec;

use crate::coords::Coords;
use crate::error::{Error, Result};
use crate::geometry::Geometry;

/// Upper bound on the number of buckets a [`GridIndex`] may allocate.
///
/// ```
/// use tpt_imaging_core::{Aabb, GridIndex, MAX_GRID_CELLS};
/// let bounds = Aabb::new(vec![0.0, 0.0], vec![1.0e6, 1.0e6]).unwrap();
/// assert!(GridIndex::new(bounds, 1.0).is_err());
/// assert_eq!(MAX_GRID_CELLS, 1 << 24);
/// ```
pub const MAX_GRID_CELLS: usize = 1 << 24;

/// An axis-aligned bounding box in physical (or any) coordinates.
///
/// ```
/// use tpt_imaging_core::Aabb;
/// let a = Aabb::new(vec![0.0, 0.0], vec![4.0, 2.0]).unwrap();
/// let b = Aabb::new(vec![3.0, 1.0], vec![6.0, 5.0]).unwrap();
/// assert!(a.contains(&[1.0, 1.0]));
/// assert!(a.intersects(&b));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Aabb {
    min: Vec<f64>,
    max: Vec<f64>,
}

impl Aabb {
    /// Creates a box. Requires `min.len() == max.len()`, finite values, and `min <= max`.
    ///
    /// ```
    /// use tpt_imaging_core::Aabb;
    /// assert!(Aabb::new(vec![0.0], vec![1.0]).is_ok());
    /// assert!(Aabb::new(vec![2.0], vec![1.0]).is_err());
    /// ```
    pub fn new(min: Vec<f64>, max: Vec<f64>) -> Result<Self> {
        if min.len() != max.len() {
            return Err(Error::RankMismatch {
                expected: min.len(),
                actual: max.len(),
            });
        }
        if min.is_empty() {
            return Err(Error::EmptyShape);
        }
        if min.iter().chain(max.iter()).any(|v| !v.is_finite())
            || min.iter().zip(&max).any(|(a, b)| a > b)
        {
            return Err(Error::InvalidDirection);
        }
        Ok(Aabb { min, max })
    }

    /// Smallest box containing all `points`. Returns `None` for an empty set.
    ///
    /// ```
    /// use tpt_imaging_core::Aabb;
    /// let pts = vec![vec![1.0, 5.0], vec![-2.0, 3.0], vec![0.0, 7.0]];
    /// let bb = Aabb::of_points(&pts).unwrap().unwrap();
    /// assert_eq!(bb.min(), &[-2.0, 3.0]);
    /// assert_eq!(bb.max(), &[1.0, 7.0]);
    /// ```
    pub fn of_points(points: &[Vec<f64>]) -> Option<Result<Self>> {
        let first = points.first()?;
        let mut min = first.clone();
        let mut max = first.clone();
        for p in &points[1..] {
            for (k, &v) in p.iter().enumerate() {
                if k < min.len() {
                    min[k] = libm::fmin(min[k], v);
                    max[k] = libm::fmax(max[k], v);
                }
            }
        }
        Some(Aabb::new(min, max))
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.min.len()
    }

    /// Lower corner.
    pub fn min(&self) -> &[f64] {
        &self.min
    }

    /// Upper corner.
    pub fn max(&self) -> &[f64] {
        &self.max
    }

    /// Whether `point` lies inside the box (boundaries included).
    pub fn contains(&self, point: &[f64]) -> bool {
        point.len() == self.rank()
            && point
                .iter()
                .enumerate()
                .all(|(k, &v)| v >= self.min[k] && v <= self.max[k])
    }

    /// Whether two boxes overlap (touching counts as overlapping).
    pub fn intersects(&self, other: &Aabb) -> bool {
        self.rank() == other.rank()
            && (0..self.rank()).all(|k| self.min[k] <= other.max[k] && other.min[k] <= self.max[k])
    }

    /// Smallest box containing both inputs.
    ///
    /// ```
    /// use tpt_imaging_core::Aabb;
    /// let a = Aabb::new(vec![0.0, 0.0], vec![1.0, 1.0]).unwrap();
    /// let b = Aabb::new(vec![3.0, -1.0], vec![4.0, 0.5]).unwrap();
    /// let u = a.union(&b).unwrap();
    /// assert_eq!(u.min(), &[0.0, -1.0]);
    /// assert_eq!(u.max(), &[4.0, 1.0]);
    /// ```
    pub fn union(&self, other: &Aabb) -> Result<Aabb> {
        if self.rank() != other.rank() {
            return Err(Error::RankMismatch {
                expected: self.rank(),
                actual: other.rank(),
            });
        }
        let min = (0..self.rank())
            .map(|k| libm::fmin(self.min[k], other.min[k]))
            .collect();
        let max = (0..self.rank())
            .map(|k| libm::fmax(self.max[k], other.max[k]))
            .collect();
        Aabb::new(min, max)
    }
}

/// Physical bounding box of a voxel grid, measured between voxel centres.
///
/// Computed from the corners of the grid, so it is exact for any orientation.
///
/// ```
/// use tpt_imaging_core::{image_bounds, Geometry};
/// let g = Geometry::new(vec![2.0, 1.0], vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
/// let bb = image_bounds(&[4, 3], &g).unwrap();
/// assert_eq!(bb.min(), &[0.0, 0.0]);
/// assert_eq!(bb.max(), &[6.0, 2.0]);
/// ```
pub fn image_bounds(shape: &[usize], geometry: &Geometry) -> Result<Aabb> {
    if shape.len() != geometry.rank() {
        return Err(Error::RankMismatch {
            expected: shape.len(),
            actual: geometry.rank(),
        });
    }
    let to_phys = geometry.voxel_to_physical();
    let corners: Vec<Vec<f64>> = Coords::new(&vec![2; shape.len()])
        .map(|c| {
            let idx: Vec<f64> = c
                .iter()
                .zip(shape)
                .map(|(&bit, &n)| if bit == 0 { 0.0 } else { (n - 1) as f64 })
                .collect();
            to_phys.apply(&idx)
        })
        .collect();
    Aabb::of_points(&corners).ok_or(Error::EmptyShape)?
}

/// A uniform-grid index over points with ids, for box queries.
///
/// Points outside the index bounds are clamped into the nearest edge cell, so
/// nothing is lost. Queries still test each candidate exactly.
///
/// ```
/// use tpt_imaging_core::{Aabb, GridIndex};
/// let bounds = Aabb::new(vec![0.0, 0.0], vec![10.0, 10.0]).unwrap();
/// let mut index = GridIndex::new(bounds, 2.0).unwrap();
/// index.insert(7, &[1.0, 1.0]).unwrap();
/// index.insert(9, &[8.0, 8.0]).unwrap();
/// let near_origin = Aabb::new(vec![0.0, 0.0], vec![2.0, 2.0]).unwrap();
/// assert_eq!(index.query(&near_origin).unwrap(), vec![7]);
/// ```
#[derive(Debug, Clone)]
pub struct GridIndex {
    bounds: Aabb,
    cell: f64,
    dims: Vec<usize>,
    buckets: Vec<Vec<(usize, Vec<f64>)>>,
}

impl GridIndex {
    /// Creates an empty index over `bounds` with cubic cells of side `cell`.
    ///
    /// Returns [`Error::CapacityExceeded`] if the grid would need more than
    /// [`MAX_GRID_CELLS`] buckets. Use a larger cell size in that case.
    ///
    /// ```
    /// use tpt_imaging_core::{Aabb, GridIndex};
    /// let bounds = Aabb::new(vec![0.0], vec![10.0]).unwrap();
    /// assert!(GridIndex::new(bounds.clone(), 2.5).is_ok());
    /// assert!(GridIndex::new(bounds, 0.0).is_err());
    /// ```
    pub fn new(bounds: Aabb, cell: f64) -> Result<Self> {
        if !(cell.is_finite() && cell > 0.0) {
            return Err(Error::InvalidSpacing { axis: 0 });
        }
        let mut dims = Vec::with_capacity(bounds.rank());
        let mut total = 1usize;
        for k in 0..bounds.rank() {
            let extent = bounds.max[k] - bounds.min[k];
            let n = libm::fmax(libm::ceil(extent / cell), 1.0) as usize;
            total = total.checked_mul(n).ok_or(Error::CapacityExceeded)?;
            if total > MAX_GRID_CELLS {
                return Err(Error::CapacityExceeded);
            }
            dims.push(n);
        }
        Ok(GridIndex {
            bounds,
            cell,
            dims,
            buckets: vec![Vec::new(); total],
        })
    }

    /// Number of stored points.
    pub fn len(&self) -> usize {
        self.buckets.iter().map(Vec::len).sum()
    }

    /// Whether the index holds no points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn cell_coord(&self, axis: usize, v: f64) -> usize {
        let f = libm::floor((v - self.bounds.min[axis]) / self.cell);
        let clamped = if f.is_nan() {
            0.0
        } else {
            libm::fmin(libm::fmax(f, 0.0), (self.dims[axis] - 1) as f64)
        };
        clamped as usize
    }

    fn bucket_of(&self, point: &[f64]) -> usize {
        let mut off = 0;
        let mut stride = 1;
        for k in 0..self.dims.len() {
            off += self.cell_coord(k, point[k]) * stride;
            stride *= self.dims[k];
        }
        off
    }

    /// Inserts a point with an id.
    ///
    /// ```
    /// use tpt_imaging_core::{Aabb, GridIndex};
    /// let mut index = GridIndex::new(Aabb::new(vec![0.0], vec![4.0]).unwrap(), 1.0).unwrap();
    /// index.insert(0, &[0.5]).unwrap();
    /// assert_eq!(index.len(), 1);
    /// assert!(index.insert(1, &[0.5, 0.5]).is_err()); // wrong rank
    /// ```
    pub fn insert(&mut self, id: usize, point: &[f64]) -> Result<()> {
        if point.len() != self.bounds.rank() {
            return Err(Error::RankMismatch {
                expected: self.bounds.rank(),
                actual: point.len(),
            });
        }
        if point.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidDirection);
        }
        let b = self.bucket_of(point);
        self.buckets[b].push((id, point.to_vec()));
        Ok(())
    }

    /// Returns the ids of all points inside `query` (boundaries included).
    ///
    /// ```
    /// use tpt_imaging_core::{Aabb, GridIndex};
    /// let mut index = GridIndex::new(Aabb::new(vec![0.0], vec![10.0]).unwrap(), 1.0).unwrap();
    /// index.insert(3, &[2.0]).unwrap();
    /// index.insert(4, &[6.0]).unwrap();
    /// let hits = index.query(&Aabb::new(vec![1.0], vec![2.0]).unwrap()).unwrap();
    /// assert_eq!(hits, vec![3]);
    /// ```
    pub fn query(&self, query: &Aabb) -> Result<Vec<usize>> {
        if query.rank() != self.bounds.rank() {
            return Err(Error::RankMismatch {
                expected: self.bounds.rank(),
                actual: query.rank(),
            });
        }
        let lo: Vec<usize> = (0..query.rank())
            .map(|k| self.cell_coord(k, query.min[k]))
            .collect();
        let hi: Vec<usize> = (0..query.rank())
            .map(|k| self.cell_coord(k, query.max[k]))
            .collect();
        let span: Vec<usize> = (0..query.rank()).map(|k| hi[k] - lo[k] + 1).collect();

        let mut out = Vec::new();
        for offset in Coords::new(&span) {
            let cell: Vec<usize> = offset.iter().zip(&lo).map(|(o, l)| o + l).collect();
            let mut b = 0;
            let mut stride = 1;
            for k in 0..cell.len() {
                b += cell[k] * stride;
                stride *= self.dims[k];
            }
            for (id, p) in &self.buckets[b] {
                if query.contains(p) {
                    out.push(*id);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;

    #[test]
    fn box_relations() {
        let a = Aabb::new(vec![0.0, 0.0], vec![2.0, 2.0]).unwrap();
        let b = Aabb::new(vec![2.0, 1.0], vec![3.0, 4.0]).unwrap();
        let c = Aabb::new(vec![5.0, 5.0], vec![6.0, 6.0]).unwrap();
        assert!(a.intersects(&b));
        assert!(!a.intersects(&c));
        assert!(a.contains(&[2.0, 0.0]));
        assert_eq!(a.union(&c).unwrap().max(), &[6.0, 6.0]);
        assert!(Aabb::new(vec![1.0], vec![0.0]).is_err());
    }

    #[test]
    fn grid_query_matches_brute_force() {
        let bounds = Aabb::new(vec![0.0, 0.0, 0.0], vec![10.0, 10.0, 10.0]).unwrap();
        let mut idx = GridIndex::new(bounds, 2.0).unwrap();
        let mut pts = Vec::new();
        let mut seed = 12345u64;
        for id in 0..200 {
            let mut p = Vec::new();
            for _ in 0..3 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                p.push((seed >> 33) as f64 / (1u64 << 31) as f64 * 10.0);
            }
            idx.insert(id, &p).unwrap();
            pts.push(p);
        }
        let q = Aabb::new(vec![2.5, 1.0, 3.0], vec![6.0, 7.5, 9.0]).unwrap();
        let mut got = idx.query(&q).unwrap();
        got.sort_unstable();
        let expected: Vec<usize> = (0..pts.len()).filter(|&i| q.contains(&pts[i])).collect();
        assert_eq!(got, expected);
        assert_eq!(idx.len(), 200);
    }

    #[test]
    fn oversized_grid_is_refused() {
        let bounds = Aabb::new(vec![0.0; 3], vec![1000.0; 3]).unwrap();
        assert_eq!(
            GridIndex::new(bounds, 0.001).err(),
            Some(Error::CapacityExceeded)
        );
    }

    #[test]
    fn image_bounds_cover_voxel_centres() {
        let g = Geometry::new(vec![2.0, 1.0], vec![1.0, 1.0], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let b = image_bounds(&[3, 2], &g).unwrap();
        assert_eq!(b.min(), &[1.0, 1.0]);
        assert_eq!(b.max(), &[5.0, 2.0]);
    }
}
