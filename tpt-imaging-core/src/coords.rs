//! Iteration over N-dimensional voxel indices.

use alloc::vec;
use alloc::vec::Vec;

/// Iterates over every index of a shape in first-axis-fastest order.
///
/// ```
/// use tpt_imaging_core::Coords;
/// let all: Vec<Vec<usize>> = Coords::new(&[2, 2]).collect();
/// assert_eq!(all, vec![vec![0, 0], vec![1, 0], vec![0, 1], vec![1, 1]]);
/// ```
#[derive(Debug, Clone)]
pub struct Coords {
    shape: Vec<usize>,
    next: Option<Vec<usize>>,
}

impl Coords {
    /// Creates an iterator over `shape`. An empty shape or a zero-size axis yields nothing.
    ///
    /// ```
    /// use tpt_imaging_core::Coords;
    /// assert_eq!(Coords::new(&[3, 0]).count(), 0);
    /// assert_eq!(Coords::new(&[2, 3]).count(), 6);
    /// ```
    pub fn new(shape: &[usize]) -> Self {
        let next = if shape.is_empty() || shape.contains(&0) {
            None
        } else {
            Some(vec![0; shape.len()])
        };
        Coords {
            shape: shape.to_vec(),
            next,
        }
    }
}

impl Iterator for Coords {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Vec<usize>> {
        let current = self.next.take()?;
        let mut successor = current.clone();
        for axis in 0..successor.len() {
            successor[axis] += 1;
            if successor[axis] < self.shape[axis] {
                self.next = Some(successor);
                return Some(current);
            }
            successor[axis] = 0;
        }
        // Every axis wrapped: `current` was the last index.
        Some(current)
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;

    #[test]
    fn visits_every_index_once() {
        let count = Coords::new(&[3, 2, 4]).count();
        assert_eq!(count, 24);
        let last = Coords::new(&[3, 2]).last().unwrap();
        assert_eq!(last, vec![2, 1]);
    }

    #[test]
    fn empty_shapes_yield_nothing() {
        assert_eq!(Coords::new(&[]).count(), 0);
        assert_eq!(Coords::new(&[3, 0]).count(), 0);
    }
}
