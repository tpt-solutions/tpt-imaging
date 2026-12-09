//! Topology checks and cavity filling for binary 3-D masks.
//!
//! Foreground voxels are grouped with 26-connectivity, and the background uses
//! 6-connectivity, which is the usual (26, 6) digital pair. A foreground component
//! is treated as the union of its closed unit cubes. Its Euler characteristic is
//! then `V - E + F - C` over that cube complex.
//!
//! For a solid with no cavities, the Euler characteristic is `1 - g`, where `g` is
//! the genus of its boundary. A ball has 1, a solid torus has 0, and a hollow shell
//! has 2 because it has an extra boundary component.
//!
//! [`correct_mask_topology`] fills background cavities that do not reach the border,
//! using [`fill_holes`], and it reports how many voxels were added. It returns an
//! error when the change exceeds the budget, or when any component is not genus 0.
//! Handle removal is not implemented, so a mask with a handle fails with
//! [`TopologyError::Handles`] instead of being edited silently. See ADR-007.

use std::fmt;

use tpt_imaging_core::{Error as CoreError, Image, Pixel};

use crate::{fill_holes, to_f64s};

/// Errors from topology checks and correction.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TopologyError {
    /// A core error, such as a rank mismatch.
    Core(CoreError),
    /// The mask has no foreground voxels, so it has no surface.
    Empty,
    /// Filling cavities would change more voxels than the budget allows.
    BudgetExceeded {
        /// Number of background voxels the fill would change.
        changed: usize,
        /// Maximum number allowed by the caller.
        budget: usize,
    },
    /// At least one component is not genus 0 after cavity filling. The field
    /// holds the Euler characteristic of each component. A value of 1 means
    /// genus 0, and smaller values mean handles.
    Handles {
        /// Euler characteristic of each 26-connected component.
        euler: Vec<i64>,
    },
}

impl From<CoreError> for TopologyError {
    fn from(e: CoreError) -> Self {
        TopologyError::Core(e)
    }
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TopologyError::Core(e) => write!(f, "{e}"),
            TopologyError::Empty => write!(f, "mask has no foreground voxels"),
            TopologyError::BudgetExceeded { changed, budget } => write!(
                f,
                "filling cavities changes {changed} voxels, over the budget of {budget}"
            ),
            TopologyError::Handles { euler } => write!(
                f,
                "{} component(s) are not genus 0 (Euler characteristics {euler:?}); handle removal is not implemented",
                euler.iter().filter(|&&c| c != 1).count()
            ),
        }
    }
}

impl std::error::Error for TopologyError {}

/// A mask after cavity filling, with the number of voxels that were added.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectedMask {
    /// Binary mask after filling: 1 is foreground, 0 is background.
    pub mask: Image<u8>,
    /// Number of background voxels that were turned to foreground.
    pub voxels_filled: usize,
    /// Euler characteristic of each 26-connected component. Every value is 1.
    pub euler: Vec<i64>,
}

/// Euler characteristic of each 26-connected foreground component of `mask`.
///
/// Foreground is any voxel with a value above 0.5. The array must be 3-D. The
/// components are numbered in raster order of their first voxel.
///
/// # Errors
///
/// Returns [`TopologyError::Core`] for a non-3-D array and [`TopologyError::Empty`]
/// if there is no foreground.
pub fn mask_euler_characteristics<T: Pixel>(mask: &Image<T>) -> Result<Vec<i64>, TopologyError> {
    let fg = check_and_foreground(mask)?;
    let (labels, count) = components26(mask, &fg);
    Ok(euler_per_label(mask, &fg, &labels, count))
}

/// Fills background cavities and checks that every component is genus 0.
///
/// `max_changed` caps how many background voxels may be filled. A mask whose
/// components are all genus 0 after filling is returned as a [`CorrectedMask`].
///
/// # Errors
///
/// - [`TopologyError::Core`] for a non-3-D array.
/// - [`TopologyError::Empty`] if there is no foreground.
/// - [`TopologyError::BudgetExceeded`] if filling would change more than `max_changed` voxels.
/// - [`TopologyError::Handles`] if any component is not genus 0 after filling.
pub fn correct_mask_topology<T: Pixel>(
    mask: &Image<T>,
    max_changed: usize,
) -> Result<CorrectedMask, TopologyError> {
    let fg = check_and_foreground(mask)?;
    let filled = fill_holes(mask, |v| v > 0.5)?;
    let voxels_filled = filled
        .data()
        .iter()
        .zip(&fg)
        .filter(|(&f, &orig)| f != 0 && !orig)
        .count();
    if voxels_filled > max_changed {
        return Err(TopologyError::BudgetExceeded {
            changed: voxels_filled,
            budget: max_changed,
        });
    }
    let filled_fg: Vec<bool> = filled.data().iter().map(|&f| f != 0).collect();
    let (labels, count) = components26(&filled, &filled_fg);
    let euler = euler_per_label(&filled, &filled_fg, &labels, count);
    if euler.iter().any(|&c| c != 1) {
        return Err(TopologyError::Handles { euler });
    }
    Ok(CorrectedMask {
        mask: filled,
        voxels_filled,
        euler,
    })
}

/// Checks that the array is 3-D and has some foreground, and returns the mask.
fn check_and_foreground<T: Pixel>(mask: &Image<T>) -> Result<Vec<bool>, TopologyError> {
    if mask.shape().len() != 3 {
        return Err(CoreError::RankMismatch {
            expected: 3,
            actual: mask.shape().len(),
        }
        .into());
    }
    let fg: Vec<bool> = to_f64s(mask).into_iter().map(|v| v > 0.5).collect();
    if !fg.iter().any(|&v| v) {
        return Err(TopologyError::Empty);
    }
    Ok(fg)
}

/// Flat index of voxel `c`, using the array's own strides.
fn index_of(strides: &[usize], c: [usize; 3]) -> usize {
    c[0] * strides[0] + c[1] * strides[1] + c[2] * strides[2]
}

/// Labels the 26-connected foreground components. Labels start at 1, in raster order.
/// Background voxels get 0. Returns the labels and the number of components.
fn components26<T: Pixel>(img: &Image<T>, fg: &[bool]) -> (Vec<u32>, usize) {
    let shape = img.shape();
    let strides = img.strides();
    let mut labels = vec![0u32; fg.len()];
    let mut count = 0u32;
    let mut stack: Vec<[usize; 3]> = Vec::new();
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            for x in 0..shape[0] {
                let c = [x, y, z];
                let i = index_of(strides, c);
                if !fg[i] || labels[i] != 0 {
                    continue;
                }
                count += 1;
                labels[i] = count;
                stack.push(c);
                while let Some(p) = stack.pop() {
                    for dz in -1isize..=1 {
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                let q =
                                    [p[0] as isize + dx, p[1] as isize + dy, p[2] as isize + dz];
                                if (0..3).any(|k| q[k] < 0 || q[k] >= shape[k] as isize) {
                                    continue;
                                }
                                let q = [q[0] as usize, q[1] as usize, q[2] as usize];
                                let j = index_of(strides, q);
                                if fg[j] && labels[j] == 0 {
                                    labels[j] = count;
                                    stack.push(q);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (labels, count as usize)
}

/// Euler characteristic of each label, from the closed-cube complex of the foreground.
///
/// Each voxel `p` contributes the 27 cells whose doubled coordinates are `2p + t`
/// for `t` in `{0, 1, 2}^3`. A cell with `k` odd coordinates has dimension `k`.
/// Cells shared between voxels are counted once, through a bitset over the doubled
/// grid. Each cell is credited to the label of the voxel that first produced it.
/// Voxels that share a cell are in one 26-component, so the choice does not matter.
fn euler_per_label<T: Pixel>(
    img: &Image<T>,
    fg: &[bool],
    labels: &[u32],
    count: usize,
) -> Vec<i64> {
    let shape = img.shape();
    let strides = img.strides();
    let dims = [2 * shape[0] + 1, 2 * shape[1] + 1, 2 * shape[2] + 1];
    let total = dims[0] * dims[1] * dims[2];
    let mut seen = vec![0u64; total.div_ceil(64)];
    let mut chi = vec![0i64; count];
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            for x in 0..shape[0] {
                let c = [x, y, z];
                let i = index_of(strides, c);
                if !fg[i] {
                    continue;
                }
                let label = (labels[i] - 1) as usize;
                for t in 0..27usize {
                    let q = [2 * x + t % 3, 2 * y + (t / 3) % 3, 2 * z + t / 9];
                    let key = q[0] + dims[0] * (q[1] + dims[1] * q[2]);
                    let (word, bit) = (key / 64, key % 64);
                    if seen[word] & (1u64 << bit) == 0 {
                        seen[word] |= 1u64 << bit;
                        let odd = q.iter().filter(|&&v| v % 2 == 1).count();
                        chi[label] += if odd % 2 == 0 { 1 } else { -1 };
                    }
                }
            }
        }
    }
    chi
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a `u8` mask of the given shape. `f` gives 1 or 0 for each voxel.
    fn mask(shape: [usize; 3], f: impl Fn([usize; 3]) -> u8) -> Image<u8> {
        let strides = [1, shape[0], shape[0] * shape[1]];
        let mut data = vec![0u8; shape[0] * shape[1] * shape[2]];
        for z in 0..shape[2] {
            for y in 0..shape[1] {
                for x in 0..shape[0] {
                    data[index_of(&strides, [x, y, z])] = f([x, y, z]);
                }
            }
        }
        Image::from_vec(&shape, data).unwrap()
    }

    #[test]
    fn single_voxel_is_a_ball() {
        let m = mask([3, 3, 3], |c| u8::from(c == [1, 1, 1]));
        assert_eq!(mask_euler_characteristics(&m).unwrap(), vec![1]);
    }

    #[test]
    fn two_separated_voxels_are_two_balls() {
        let m = mask([5, 3, 3], |c| u8::from(c == [0, 0, 0] || c == [4, 2, 2]));
        assert_eq!(mask_euler_characteristics(&m).unwrap(), vec![1, 1]);
    }

    #[test]
    fn diagonal_neighbours_are_one_component() {
        // 26-connectivity joins voxels that touch along an edge.
        let m = mask([3, 3, 3], |c| u8::from(c == [0, 0, 0] || c == [1, 1, 0]));
        assert_eq!(mask_euler_characteristics(&m).unwrap(), vec![1]);
    }

    #[test]
    fn solid_cube_is_a_ball() {
        let m = mask([3, 3, 3], |_| 1);
        assert_eq!(mask_euler_characteristics(&m).unwrap(), vec![1]);
    }

    #[test]
    fn hollow_shell_has_two_boundaries() {
        // The outer faces of a 5 x 5 x 5 cube, so the central 3 x 3 x 3 block is a cavity.
        let shell = mask([5, 5, 5], |c| u8::from(c.iter().any(|&v| v == 0 || v == 4)));
        assert_eq!(mask_euler_characteristics(&shell).unwrap(), vec![2]);
    }

    #[test]
    fn cavity_is_filled_and_counted() {
        let shell = mask([5, 5, 5], |c| u8::from(c.iter().any(|&v| v == 0 || v == 4)));
        let out = correct_mask_topology(&shell, 27).unwrap();
        assert_eq!(out.voxels_filled, 27);
        assert_eq!(out.euler, vec![1]);
        assert!(out.mask.data().iter().all(|&v| v == 1));
    }

    #[test]
    fn budget_limits_the_fill() {
        let shell = mask([5, 5, 5], |c| u8::from(c.iter().any(|&v| v == 0 || v == 4)));
        assert_eq!(
            correct_mask_topology(&shell, 26),
            Err(TopologyError::BudgetExceeded {
                changed: 27,
                budget: 26
            })
        );
    }

    #[test]
    fn solid_torus_is_reported_not_edited() {
        // A 9 x 9 x 3 block with a 3 x 3 column removed through the middle. The
        // column reaches the border, so it is not a cavity and filling does not
        // touch it. The Euler characteristic is 0, which is a handle.
        let m = mask([9, 9, 3], |c| {
            let hole = (3..6).contains(&c[0]) && (3..6).contains(&c[1]);
            u8::from(!hole)
        });
        assert_eq!(mask_euler_characteristics(&m).unwrap(), vec![0]);
        match correct_mask_topology(&m, usize::MAX) {
            Err(TopologyError::Handles { euler }) => assert_eq!(euler, vec![0]),
            other => panic!("expected Handles, got {other:?}"),
        }
    }

    #[test]
    fn empty_mask_is_rejected() {
        let m = mask([3, 3, 3], |_| 0);
        assert_eq!(mask_euler_characteristics(&m), Err(TopologyError::Empty));
        assert_eq!(correct_mask_topology(&m, 0), Err(TopologyError::Empty));
    }

    #[test]
    fn two_dimensional_input_is_rejected() {
        let m = Image::from_vec(&[3, 3], vec![1u8; 9]).unwrap();
        assert!(matches!(
            mask_euler_characteristics(&m),
            Err(TopologyError::Core(CoreError::RankMismatch { .. }))
        ));
    }
}
