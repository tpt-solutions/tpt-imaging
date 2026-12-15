//! Topology checks, cavity filling and thin-handle removal for binary 3-D masks.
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
//! [`correct_mask_topology`] does two things, in order:
//!
//! 1. It fills background cavities that do not reach the border, using
//!    [`fill_holes`].
//! 2. It removes single voxels that cut a thin handle. A voxel qualifies only if
//!    removing it raises the Euler characteristic by exactly 1, keeps its
//!    component connected, and does not create a new cavity. The scan is greedy,
//!    so it can miss a cut that needs several voxels removed together.
//!
//! Every changed voxel counts toward the budget. If a component still has a
//! handle after that, the function returns [`TopologyError::Handles`] and does not
//! return an edited mask. Thick handles are reported this way. See ADR-007.

use std::fmt;

use tpt_imaging_core::{Error as CoreError, Image, Pixel};

use crate::{fill_holes, to_f64s};

/// Errors from topology checks and correction.
///
/// ```
/// use tpt_imaging_core::phantom::sphere;
/// use tpt_imaging_process::{correct_mask_topology, TopologyError};
/// // A mask with no foreground voxels has no surface to check.
/// let empty = sphere::<u8>(&[8, 8, 8], &[4.0, 4.0, 4.0], 2.0, 0.0).unwrap();
/// assert_eq!(correct_mask_topology(&empty, 0).unwrap_err(), TopologyError::Empty);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TopologyError {
    /// A core error, such as a rank mismatch.
    Core(CoreError),
    /// The mask has no foreground voxels, so it has no surface.
    Empty,
    /// The correction would change more voxels than the budget allows.
    BudgetExceeded {
        /// Number of voxels changed so far, including the one that exceeded the budget.
        changed: usize,
        /// Maximum number allowed by the caller.
        budget: usize,
    },
    /// At least one component is not genus 0, and no single-voxel cut removes its
    /// handle. The field holds the Euler characteristic of each component. A value
    /// of 1 means genus 0, and smaller values mean handles.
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
                "correction changes {changed} voxels, over the budget of {budget}"
            ),
            TopologyError::Handles { euler } => write!(
                f,
                "{} component(s) are not genus 0 (Euler characteristics {euler:?}) and no single-voxel cut removes the handle",
                euler.iter().filter(|&&c| c != 1).count()
            ),
        }
    }
}

impl std::error::Error for TopologyError {}

/// A mask after correction, with the number of voxels changed.
///
/// ```
/// use tpt_imaging_core::phantom::sphere;
/// use tpt_imaging_process::correct_mask_topology;
/// // A solid ball is genus 0 already, so nothing is filled or removed.
/// let ball = sphere::<u8>(&[16, 16, 16], &[8.0, 8.0, 8.0], 5.0, 1.0).unwrap();
/// let c = correct_mask_topology(&ball, 100).unwrap();
/// assert_eq!(c.euler, vec![1]);
/// assert_eq!((c.voxels_filled, c.voxels_removed), (0, 0));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectedMask {
    /// Binary mask after correction: 1 is foreground, 0 is background.
    pub mask: Image<u8>,
    /// Number of background voxels turned to foreground by cavity filling.
    pub voxels_filled: usize,
    /// Number of foreground voxels removed to cut thin handles.
    pub voxels_removed: usize,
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
    let (labels, count) = components26(mask.shape(), mask.strides(), &fg);
    Ok(euler_per_label(
        mask.shape(),
        mask.strides(),
        &fg,
        &labels,
        count,
    ))
}

/// Fills background cavities, cuts thin handles, and checks that every component
/// is genus 0.
///
/// `max_changed` caps the total number of voxels changed, counting fills and
/// removals together. The result is a [`CorrectedMask`] only if every component
/// is genus 0 at the end.
///
/// # Errors
///
/// - [`TopologyError::Core`] for a non-3-D array.
/// - [`TopologyError::Empty`] if there is no foreground.
/// - [`TopologyError::BudgetExceeded`] if the correction would change more than `max_changed` voxels.
/// - [`TopologyError::Handles`] if a component keeps a handle that no single-voxel cut removes.
pub fn correct_mask_topology<T: Pixel>(
    mask: &Image<T>,
    max_changed: usize,
) -> Result<CorrectedMask, TopologyError> {
    let shape = mask.shape();
    let strides = mask.strides();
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

    let mut cur: Vec<bool> = filled.data().iter().map(|&f| f != 0).collect();
    let mut voxels_removed = 0usize;
    let euler = loop {
        let (labels, count) = components26(shape, strides, &cur);
        let euler = euler_per_label(shape, strides, &cur, &labels, count);
        if euler.iter().all(|&c| c == 1) {
            break euler;
        }
        let Some(p) = find_handle_cut(shape, strides, &cur) else {
            return Err(TopologyError::Handles { euler });
        };
        let changed = voxels_filled + voxels_removed + 1;
        if changed > max_changed {
            return Err(TopologyError::BudgetExceeded {
                changed,
                budget: max_changed,
            });
        }
        cur[p] = false;
        voxels_removed += 1;
    };

    let data: Vec<u8> = cur.iter().map(|&b| u8::from(b)).collect();
    Ok(CorrectedMask {
        mask: Image::from_vec(shape, data)?,
        voxels_filled,
        voxels_removed,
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

/// The 26 neighbour offsets.
fn offsets26() -> impl Iterator<Item = [isize; 3]> {
    (-1isize..=1)
        .flat_map(|dz| (-1isize..=1).flat_map(move |dy| (-1isize..=1).map(move |dx| [dx, dy, dz])))
        .filter(|d| *d != [0, 0, 0])
}

/// Offset `c` by `d`, or `None` if it leaves the array.
fn step(shape: &[usize], c: [usize; 3], d: [isize; 3]) -> Option<[usize; 3]> {
    let mut out = [0usize; 3];
    for k in 0..3 {
        let v = c[k] as isize + d[k];
        if v < 0 || v >= shape[k] as isize {
            return None;
        }
        out[k] = v as usize;
    }
    Some(out)
}

/// Labels the 26-connected foreground components. Labels start at 1, in raster order.
/// Background voxels get 0. Returns the labels and the number of components.
fn components26(shape: &[usize], strides: &[usize], fg: &[bool]) -> (Vec<u32>, usize) {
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
                    for d in offsets26() {
                        if let Some(q) = step(shape, p, d) {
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
    (labels, count as usize)
}

/// Euler characteristic of each label, from the closed-cube complex of the foreground.
///
/// Each voxel `p` contributes the 27 cells whose doubled coordinates are `2p + t`
/// for `t` in `{0, 1, 2}^3`. A cell with `k` odd coordinates has dimension `k`.
/// Cells shared between voxels are counted once, through a bitset over the doubled
/// grid. Each cell is credited to the label of the voxel that first produced it.
/// Voxels that share a cell are in one 26-component, so the choice does not matter.
fn euler_per_label(
    shape: &[usize],
    strides: &[usize],
    fg: &[bool],
    labels: &[u32],
    count: usize,
) -> Vec<i64> {
    let dims = [2 * shape[0] + 1, 2 * shape[1] + 1, 2 * shape[2] + 1];
    let total = dims[0] * dims[1] * dims[2];
    let mut seen = vec![0u64; total.div_ceil(64)];
    let mut chi = vec![0i64; count];
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            for x in 0..shape[0] {
                let i = index_of(strides, [x, y, z]);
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

/// Change in the Euler characteristic if voxel `p` is removed.
///
/// A cell of `p` disappears if no other foreground voxel contains it. The change
/// is minus the sum of `(-1)^dim` over the disappearing cells.
fn removal_euler_change(shape: &[usize], strides: &[usize], fg: &[bool], p: [usize; 3]) -> i64 {
    let mut lost = 0i64;
    for t in 0..27usize {
        let q = [2 * p[0] + t % 3, 2 * p[1] + (t / 3) % 3, 2 * p[2] + t / 9];
        if !cell_held_by_other(shape, strides, fg, p, q) {
            let odd = q.iter().filter(|&&v| v % 2 == 1).count();
            lost += if odd % 2 == 0 { 1 } else { -1 };
        }
    }
    -lost
}

/// Whether a foreground voxel other than `p` contains doubled cell `q`.
///
/// Voxel `v` contains `q` when `2 v_k <= q_k <= 2 v_k + 2` on every axis.
fn cell_held_by_other(
    shape: &[usize],
    strides: &[usize],
    fg: &[bool],
    p: [usize; 3],
    q: [usize; 3],
) -> bool {
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for k in 0..3 {
        let qk = q[k] as isize;
        // v_k in [ceil((qk - 2) / 2), floor(qk / 2)], clipped to the array.
        let l = (qk - 1).div_euclid(2).max(0);
        let h = qk.div_euclid(2).min(shape[k] as isize - 1);
        if l > h {
            return false;
        }
        lo[k] = l as usize;
        hi[k] = h as usize;
    }
    for z in lo[2]..=hi[2] {
        for y in lo[1]..=hi[1] {
            for x in lo[0]..=hi[0] {
                let v = [x, y, z];
                if v != p && fg[index_of(strides, v)] {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether removing `p` keeps all of its foreground 26-neighbours in one component.
fn keeps_connected(shape: &[usize], strides: &[usize], fg: &[bool], p: [usize; 3]) -> bool {
    let nbrs: Vec<[usize; 3]> = offsets26()
        .filter_map(|d| step(shape, p, d))
        .filter(|&q| fg[index_of(strides, q)])
        .collect();
    if nbrs.len() < 2 {
        return true;
    }
    let mut visited = vec![false; fg.len()];
    visited[index_of(strides, p)] = true;
    visited[index_of(strides, nbrs[0])] = true;
    let mut stack = vec![nbrs[0]];
    let mut reached = 1usize;
    while let Some(c) = stack.pop() {
        for d in offsets26() {
            if let Some(q) = step(shape, c, d) {
                let j = index_of(strides, q);
                if fg[j] && !visited[j] {
                    visited[j] = true;
                    stack.push(q);
                    if nbrs.contains(&q) {
                        reached += 1;
                    }
                }
            }
        }
    }
    reached == nbrs.len()
}

/// Whether `p` has a 6-neighbour that is background or outside the array. If not,
/// removing `p` would leave an isolated background voxel, which is a new cavity.
fn has_background_face_neighbour(
    shape: &[usize],
    strides: &[usize],
    fg: &[bool],
    p: [usize; 3],
) -> bool {
    let faces = [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ];
    faces.iter().any(|&d| match step(shape, p, d) {
        None => true,
        Some(q) => !fg[index_of(strides, q)],
    })
}

/// Index of the first foreground voxel (in raster order) whose removal cuts a
/// handle without disconnecting its component or creating a cavity.
fn find_handle_cut(shape: &[usize], strides: &[usize], fg: &[bool]) -> Option<usize> {
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            for x in 0..shape[0] {
                let p = [x, y, z];
                let i = index_of(strides, p);
                if !fg[i] {
                    continue;
                }
                if removal_euler_change(shape, strides, fg, p) != 1 {
                    continue;
                }
                if !has_background_face_neighbour(shape, strides, fg, p) {
                    continue;
                }
                if keeps_connected(shape, strides, fg, p) {
                    return Some(i);
                }
            }
        }
    }
    None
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

    /// A 9 x 9 x 1 square ring of width 1: a single-voxel-thick loop of 24 voxels.
    fn thin_ring() -> Image<u8> {
        mask([9, 9, 1], |c| {
            u8::from((c[0] as isize - 4).abs().max((c[1] as isize - 4).abs()) == 3)
        })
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
    fn thin_ring_is_a_handle() {
        assert_eq!(mask_euler_characteristics(&thin_ring()).unwrap(), vec![0]);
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
        assert_eq!(out.voxels_removed, 0);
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
    fn thin_ring_is_cut_by_removing_one_voxel() {
        let out = correct_mask_topology(&thin_ring(), 1).unwrap();
        assert_eq!(out.voxels_filled, 0);
        assert_eq!(out.voxels_removed, 1);
        assert_eq!(out.euler, vec![1]);
        let kept: usize = out.mask.data().iter().map(|&v| usize::from(v)).sum();
        assert_eq!(kept, 23);
    }

    #[test]
    fn thin_ring_cut_respects_budget() {
        assert_eq!(
            correct_mask_topology(&thin_ring(), 0),
            Err(TopologyError::BudgetExceeded {
                changed: 1,
                budget: 0
            })
        );
    }

    #[test]
    fn thick_handle_is_reported_not_edited() {
        // A 9 x 9 x 3 block with a 3 x 3 column removed through the middle. The
        // handle is three voxels thick, so no single-voxel removal cuts it.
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
    #[ignore = "timing check on a 128^3 mask; run in release with --ignored --nocapture"]
    fn timing_on_a_realistic_size_mask() {
        // A ball of radius 50 with three one-voxel tunnels drilled along z.
        let n = 128usize;
        let m = mask([n, n, n], |c| {
            let (x, y, z) = (c[0] as f64 - 63.5, c[1] as f64 - 63.5, c[2] as f64 - 63.5);
            let inside = x * x + y * y + z * z <= 50.0 * 50.0;
            let tunnel =
                (c[0], c[1]) == (32, 32) || (c[0], c[1]) == (96, 40) || (c[0], c[1]) == (64, 96);
            u8::from(inside && !tunnel)
        });
        let start = std::time::Instant::now();
        let before = mask_euler_characteristics(&m).unwrap();
        let t_chi = start.elapsed();
        let start = std::time::Instant::now();
        let result = correct_mask_topology(&m, usize::MAX);
        let t_fix = start.elapsed();
        println!("euler before: {before:?} ({t_chi:?})");
        match &result {
            Ok(out) => println!(
                "corrected: removed {} voxels, euler {:?}",
                out.voxels_removed, out.euler
            ),
            Err(e) => println!("error: {e} ({t_fix:?})"),
        }
        println!("correction time: {t_fix:?}");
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
