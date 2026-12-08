//! Connected components and hole filling for binary masks.
//!
//! Connectivity is face (6-neighbour in 3-D, 4-neighbour in 2-D), along every axis.

use tpt_imaging_core::{Image, Pixel, Result};

use crate::to_f64s;

/// Coordinates of linear index `lin`.
fn coords_of(lin: usize, shape: &[usize], strides: &[usize]) -> Vec<usize> {
    (0..shape.len())
        .map(|k| (lin / strides[k]) % shape[k])
        .collect()
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Labels face-connected foreground components.
///
/// A voxel is foreground when `fg(value)` is true. Labels are numbered from 1
/// in raster order, and background is 0. Returns the label image and the
/// number of components.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::label_components;
/// let img = Image::from_vec(&[5], vec![1u8, 1, 0, 1, 0]).unwrap();
/// let (labels, n) = label_components(&img, |v| v > 0.0).unwrap();
/// assert_eq!(n, 2);
/// assert_eq!(labels.data(), &[1, 1, 0, 2, 0]);
/// ```
pub fn label_components<T: Pixel>(
    img: &Image<T>,
    fg: impl Fn(f64) -> bool,
) -> Result<(Image<u32>, u32)> {
    let shape = img.shape().to_vec();
    let strides = img.strides().to_vec();
    let mask: Vec<bool> = to_f64s(img).into_iter().map(&fg).collect();
    let mut parent: Vec<usize> = (0..mask.len()).collect();

    for lin in 0..mask.len() {
        if !mask[lin] {
            continue;
        }
        let c = coords_of(lin, &shape, &strides);
        for k in 0..shape.len() {
            if c[k] > 0 {
                let prev = lin - strides[k];
                if mask[prev] {
                    let a = find(&mut parent, lin);
                    let b = find(&mut parent, prev);
                    if a != b {
                        parent[a.max(b)] = a.min(b);
                    }
                }
            }
        }
    }

    let mut label_of_root = vec![0u32; mask.len()];
    let mut next = 0u32;
    let mut labels = vec![0u32; mask.len()];
    for lin in 0..mask.len() {
        if !mask[lin] {
            continue;
        }
        let root = find(&mut parent, lin);
        if label_of_root[root] == 0 {
            next += 1;
            label_of_root[root] = next;
        }
        labels[lin] = label_of_root[root];
    }
    let mut out = Image::from_vec(&shape, labels)?;
    out.set_geometry(img.geometry().clone())?;
    Ok((out, next))
}

/// Fills background holes: background not connected to the image border becomes foreground.
///
/// Returns a `u8` mask with 1 for foreground and filled holes, and 0 for
/// background connected to the border.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::fill_holes;
/// // A 3x3 ring of foreground with a background hole in the centre.
/// let ring = Image::from_vec(&[3, 3], vec![1u8, 1, 1, 1, 0, 1, 1, 1, 1]).unwrap();
/// let filled = fill_holes(&ring, |v| v > 0.5).unwrap();
/// assert_eq!(filled.data(), &[1; 9]);
/// ```
pub fn fill_holes<T: Pixel>(img: &Image<T>, fg: impl Fn(f64) -> bool) -> Result<Image<u8>> {
    let shape = img.shape().to_vec();
    let strides = img.strides().to_vec();
    let mask: Vec<bool> = to_f64s(img).into_iter().map(&fg).collect();
    let mut exterior = vec![false; mask.len()];
    let mut stack = Vec::new();

    for lin in 0..mask.len() {
        if mask[lin] {
            continue;
        }
        let c = coords_of(lin, &shape, &strides);
        if c.iter().zip(&shape).any(|(&ci, &n)| ci == 0 || ci + 1 == n) {
            exterior[lin] = true;
            stack.push(lin);
        }
    }
    while let Some(lin) = stack.pop() {
        let c = coords_of(lin, &shape, &strides);
        for k in 0..shape.len() {
            for &delta in &[-1isize, 1] {
                let p = c[k] as isize + delta;
                if p < 0 || p >= shape[k] as isize {
                    continue;
                }
                let next = (lin as isize + delta * strides[k] as isize) as usize;
                if !mask[next] && !exterior[next] {
                    exterior[next] = true;
                    stack.push(next);
                }
            }
        }
    }

    let data: Vec<u8> = (0..mask.len())
        .map(|i| u8::from(mask[i] || !exterior[i]))
        .collect();
    let mut out = Image::from_vec(&shape, data)?;
    out.set_geometry(img.geometry().clone())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_components_in_2d() {
        let v = vec![
            1u8, 1, 0, 0, //
            0, 0, 0, 1, //
            1, 0, 0, 1, //
        ];
        let img = Image::from_vec(&[4, 3], v).unwrap();
        let (_, n) = label_components(&img, |x| x > 0.0).unwrap();
        assert_eq!(n, 3);
    }

    #[test]
    fn diagonal_neighbours_are_not_connected() {
        let img = Image::from_vec(&[2, 2], vec![1u8, 0, 0, 1]).unwrap();
        let (_, n) = label_components(&img, |x| x > 0.0).unwrap();
        assert_eq!(n, 2);
    }

    #[test]
    fn fills_enclosed_hole_only() {
        // 5x5 ring with a hole in the middle, plus a background pocket open to the edge.
        let mut v = vec![0u8; 25];
        for y in 1..4 {
            for x in 1..4 {
                v[y * 5 + x] = 1;
            }
        }
        v[2 * 5 + 2] = 0; // hole in the centre
        let img = Image::from_vec(&[5, 5], v).unwrap();
        let filled = fill_holes(&img, |x| x > 0.0).unwrap();
        assert_eq!(filled.get(&[2, 2]).unwrap(), 1);
        assert_eq!(filled.get(&[0, 0]).unwrap(), 0);
    }
}
