//! Grey-scale and binary morphology: erosion, dilation, opening and closing.
//!
//! The structuring element is a box or a ball of the given radius, in voxels.
//! Neighbours outside the image are ignored, so erosion does not erode
//! against the image border.

use tpt_imaging_core::{Coords, Image, Pixel, Result};

use crate::{fill_indexed, from_f64s, linear, to_f64s};

/// Offsets of the structuring element. `ball` selects `|d|^2 <= r^2`.
fn offsets(rank: usize, radius: usize, ball: bool) -> Vec<Vec<isize>> {
    let r = radius as isize;
    let r2 = (radius * radius) as isize;
    Coords::new(&vec![2 * radius + 1; rank])
        .map(|c| c.iter().map(|&i| i as isize - r).collect::<Vec<isize>>())
        .filter(|d| !ball || d.iter().map(|x| x * x).sum::<isize>() <= r2)
        .collect()
}

/// Generic min/max filter over the structuring element.
fn extremum<T: Pixel>(
    img: &Image<T>,
    radius: usize,
    ball: bool,
    take_max: bool,
) -> Result<Image<T>> {
    let shape = img.shape().to_vec();
    let strides = img.strides().to_vec();
    let src = to_f64s(img);
    let offs = offsets(img.rank(), radius, ball);
    let mut out = vec![0.0; src.len()];
    fill_indexed(
        &mut out,
        || (),
        |(), lin| {
            let coords: Vec<usize> = (0..shape.len())
                .map(|k| (lin / strides[k]) % shape[k])
                .collect();
            let mut best: Option<f64> = None;
            'neighbours: for d in &offs {
                let mut idx = Vec::with_capacity(coords.len());
                for k in 0..coords.len() {
                    let p = coords[k] as isize + d[k];
                    if p < 0 || p >= shape[k] as isize {
                        continue 'neighbours;
                    }
                    idx.push(p as usize);
                }
                let v = src[linear(&idx, &strides)];
                best = Some(match best {
                    None => v,
                    Some(b) if take_max => b.max(v),
                    Some(b) => b.min(v),
                });
            }
            best.unwrap_or(src[lin])
        },
    );
    from_f64s(img, &shape, out)
}

/// Grey-scale erosion (local minimum).
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::erode;
/// let img = Image::from_vec(&[5], vec![1u8, 1, 1, 0, 1]).unwrap();
/// let out = erode(&img, 1, false).unwrap();
/// assert_eq!(out.data(), &[1, 1, 0, 0, 0]);
/// ```
pub fn erode<T: Pixel>(img: &Image<T>, radius: usize, ball: bool) -> Result<Image<T>> {
    extremum(img, radius, ball, false)
}

/// Grey-scale dilation (local maximum).
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::dilate;
/// let img = Image::from_vec(&[5], vec![0u8, 0, 1, 0, 0]).unwrap();
/// let out = dilate(&img, 1, false).unwrap();
/// assert_eq!(out.data(), &[0, 1, 1, 1, 0]);
/// ```
pub fn dilate<T: Pixel>(img: &Image<T>, radius: usize, ball: bool) -> Result<Image<T>> {
    extremum(img, radius, ball, true)
}

/// Opening: erosion followed by dilation. Removes features smaller than the element.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::open;
/// // A single-voxel speck is smaller than a radius-1 element, so it is removed.
/// let img = Image::from_vec(&[7], vec![0u8, 1, 0, 0, 0, 0, 0]).unwrap();
/// assert_eq!(open(&img, 1, false).unwrap().data(), &[0, 0, 0, 0, 0, 0, 0]);
/// ```
pub fn open<T: Pixel>(img: &Image<T>, radius: usize, ball: bool) -> Result<Image<T>> {
    dilate(&erode(img, radius, ball)?, radius, ball)
}

/// Closing: dilation followed by erosion. Fills gaps smaller than the element.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::close;
/// // A one-voxel gap in a run of foreground is filled.
/// let img = Image::from_vec(&[5], vec![1u8, 1, 0, 1, 1]).unwrap();
/// assert_eq!(close(&img, 1, false).unwrap().data(), &[1, 1, 1, 1, 1]);
/// ```
pub fn close<T: Pixel>(img: &Image<T>, radius: usize, ball: bool) -> Result<Image<T>> {
    erode(&dilate(img, radius, ball)?, radius, ball)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_removes_isolated_speck_but_keeps_block() {
        let mut v = vec![0u8; 25];
        v[0] = 1; // single speck
        for y in 2..5 {
            for x in 2..5 {
                v[y * 5 + x] = 1; // 3x3 block
            }
        }
        let img = Image::from_vec(&[5, 5], v).unwrap();
        let opened = open(&img, 1, false).unwrap();
        assert_eq!(opened.get(&[0, 0]).unwrap(), 0);
        assert_eq!(opened.get(&[3, 3]).unwrap(), 1);
    }

    #[test]
    fn closing_fills_single_voxel_gap() {
        let mut v = vec![1u8; 7];
        v[3] = 0;
        let img = Image::from_vec(&[7], v).unwrap();
        let closed = close(&img, 1, false).unwrap();
        assert_eq!(closed.get(&[3]).unwrap(), 1);
    }

    #[test]
    fn ball_is_smaller_than_box_at_corners() {
        assert!(offsets(2, 2, true).len() < offsets(2, 2, false).len());
    }
}
