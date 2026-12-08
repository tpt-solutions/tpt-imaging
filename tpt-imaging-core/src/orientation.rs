//! Anatomical orientation codes and reorientation of 3-D images.
//!
//! Codes name the anatomical direction each voxel axis points toward, using
//! the RAS+ world convention. For example `"RAS"` means axis 0 increases
//! toward the subject's right, axis 1 toward anterior, and axis 2 toward
//! superior. `"LPS"` is the same grid as seen by DICOM.

use alloc::string::String;
use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::geometry::Geometry;
use crate::image::Image;
use crate::pixel::Pixel;

/// Letters for each world axis (RAS+), as (positive, negative).
const WORLD_LETTERS: [(char, char); 3] = [('R', 'L'), ('A', 'P'), ('S', 'I')];

/// Returns the world axis (0 = x, 1 = y, 2 = z) and sign for an orientation letter.
fn letter_meaning(c: char) -> Option<(usize, bool)> {
    for (axis, &(pos, neg)) in WORLD_LETTERS.iter().enumerate() {
        if c == pos {
            return Some((axis, true));
        }
        if c == neg {
            return Some((axis, false));
        }
    }
    None
}

/// Computes the orientation code of a 3-D geometry.
///
/// Each voxel axis is assigned the world direction it is most aligned with.
/// Oblique grids are rounded to the nearest code. Returns
/// [`Error::RankMismatch`] for non-3-D geometries and [`Error::InvalidDirection`]
/// if two voxel axes map to the same world axis (a degenerate direction matrix).
///
/// ```
/// use tpt_imaging_core::{orientation_code, Geometry};
/// let g = Geometry::identity(3).unwrap();
/// assert_eq!(orientation_code(&g).unwrap(), "RAS");
/// ```
pub fn orientation_code(geometry: &Geometry) -> Result<String> {
    if geometry.rank() != 3 {
        return Err(Error::RankMismatch {
            expected: 3,
            actual: geometry.rank(),
        });
    }
    let d = geometry.direction();
    let mut code = String::with_capacity(3);
    let mut used = [false; 3];
    for k in 0..3 {
        // Column k: the physical direction of voxel axis k.
        let col = [d[k], d[3 + k], d[6 + k]];
        let mut best = 0;
        for j in 1..3 {
            if libm::fabs(col[j]) > libm::fabs(col[best]) {
                best = j;
            }
        }
        if used[best] {
            return Err(Error::InvalidDirection);
        }
        used[best] = true;
        let (pos, neg) = WORLD_LETTERS[best];
        code.push(if col[best] >= 0.0 { pos } else { neg });
    }
    Ok(code)
}

/// Reorients a 3-D image to the target orientation code.
///
/// Axes are permuted and flipped without changing voxel values or physical
/// positions. For example, reorienting a `"LPS"` image to `"RAS"` flips x and y.
///
/// Returns [`Error::InvalidDirection`] if `target` is not a valid three-letter
/// code with one letter per world axis.
///
/// ```
/// use tpt_imaging_core::{orientation_code, reorient, Geometry, Image};
/// let mut img = Image::from_vec(&[2, 1, 1], vec![1u8, 2]).unwrap();
/// img.set_geometry(Geometry::new(vec![1.0; 3], vec![0.0; 3], vec![
///     -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
/// ]).unwrap()).unwrap();
/// assert_eq!(orientation_code(img.geometry()).unwrap(), "LAS");
/// let ras = reorient(&img, "RAS").unwrap();
/// assert_eq!(ras.data(), &[2, 1]);
/// assert_eq!(orientation_code(ras.geometry()).unwrap(), "RAS");
/// ```
pub fn reorient<T: Pixel>(image: &Image<T>, target: &str) -> Result<Image<T>> {
    if image.rank() != 3 {
        return Err(Error::RankMismatch {
            expected: 3,
            actual: image.rank(),
        });
    }
    let target: Vec<char> = target.chars().collect();
    if target.len() != 3 {
        return Err(Error::InvalidDirection);
    }
    let mut target_world = [0usize; 3];
    let mut target_sign = [false; 3];
    let mut seen = [false; 3];
    for (t, &c) in target.iter().enumerate() {
        let (axis, positive) = letter_meaning(c).ok_or(Error::InvalidDirection)?;
        if seen[axis] {
            return Err(Error::InvalidDirection);
        }
        seen[axis] = true;
        target_world[t] = axis;
        target_sign[t] = positive;
    }

    let geom = image.geometry();
    let source = orientation_code(geom)?;
    let source: Vec<char> = source.chars().collect();

    // For each target axis, find the source axis on the same world axis.
    let mut src_of = [0usize; 3];
    let mut flip = [false; 3];
    for t in 0..3 {
        let s = (0..3)
            .find(|&s| letter_meaning(source[s]).map(|m| m.0) == Some(target_world[t]))
            .ok_or(Error::InvalidDirection)?;
        src_of[t] = s;
        let (_, source_positive) = letter_meaning(source[s]).ok_or(Error::InvalidDirection)?;
        flip[t] = source_positive != target_sign[t];
    }

    let src_shape = image.shape().to_vec();
    let new_shape: Vec<usize> = (0..3).map(|t| src_shape[src_of[t]]).collect();
    let src_strides = image.strides().to_vec();

    let total: usize = new_shape.iter().product();
    let mut data = Vec::with_capacity(total);
    let src = image.data();
    // Iterate in target order, first axis fastest.
    for z in 0..new_shape[2] {
        for y in 0..new_shape[1] {
            for x in 0..new_shape[0] {
                let t_idx = [x, y, z];
                let mut off = 0;
                for t in 0..3 {
                    let s = src_of[t];
                    let i = if flip[t] {
                        src_shape[s] - 1 - t_idx[t]
                    } else {
                        t_idx[t]
                    };
                    off += i * src_strides[s];
                }
                data.push(src[off]);
            }
        }
    }

    let spacing = geom.spacing();
    let d = geom.direction();
    let o = geom.origin();
    let mut new_spacing = [0.0; 3];
    let mut new_origin = [o[0], o[1], o[2]];
    let mut new_dir = [0.0; 9];
    for t in 0..3 {
        let s = src_of[t];
        new_spacing[t] = spacing[s];
        let sign = if flip[t] { -1.0 } else { 1.0 };
        for r in 0..3 {
            new_dir[r * 3 + t] = sign * d[r * 3 + s];
        }
        if flip[t] {
            // New voxel 0 is the old last voxel along axis s.
            let shift = (src_shape[s] - 1) as f64 * spacing[s];
            for r in 0..3 {
                new_origin[r] += shift * d[r * 3 + s];
            }
        }
    }
    let new_geom = Geometry::new(new_spacing.to_vec(), new_origin.to_vec(), new_dir.to_vec())?;
    let mut out = Image::from_vec(&new_shape, data)?;
    out.set_geometry(new_geom)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;
    use crate::transform::identity_matrix;
    use alloc::vec;

    #[test]
    fn lps_direction_gives_lps_code() {
        let g = Geometry::new(
            vec![1.0, 1.0, 1.0],
            vec![0.0; 3],
            vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        assert_eq!(orientation_code(&g).unwrap(), "LPS");
    }

    #[test]
    fn degenerate_direction_is_rejected() {
        let g = Geometry::new(vec![1.0; 3], vec![0.0; 3], identity_matrix(3)).unwrap();
        let swapped = Geometry::new(
            vec![1.0; 3],
            vec![0.0; 3],
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        assert!(orientation_code(&g).is_ok());
        assert_eq!(orientation_code(&swapped), Err(Error::InvalidDirection));
    }

    #[test]
    fn reorient_lps_to_ras_preserves_physical_positions() {
        // LPS grid: x and y point toward L and P.
        let mut img = Image::from_vec(&[2, 3, 2], (0..12).map(|v| v as f64).collect()).unwrap();
        img.set_geometry(
            Geometry::new(
                vec![1.0, 2.0, 3.0],
                vec![5.0, 6.0, 7.0],
                vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
        let out = reorient(&img, "RAS").unwrap();
        assert_eq!(orientation_code(out.geometry()).unwrap(), "RAS");
        assert_eq!(out.shape(), img.shape());

        // Every voxel must keep its physical position.
        let g_in = img.geometry().voxel_to_physical();
        let g_out = out.geometry().voxel_to_physical();
        for x in 0..2 {
            for y in 0..3 {
                for z in 0..2 {
                    let p_in = g_in.apply(&[x as f64, y as f64, z as f64]);
                    let found = (0..2)
                        .flat_map(|i| (0..3).flat_map(move |j| (0..2).map(move |k| (i, j, k))))
                        .find(|&(i, j, k)| {
                            let p = g_out.apply(&[i as f64, j as f64, k as f64]);
                            (0..3).all(|c| libm::fabs(p[c] - p_in[c]) < 1e-9)
                        })
                        .expect("physical position must exist in output");
                    assert_eq!(
                        out.get(&[found.0, found.1, found.2]).unwrap(),
                        img.get(&[x, y, z]).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn reorient_rejects_bad_codes() {
        let img = Image::new(&[2, 2, 2], 0u8).unwrap();
        assert_eq!(reorient(&img, "RRS"), Err(Error::InvalidDirection));
        assert_eq!(reorient(&img, "RA"), Err(Error::InvalidDirection));
        assert_eq!(reorient(&img, "RAX"), Err(Error::InvalidDirection));
    }
}
