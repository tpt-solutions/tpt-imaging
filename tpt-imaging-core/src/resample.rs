//! Resampling an image onto a different voxel grid.

use alloc::vec::Vec;

use crate::border::BorderPolicy;
use crate::coords::Coords;
use crate::error::{Error, Result};
use crate::geometry::Geometry;
use crate::image::Image;
use crate::interp::Interpolator;
use crate::pixel::Pixel;

/// Resamples `src` onto the grid described by `target_shape` and
/// `target_geometry`.
///
/// Each target voxel centre is mapped to physical space, then to a continuous
/// index in `src`, and sampled with `method`. Values are converted back to `T`
/// with [`Pixel::from_f64`], so integer types are rounded and saturated.
///
/// Returns [`Error::RankMismatch`] if the ranks of the grids differ.
///
/// ```
/// use tpt_imaging_core::{resample, BorderPolicy, Geometry, Image, Interpolator};
/// let src = Image::from_vec(&[2], vec![0.0f32, 10.0]).unwrap();
/// // Twice as many samples at half the spacing covering the same extent.
/// let mut g = Geometry::identity(1).unwrap();
/// g = Geometry::new(vec![0.5], vec![0.0], g.direction().to_vec()).unwrap();
/// let out = resample(&src, &[3], &g, Interpolator::Linear, BorderPolicy::Clamp).unwrap();
/// assert_eq!(out.data(), &[0.0, 5.0, 10.0]);
/// ```
pub fn resample<T: Pixel>(
    src: &Image<T>,
    target_shape: &[usize],
    target_geometry: &Geometry,
    method: Interpolator,
    border: BorderPolicy,
) -> Result<Image<T>> {
    if target_shape.len() != src.rank() {
        return Err(Error::RankMismatch {
            expected: src.rank(),
            actual: target_shape.len(),
        });
    }
    if target_geometry.rank() != src.rank() {
        return Err(Error::RankMismatch {
            expected: src.rank(),
            actual: target_geometry.rank(),
        });
    }
    let to_physical = target_geometry.voxel_to_physical();
    let to_src_voxel = src.geometry().physical_to_voxel()?;

    let total: usize = target_shape.iter().product();
    let mut data = Vec::with_capacity(total);
    for idx in Coords::new(target_shape) {
        let as_f64: Vec<f64> = idx.iter().map(|&i| i as f64).collect();
        let physical = to_physical.apply(&as_f64);
        let source_index = to_src_voxel.apply(&physical);
        data.push(T::from_f64(src.sample(&source_index, method, border)));
    }

    let mut out = Image::from_vec(target_shape, data)?;
    out.set_geometry(target_geometry.clone())?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn identity_resample_is_a_copy() {
        let src = Image::from_vec(&[3, 2], vec![1u16, 2, 3, 4, 5, 6]).unwrap();
        let g = src.geometry().clone();
        let out = resample(&src, &[3, 2], &g, Interpolator::Nearest, BorderPolicy::Zero).unwrap();
        assert_eq!(out.data(), src.data());
    }

    #[test]
    fn shifted_origin_samples_the_right_voxels() {
        let src = Image::from_vec(&[4], vec![0.0f64, 1.0, 2.0, 3.0]).unwrap();
        // Target voxel 0 sits at physical x = 2, i.e. source index 2.
        let g = Geometry::new(vec![1.0], vec![2.0], vec![1.0]).unwrap();
        let out = resample(&src, &[2], &g, Interpolator::Nearest, BorderPolicy::Zero).unwrap();
        assert_eq!(out.data(), &[2.0, 3.0]);
    }

    #[test]
    fn rank_mismatch_is_reported() {
        let src = Image::new(&[2, 2], 0u8).unwrap();
        let g = Geometry::identity(2).unwrap();
        assert_eq!(
            resample(&src, &[2], &g, Interpolator::Nearest, BorderPolicy::Zero),
            Err(Error::RankMismatch {
                expected: 2,
                actual: 1
            })
        );
    }
}
