//! Volumetric processing for tpt-imaging: filtering, morphology, labelling,
//! distance transforms and intensity operations.
//!
//! Every filter takes an [`Image`] of any [`Pixel`] type and returns a new
//! image. Calculations run in `f64`. Results keep the input geometry.
//!
//! Not yet implemented (see `todo.md`): registration, `rayon` parallelism
//! and `tpt-simd` kernels.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use tpt_imaging_core::{Image, Pixel, Result};

mod distance;
mod edge;
mod intensity;
mod label;
mod linear;
mod morph;
mod rank;
mod region;
mod shape;

pub use distance::distance_transform;
pub use edge::{anisotropic_diffusion, bilateral_filter};
pub use intensity::{histogram_equalize, otsu_threshold, rescale, threshold};
pub use label::{fill_holes, label_components};
pub use linear::{
    gaussian_derivative, gaussian_smooth, gradient_magnitude, laplacian, mean_filter,
};
pub use morph::{close, dilate, erode, open};
pub use rank::median_filter;
pub use region::connected_threshold;
pub use shape::pad;

/// Copies an image's voxels into `f64`.
pub(crate) fn to_f64s<T: Pixel>(img: &Image<T>) -> Vec<f64> {
    img.data().iter().map(|v| v.to_f64()).collect()
}

/// Builds an image of type `U` from `f64` values on the geometry of `like`.
pub(crate) fn from_f64s<T: Pixel, U: Pixel>(
    like: &Image<T>,
    shape: &[usize],
    values: Vec<f64>,
) -> Result<Image<U>> {
    let data: Vec<U> = values.into_iter().map(U::from_f64).collect();
    let mut out = Image::from_vec(shape, data)?;
    if shape == like.shape() {
        out.set_geometry(like.geometry().clone())?;
    }
    Ok(out)
}

/// Linear index of `coords` given `strides`.
pub(crate) fn linear(coords: &[usize], strides: &[usize]) -> usize {
    coords.iter().zip(strides).map(|(c, s)| c * s).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_round_trip_values() {
        let img = Image::from_vec(&[2, 2], vec![1u8, 2, 3, 4]).unwrap();
        let v = to_f64s(&img);
        let back: Image<u8> = from_f64s(&img, &[2, 2], v).unwrap();
        assert_eq!(back.data(), img.data());
        assert_eq!(linear(&[1, 1], &[1, 2]), 3);
    }
}
