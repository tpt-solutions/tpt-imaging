//! Morphology, connected components, hole filling and distance transforms.
//!
//! Binary operations take a mask of any dtype. A voxel is foreground when it
//! lies in `[lower, upper]`. With no bounds, any nonzero voxel is foreground,
//! so a `uint8` 0/1 mask needs no arguments. Grey-scale erosion and dilation
//! are the same functions applied to intensity arrays.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use tpt_imaging_process as process;

use crate::array::{geometry_from_dict, image_from_array, image_to_py, map_any, with_any};
use crate::errors::core_err;

/// Foreground test from optional bounds. Without bounds, nonzero means foreground.
fn foreground(lower: Option<f64>, upper: Option<f64>) -> impl Fn(f64) -> bool {
    move |v| match (lower, upper) {
        (None, None) => v != 0.0,
        (lo, hi) => lo.is_none_or(|l| v >= l) && hi.is_none_or(|h| v <= h),
    }
}

/// Grey-scale erosion (local minimum) over a box or ball of half-width `radius` voxels.
///
/// With `ball=True` the element is `|d| <= radius`, otherwise a cube. Neighbours
/// outside the image are ignored, so the border does not erode. Returns the input dtype.
/// For a binary mask, pass `uint8` values 0 and 1.
#[pyfunction]
#[pyo3(signature = (array, radius=1, *, ball=false))]
pub fn erode<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    radius: usize,
    ball: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let out = map_any!(&img, |i| process::erode(i, radius, ball)).map_err(core_err)?;
    out.into_py(py)
}

/// Grey-scale dilation (local maximum). Same element and border rules as `erode`.
#[pyfunction]
#[pyo3(signature = (array, radius=1, *, ball=false))]
pub fn dilate<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    radius: usize,
    ball: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let out = map_any!(&img, |i| process::dilate(i, radius, ball)).map_err(core_err)?;
    out.into_py(py)
}

/// Opening: erosion then dilation. Removes features smaller than the element. Returns the input dtype.
#[pyfunction(name = "open")]
#[pyo3(signature = (array, radius=1, *, ball=false))]
pub fn open_py<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    radius: usize,
    ball: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let out = map_any!(&img, |i| process::open(i, radius, ball)).map_err(core_err)?;
    out.into_py(py)
}

/// Closing: dilation then erosion. Fills gaps smaller than the element. Returns the input dtype.
#[pyfunction(name = "close")]
#[pyo3(signature = (array, radius=1, *, ball=false))]
pub fn close_py<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    radius: usize,
    ball: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let out = map_any!(&img, |i| process::close(i, radius, ball)).map_err(core_err)?;
    out.into_py(py)
}

/// Labels connected foreground components.
///
/// Returns `(labels, count)`. `labels` is a `uint32` array with 0 for
/// background and 1..count for components, numbered in raster order. Uses
/// 6-connectivity in 3-D and 4-connectivity in 2-D.
#[pyfunction]
#[pyo3(signature = (array, *, lower=None, upper=None))]
pub fn label_components<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    lower: Option<f64>,
    upper: Option<f64>,
) -> PyResult<(Bound<'py, PyAny>, u32)> {
    let img = image_from_array(array)?;
    let (labels, count) = with_any!(&img, |i| process::label_components(
        i,
        foreground(lower, upper)
    ))
    .map_err(core_err)?;
    Ok((image_to_py(py, labels)?, count))
}

/// Fills background holes: background not connected to the image border becomes foreground.
///
/// Returns a `uint8` mask with 1 for foreground and filled holes, and 0 for
/// background connected to the border.
#[pyfunction]
#[pyo3(signature = (array, *, lower=None, upper=None))]
pub fn fill_holes<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    lower: Option<f64>,
    upper: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let mask =
        with_any!(&img, |i| process::fill_holes(i, foreground(lower, upper))).map_err(core_err)?;
    image_to_py(py, mask)
}

/// Euclidean distance from each voxel to the nearest background voxel.
///
/// Background voxels are 0. Distances use the physical spacing from
/// `geometry` (default: unit spacing), so the result is in physical units.
/// Returns a `float64` array.
#[pyfunction]
#[pyo3(signature = (array, *, lower=None, upper=None, geometry=None))]
pub fn distance_transform<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    lower: Option<f64>,
    upper: Option<f64>,
    geometry: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut img = image_from_array(array)?;
    let geom = geometry_from_dict(geometry, img.shape().len())?;
    img.set_geometry(geom)?;
    let out = with_any!(&img, |i| process::distance_transform(
        i,
        foreground(lower, upper)
    ))
    .map_err(core_err)?;
    image_to_py(py, out)
}

/// Registers the morphology functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(erode, m)?)?;
    m.add_function(wrap_pyfunction!(dilate, m)?)?;
    m.add_function(wrap_pyfunction!(open_py, m)?)?;
    m.add_function(wrap_pyfunction!(close_py, m)?)?;
    m.add_function(wrap_pyfunction!(label_components, m)?)?;
    m.add_function(wrap_pyfunction!(fill_holes, m)?)?;
    m.add_function(wrap_pyfunction!(distance_transform, m)?)?;
    Ok(())
}
