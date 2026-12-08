//! Filters, thresholds and region growing.
//!
//! Every filter takes an array of any supported dtype. Smoothing and median
//! filters return the input dtype. Masks are `uint8` arrays with values 0 or 1.
//! Sigma and radius are in voxels. Geometry does not affect these results.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tpt_imaging_core::{BorderPolicy, Interpolator};
use tpt_imaging_process as process;

use crate::array::{image_from_array, map_any, per_axis_f64, with_any};
use crate::errors::core_err;

/// Parses a border policy: `"zero"`, `"clamp"`, `"mirror"`, or a float constant.
pub fn parse_border(value: &Bound<'_, PyAny>) -> PyResult<BorderPolicy> {
    if let Ok(name) = value.extract::<String>() {
        return match name.as_str() {
            "zero" => Ok(BorderPolicy::Zero),
            "clamp" => Ok(BorderPolicy::Clamp),
            "mirror" => Ok(BorderPolicy::Mirror),
            other => Err(PyValueError::new_err(format!(
                "unknown border '{other}': expected 'zero', 'clamp', 'mirror' or a float"
            ))),
        };
    }
    value
        .extract::<f64>()
        .map(BorderPolicy::Constant)
        .map_err(|_| PyValueError::new_err("border must be 'zero', 'clamp', 'mirror' or a float"))
}

/// Parses an optional border argument; `None` means zero.
pub fn border_or_zero(value: Option<&Bound<'_, PyAny>>) -> PyResult<BorderPolicy> {
    value.map_or(Ok(BorderPolicy::Zero), parse_border)
}

/// Parses an interpolator: `"nearest"`, `"linear"` or `"cubic"`.
pub fn parse_interpolator(name: &str) -> PyResult<Interpolator> {
    match name {
        "nearest" => Ok(Interpolator::Nearest),
        "linear" => Ok(Interpolator::Linear),
        "cubic" => Ok(Interpolator::Cubic),
        other => Err(PyValueError::new_err(format!(
            "unknown interpolator '{other}': expected 'nearest', 'linear' or 'cubic'"
        ))),
    }
}

/// Gaussian smoothing with standard deviation `sigma` in voxels.
///
/// `border` is `"zero"` (the default), `"clamp"`, `"mirror"` or a float constant.
///
/// `sigma` is a float (applied on every axis) or a sequence with one value per
/// axis. A value of 0 leaves that axis unchanged. Returns the input dtype.
#[pyfunction]
#[pyo3(signature = (array, sigma, *, border=None))]
fn gaussian_smooth<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let sig = per_axis_f64(sigma, img.shape().len())?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |i| process::gaussian_smooth(i, &sig, border)).map_err(core_err)?;
    out.into_py(py)
}

/// Median filter over a box of half-width `radius` voxels. Returns the input dtype.
#[pyfunction]
#[pyo3(signature = (array, radius=1, *, border=None))]
fn median<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    radius: usize,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |i| process::median_filter(i, radius, border)).map_err(core_err)?;
    out.into_py(py)
}

/// Binary mask of voxels with `lower <= value <= upper` (a `uint8` array of 0 and 1).
#[pyfunction]
#[pyo3(signature = (array, lower, upper))]
fn threshold<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    lower: f64,
    upper: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let mask = with_any!(&img, |i| process::threshold(i, lower, upper)).map_err(core_err)?;
    crate::array::image_to_py(py, mask)
}

/// Otsu's threshold: the cut that maximises between-class variance of the histogram.
#[pyfunction]
fn otsu_threshold(array: &Bound<'_, PyAny>) -> PyResult<f64> {
    let img = image_from_array(array)?;
    Ok(with_any!(&img, |i| process::otsu_threshold(i)))
}

/// Region growing from `seed` (an index tuple in array order), accepting
/// connected voxels with `lower <= value <= upper`. Returns a `uint8` mask.
#[pyfunction]
#[pyo3(signature = (array, seed, lower, upper))]
fn connected_threshold<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    seed: Vec<usize>,
    lower: f64,
    upper: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let mask = with_any!(&img, |i| process::connected_threshold(
        i, &seed, lower, upper
    ))
    .map_err(core_err)?;
    crate::array::image_to_py(py, mask)
}

/// Confidence-connected region growing (Yoo and Wiesel style). From `seed`, the
/// region's mean and standard deviation set an acceptance interval of
/// `mean +/- multiplier * std`. The interval is refined over `iterations`
/// passes, with statistics taken over a neighbourhood of half-width `radius`.
/// Returns a `uint8` mask.
#[pyfunction]
#[pyo3(signature = (array, seed, multiplier=2.5, iterations=3, radius=1))]
fn confidence_connected<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    seed: Vec<usize>,
    multiplier: f64,
    iterations: usize,
    radius: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let mask = with_any!(&img, |i| process::confidence_connected(
        i, &seed, multiplier, iterations, radius
    ))
    .map_err(core_err)?;
    crate::array::image_to_py(py, mask)
}

/// Linearly rescales intensities so that the input range maps to `[out_min, out_max]`.
/// Returns a `float64` array.
#[pyfunction]
#[pyo3(signature = (array, out_min=0.0, out_max=1.0))]
fn rescale<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    out_min: f64,
    out_max: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let out: tpt_imaging_core::Image<f64> =
        with_any!(&img, |i| process::rescale::<_, f64>(i, out_min, out_max)).map_err(core_err)?;
    crate::array::image_to_py(py, out)
}

/// Box (mean) filter of half-width `radius` voxels on every axis. Returns the input dtype.
#[pyfunction]
#[pyo3(signature = (array, radius=1, *, border=None))]
fn mean_filter<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    radius: usize,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |i| process::mean_filter(i, radius, border)).map_err(core_err)?;
    out.into_py(py)
}

/// Edge-preserving bilateral filter. Each voxel averages neighbours within
/// `radius`, weighted by spatial distance (`sigma_space`, in voxels) and by
/// intensity difference (`sigma_range`, in intensity units). Returns the input dtype.
#[pyfunction]
#[pyo3(signature = (array, radius=1, sigma_space=1.0, sigma_range=1.0, *, border=None))]
fn bilateral_filter<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    radius: usize,
    sigma_space: f64,
    sigma_range: f64,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |i| process::bilateral_filter(
        i,
        radius,
        sigma_space,
        sigma_range,
        border
    ))
    .map_err(core_err)?;
    out.into_py(py)
}

/// Perona-Malik anisotropic diffusion. `iterations` explicit steps of size
/// `step` (clamped to the stability limit `1 / (2 * ndim)`), with conductance
/// set by `kappa` in intensity units. Edges above about `kappa` are kept.
/// Returns the input dtype.
#[pyfunction]
#[pyo3(signature = (array, iterations=5, kappa=10.0, step=0.25, *, border=None))]
fn anisotropic_diffusion<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    iterations: usize,
    kappa: f64,
    step: f64,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |i| process::anisotropic_diffusion(
        i, iterations, kappa, step, border
    ))
    .map_err(core_err)?;
    out.into_py(py)
}

/// Curvature flow: each step moves intensities along their level-set
/// curvature, so small structures shrink and straight edges stay put.
/// `step` is clamped to `1 / (2 * ndim)`. Returns the input dtype.
#[pyfunction]
#[pyo3(signature = (array, iterations=5, step=0.25, *, border=None))]
fn curvature_flow<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    iterations: usize,
    step: f64,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |i| process::curvature_flow(
        i, iterations, step, border
    ))
    .map_err(core_err)?;
    out.into_py(py)
}

/// Gradient magnitude from central differences, in intensity per voxel.
/// Physical spacing is not applied. Returns a `float64` array.
#[pyfunction]
#[pyo3(signature = (array, *, border=None))]
fn gradient_magnitude<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = with_any!(&img, |i| process::gradient_magnitude(i, border)).map_err(core_err)?;
    crate::array::image_to_py(py, out)
}

/// Laplacian (sum of second derivatives along every axis), in intensity per voxel squared.
/// Returns a `float64` array.
#[pyfunction]
#[pyo3(signature = (array, *, border=None))]
fn laplacian<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = with_any!(&img, |i| process::laplacian(i, border)).map_err(core_err)?;
    crate::array::image_to_py(py, out)
}

/// First derivative along `axis`, with Gaussian smoothing of standard deviation
/// `sigma` (voxels) on the other axes. Returns a `float64` array in intensity per voxel.
#[pyfunction]
#[pyo3(signature = (array, axis, sigma, *, border=None))]
fn gaussian_derivative<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    axis: usize,
    sigma: f64,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = with_any!(&img, |i| process::gaussian_derivative(
        i, axis, sigma, border
    ))
    .map_err(core_err)?;
    crate::array::image_to_py(py, out)
}

/// Histogram equalisation onto `[out_min, out_max]`. Returns a `float64` array.
#[pyfunction]
#[pyo3(signature = (array, out_min=0.0, out_max=1.0))]
fn histogram_equalize<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    out_min: f64,
    out_max: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let img = image_from_array(array)?;
    let out = with_any!(&img, |i| process::histogram_equalize::<_, f64>(
        i, out_min, out_max
    ))
    .map_err(core_err)?;
    crate::array::image_to_py(py, out)
}

/// Pads the array with `before` and `after` voxels per axis.
///
/// `border` fills the new voxels: `"zero"` (default), `"clamp"` (edge
/// replication), `"mirror"` (reflection) or a float constant. Returns
/// `(array, geometry)`. The origin moves so existing voxels keep their physical
/// positions, and `geometry` is the dict in the same format as `read`.
#[pyfunction]
#[pyo3(signature = (array, before, after, *, border=None))]
fn pad<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    before: Vec<usize>,
    after: Vec<usize>,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let img = image_from_array(array)?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |i| process::pad(i, &before, &after, border)).map_err(core_err)?;
    let meta = crate::array::geometry_to_dict(py, &out.geometry())?;
    Ok((out.into_py(py)?, meta))
}

/// Registers the filter functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gaussian_smooth, m)?)?;
    m.add_function(wrap_pyfunction!(median, m)?)?;
    m.add_function(wrap_pyfunction!(mean_filter, m)?)?;
    m.add_function(wrap_pyfunction!(bilateral_filter, m)?)?;
    m.add_function(wrap_pyfunction!(anisotropic_diffusion, m)?)?;
    m.add_function(wrap_pyfunction!(curvature_flow, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_magnitude, m)?)?;
    m.add_function(wrap_pyfunction!(laplacian, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_derivative, m)?)?;
    m.add_function(wrap_pyfunction!(histogram_equalize, m)?)?;
    m.add_function(wrap_pyfunction!(pad, m)?)?;
    m.add_function(wrap_pyfunction!(threshold, m)?)?;
    m.add_function(wrap_pyfunction!(otsu_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(connected_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(confidence_connected, m)?)?;
    m.add_function(wrap_pyfunction!(rescale, m)?)?;
    Ok(())
}
