//! Synthetic test data: the head phantom, sphere, torus and Shepp-Logan generators,
//! and registration pairs with a known deformation.
//!
//! Arrays are returned in the crate's axis order (first axis `x`, Fortran order), so
//! `array[x, y, z]` is the voxel at `(x, y, z)`. The generators are deterministic. The
//! random parts (noise and deformations) depend only on the seed.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tpt_imaging_core::phantom::{self, HeadOptions, TissueOptions};
use tpt_imaging_core::{DisplacementField, Image};
use tpt_imaging_process::{deformed_pair, rigid_pair};

use crate::array::{image_from_array, image_to_py};
use crate::errors::core_err;

/// Converts a Python sequence of three numbers to a fixed-size array.
fn three(name: &str, values: Vec<f64>) -> PyResult<[f64; 3]> {
    <[f64; 3]>::try_from(values.as_slice())
        .map_err(|_| PyValueError::new_err(format!("{name} must have exactly 3 values")))
}

/// A 3-D T1-like head phantom with ground-truth labels.
///
/// Returns a dict with `intensity` (float32), `labels` (uint8) and `bias` (float64).
/// Labels: 0 background, 1 CSF, 2 grey matter, 3 white matter, 4 skull, 5 scalp.
/// `partial_volume` is the supersampling factor (1 disables it). `rician` switches
/// the noise to magnitude noise, which is never negative.
#[allow(clippy::too_many_arguments)]
#[pyfunction(name = "head")]
#[pyo3(signature = (
    shape,
    *,
    csf_mean = 250.0,
    gm_mean = 600.0,
    wm_mean = 1000.0,
    skull_mean = 80.0,
    scalp_mean = 400.0,
    bias_strength = 0.3,
    noise_sigma = 0.0,
    seed = 1,
    partial_volume = 1,
    rician = false,
))]
fn head_py(
    py: Python<'_>,
    shape: Vec<usize>,
    csf_mean: f64,
    gm_mean: f64,
    wm_mean: f64,
    skull_mean: f64,
    scalp_mean: f64,
    bias_strength: f64,
    noise_sigma: f64,
    seed: u64,
    partial_volume: usize,
    rician: bool,
) -> PyResult<Bound<'_, PyDict>> {
    let options = HeadOptions {
        tissue: TissueOptions {
            csf_mean,
            gm_mean,
            wm_mean,
            bias_strength,
            noise_sigma,
            seed,
        },
        skull_mean,
        scalp_mean,
        partial_volume,
        rician,
    };
    let head = phantom::head::<f32>(&shape, &options).map_err(core_err)?;
    let d = PyDict::new(py);
    d.set_item("intensity", image_to_py(py, head.intensity)?)?;
    d.set_item("labels", image_to_py(py, head.labels)?)?;
    d.set_item("bias", image_to_py(py, head.bias)?)?;
    Ok(d)
}

/// Builds the result dict of a registration pair: the warped `moving` image and the
/// `truth` displacement, one float64 array per axis, in voxels.
fn pair_dict<'py>(
    py: Python<'py>,
    moving: Image<f64>,
    truth: &DisplacementField,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = truth.shape().to_vec();
    let mut components = Vec::with_capacity(truth.rank());
    for axis in 0..truth.rank() {
        let values = truth.component(axis).map_err(core_err)?;
        let img = Image::from_vec(&shape, values).map_err(core_err)?;
        components.push(image_to_py(py, img)?);
    }
    let d = PyDict::new(py);
    d.set_item("moving", image_to_py(py, moving)?)?;
    d.set_item("truth", components)?;
    Ok(d)
}

/// A smooth random deformation of an image, with its known displacement.
///
/// The deformation is the exponential of a random velocity field, so it is invertible.
/// `max_displacement` is the peak of each velocity component in voxels, so the peak
/// displacement magnitude is only approximately this value. `smoothness` is the
/// Gaussian sigma of the velocity noise in voxels. Returns a dict with `moving`
/// (float64, the warped image) and `truth` (a list of per-axis displacement arrays).
/// The convention is `moving(x) = fixed(x + truth(x))`.
#[pyfunction(name = "deformed_pair")]
#[pyo3(signature = (array, max_displacement, smoothness, seed = 0))]
fn deformed_pair_py<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    max_displacement: f64,
    smoothness: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let fixed = image_from_array(array)?.to_f64();
    let (moving, truth) =
        deformed_pair(&fixed, max_displacement, smoothness, seed).map_err(core_err)?;
    pair_dict(py, moving, &truth)
}

/// A rigid motion of a 3-D image, with its known displacement.
///
/// The motion is a rotation about the grid centre followed by a translation. `rotation`
/// holds the Euler angles `[rx, ry, rz]` in radians, and `translation` is in voxels.
/// Both default to zero. Returns the same dict as `deformed_pair`.
#[pyfunction(name = "rigid_pair")]
#[pyo3(signature = (array, translation = None, rotation = None))]
fn rigid_pair_py<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    translation: Option<Vec<f64>>,
    rotation: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let fixed = image_from_array(array)?.to_f64();
    let t = three("translation", translation.unwrap_or_else(|| vec![0.0; 3]))?;
    let r = three("rotation", rotation.unwrap_or_else(|| vec![0.0; 3]))?;
    let (moving, truth) = rigid_pair(&fixed, t, r).map_err(core_err)?;
    pair_dict(py, moving, &truth)
}

/// A filled ball of `value` (float32) centred at `center` (voxels), of the given radius.
#[pyfunction(name = "sphere")]
#[pyo3(signature = (shape, center, radius, value = 1.0))]
fn sphere_py(
    py: Python<'_>,
    shape: Vec<usize>,
    center: Vec<f64>,
    radius: f64,
    value: f64,
) -> PyResult<Bound<'_, PyAny>> {
    let img = phantom::sphere::<f32>(&shape, &center, radius, value).map_err(core_err)?;
    image_to_py(py, img)
}

/// A filled torus of `value` (float32) with its symmetry axis along z.
///
/// `major` is the ring radius and `minor` is the tube radius, both in voxels.
#[pyfunction(name = "torus")]
#[pyo3(signature = (shape, center, major, minor, value = 1.0))]
fn torus_py(
    py: Python<'_>,
    shape: Vec<usize>,
    center: Vec<f64>,
    major: f64,
    minor: f64,
    value: f64,
) -> PyResult<Bound<'_, PyAny>> {
    let img = phantom::torus::<f32>(&shape, &center, major, minor, value).map_err(core_err)?;
    image_to_py(py, img)
}

/// The 2-D Shepp-Logan phantom, `n` by `n`, as float32.
#[pyfunction(name = "shepp_logan")]
fn shepp_logan_py(py: Python<'_>, n: usize) -> PyResult<Bound<'_, PyAny>> {
    let img = phantom::shepp_logan::<f32>(n).map_err(core_err)?;
    image_to_py(py, img)
}

/// Registers the phantom functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(head_py, m)?)?;
    m.add_function(wrap_pyfunction!(deformed_pair_py, m)?)?;
    m.add_function(wrap_pyfunction!(rigid_pair_py, m)?)?;
    m.add_function(wrap_pyfunction!(sphere_py, m)?)?;
    m.add_function(wrap_pyfunction!(torus_py, m)?)?;
    m.add_function(wrap_pyfunction!(shepp_logan_py, m)?)?;
    Ok(())
}
