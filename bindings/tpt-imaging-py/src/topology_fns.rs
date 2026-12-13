//! Mask topology: Euler characteristics, cavity filling and thin-handle removal.
//!
//! The mask is any 3-D array, with foreground above 0.5. The corrected mask is
//! returned as `uint8` in the same axis order. Geometry is not carried over, so
//! the caller should reattach it.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use tpt_imaging_process::{correct_mask_topology, mask_euler_characteristics, TopologyError};

use crate::array::{image_from_array, image_to_py, with_any};
use crate::errors::{core_err, TptImagingError};

/// Maps a topology error to a Python exception. Core errors keep their own mapping.
fn topology_err(e: TopologyError) -> PyErr {
    match e {
        TopologyError::Core(c) => core_err(c),
        other => TptImagingError::new_err(other.to_string()),
    }
}

/// Euler characteristic of each 26-connected foreground component of a 3-D mask.
///
/// A value of 1 means genus 0. Smaller values mean handles, and larger values
/// mean cavities. Returns a list of integers, one per component.
#[pyfunction(name = "mask_euler_characteristics")]
fn mask_euler_py(array: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let img = image_from_array(array)?;
    with_any!(&img, |i| mask_euler_characteristics(i)).map_err(topology_err)
}

/// Fills background cavities and cuts one-voxel handles so that every component is genus 0.
///
/// `max_changed` caps the total number of voxels changed. Raises
/// `TptImagingError` if the budget is exceeded, or if a component keeps a handle
/// that no single-voxel cut removes. Returns a dict with `mask` (uint8, same
/// shape), `voxels_filled`, `voxels_removed` and `euler`.
#[pyfunction(name = "correct_mask_topology")]
#[pyo3(signature = (array, max_changed))]
fn correct_mask_py<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    max_changed: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let img = image_from_array(array)?;
    let out = with_any!(&img, |i| correct_mask_topology(i, max_changed)).map_err(topology_err)?;
    let d = PyDict::new(py);
    d.set_item("mask", image_to_py(py, out.mask)?)?;
    d.set_item("voxels_filled", out.voxels_filled)?;
    d.set_item("voxels_removed", out.voxels_removed)?;
    d.set_item("euler", out.euler)?;
    Ok(d)
}

/// Registers the topology functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mask_euler_py, m)?)?;
    m.add_function(wrap_pyfunction!(correct_mask_py, m)?)?;
    Ok(())
}
