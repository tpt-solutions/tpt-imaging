//! Python bindings for tpt-imaging.
//!
//! The compiled module is `tpt_imaging._native`. The pure-Python package
//! `tpt_imaging` re-exports these names and ships the type stubs.
//!
//! # Array convention
//!
//! Image arrays use the crate's axis order: the first axis is `x` and varies
//! fastest in memory. The NumPy array has `shape == image.shape` and is
//! Fortran-ordered, so `array[x, y, z]` is the voxel at `(x, y, z)`. Spacing,
//! origin and direction are given per axis in that same order. Reading and
//! writing with NumPy's default C order is also supported, but it costs a copy.
//! Mesh vertices are physical `(x, y, z)` points.

#![forbid(unsafe_code)]
// pyo3 extracts arguments by value, so `needless_pass_by_value` is expected in
// the glue code.
#![allow(clippy::needless_pass_by_value)]

use pyo3::prelude::*;

mod array;
mod errors;
mod filters;
mod image_io;
mod mesh_fns;
mod morphology;
mod phantom_fns;
mod registration;
mod topology_fns;

pub use errors::{TptImagingError, TptImagingIoError};

/// Returns the version of the native tpt-imaging core library.
#[pyfunction]
fn core_version() -> &'static str {
    tpt_imaging_core::VERSION
}

/// The compiled `tpt_imaging._native` module.
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("TptImagingError", py.get_type::<TptImagingError>())?;
    m.add("TptImagingIoError", py.get_type::<TptImagingIoError>())?;
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    image_io::register(m)?;
    filters::register(m)?;
    registration::register(m)?;
    morphology::register(m)?;
    mesh_fns::register(m)?;
    topology_fns::register(m)?;
    phantom_fns::register(m)?;
    Ok(())
}
