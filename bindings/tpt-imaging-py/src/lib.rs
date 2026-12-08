//! Python bindings for tpt-imaging.

use pyo3::prelude::*;

/// Returns the version of the native tpt-imaging core library.
#[pyfunction]
fn core_version() -> &'static str {
    tpt_imaging_core::VERSION
}

/// The `tpt_imaging` Python module.
#[pymodule]
fn tpt_imaging(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
