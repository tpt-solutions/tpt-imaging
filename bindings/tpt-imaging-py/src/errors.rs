//! Python exception types and conversions from the Rust error enums.
//!
//! Invalid input, malformed files and algorithm errors raise
//! [`TptImagingError`], a `ValueError`. Operating-system I/O failures raise
//! [`TptImagingIoError`], an `OSError`.

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::PyErr;

create_exception!(
    tpt_imaging,
    TptImagingError,
    PyValueError,
    "Invalid input, a malformed or unsupported file, or a failed algorithm."
);

create_exception!(
    tpt_imaging,
    TptImagingIoError,
    pyo3::exceptions::PyOSError,
    "An operating-system I/O failure while reading or writing a file."
);

/// Maps an error from `tpt-imaging-core`.
pub fn core_err(e: tpt_imaging_core::Error) -> PyErr {
    TptImagingError::new_err(e.to_string())
}

/// Maps an error from `tpt-imaging-io`. OS errors become `TptImagingIoError`.
pub fn io_err(e: tpt_imaging_io::Error) -> PyErr {
    match e {
        tpt_imaging_io::Error::Io(inner) => TptImagingIoError::new_err(inner.to_string()),
        other => TptImagingError::new_err(other.to_string()),
    }
}

/// Maps an error from `tpt-imaging-mesh`. OS errors become `TptImagingIoError`.
pub fn mesh_err(e: tpt_imaging_mesh::Error) -> PyErr {
    match e {
        tpt_imaging_mesh::Error::Io(inner) => TptImagingIoError::new_err(inner.to_string()),
        other => TptImagingError::new_err(other.to_string()),
    }
}

/// Maps an I/O error from the transform file functions. Malformed content
/// (`InvalidData`) is a `TptImagingError`. Other failures are `TptImagingIoError`.
pub fn transform_err(e: std::io::Error) -> PyErr {
    if e.kind() == std::io::ErrorKind::InvalidData {
        TptImagingError::new_err(e.to_string())
    } else {
        TptImagingIoError::new_err(e.to_string())
    }
}
