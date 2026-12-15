//! Error type for image I/O.

use std::fmt;

/// Errors from reading or writing image files.
///
/// ```
/// use tpt_imaging_io::Error;
/// let err = tpt_imaging_io::inspect("does-not-exist.nii").unwrap_err();
/// assert!(matches!(err, Error::Io(_)));
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// An operating-system I/O error.
    Io(std::io::Error),
    /// A header or payload is malformed.
    Invalid(String),
    /// The file is valid but uses a feature this crate does not support.
    Unsupported(String),
    /// An error from the core spatial crate (geometry or shape validation).
    Core(tpt_imaging_core::Error),
    /// A DICOM series has slices at uneven spacing. The series is not resampled.
    NonUniformSpacing {
        /// Smallest gap between neighbouring slices, in millimetres.
        min_mm: f64,
        /// Largest gap between neighbouring slices, in millimetres.
        max_mm: f64,
    },
    /// A NIfTI file is not a displacement field: its intent code is not
    /// `NIFTI_INTENT_DISPVECT` (1006).
    NotDisplacement {
        /// The intent code found in the header.
        intent: i32,
    },
    /// A displacement field must store three components in its fifth
    /// dimension, one per spatial axis.
    ComponentCount {
        /// The size of the fifth dimension found in the header.
        found: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Invalid(msg) => write!(f, "invalid image file: {msg}"),
            Error::Unsupported(msg) => write!(f, "unsupported image feature: {msg}"),
            Error::Core(e) => write!(f, "{e}"),
            Error::NonUniformSpacing { min_mm, max_mm } => write!(
                f,
                "DICOM slice spacing varies from {min_mm} to {max_mm} mm; resampling is not performed"
            ),
            Error::NotDisplacement { intent } => write!(
                f,
                "NIfTI intent code {intent} is not a displacement field (expected 1006)"
            ),
            Error::ComponentCount { found } => write!(
                f,
                "displacement field has {found} components in dimension 5, expected 3"
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Core(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<tpt_imaging_core::Error> for Error {
    fn from(e: tpt_imaging_core::Error) -> Self {
        Error::Core(e)
    }
}

/// Result alias for the I/O crate.
///
/// ```
/// use tpt_imaging_io::{Error, Result};
/// fn check_header(ok: bool) -> Result<()> {
///     if ok {
///         Ok(())
///     } else {
///         Err(Error::Invalid("bad magic".to_string()))
///     }
/// }
/// assert!(check_header(true).is_ok());
/// assert!(matches!(check_header(false), Err(Error::Invalid(_))));
/// ```
pub type Result<T> = std::result::Result<T, Error>;

/// Builds an [`Error::Invalid`] from a message.
pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(msg.into()))
}

/// Builds an [`Error::Unsupported`] from a message.
pub(crate) fn unsupported<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Unsupported(msg.into()))
}
