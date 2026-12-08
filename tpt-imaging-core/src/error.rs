//! Error type for the core crate.
//!
//! Hand-written so the crate has no dependencies beyond `libm` and works
//! without `std` (see ADR-004).

use core::fmt;

/// Errors produced by core spatial operations.
///
/// ```
/// use tpt_imaging_core::{Error, Image};
/// let img = Image::new(&[2, 2], 0u8).unwrap();
/// assert_eq!(
///     img.get(&[2, 0]),
///     Err(Error::IndexOutOfBounds { axis: 0, index: 2, size: 2 })
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A shape, spacing, or direction had the wrong rank.
    RankMismatch {
        /// Rank the operation expected.
        expected: usize,
        /// Rank that was supplied.
        actual: usize,
    },
    /// The number of data elements does not match the shape.
    LengthMismatch {
        /// Number of elements implied by the shape.
        expected: usize,
        /// Number of elements supplied.
        actual: usize,
    },
    /// A dimension of size zero, or a zero-rank shape, was supplied.
    EmptyShape,
    /// An index was outside the image along the given axis.
    IndexOutOfBounds {
        /// Axis that was out of range.
        axis: usize,
        /// Index that was supplied.
        index: isize,
        /// Size of that axis.
        size: usize,
    },
    /// A spacing value was zero, negative, or not finite.
    InvalidSpacing {
        /// Axis with the bad spacing.
        axis: usize,
    },
    /// A direction matrix contained non-finite values, or was not usable
    /// for the requested operation (for example, not axis-aligned).
    InvalidDirection,
    /// A transform could not be inverted.
    Singular,
    /// A requested allocation exceeds the configured limit.
    CapacityExceeded,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::RankMismatch { expected, actual } => {
                write!(f, "rank mismatch: expected {expected}, got {actual}")
            }
            Error::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "length mismatch: expected {expected} elements, got {actual}"
                )
            }
            Error::EmptyShape => write!(f, "shape must have rank >= 1 and no zero-size axes"),
            Error::IndexOutOfBounds { axis, index, size } => {
                write!(
                    f,
                    "index {index} out of bounds for axis {axis} of size {size}"
                )
            }
            Error::InvalidSpacing { axis } => {
                write!(f, "spacing for axis {axis} must be finite and positive")
            }
            Error::InvalidDirection => write!(f, "direction matrix is invalid or not axis-aligned"),
            Error::Singular => write!(f, "transform is singular and cannot be inverted"),
            Error::CapacityExceeded => write!(f, "requested size exceeds the allowed limit"),
        }
    }
}

impl core::error::Error for Error {}

/// Result alias used throughout the core crate.
///
/// ```
/// use tpt_imaging_core::{Image, Result};
/// fn voxel_count(shape: &[usize]) -> Result<usize> {
///     Ok(Image::new(shape, 0u8)?.len())
/// }
/// assert_eq!(voxel_count(&[3, 4]).unwrap(), 12);
/// assert!(voxel_count(&[]).is_err());
/// ```
pub type Result<T> = core::result::Result<T, Error>;
