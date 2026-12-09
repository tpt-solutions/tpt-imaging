//! Core spatial types for tpt-imaging.
//!
//! This crate is `no_std` and requires `alloc`. It has no I/O and no
//! platform-specific code, so it can run on embedded medical edge devices.
//!
//! # Feature flags
//!
//! - `std` (default): enables `std` interop. Implies `alloc`.
//! - `alloc`: enables the heap-allocating types.
//!
//! The crate is built around:
//!
//! - [`Image`], an owned N-D voxel grid with physical [`Geometry`]
//! - [`ImageView`] and [`ImageViewMut`], borrowed sub-volumes
//! - [`Affine`] transforms and [`orientation_code`] / [`reorient`]
//! - [`Interpolator`] and [`BorderPolicy`] for sampling and [`resample`]
//! - [`GridIndex`] and [`Aabb`] for spatial queries
//! - [`phantom`] generators for tests
//!
//! ```
//! use tpt_imaging_core::{Geometry, Image, Interpolator, BorderPolicy};
//!
//! let img = Image::from_vec(&[2, 2], vec![0.0f32, 1.0, 2.0, 3.0]).unwrap();
//! let centre = img.sample(&[0.5, 0.5], Interpolator::Linear, BorderPolicy::Clamp);
//! assert!((centre - 1.5).abs() < 1e-6);
//! assert_eq!(img.geometry(), &Geometry::identity(2).unwrap());
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

mod border;
mod coords;
mod displacement;
mod error;
mod geometry;
mod image;
mod index;
mod interp;
mod orientation;
pub mod phantom;
mod pixel;
mod resample;
mod rng;
mod transform;

pub use border::BorderPolicy;
pub use coords::Coords;
pub use displacement::DisplacementField;
pub use error::{Error, Result};
pub use geometry::Geometry;
pub use image::{Image, ImageView, ImageViewMut};
pub use index::{image_bounds, Aabb, GridIndex, MAX_GRID_CELLS};
pub use interp::Interpolator;
pub use orientation::{orientation_code, reorient};
pub use pixel::{Pixel, Rgb8};
pub use resample::resample;
pub use rng::Rng;
pub use transform::Affine;

/// Version of this crate, as declared in `Cargo.toml`.
///
/// ```
/// assert_eq!(tpt_imaging_core::VERSION, env!("CARGO_PKG_VERSION"));
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
