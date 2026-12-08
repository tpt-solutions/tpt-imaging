# Changelog

All notable changes to `tpt-imaging-core` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate uses
[Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- `Image<T>`: owned N-dimensional voxel grid with shape, strides, and geometry,
  constructed with `new` or `from_vec`.
- `ImageView<'a, T>`: borrowed, immutable sub-volume with `sub_view` and
  `to_image`.
- `Pixel` trait for `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `f32`, `f64`, and the
  `Rgb8` pixel type.
- `Geometry`: spacing, origin, and direction cosines, with voxel-to-physical and
  physical-to-voxel affine conversion.
- `Affine`: affine transforms with `apply`, `compose`, and `inverse`.
- `orientation_code` and `reorient` for RAS, LPS, and related anatomical codes.
- `Interpolator` (nearest, linear, cubic) and `BorderPolicy` (zero, constant,
  mirror, clamp).
- `resample` onto an arbitrary target shape and geometry.
- `Aabb`, `GridIndex`, and `image_bounds` for spatial bounding and grid-based
  point queries, with `MAX_GRID_CELLS` as a size cap.
- `Coords`: iterator over N-D indices.
- `phantom` module: `sphere`, `cuboid`, `torus`, and `shepp_logan` test volumes.
- `Error` and `Result` types that work without `std`.
- Optional `std` feature (default) and `alloc` feature. The crate is `no_std`.
- Unit tests and property tests for transforms and indexing.
