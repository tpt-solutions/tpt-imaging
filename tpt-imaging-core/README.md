# tpt-imaging-core

Spatial foundations for tpt-imaging: N-dimensional voxel grids,
physical geometry, affine transforms, interpolation, resampling, spatial
indexing, and synthetic phantoms.

This is the leaf crate of the workspace. Every other tpt-imaging crate depends
on it. It performs no file I/O and has no platform-specific code, so it can run
on embedded medical edge devices such as portable MRI controllers.

## Features

- **`no_std` + `alloc`.** The crate is always `no_std` and uses `alloc` for its
  heap-allocating types. The default `std` feature only adds `std` interop.
- **Generic voxel storage.** `Image<T>` is an owned N-D grid over any type
  implementing `Pixel`: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `f32`, `f64`,
  and the RGB type `Rgb8`.
- **Physical geometry.** Each image carries a `Geometry` (spacing, origin, and
  direction cosines) that maps voxel indices to physical coordinates.
- **Affine transforms.** `Affine` stores a matrix and translation, with apply,
  compose, and inverse operations.
- **Orientation handling.** `orientation_code` reports an image's anatomical
  axis codes (such as RAS or LPS), and `reorient` converts an image to a target
  code.
- **Sampling and resampling.** `Interpolator` offers nearest-neighbour, linear,
  and cubic interpolation. `BorderPolicy` controls out-of-bounds sampling
  (zero, constant, mirror, or clamp). `resample` maps an image onto a new grid.
- **Views.** `ImageView` is a borrowed, immutable sub-volume. `Image::crop`
  copies a region out.
- **Spatial indexing.** `Aabb` is an axis-aligned bounding box. `GridIndex` is a
  uniform-grid index that stores point IDs and answers box queries. `image_bounds`
  returns an image's physical bounds.
- **Phantoms.** `phantom::sphere`, `cuboid`, `torus`, and `shepp_logan` generate
  synthetic test volumes.

## Quick start

Add the crate to `Cargo.toml`:

```toml
[dependencies]
tpt-imaging-core = "0.1"
```

Create an image, then sample it at a fractional position:

```rust
use tpt_imaging_core::{BorderPolicy, Geometry, Image, Interpolator};

let img = Image::from_vec(&[2, 2], vec![0.0f32, 1.0, 2.0, 3.0]).unwrap();

// Linear interpolation at the centre of the 2x2 image.
let centre = img.sample(&[0.5, 0.5], Interpolator::Linear, BorderPolicy::Clamp);
assert!((centre - 1.5).abs() < 1e-6);

// Geometry defaults to unit spacing, zero origin, identity direction.
assert_eq!(img.geometry(), &Geometry::identity(2).unwrap());
```

## Using `no_std`

The crate needs `alloc` even without `std`:

```toml
[dependencies]
tpt-imaging-core = { version = "0.1", default-features = false, features = ["alloc"] }
```

Build check:

```sh
cargo build -p tpt-imaging-core --no-default-features --features alloc
```

## Modules and main types

| Item | Purpose |
| --- | --- |
| `Image<T>`, `ImageView<'a, T>` | Owned and borrowed N-D voxel grids |
| `Geometry` | Spacing, origin, and direction for voxel-to-physical mapping |
| `Pixel`, `Rgb8` | Element trait and RGB pixel type |
| `Affine` | Affine transform with compose and inverse |
| `Interpolator`, `BorderPolicy` | Sampling and out-of-bounds behaviour |
| `resample` | Resample an image onto a target shape and geometry |
| `orientation_code`, `reorient` | Anatomical orientation codes and reorientation |
| `Aabb`, `GridIndex`, `image_bounds` | Bounding boxes and spatial index |
| `Coords` | Iterator over N-D indices of a shape |
| `phantom` | Synthetic test volumes |
| `Error`, `Result` | Error type, usable without `std` |

Full API reference: `cargo doc -p tpt-imaging-core --open`.

## Limits

- Grid indexes are capped at `MAX_GRID_CELLS` (2^24 cells) to bound memory use.
- Only `Image` (owned) and `ImageView` (immutable) exist. A mutable view type is
  not yet implemented.
- Some public items still lack rustdoc examples (for example `GridIndex`, `Aabb`,
  and the phantom functions).

## Status

Early development. The API may change before 0.1.0 is released. The tracked
work is listed in the workspace `todo.md`.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
