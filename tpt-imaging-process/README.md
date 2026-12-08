# tpt-imaging-process

N-dimensional image processing for tpt-imaging: linear and rank filters,
morphology, connected-component labelling, hole filling, distance transforms,
thresholding, and intensity rescaling.

Every operation takes an `Image<T>` of any `Pixel` type from
`tpt-imaging-core` and returns a new image. Calculations run in `f64`, and
results keep the input's geometry (spacing, origin, and direction).

## Quick start

```toml
[dependencies]
tpt-imaging-process = "0.1"
tpt-imaging-core = "0.1"
```

Smooth a volume, segment it with Otsu's threshold, then label the foreground:

```rust
use tpt_imaging_core::{BorderPolicy, Image};
use tpt_imaging_process::{gaussian_smooth, label_components, otsu_threshold, threshold};

fn segment(img: &Image<f32>) -> Result<(), Box<dyn std::error::Error>> {
    let smooth = gaussian_smooth(img, &[1.0, 1.0, 1.0], BorderPolicy::Clamp)?;
    let lo = otsu_threshold(&smooth);
    let mask = threshold(&smooth, lo, f64::INFINITY)?; // Image<u8>, 1 inside
    let (_labels, count) = label_components(&mask, |v| v > 0.0)?;
    println!("{count} connected components");
    Ok(())
}
```

## Operations

| Category | Functions |
| --- | --- |
| Linear filters | `gaussian_smooth`, `mean_filter`, `gradient_magnitude`, `laplacian` |
| Rank filters | `median_filter` |
| Morphology | `erode`, `dilate`, `open`, `close` (box or ball structuring element) |
| Labelling | `label_components`, `fill_holes` |
| Distance | `distance_transform` |
| Intensity | `threshold`, `otsu_threshold`, `rescale` |
| Shape | `pad` |

Notes on specific operations:

- `gaussian_smooth` takes one sigma per axis, in voxels.
- `mean_filter` and `median_filter` take a radius in voxels.
- `erode`, `dilate`, `open`, and `close` take a radius and a `ball` flag. Set
  `ball` to `true` for a spherical element and `false` for a box.
- `label_components` and `fill_holes` take a predicate that decides which
  values count as foreground. `label_components` returns the label image
  (`u32`) and the component count.
- `distance_transform` returns an `f64` image of distances to the foreground,
  using the image's voxel spacing.
- `threshold` returns a `u8` mask, 1 where `lo <= value <= hi` and 0 elsewhere.

## Limitations

- Registration optimises with derivative-free Nelder-Mead and has no voxel
  subsampling yet. Transforms: translation, rigid, similarity and affine.
  Metrics: MSE, MI (32-bin and Mattes), NMI and NCC.
- `rayon` parallelism is available behind the optional `rayon` feature (off by
  default). `tpt-simd` kernels are not implemented.
- Curvature flow is serial.
- Non-linear registration and watershed segmentation are not implemented.

## Dependencies

- `tpt-imaging-core`: image, geometry, border policy, and pixel types.
- `libm`: math routines.

## Status

Early development. The API may change before 0.1.0 is released.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
