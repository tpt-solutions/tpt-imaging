# Migrating from ITK or SimpleITK

This page maps common ITK and SimpleITK operations to tpt-imaging. It is a guide to
the concepts, not a drop-in API. Three conventions differ from ITK and SimpleITK, and
they cause most silent errors. Read the first section before porting code.

## Conventions that differ

**Array order.** In Python, `array[x, y, z]` is the voxel at `(x, y, z)`, with x
varying fastest. Arrays are Fortran-ordered, so no copy is needed. SimpleITK's
`GetArrayFromImage` returns `[z, y, x]`, so transpose before passing arrays across:

```python
import numpy as np
array_xyz = np.asfortranarray(sitk_array.transpose(2, 1, 0))  # [z, y, x] -> [x, y, z]
```

**Physical space.** tpt-imaging uses RAS+ world coordinates with voxel centres (ADR-004).
ITK and SimpleITK use LPS. To move an LPS origin into RAS, negate the first two
components (x and y) of the origin, and negate the first two rows of the direction
matrix. Check one known landmark before trusting a converted geometry.

**Units of sigma and radius.** `gaussian_smooth` and the other filters take sigma and
radius in voxels. ITK's `DiscreteGaussianImageFilter` takes variance in physical units by
default. Convert with `sigma_voxels = sigma_mm / spacing`.

## Operation map

| ITK or SimpleITK | tpt-imaging (Python) | tpt-imaging (Rust or CLI) |
| --- | --- | --- |
| `ReadImage` / `WriteImage` | `ti.read` / `ti.write` | `read_image` / `write_image`; `tptimg convert` |
| `ImageSeriesReader` (DICOM) | not in Python yet | `read_dicom_series`; `tptimg convert <dir>` |
| `SmoothingRecursiveGaussian` | `ti.gaussian_smooth` | `gaussian_smooth`; `tptimg filter --gaussian` |
| `MedianImageFilter` | `ti.median` | `tptimg filter --median` |
| `BinaryThreshold` | `ti.threshold` | `tptimg threshold --lo --hi` |
| `OtsuThresholdImageFilter` | `ti.otsu_threshold` | `tptimg threshold --otsu` |
| `ConnectedThresholdImageFilter` | `ti.connected_threshold` | `tptimg segment` |
| `ConnectedComponentImageFilter` | `ti.label_components` | `label_components` |
| `BinaryErode` / `BinaryDilate` | `ti.erode` / `ti.dilate` | `erode` / `dilate` |
| `ResampleImageFilter` | not in Python yet | `resample`; `tptimg resample` |
| `N4BiasFieldCorrectionImageFilter` | not in Python yet | `n4_bias_correct` (simplified; see limits) |
| `ImageRegistrationMethod` (rigid or affine) | `ti.register` / `ti.apply_registration` | `register`; `tptimg register` |
| `DemonsRegistrationFilter` | not in Python yet | `diffeomorphic_demons` (3-D accuracy open; see limits) |
| `TransformFileWriter` (`.tfm`) | `ti.save_transform` / `ti.load_transform` (own text format) | `save_transform` / `load_transform` (own text format) |

## Registration

- **Direction.** The transform maps fixed physical coordinates to moving physical
  coordinates. This matches ITK's registration transform, so a transform estimated from
  fixed-to-moving can be applied with `apply_registration` in the same way.
- **Metrics.** Mean squares, normalised cross-correlation, mutual information (32-bin),
  normalised mutual information and Mattes mutual information are available. In Rust,
  `Metric::MattesMutualInformation { bins }` needs `bins >= 8`.
- **Optimiser.** The optimiser is an in-house Nelder-Mead simplex. ITK's gradient
  descent and L-BFGS are not available yet. Convergence on large volumes may need
  more iterations than an ITK setup with an analytic gradient.
- **Sampling.** Rust callers can subsample the fixed image with `RegistrationOptions::sampling`
  (`Sampling::Regular` or `Sampling::Random`). The Python binding and the CLI do not
  expose it yet.
- **Transform files.** `.tfm` and `.mat` files are not read or written. Use the own
  text format (`tpt-transform 1`), or convert with a script.

## Surfaces

ITK has no mesh surface extraction in the same sense. The equivalent path is:

1. Segment to a binary mask (threshold, region growing, or `tptimg recon`).
2. Smooth lightly, then run marching cubes at level 0.5 (`ti.marching_cubes`,
   `tptimg mesh extract`).
3. Check the result with `tptimg mesh report` (closed, manifold, genus).

The cortical pipeline (`tptimg recon`, `ti.cortical_thickness`) is not a replacement
for FreeSurfer's `recon-all`. It has not been validated against FreeSurfer outputs.

## What is not available yet

- Python bindings for resampling, N4 bias correction, Demons registration and DICOM
  reading. Each is in the Rust crates and in the CLI where noted above.
- Non-rigid registration in Python, and LDDMM.
- ITK transform file formats.
- Watershed segmentation (deferred past v0.1).
- Threads: `rayon` is an optional feature. Build with `--features rayon` where a crate
  offers it.

For the full list, see the todo file in the repository and [Limits and status](limits.md).
