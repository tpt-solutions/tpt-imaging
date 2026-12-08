# tpt-imaging (Python)

Python bindings for tpt-imaging, a pure-Rust library for medical image I/O,
filtering, registration and mesh extraction. The compiled module is
`tpt_imaging._native`, re-exported by the pure-Python package `tpt_imaging`.
Type stubs are included (`py.typed`).

## Building

Needs Python 3.9 or later, a Rust toolchain (1.88 or later), and
[maturin](https://www.maturin.rs/). The wheel is abi3, so one build serves
Python 3.9 and later.

```sh
pip install maturin pytest numpy
cd bindings/tpt-imaging-py
maturin develop --release        # install into the active virtualenv
pytest tests                     # tests skip if the extension is missing
```

To build a wheel and install it instead:

```sh
maturin build --release -o dist
pip install dist/tpt_imaging-*.whl
```

Only the Windows wheel build has been verified. There is no Linux or macOS CI yet.

## Array convention

Arrays use the crate's axis order: the first axis is `x` and varies fastest.
Arrays are Fortran-ordered, so `array[x, y, z]` is the voxel at `(x, y, z)`.
Spacing, origin and direction are per axis in the same order. Mesh vertices are
physical `(x, y, z)` points.

C-ordered arrays are accepted, but they are copied into the core's layout, so
pass `np.asfortranarray(a)` to avoid the copy.

## Example

```python
import numpy as np
import tpt_imaging as tpt

vol, meta = tpt.read("brain.nii.gz")          # meta: spacing, origin, direction
smooth = tpt.gaussian_smooth(vol, 1.5)        # sigma in voxels
mask = tpt.threshold(smooth, tpt.otsu_threshold(smooth), np.inf)

reg = tpt.register(fixed, moving, transform="rigid", fixed_geometry=meta)
print(reg.params, reg.affine)                 # affine: 4x4 for 3-D

verts, faces = tpt.marching_tetrahedra(smooth, 0.5, geometry=meta)
tpt.write_mesh("surface.stl", verts, faces)   # .obj, .ply or .stl
```

Errors raise `tpt_imaging.TptImagingError` (a `ValueError`) for invalid input
or algorithm failures, and `tpt_imaging.TptImagingIoError` (an `OSError`) for
file system failures.

## Limitations

- Reads and writes NIfTI-1/2, NRRD and Analyze, as the core crate does.
  Analyze does not store an origin.
- `read` returns the file's stored type unless `dtype` is given. NIfTI scale
  factors are applied, so pass `dtype="float32"` for scaled integer data.
- Arrays are copied once into the core. The output is not copied.
- Registration converts both images to `float64`. Its cost grows with volume
  size because it has no subsampling yet.
- Morphology and filters use a box or ball element of integer radius only.
  Anisotropic structuring elements are not exposed.
- Mesh repair, decimation, smoothing and curvature from the mesh crate are not
  bound yet.
- Marching cubes can produce non-manifold output in ambiguous cases.
- Not published to PyPI (`publish = false`).

## API reference

Every function has a docstring with the full details. `help(tpt_imaging.name)`
shows the same text. Dtypes are noted as "input dtype" where the output keeps the
input's type. Otherwise the output is the stated type. Masks are `uint8` 0/1.

**Image I/O**

| Function | Returns | Notes |
|---|---|---|
| `read(path, *, dtype=None)` | `(array, meta)` | NIfTI, NRRD, Analyze. |
| `write(path, array, *, spacing, origin, direction, dtype)` | `None` | Format from the extension. |
| `info(path)` | dict | Header only. |

**Filters** (sigma and radius in voxels; `border` is `"zero"`, `"clamp"`, `"mirror"` or a float)

| Function | Returns |
|---|---|
| `gaussian_smooth(a, sigma, *, border)` | input dtype |
| `median(a, radius, *, border)` | input dtype |
| `mean_filter(a, radius, *, border)` | input dtype |
| `bilateral_filter(a, radius, sigma_space, sigma_range, *, border)` | input dtype |
| `anisotropic_diffusion(a, iterations, kappa, step, *, border)` | input dtype |
| `curvature_flow(a, iterations, step, *, border)` | input dtype |
| `gradient_magnitude(a, *, border)` | `float64` |
| `laplacian(a, *, border)` | `float64` |
| `gaussian_derivative(a, axis, sigma, *, border)` | `float64` |
| `histogram_equalize(a, out_min, out_max)` | `float64` |
| `rescale(a, out_min, out_max)` | `float64` |
| `pad(a, before, after, *, border)` | `(array, meta)` |

**Thresholds and segmentation**

| Function | Returns |
|---|---|
| `threshold(a, lower, upper)` | `uint8` mask |
| `otsu_threshold(a)` | `float` |
| `connected_threshold(a, seed, lower, upper)` | `uint8` mask |
| `confidence_connected(a, seed, multiplier, iterations, radius)` | `uint8` mask |

**Morphology and labelling**

Foreground for the binary functions is `lower <= value <= upper`, with either
bound optional. With no bounds, nonzero voxels are foreground.

| Function | Returns |
|---|---|
| `erode(a, radius, *, ball)`, `dilate(...)`, `open(...)`, `close(...)` | input dtype |
| `label_components(a, *, lower, upper)` | `(uint32 labels, count)` |
| `fill_holes(a, *, lower, upper)` | `uint8` mask |
| `distance_transform(a, *, lower, upper, geometry)` | `float64` |

**Registration**

| Function | Returns |
|---|---|
| `register(fixed, moving, *, transform, metric, bins, shrink, ...)` | `Registration` |
| `apply_registration(moving, reg, reference, ...)` | moving dtype |
| `save_transform(path, reg)` | `None` |
| `load_transform(path)` | `Registration` |

`transform` is `"translation"`, `"rigid"` (default), `"similarity"` or `"affine"`.
`metric` is `"mean_squares"` (default), `"mutual_information"`,
`"normalized_mutual_information"`, `"normalized_cross_correlation"` or
`"mattes_mutual_information"` (uses `bins`, default 32, at least 8).
`Registration` has `params`, `kind`, `affine`, `cost` and `evaluations`.

**Meshes**

| Function | Returns |
|---|---|
| `marching_tetrahedra(a, iso, *, geometry)` | `(vertices f64 (n,3), faces u32 (m,3))` |
| `marching_cubes(a, iso, *, geometry)` | same |
| `read_obj(path)`, `read_ply(path)`, `read_stl(path)`, `read_freesurfer(path)` | same |
| `write_mesh(path, vertices, faces)` | `.obj`, binary `.ply` or binary `.stl` |
| `write_freesurfer(path, vertices, faces, *, comment)` | `None` |
| `Bvh(vertices, faces)` | `.nearest_point(p)` returns `(distance, face, point)` |

## Changelog

See [CHANGELOG.md](CHANGELOG.md). The unsafe-code audit is in
[SAFETY.md](SAFETY.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
