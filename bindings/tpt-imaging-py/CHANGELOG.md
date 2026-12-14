# Changelog

All notable changes to `tpt-imaging-py` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate uses
[Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- Synthetic data: `head(shape, *, ...)` returns a dict with `intensity`, `labels` and
  `bias`. `deformed_pair(array, max_displacement, smoothness, seed=0)` and
  `rigid_pair(array, translation=None, rotation=None)` return the warped `moving`
  image and the true `truth` displacement per axis. `sphere`, `torus` and
  `shepp_logan` return the shapes used in the tests. See `docs/synthetic-data.md`.
- PyO3 crate scaffold building the `tpt_imaging` extension module with the
  `abi3-py39` stable ABI.
- `core_version()` function returning the `tpt-imaging-core` version.
- `__version__` module attribute.
- Mesh file input: `read_obj`, `read_ply`, `read_stl` and `read_freesurfer`.
  Each returns `(vertices, faces)` as `float64 (n, 3)` and `uint32 (m, 3)` arrays.
- `write_freesurfer(path, vertices, faces, *, comment="")`.
- `marching_cubes(array, iso, *, geometry)`, alongside `marching_tetrahedra`.
- `Bvh(vertices, faces)` with `nearest_point(point)`, returning
  `(distance, face, closest_point)`.
- `cortical_thickness(white_vertices, white_faces, pial_vertices, pial_faces,
  *, symmetric=False)`, returning a dict with `values`, `mean`, `min`, `max`
  and `invalid`. This is the unsigned nearest-surface distance, not streamline
  thickness.
- `sulcal_depth(vertices, faces)` and `gyrification_index(vertices, faces)`.
- `mask_euler_characteristics(array)` and `correct_mask_topology(array,
  max_changed)` for 3-D masks: Euler characteristic per 26-connected component,
  cavity filling, and greedy one-voxel handle removal under a voxel budget.
  Thick handles raise `TptImagingError`. Geometry is not carried over.
  Both are convex-hull proxies, not FreeSurfer's measures.
- Morphology: `erode`, `dilate`, `open` and `close`, each with a `radius` and a
  `ball` option. They keep the input dtype.
- `label_components` (returns `(labels, count)`), `fill_holes` and
  `distance_transform`. Each takes `lower` and `upper` bounds for foreground.
- Filters: `mean_filter`, `bilateral_filter`, `anisotropic_diffusion`,
  `curvature_flow`, `gradient_magnitude`, `laplacian`, `gaussian_derivative`,
  `histogram_equalize` and `pad`. `pad` returns `(array, geometry)`.
- `register` accepts `transform="similarity"` and `transform="affine"`, and
  `metric="mattes_mutual_information"` with a `bins` argument (at least 8).
- `Registration.kind` reports the transform family.
- `save_transform(path, registration)` and `load_transform(path)`, using the
  `tpt-transform 1` text format. A loaded transform has `cost` NaN and
  `evaluations` 0.
- Type stubs and docstrings for every function, a README API reference, and
  `SAFETY.md`, which audits the crate's `unsafe` use.
- Tests for each new function, with small hand-checked inputs.

### Changed

- `register(transform="affine")` is now supported. The test that expected it to
  be rejected now uses an unknown name, `"shear"`.
- `src/lib.rs` sets `#![forbid(unsafe_code)]`. The crate has no `unsafe` code.
