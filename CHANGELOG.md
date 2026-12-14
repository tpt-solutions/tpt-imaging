# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- `tptimg doctor`: preflight report for an image (shape, spacing, orientation,
  value range, NaN or infinite voxels, empty or constant volumes). `--strict` exits 3
  when a problem is found.
- `tptimg mesh report`: topology and size summary for an OBJ, PLY or STL file
  (closed, manifold, orientable, self-crossings, Euler characteristic, genus, area,
  volume, convex-hull proxies). The mesh crate now re-exports `analyze`.
- `examples/python/mesh_topology.py`: checks area, closedness, Euler characteristic,
  convexity proxies, OBJ round trip and shell thickness on synthetic spheres against
  fixed tolerances.
- Synthetic test data with known ground truth, so the pipeline runs without any
  downloaded data. Described, with its limits, in `docs/synthetic-data.md`.
  - Core: `phantom::head` (T1-like head with white and grey matter, CSF, skull and
    scalp labels, bias field, Gaussian or Rician noise, optional partial volume).
  - Process: `deformed_pair` (smooth invertible random warp with its true
    displacement) and `rigid_pair` (rotation and translation, 3-D only).
  - CLI: `tptimg phantom head` and `tptimg phantom pair`.
  - Examples: `segment_and_surface.py` and `register.py`. `quickstart.py` and
    `cli/pipeline.sh` now use the head phantom. `pipeline.sh` takes the surface
    level for your own image as its second argument.
- Cargo workspace with crates `tpt-imaging-core` (`no_std` + `alloc`),
  `tpt-imaging-io`, `tpt-imaging-process`, `tpt-imaging-mesh`,
  `tpt-imaging-cli` (binary `tptimg`), and the `bindings/tpt-imaging-py` PyO3 crate.
- Dual MIT OR Apache-2.0 licensing (`LICENSE-MIT`, `LICENSE-APACHE`).
- `deny.toml` for `cargo-deny` with a permissive-only license allowlist and
  banned C/C++ FFI crates.
- Project documentation: README, CONTRIBUTING (issues only), dependency policy.
- Lint and formatting configuration: `rustfmt.toml`, `clippy.toml`,
  workspace lints, and `rust-toolchain.toml`.
- Core: `Affine`, `Geometry`, `Aabb`, `GridIndex`, and phantom functions have
  rustdoc examples; affine inverse property test.
- Process: `bilateral_filter`, `anisotropic_diffusion` (Perona-Malik),
  `histogram_equalize`, `connected_threshold` (seeded region growing),
  `confidence_connected` (iterative mean/sigma region growing), `curvature_flow`
  (level-set curvature smoothing), `gaussian_derivative`, and registration
  (`register`, `apply_registration`) with translation and rigid transforms,
  MSE, mutual information, normalised mutual information and normalised
  cross-correlation metrics, and a coarse-to-fine pyramid.
- Mesh: `read_stl` (ASCII and binary, with vertex welding), `write_stl_binary`,
  `read_ply` (ASCII, binary little- and big-endian), `write_ply_binary`,
  `gaussian_curvature`, and `mean_curvature`.
- CLI: `tptimg resample`, `tptimg segment`, `tptimg register`, and
  `tptimg mesh extract` (`.obj`, `.ply`, `.stl`). `register --metric` accepts
  `nmi` and `ncc` as well as `mse` and `mi`.
- Core: `ImageViewMut`, a mutable view mirroring `ImageView`.
- Process: similarity and affine registration transforms, Mattes mutual
  information, saved transforms in the `tpt-transform 1` text format
  (`save_transform` / `load_transform`), and an opt-in `rayon` feature that
  parallelises the filters and registration cost evaluation with identical
  results.
- IO: in-house DICOM reader (implicit and explicit VR, little and big endian,
  deflated, RLE Lossless), series grouping and slice sorting, `skip_phi`;
  `SlabReader` and `NiftiWriter` for bounded-memory slab access; opt-in `mmap`
  feature (`MappedVolume`). JPEG and JPEG 2000 transfer syntaxes return an
  unsupported error.
- Mesh: half-edge structure, marching cubes (table generated and checked),
  BVH ray and nearest-point queries, quadric edge-collapse decimation,
  topology reporting, hole filling by centroid fan, and FreeSurfer surface I/O.
- Python: `tpt-imaging-py` bindings (`tpt_imaging` package) built with pyo3
  0.29 and maturin, NumPy arrays in x-first order, and type stubs.
- CLI: `tptimg convert` (DICOM series or file to any writable format).
- IO: multi-frame DICOM (uncompressed and RLE Lossless) with frames as
  slices; JPEG Extended 8-bit and 12-bit sequential decoding.
- Mesh: optional `rayon` feature for marching cubes and tetrahedra, with
  identical output to the serial path.
- CLI: `-v`/`-q` verbosity, one-line progress on a terminal, documented
  exit codes (input errors now exit 3), `tptimg completions <shell>` and
  `tptimg man <dir>`.
- Docs: runnable examples for 62 more public items in core and process.
- Core: deterministic tissue phantom with ground-truth labels and bias
  field, a seeded xorshift RNG, and a voxel-unit displacement field with
  composition and exponentiation.
- Process: N4 bias correction (in-house B-spline), WM-peak and histogram
  normalisation, and 3-D non-local means denoising.
- Docs: Phase 5 scope, ADR-005 (in-house numerics) and ADR-006
  (user-supplied atlases), and the topology-preserving isosurface study.
- Process: diffeomorphic Demons registration (approximation of Vercauteren
  et al. 2009; 2-D validated) and warp_image.
- IO: NIfTI displacement field read and write (intent DISPVECT, mm
  components; not yet checked against other readers).
- Docs: ADR-007 (proposed) on input topology correction before extraction.
- Process: intensity brain mask (histogram-valley threshold by default,
  morphology, hole filling, largest component); atlas mask resampling with a
  caller-supplied transform; 3-class Gaussian EM tissue classification with
  an ICM Potts prior, optional N4 input; Dice overlap helpers. Partial
  volume is not modelled.
- Mesh: `cortical_thickness` between a white and a pial triangle mesh,
  as the unsigned distance from each white vertex to the nearest pial
  point (`ThicknessMode::WhiteToPial`, default), or averaged with the
  paired pial-to-white distances (`ThicknessMode::Symmetric`). Streamline
  (Fischl-Dale) thickness is not implemented.
- Mesh: `sulcal_depth` (distance from each vertex to the convex hull of the
  surface) and `gyrification_index` (surface area over hull area). Both are
  convex-hull proxies, not FreeSurfer's `sulc`. The hull is an in-house
  incremental algorithm, O(n * faces), without conflict lists.
- Process: `correct_mask_topology` fills background cavities (6-connected,
  not reaching the border), then greedily removes single voxels that cut a thin
  handle (the Euler characteristic rises by exactly 1, the component stays
  connected, and no cavity is created). All changes count toward one voxel
  budget. A component with a thick handle returns a typed
  `TopologyError::Handles`; multi-voxel cuts are not implemented.
  `mask_euler_characteristics` exposes the check on its own.
- Known open: 3-D Demons recovery misses its accuracy bound on two
  fixtures at the default options (0.34 and 0.44 voxels against 0.2); both tests
  are ignored. A sweep on those fixtures found three levels with sigma_fluid 2.5
  passes the radial fixture (0.15) but no setting passes the asymmetric one.
  Defaults are unchanged. A held-out 3-D fixture (rotated anisotropic Gaussian,
  sinusoidal deformation) gives 0.71 voxels at defaults and does not improve with
  the candidate settings, so the 3-D recovery is not shown to meet the bound in
  general. The held-out test is ignored. A global Horn-Schunck-style solve did
  not help, and an identifiability check shows that the held-out pair admits
  several fields that fit about equally well, so the bound cannot be assessed on
  it yet. A textured fixture with identifiable correspondence gives 0.42 voxels
  at defaults, and more iterations or levels do not help. The 3-D Demons
  approximation does not meet the 0.2-voxel bound; the test is ignored.
  Composition in place of the additive update was tested and did not help,
  so the additive approximation is not the cause.
- IO: in-house JPEG Baseline (8-bit sequential, grayscale and YCbCr) and JPEG
  Lossless (2-16 bit, grayscale) decoders for DICOM encapsulated pixel data.
  JPEG-LS and JPEG 2000 still return an unsupported error.
- Process: 3-D similarity and affine recovery tests; criterion benchmarks.
- Mesh: spherical mapping to the unit sphere (cotangent Laplacian, in-house
  PCG solver, distortion metrics; not Gu-Wang-Yau), GIFTI POINTSET/TRIANGLE
  I/O (ASCII and Base64), genus, and BVH-accelerated self-intersection
  detection. Handle removal is not implemented.
- Fuzz: six `cargo-fuzz` targets under `fuzz/`, compile-checked on stable and
  run through a stable smoke example.
- Python: mesh readers and writers, morphology, labelling, the extra filters,
  similarity, affine and Mattes registration, saved transforms, and a BVH
  nearest-point class; 99 pytest tests.

### Changed

- The `target-lexicon` dependency (pulled in by `pyo3-build-config`) is patched
  to an MIT-licensed drop-in vendored in `third_party/target-lexicon-mit`. This
  removes the Apache-2.0 WITH LLVM-exception allowance.
- Minimum supported Rust version is 1.88.
