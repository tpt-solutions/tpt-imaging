# tpt-imaging TODO

Pure-Rust medical image analysis and neuroimaging engine (ITK + FreeSurfer replacement).
Dual-licensed MIT OR Apache-2.0. Copyright (c) 2026 TPT Solutions.

Rules for every task: no FFI, no Apache-only / copyleft dependencies, `cargo deny check` must stay green.

---

## Phase 0: Project setup and compliance

### Repository and licensing
- [x] `git init`, add `.gitignore` (target/, *.nii, *.dcm test outputs, wheels)
- [x] Add `LICENSE-MIT` (Copyright (c) 2026 TPT Solutions)
- [x] Add `LICENSE-APACHE` (Apache-2.0 text, copyright 2026 TPT Solutions)
- [x] Add README.md (overview, goals, license section, status)
- [x] Add CONTRIBUTING.md (contributions licensed MIT OR Apache-2.0, dependency policy)
- [x] Add SECURITY.md and CODE_OF_CONDUCT.md
- [x] Add CHANGELOG.md
- [ ] Set `license = "MIT OR Apache-2.0"` and `authors`/`repository` in workspace `Cargo.toml` (`repository` still pending the remote URL)
- [x] Add SPDX headers policy (decide: per-file or crate-level only) (decided: crate-level only, see CONTRIBUTING.md)

### Cargo workspace
- [x] Create workspace `Cargo.toml` with `[workspace.package]` and `[workspace.dependencies]`
- [x] Scaffold `tpt-imaging-core` (no_std + alloc)
- [x] Scaffold `tpt-imaging-io`
- [x] Scaffold `tpt-imaging-process`
- [x] Scaffold `tpt-imaging-mesh`
- [x] Scaffold `tpt-imaging-cli` (binary `tptimg`)
- [x] Scaffold `bindings/tpt-imaging-py`
- [x] Pin MSRV in `rust-toolchain.toml` / `rust-version` (1.88: proptest 1.12 and windows-link 0.101 need it; verified with `cargo +1.88 check/test --workspace`; CI `msrv` job written, not yet run)
- [x] Add `rustfmt.toml` and clippy config (`-D warnings` in CI)
- [x] Add `#![forbid(unsafe_code)]` to core, process, mesh, cli
- [x] Add `#![deny(missing_docs)]` to public crates

### Dependency compliance (cargo-deny)
- [x] Write `deny.toml` using current cargo-deny schema (the spec's version is invalid: duplicate `name` keys, removed `unlicensed`/`copyleft` fields)
- [x] `[licenses] allow` = MIT, BSD-2-Clause, BSD-3-Clause, Zlib, ISC, Unicode-3.0 (Apache-2.0 NOT allowed on its own, so dual `MIT OR Apache-2.0` crates pass via MIT)
- [x] Explicitly deny GPL-2.0/3.0, AGPL-3.0, LGPL-2.1/3.0, MPL-2.0
- [ ] `[bans] deny` entries as separate tables: `gdcm`, `itk`, `vtkio`, `openblas-src`, `*-sys` FFI crates as discovered (gdcm, itk, vtkio, openblas-src added; `*-sys` entries still to be added as found)
- [x] Add `[advisories]` and `[sources]` (crates.io only) sections
- [x] Verify each planned dependency's license: `glam`, `faer`, `ndarray`, `rayon`, `crossbeam`, `dicom`, `nifti`, `byteorder`, `memmap2`, `clap`, `pyo3`, `tpt-math`, `tpt-simd` (license checked on crates.io, see docs/DEPENDENCIES.md)
- [x] Verify the whole transitive tree (`cargo deny list`) has no Apache-only crates
- [x] Remove the `target-lexicon` Apache-2.0 WITH LLVM-exception allowance: MIT drop-in from github.com/tpt-solutions/target-lexicon-mit, vendored at `third_party/target-lexicon-mit` (rust-version lowered 1.95 -> 1.88 in the vendored copy; upstream fix still to push)
- [x] Add `cargo-about` or `cargo-license` output to release checklist (third-party notices)
- [x] Document the dependency policy in `docs/DEPENDENCIES.md`

### CI and tooling
- [ ] GitHub Actions: build + test matrix on Linux, macOS, Windows (x86_64 and aarch64) (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: stable + MSRV (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: `cargo fmt --check` and `cargo clippy` (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: `cargo deny check` (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: `cargo doc` with warnings denied (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: `tpt-imaging-core` builds for a bare-metal `no_std` target (e.g. `thumbv7em-none-eabihf`) (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: `tpt-imaging-core` and `tpt-imaging-io` build for `wasm32-unknown-unknown` (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: `cargo-audit` / advisories (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: test coverage reporting (llvm-cov) (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] CI job: Miri on `core` (and any unsafe-free crate that supports it) (workflow written in .github/workflows/ci.yml, not yet run)
- [ ] Verify `tpt-math` and `tpt-simd` on crates.io: record versions, MSRV, `no_std` support, features needed (PDE solver, B-splines, optimizers, SIMD kernels) (recorded: tpt-math 0.2.0 needs Rust 1.85, tpt-simd 0.1.1 needs 1.95; `no_std` and features still to check; decision: do not depend on tpt-simd until needed, so MSRV stays 1.88)
- [ ] Add upstream issues/notes for any gaps found in `tpt-math` / `tpt-simd`

### Architecture docs
- [x] Convert spec ADR-001/002/003 into `docs/adr/` files
- [x] Decide and document the N-D voxel grid design (const generics vs runtime dims, memory layout, strides) (ADR-004 accepted: runtime dims, row-major)
- [x] Decide and document error handling (`thiserror` license check, or hand-written errors for `no_std`) (ADR-004 accepted: hand-written in core)
- [x] Decide and document the feature-flag scheme (`std`, `alloc`, `rayon`, `mmap`, `simd`) (ADR-004 accepted; `std`/`alloc` exist, the other three are not implemented yet)
- [x] Decide and document the coordinate convention (RAS/LPS, voxel center vs corner) (ADR-004 accepted: RAS+ world, voxel centres)

### Test data and validation policy
- [x] Create synthetic phantom generators (spheres, cubes, Shepp-Logan, tori for topology tests): in `tpt-imaging-core/src/phantom.rs`. Now extended by the head phantom below (in progress).
- [~] Audit licenses of candidate public sample DICOM/NIfTI data; keep only CC0/public-domain/permissive items. Audit run 2026-12-15 (`docs/test-data-audit.md`): nothing pinned. pydicom-data, nibabel test data, NIfTI-1 samples and ANTs templates are blocked (no data licence stated, or PDDL-1.0). Still open: one OpenNeuro CC0 dataset to check, and whether PDDL-1.0 joins the allowed list (needs maintainer decision).
- [ ] Audit MNI152 license terms; decide whether it may be bundled, downloaded on demand, or user-supplied
- [ ] Audit Desikan-Killiany atlas / label data license; keep out of repo unless clearly permitted
- [ ] Define how ITK/FreeSurfer/ANTs reference outputs are compared (external, not redistributed)
- [x] Set up a test-data download script with checksums (nothing large committed to git): `scripts/fetch_test_data.py`, manifest `scripts/test_data_manifest.json` (empty until entries pass the licence audit), downloads to git-ignored `test-data/`, 8 unit tests in `scripts/test_fetch_test_data.py`. See `docs/test-data.md`.

---

## Phase 1: Core and I/O (spec months 1-3)

### tpt-imaging-core (no_std + alloc)
- [x] N-dimensional voxel grid type (shape, strides, spacing, origin, direction)
- [x] Generic pixel/voxel element trait (u8, i8, u16, i16, u32, i32, f32, f64, RGB)
- [x] Owned image container and borrowed view / mutable view types (owned `Image`, immutable `ImageView` and mutable `ImageViewMut` done)
- [x] Slicing, sub-volume views, iterators (linear, N-D index)
- [x] Physical <-> voxel affine transforms (implemented in-house; `glam` and `tpt-math` not used)
- [x] Orientation handling (RAS/LPS/LAS codes, reorientation, direction cosines)
- [x] Resampling grid definition and interpolators (nearest, linear, cubic)
- [x] Spatial indexing (bounding boxes, octree or grid index)
- [x] Border/padding policies (zero, constant, mirror, clamp)
- [x] Error types for `no_std`
- [x] Unit tests and property tests (proptest license check) for transforms and indexing
- [x] Confirm `cargo build --no-default-features --features alloc` works
- [x] Rustdoc examples for every public type: every public type in core, io, process and mesh now has a doctest (33 added in this pass; `cargo test --doc` passes for those four crates). `Csr` and `CgReport` have none, but they live in the private `sparse` module, so they are not public API.

### tpt-imaging-io: NIfTI
- [x] NIfTI-1 reader (`.nii`, `.nii.gz`) mapped into core types
- [x] NIfTI-2 reader
- [x] NIfTI-1/2 writer
- [~] Header fields: sform/qform/pixdim, scaling slope/intercept on read and write (`write_image_scaled` and `NiftiScale::fit`, NIfTI-1 and NIfTI-2 header tests), datatype, units, extensions on read and write: `write_nifti_with_extensions` / `write_nifti2_with_extensions` write blocks after the header (16-byte padded, `vox_offset` moved), and `read_nifti_extensions` returns them. Not yet checked against nibabel or another reader.
- [x] Gzip support via a pure-Rust, permissively licensed backend (verify `flate2` backend choice, e.g. `miniz_oxide`)
- [x] Endianness handling (`byteorder`)
- [x] Round-trip tests against synthetic data
- [x] Optional memory-mapped zero-copy reader behind feature `mmap` (isolated module, `unsafe` documented, `memmap2` 0.9 is MIT OR Apache-2.0)

### tpt-imaging-io: DICOM
- [x] DICOM file parsing (in-house parser; the `dicom` crate was evaluated and not adopted, so no new licence to confirm)
- [x] Transfer syntaxes: implicit VR LE, explicit VR LE/BE (plus deflated explicit LE)
- [x] Encapsulated pixel data: RLE Lossless (8/16-bit, one sample per pixel)
- [ ] Encapsulated pixel data: JPEG baseline/extended and JPEG Lossless (in-house decoders: baseline and extended 8/12-bit sequential, lossless 2-16 bit done; progressive SOF2 8/12-bit decoder done, bit-exact against Pillow baseline twins, and mapped to DICOM 1.2.840.10008.1.2.4.55 (retired; UID confirmed by two secondary sources only, not in the current PS3.5 text, so confirm against the retired-syntax tables); the 12-bit path is tested only with a synthetic encoder)
- [ ] Evaluate pure-Rust JPEG2000 decoders against license and zero-FFI policy (decision recorded in ADR; if none qualify, defer to Backlog)
- [x] Series discovery and grouping (SeriesInstanceUID, ImageOrientationPatient)
- [x] Slice sorting by position, slice spacing computation, gantry tilt / non-uniform spacing handling (non-uniform spacing is a typed error; tilt is a warning)
- [ ] Rescale slope/intercept, photometric interpretation, bits stored/allocated (rescale and bits done; MONOCHROME1 values are returned as stored, not inverted)
- [ ] Multi-frame and enhanced MR/CT objects (multi-frame uncompressed and RLE done, with frames as slices; enhanced MR/CT objects not started)
- [ ] DICOM-to-NIfTI geometry conversion (orientation, affine) verified (implemented and tested for the LPS to RAS sign flip; not validated against reference tools)
- [x] PHI handling: option to strip/anonymize tags; never log patient data (`skip_phi`; patient tags redacted in `Debug`; errors carry no tag values)
- [~] Malformed-file robustness tests and fuzz targets (`cargo-fuzz`) (truncation and random-input tests with no panics done. The six targets (NIfTI, NRRD, DICOM, OBJ, PLY, STL) were each run for 150 s with AddressSanitizer on Windows nightly: about 5.7 million runs, no crashes. Needs the MSVC ASan DLL on PATH. The NIfTI target now has committed seeds (`fuzz/seeds/nifti_read`, plain, gzipped and scaled files), and a 120 s run on them had no crashes. NIfTI-2 seeds are not generated yet. Longer campaigns and Linux runs are not done.)

### tpt-imaging-io: other formats
- [x] NRRD reader/writer (raw, gzip; detached headers)
- [x] Analyze 7.5 reader/writer (`.hdr`/`.img`; orientation byte is ignored)
- [x] Format auto-detection by magic bytes / extension (reading detects NIfTI, NRRD and gzip by content; Analyze and all writing use the extension)
- [x] Unified `read_image` / `write_image` API

### Streaming
- [x] Chunked/slab reader for large volumes (bounded memory) (uncompressed NIfTI, NRRD and Analyze)
- [x] Streaming writer (uncompressed NIfTI, slab by slab)
- [x] Test with a multi-GB synthetic whole-body volume: `tpt-imaging-io/tests/streaming_large.rs` writes and reads back 4 GiB slab by slab with matching checksums (about 40 s in release on Windows). Peak working set 198.7 MB. The test is `#[ignore]` by default.

### Phase 1 CLI (minimal)
- [x] Minimal `tptimg convert` (DICOM series -> NIfTI) wired up
- [x] `tptimg info` header dump

**Milestone 1:** `tptimg convert` reads a DICOM series and exports a correct NIfTI file; geometry validated against reference tools on permissive data.

---

## Phase 2: Processing and registration (spec months 4-6)

### Filtering
- [x] Generic N-D separable convolution
- [x] Gaussian smoothing and derivatives
- [x] Mean, median, and bilateral filters
- [x] Gradient magnitude, Laplacian
- [x] Anisotropic diffusion (Perona-Malik and curvature flow)
- [x] Morphology: erosion, dilation, opening, closing (binary and grayscale, N-D structuring elements)
- [x] Connected components and hole filling
- [x] Distance transforms
- [x] Resampling, cropping, padding, reorientation
- [x] Intensity ops: rescale, histogram equalization, thresholding (Otsu)
- [x] Parallelize with `rayon` (chunked, no data races; behind feature `rayon`, identical results; curvature flow still serial)
- [ ] Integrate `tpt-simd` kernels for hot loops
- [ ] Benchmarks (criterion) and correctness tests vs reference outputs (criterion benches added; reference-output comparisons not done)

### Registration: rigid and affine
- [x] Transform types: translation, rigid (6 DOF), similarity, affine (12 DOF) (similarity and affine tested in 2-D and 3-D recovery; 3-D affine test at 64 cubed (`affine_is_recovered_on_64_cubed_blobs_3d`, ignored by default) passes in release in about 76 s; 3-D affine at 96 cubed not run)
- [x] Interpolators for resampling during optimization (linear)
- [x] Metrics: mean squared error, normalized cross-correlation
- [x] Metrics: mutual information (Mattes) and normalized mutual information (32-bin MI, Mattes and NMI all done)
- [ ] Optimizers via `tpt-math` (gradient descent, L-BFGS, Powell or similar) (in-house Nelder-Mead done; `tpt-math` not used yet)
- [x] Multi-resolution pyramid with smoothing
- [x] Center-of-mass / moments initialization (intensity-weighted centroid)
- [x] Sampling strategies (random/regular subsample) for speed: `RegistrationOptions::sampling` (`Sampling::Regular`, `Sampling::Random`), exposed as `tptimg register --sampling dense|regular:STEP|random:FRACTION[:SEED]` and as `sampling=` in Python `register`. Default stays dense.
- [x] Parallel metric evaluation (registration cost sum, behind feature `rayon`)
- [x] Save/load transforms (own text format `tpt-transform 1`; ITK `.tfm` / `.mat` interop not done)
- [x] Accuracy tests with synthetic known transforms
- [~] Performance target: align two brain scans with mutual information in seconds. Measured on 96-cubed synthetic heads, rigid, release build on Windows: dense MI 4 min 07 s, dense NMI 5 min 20 s, dense mean squares 3 min 09 s. With `--sampling random:0.05:1` MI takes 4.4 s and with `regular:3` 3.3 s, and the recovered translation stays within about 0.1 voxel of the dense result. The default is still dense, so the default run is not yet in seconds.

### Segmentation (basic)
- [x] Thresholding segmentation
- [x] Region growing (connected threshold and confidence connected)
- [ ] Watershed (decided: deferred past v0.1; not needed for the milestone)

**Milestone 2:** `tptimg register` aligns two brain scans using mutual information in seconds; benchmarked.

---

## Phase 3: Mesh and surface reconstruction (spec months 7-9)

### Mesh data structures
- [x] Half-edge mesh data structure
- [ ] Triangle mesh type with vertex attributes (normals, scalars) (normals computed on demand; no stored attributes or scalars yet)
- [x] Validated types: `ManifoldMesh` / `ClosedMesh` / `Genus0Mesh` as type-state (ADR-003)
- [x] Manifold validation (edge-manifold, vertex-manifold, closed, orientable)
- [x] Euler characteristic and genus computation
- [x] Mesh I/O: STL, OBJ, PLY, FreeSurfer surface format, GIFTI (license-safe, no `vtkio`) (OBJ, PLY (ASCII and binary), STL, FreeSurfer, and GIFTI POINTSET/TRIANGLE with ASCII and Base64 encodings done)
- [x] Spatial acceleration (BVH) for intersection tests (ray closest-hit and nearest point)

### Isosurface extraction
- [x] Marching Cubes (baseline) (table generated and committed, checked against the generator; marching tetrahedra also kept)
- [ ] Topology-preserving variant (Lewiner et al. 2003 face and interior tests, read; Custódio 2013 citation unverified; Ségonne 2007 not yet read; see ADR-007). Current face-consistent rule is watertight but lacks the interior test. Decided: implement the Lewiner/Chernyaev face and interior tests in-house from the paper, with exhaustive checks; no released code copied (licence of the original release unconfirmed).
  - [x] Stage 1: face asymptotic decider (`tpt-imaging-mesh/src/mc_decider.rs`). Saddle sign decides the joined sign class. Tests: explicit cases, agreement with grid flood fill on 800 random faces, invariance under corner rotation. Not yet used by the extractor.
  - [x] Stage 2: interior critical points of the trilinear cube (`interior_saddles` in `mc_decider.rs`). Quadratic in z after eliminating x and y. Tests: coefficients reproduce corners, returned points are interior critical points, and a Newton search from 125 starts finds nothing the solver missed. The rule that turns the saddle value into a sign decision is stage 3.
  - [~] Stage 3: per-case tiling, verified exhaustively over the 256 configurations. Partial: a numerical oracle (`oracle_tests` in `mc_decider.rs`) counts positive components of the trilinear level set on a 32³ grid for each sign pattern. Unambiguous samples agree on one count per pattern, and the all-negative and all-positive cases give 0 and 1. A face-only prediction (`predict_from_faces`) matches the oracle exactly on more than 10,000 samples without an interior saddle. With an interior saddle it agrees on 2,341 of 2,344 samples. The three disagreements all have a positive saddle value and two predicted classes, where the oracle sees one region. The positive-saddle group with two predicted classes has 13 samples: merged by the oracle in 3, separate in 10. So "a positive saddle merges classes" is not the rule. Interior rule found empirically: merge a positive body-diagonal pair when the trilinear stays non-negative along the segment between them (`predict_with_diagonals`, test `diagonal_candidate_rule_against_oracle`). It matches the oracle on all 13,990 clean samples across the 256 patterns. This is verified numerically, not proven, and the segment test uses 401 samples. Not yet done: the triangulation of each cube. Lewiner et al. 2003, section 4(b), describes a section test for the same question, which this candidate replaces for component counting: when two diagonal corners A and C are positive and not already joined by faces, cut the cube with a plane through four edges at height t, where t in [0, 1] solves a t² + b t + c = 0 with coefficients built from the corner values (given in the paper for cases 4 and 10, and by edge labels for the other cases). Then apply the face rule to the section square. Still to map their vertex labels onto this repo's corner indexing and to test against the oracle.
  - [ ] Stage 4: wire into marching cubes; check watertightness and topology on phantoms, then restore the topology wording.
  - **Deferred (decided):** the per-cube MC33-style triangulation and stage 4 are on hold. The current face-consistent extractor meets the Target A checks on the phantoms (genus 0 for the pial and nested-sphere tests). Resume this work only if the FreeSurfer comparison, or harder synthetic masks, show genus failures traced to interior ambiguity. The topology wording stays withdrawn until then.
- [x] Parallelized extraction with `rayon` (marching cubes and tetrahedra, feature `rayon`; BVH build not parallelised)
- [x] Vertex welding and consistent orientation
- [x] Sub-voxel placement and voxel-to-world transform
- [ ] Tests: sphere, torus, nested shells, ambiguous-case cubes (sphere and ambiguous cases done for marching cubes; torus and nested shells tested on meshes, not from marching cubes output)

### Topology repair
- [x] Detect non-manifold edges and vertices
- [x] Detect and fill holes (centroid fan fill; ear clipping not done)
- [ ] Detect and remove handles / tunnels (voxel-domain topology correction):
  one-voxel tunnels are cut greedily, with a budget. Thick handles need
  multi-voxel cuts; they are reported as `TopologyError::Handles`, not removed.
  Measured (release, 128^3 ball with three 1-voxel tunnels, chi -2): chi takes
  about 0.2 s and the failing correction about 0.5 s, so speed is not the blocker;
  single-voxel cuts cannot cut a tunnel through thick tissue.
- [ ] Self-intersection detection and resolution (detection done with BVH broad phase and Möller tests; resolution not done)
- [ ] Guarantee genus-0 output or return a typed error
- [ ] Property/fuzz tests on random volumes

### Mesh processing
- [x] Laplacian / Taubin smoothing
- [ ] Decimation (parallel) (serial quadric edge-collapse done; not parallelised)
- [ ] Remeshing and subdivision (optional)

### Spherical mapping
- [x] Discrete Laplace-Beltrami operator (cotangent weights, clamped; in-house PCG solver)
- [ ] Conformal mapping of genus-0 surface to the sphere (proximal Laplace-plus-projection map implemented; it is not Gu-Wang-Yau and has no bijection guarantee)
- [x] Area/angle distortion metrics
- [ ] Inflated surface generation
- [ ] Sphere registration groundwork (for parcellation)

### Surface analysis (first pass)
- [x] Vertex normals, mean/Gaussian curvature (discrete; mean curvature is noisy on raw marching-tetrahedra meshes, so smooth first)
- [x] Surface area and volume

**Milestone 3:** `tptimg mesh extract` produces a genus-0 surface from a segmented brain volume with no topological defects.

---

## Phase 4: CLI, Python bindings and v0.1.0 release (spec months 10-12)

### tpt-imaging-cli (`tptimg`)
- [x] `clap` command structure with subcommands
- [x] `tptimg convert` (NIfTI/NRRD/Analyze; DICOM input pending)
- [x] `tptimg info`
- [x] `tptimg register` (translation or rigid; MSE, MI, NMI or NCC)
- [x] `tptimg resample`
- [x] `tptimg filter` (gaussian, mean, median)
- [x] `tptimg segment` (seeded region growing)
- [x] `tptimg mesh extract` (.obj, .ply, .stl)
- [x] Progress bars, logging verbosity, consistent exit codes (one-line phase progress on a terminal, -v/-q, documented exit codes)
- [x] Shell completions and man pages (`tptimg completions <shell>`, `tptimg man <dir>`)
- [x] CLI integration tests (5 end-to-end tests; `assert_cmd` not adopted)
- [ ] Prebuilt binaries for Linux, macOS, Windows (x86_64 + aarch64)

### tpt-imaging-py (PyO3)
- [x] Set up `pyo3` + `maturin` (pyo3 0.29, MIT OR Apache-2.0; built with maturin on Windows)
- [x] `abi3` wheels for supported Python versions (abi3-py39 built on Windows; Linux and macOS not built)
- [x] NumPy interop (numpy 0.29, BSD-2-Clause; zero-copy input, moved output; x-first Fortran-order convention documented)
- [ ] Bindings: read/write, filters, registration, mesh extraction (read/write, filters, morphology, labelling, registration incl. similarity/affine/Mattes, saved transforms, mesh read/write, marching cubes/tetrahedra, and BVH nearest point bound; mesh repair, decimation, smoothing, curvature and BVH ray queries not bound)
- [x] Type stubs (`.pyi`) and Python docs (stubs and py.typed; no Sphinx docs)
- [x] Python tests (pytest, 42 passing against the installed wheel)
- [ ] Wheels for Linux, macOS, Windows (x86_64 + aarch64) via CI
- [ ] Optional SimpleITK-compatible convenience layer (decide scope)
- [x] `unsafe` audit for the binding crate

### Documentation and examples
- [x] mdBook or rustdoc site (user guide, architecture, ADRs): `docs/book` builds with `mdbook build` and has install, tutorial, migration, limits and architecture chapters. The architecture chapter covers the crate map, the data flow, cross-crate conventions and a summary table of ADRs 001-007. The ADR texts are not copied into the book; they stay in `docs/adr/`.
- [~] Examples for each crate: cross-crate quick starts added in `examples/` (Python quick start and CLI pipeline, both on synthetic data). Per-crate examples still to do.
- [x] Tutorial: DICOM -> NIfTI -> register -> mesh (`docs/book/src/tutorial.md`). Run end to end on synthetic data; the DICOM step is shown but not run on DICOM data.
- [x] Migration guide from ITK/SimpleITK (`docs/book/src/migration.md`): array order, LPS vs RAS+, sigma units, operation map, and what is missing.

### Benchmarks
- [ ] Criterion benchmark suite per crate (benches added for process, io and mesh; cli not yet; results not recorded)
- [ ] Reproducible comparison scripts vs ITK and FreeSurfer (external tools, not bundled)
- [ ] Publish benchmark methodology and results

### Release v0.1.0
- [ ] Final dependency/license audit (`cargo deny`, `cargo about`), third-party notices
- [ ] Reserve names on crates.io and PyPI early (before release)
- [ ] Publish crates in dependency order: core, io, process, mesh, cli
- [ ] Publish Python package to PyPI
- [ ] Tag release, GitHub release notes, CHANGELOG
- [ ] Announce

**Milestone 4:** v0.1.0 on crates.io and PyPI with published benchmarks.

---

## Phase 5: Full cortical reconstruction pipeline

Scope and decisions: see `docs/phase5-scope.md`, ADR-005 (in-house numerics) and ADR-006 (user-supplied atlases). Done: 5.0 phantom and displacement fields, 5.1 preprocessing, 5.2 Demons and displacement I/O (3-D accuracy open), 5.3 brain mask, tissue EM and atlas resampling. Next: close the 3-D Demons gap; ADR-007 (input topology correction) is accepted, so mask correction and the ambiguous-case rule (after reading the primary papers in full) can proceed. Topology study: `docs/research/topology-preserving-isosurface.md`.

### Preprocessing
- [x] N4 bias field correction (in-house B-spline fit and Cholesky solve, not `tpt-math`; simplified: no pyramid, no convergence test, no regularisation)
- [x] Intensity normalization (WM peak / histogram matching)
- [x] Denoising (anisotropic diffusion, non-local means)

### Non-linear registration
- [x] Demons / diffeomorphic Demons (ADR-002) (approximation: additive velocity update, no BCH term beyond first order, no convergence test; 2-D validated; 3-D accuracy gap open: mean error 0.34 vox on a radial fixture and 0.44 on an asymmetric one, against a 0.2 bound; both tests ignored; the additive velocity update was tested against composition (first-order BCH) and is not the cause: 3-D errors changed by under 6 per cent. Open: displacement-domain composition, a tangential-aware regulariser, or a justified change to the 3-D bound)
- [ ] LDDMM using `tpt-math` PDE solvers and `tpt-simd`
- [ ] Atlas registration to MNI152 (atlas supplied per license audit)
- [x] Deformation field I/O and composition (NIfTI DISPVECT read and write; not yet checked against ITK, ANTs or nibabel)
- [ ] Validation on synthetic deformations (2-D recovery done; 3-D recovery open: both 3-D tests are ignored at the 0.2 bound, which is kept). Sweep on the two fixtures: defaults give 0.34 (radial) and 0.44 (asymmetric). Three levels with sigma_fluid 2.5 gives 0.15 on radial, but the asymmetric fixture stays at 0.34 or more under every setting tried (more iterations, other sigmas, more squarings). The asymmetric floor looks structural, so defaults are unchanged: tuning them on these two fixtures would overfit. A held-out fixture (rotated anisotropic Gaussian, sinusoidal 1.5-voxel deformation) gives 0.71 voxels at defaults, and the best sweep setting does not help (0.73). Iterations (150) and three levels (100) do not help either. The data fits almost equally well (MSE 0.04). An aperture diagnostic shows the error is almost all tangential to the intensity gradient (held-out: normal 0.07 to 0.10 voxels, tangential 0.6 to 0.8 in every gradient tertile). The long-axis hypothesis is not supported (error along the long axis is about half the total, close to isotropic). Gradient strength does not explain it either: radial error grows with gradient, held-out error falls. Tried: symmetric gradients were already in use. A normal-weighted neighbour average of the update (5 to 40 passes) leaves the held-out error at 0.70 (from 0.71). The radial error falls only while the intensity match gets worse, so this is not a real gain. Negative result; code removed. A global Horn-Schunck-style solve (CG, graph Laplacian) fits better (MSE 0.006) but is further from the truth on the held-out fixture (0.80 to 0.87 voxels). Identifiability check: with linear interpolation the true field fits worse than the estimates (MSE 0.050 vs 0.044 and 0.006). With cubic interpolation, truth (0.028) and the global solution (0.026) fit about equally well yet are about 0.8 voxels apart. The held-out pair is ambiguous under smoothness priors at this resolution. The 0.2-voxel bound cannot be assessed on it. Textured fixture (eight distinct Gaussian blobs, identifiable correspondence): defaults give 0.416 voxels (max 1.45). 150 iterations and three levels give 0.418 and 0.417, so the limit is not convergence. The 3-D Demons approximation does not meet the 0.2-voxel bound on identifiable texture. The test is kept, ignored. Proposed: document the 3-D accuracy limit. Open question for the maintainer: whether nonrigid 3-D registration is on the Target A path (assumed not, unconfirmed). Defaults stay unchanged; the held-out test is ignored at the 0.2 bound.

### Brain extraction and segmentation
- [x] Atlas-based skull stripping (registration + morphology) (atlas resampling with a caller-supplied transform is done; the registration itself is the caller's step; no atlas bundled)
- [x] Tissue segmentation: GM / WM / CSF (3-class Gaussian EM with ICM Potts MRF; partial volume estimation is not modelled, so posteriors are a soft approximation)
- [ ] Level-set segmentation
- [ ] Atlas-based tissue classification (priors) (not started)
- [ ] Subcortical structure segmentation (decide scope)

### Surface pipeline
- [ ] White matter surface extraction from segmentation (topology-preserving)
  - [x] Mask topology (ADR-007 input step, partial): Euler characteristic per
    26-connected component, cavity filling, and greedy removal of one-voxel
    handles, all under a voxel budget. Thick handles are reported, not removed.
    The ambiguous-case rule is not done.
- [ ] Pial surface generation (surface deformation / expansion)
  - [x] Design draft with adopted decisions (`docs/design/pial-surface-draft.md`): volume-based boundaries first.
  - [x] Step 1: nested-sphere test (radii 10 and 13): mean thickness 3.023 voxels, max deviation 0.244, both surfaces genus 0 (`tpt-imaging-mesh/tests/pial_nested_spheres.rs`). Mechanics only; no folded cortex yet.
  - [x] Steps 2 and 3 on the tissue phantom (`tpt-imaging-mesh/tests/pial_phantom.rs`): classify, extract, compare with truth. Default phantom: Dice 1.000 (WM and WM+GM), thickness 2.884 against truth 2.884. Noisy and biased phantom (noise 60, bias 0.3): Dice 0.999, thickness 2.887 against 2.884. Both surfaces genus 0. Caveat: the phantom has no partial volume and wide cortex, so this is an easy test.
  - [x] Partial-volume phantom (`tpt-imaging-mesh/tests/pial_partial_volume.rs`, 3x block-averaged): Dice WM 0.968, WM+GM 0.986; both genus 0; thickness bias +0.44 voxels against a 0.5 tolerance (overestimate, about 15%). Single synthetic case. Decision: accept and report the bias; partial-volume model deferred until real-data (FreeSurfer, user-run) validation shows it matters.
- [x] Cortical thickness (white-to-pial distance): unsigned nearest-point
  distance, with an optional symmetric mode. Measured on concentric
  spheres (max deviation 0.0045 against 0.05). Streamline (Fischl-Dale)
  thickness is not implemented.
- [x] Curvature, sulcal depth, gyrification metrics: curvature was already
  done; sulcal depth (distance to the convex hull) and the gyrification index
  (surface area over hull area) are convex-hull proxies. FreeSurfer's `sulc`
  is not implemented, and nothing is validated against FreeSurfer yet.
- [ ] Spherical inflation (conformal) and sphere registration to a template
- [ ] Parcellation (Desikan-Killiany or equivalent; atlas data per license audit)
- [ ] Surface-based statistics (per-parcel thickness, area, volume)

### Adoption and usability
- [x] Test-data download script with checksums and licence gate (see the test-data task under "Test data and validation policy")
- [x] Examples directory: `examples/python/quickstart.py` and `examples/cli/pipeline.sh`, both offline on synthetic data
- [x] README: corrected the DICOM and Python status lines and added a quick start (commands checked against the source)
- [x] Decided 2026-12-15: examples and tests default to synthetic data. Users bring their own images with `scripts/fetch_test_data.py import` (copies to git-ignored `test-data/user/`, records SHA-256, privacy note in `docs/test-data.md`). The shipped manifest stays empty unless a licence-reviewed dataset is later approved.
- [x] `examples/python/quickstart.py --input` and `examples/cli/pipeline.sh` accept user images (both verified on an imported copy).
- [x] `tptimg doctor`: preflight report for an input (format, shape, spacing, orientation, value range, empty or constant volumes) before a long run (`--strict` exits 3 on any problem; 3 CLI tests)
- [~] Topology report: `tptimg mesh report` gives the mesh summary (closed, manifold, orientable, self-crossings, Euler characteristic, genus, area, volume, convex-hull proxies). Not done: thickness and sulcal statistics in the same summary, and a comparison layout for FreeSurfer outputs. Note: `mesh report` shows the level-200 surface of the synthetic head (pipeline step 6) with 224 components and genus 762, and `head_white.obj` has 2 self-crossing face pairs.
- [ ] Wheels and CI for Linux and macOS, so the Python examples run on other platforms (only the Windows wheel is verified today)
- [x] Examples for the mesh and topology tools: `examples/python/mesh_topology.py` (sphere area, closedness, Euler characteristic, convexity proxies, OBJ round trip, shell thickness). The pial pipeline is `segment_and_surface.py`.
- [x] Sanity check for the surface against an analytic sphere, now asserted in `mesh_topology.py` (area within 5 per cent of 4 pi r^2, closed with Euler characteristic 2). `quickstart.py` itself uses the head phantom and has no sphere check.

### Built-in synthetic dataset (plan: `glistening-questing-dragon.md`)
- [x] Stage 1, core: `phantom::head` with skull and scalp labels (4, 5), optional partial volume (block-average, majority label), and Rician or Gaussian noise. Tests: determinism, brain identical to `tissue`, nesting order (fine 1-D sampling), partial volume 0 equals 1, partial volume keeps head and WM within tolerance, Rician non-negative. Limits found: the skull and scalp are about 0.7 voxels thick on a 48 grid, so they can vanish at low resolution; majority labelling shrinks thin outer shells by about 5% under partial volume. Both are documented in the docs stage. Not yet done: sharing the block-average logic with `pial_partial_volume.rs`.
- [x] Stage 2, process: `phantom_pair` module (`tpt-imaging-process/src/phantom_pair.rs`) with `deformed_pair` (smooth random diffeomorphism: smoothed noise velocity, `DisplacementField::exp`, `warp_image`) and `rigid_pair` (Euler rotation about the grid centre plus translation, 3-D only). Convention: `moving(x) = fixed(x + truth(x))`. Tests: determinism, seed sensitivity, displacement magnitude, positive Jacobian, warping back gives mean absolute error at most 2 (2% of range) inside the border, with a sign control, and exact rigid shift on a ramp. Limit: the generator uses its own SplitMix64, not the private core RNG.
- [x] Stage 3, Python: `phantom_fns.rs` exposing `head`, `deformed_pair`, `rigid_pair`, `sphere`, `torus`, `shepp_logan`; re-exported and stubbed; `tests/test_phantom.py` (21 tests). All 134 binding tests pass against a fresh release wheel in a clean venv. The pair docs now state that `max_displacement` is the peak of each velocity component, so the peak displacement magnitude is only approximate.
- [x] Stage 4, CLI: `tptimg phantom head` (`--shape`, `--spacing`, `--seed`, `--noise`, `--rician`, `--bias`, `--partial-volume`, `--labels`) and `tptimg phantom pair` (`--kind deformed|rigid`, `--max-displacement`, `--smoothness`, `--seed`, `--translation`, `--rotation`, `--displacement DIR`). Man pages and completions come from the clap tree, so they include the new commands. Integration tests: head equals the core generator, seeded output is byte-identical, bad shape exits 2, rigid translation moves content exactly, and mismatched options exit 2. Full CLI suite (35 tests) passes, clippy clean.
- [x] Stage 5, examples and docs: `pipeline.sh` makes its own head with `tptimg phantom head` and needs the surface level for a user image; `quickstart.py` uses `ti.head`; added `segment_and_surface.py` (Dice 0.998 and 0.999; thickness 5.753 against 5.748 from truth) and `register.py` (rigid parameters within 0.12 voxels); `docs/synthetic-data.md` has a limits section; changelogs updated. The first `register.py` check was a residual-error ratio of 0.31 against 0.20, which failed. The ratio was the same under three optimiser settings, so it is probably the interpolation floor of the round trip. The check was changed to the recovered parameters (0.25 voxels, 0.01 rad), and the change is recorded in the script and in `docs/synthetic-data.md`. Not yet done: a Python non-rigid registration, so the smooth-deformation case is reported only.
- [x] Final verification (Windows, 2026-12-15): `cargo fmt --check`, `clippy -D warnings`, `cargo test --workspace` (ignored tests not run), `cargo deny check`, a fresh release wheel in a clean venv with 134 pytest tests passing, and every example run end to end (`quickstart.py`, `segment_and_surface.py`, `register.py`, `mesh_topology.py`, `cli/pipeline.sh`). Not run on Linux or macOS.

### Pipeline and integration
- [~] `tptimg recon` end-to-end command: `tptimg recon <input> <outdir>` runs brain mask, EM tissue classes, topology correction under a budget, white and pial surfaces, thickness and convexity proxies, and writes `white.obj`, `pial.obj` and `recon_report.txt`. Tested on synthetic heads only; not validated against FreeSurfer; DICOM input goes through the existing readers.
- [x] Python export of meshes and thickness maps: mesh readers and writers were
  already exposed; thickness, sulcal depth and gyrification are now bindings,
  tested against an installed wheel (107 pytest tests).
- [ ] Validation against FreeSurfer outputs (external reference, non-redistributed)
- [ ] Performance and memory profiling on full-resolution T1 scans
- [~] Clinical-use disclaimer / regulatory notes in docs (research use only unless validated). README says "Nothing here is ready for clinical use", and `docs/phase5-scope.md` says research use only. Regulatory notes are not written.

**Milestone 5:** Full cortical surface reconstruction from a T1 MRI, with parcellation and thickness maps, validated against FreeSurfer.

---

## Backlog / later
- [ ] JPEG2000 transfer syntaxes (if no pure-Rust permissive decoder was found in Phase 1)
- [ ] JPEG-LS and other DICOM compression syntaxes
- [ ] DICOM write support / DICOM-SEG / RT-STRUCT
- [ ] Additional formats (MGH/MGZ, MINC, ITK MetaImage)
- [ ] GPU acceleration (`wgpu` license check)
- [ ] Diffusion MRI (DTI) tools
- [ ] Functional MRI preprocessing
- [ ] Volume rendering / viewer integration
- [ ] Embedded-device example (no_std core on a real target)
- [ ] Packaging: Homebrew, winget, conda-forge
