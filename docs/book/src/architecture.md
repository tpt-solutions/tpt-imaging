# Architecture

tpt-imaging is a Cargo workspace of small crates. Each one has a single job, and
the dependencies only point one way, from the front ends down to the core.

## Crates

| Crate | Role | Depends on |
| --- | --- | --- |
| `tpt-imaging-core` | Voxel grids, affine transforms, interpolation, orientation, borders, error types, and synthetic phantoms. `no_std` + `alloc`. | nothing in the workspace |
| `tpt-imaging-io` | NIfTI-1/2, NRRD, Analyze 7.5, and DICOM readers and writers, plus streaming slab I/O and displacement files. | core |
| `tpt-imaging-process` | Filters, morphology, intensity operations, rigid and affine registration, Demons, N4 bias correction, brain masks, tissue classification, and mask topology. | core |
| `tpt-imaging-mesh` | Mesh types, manifold and genus checks, marching cubes and tetrahedra, repair, smoothing, curvature, spherical mapping, and cortical thickness. | core (process in tests) |
| `tpt-imaging-cli` | The `tptimg` command-line tool, including the `recon` pipeline. | all of the above |
| `bindings/tpt-imaging-py` | The Python package `tpt_imaging`, built with PyO3 and maturin. | core, io, process, mesh |

The library crates are not on crates.io yet. Use them from the workspace, or
through the `tptimg` binary and the Python package.

## How a volume moves through the crates

A typical run reads an image with `tpt-imaging-io`, processes it with
`tpt-imaging-process`, and then extracts and measures surfaces with
`tpt-imaging-mesh`:

```text
file (DICOM / NIfTI / NRRD / Analyze)
  -> io::read_image / read_dicom_series        Image<T> in RAS+ millimetres
  -> process: bias correction, normalisation,
              brain mask, tissue classes,
              mask topology correction         Image<u8> masks and labels
  -> mesh: marching cubes, repair,
           topology checks, thickness          TriMesh, ManifoldMesh, Genus0Mesh
  -> io / mesh writers                         OBJ, PLY, STL, GIFTI, FreeSurfer
```

Registration sits beside this path. `process::register` and
`process::diffeomorphic_demons` return transforms that can be saved, applied to
images, or passed to `process::atlas_brain_mask`.

## Conventions that cross crate boundaries

- **Geometry.** Physical coordinates are RAS+ in millimetres. DICOM is converted
  from LPS on read. Voxel positions refer to voxel centres.
- **Array order.** Storage is row-major, with the first axis varying slowest.
  The Python binding accepts x-first Fortran-order arrays, which is documented on
  the Python side and is the main difference from SimpleITK. See the
  [migration guide](migration.md).
- **Pixel types.** Readers and writers are generic over the `Pixel` trait, which
  covers the integer types from `u8` to `i32`, `f32`, `f64`, and `Rgb8`. Process
  operations that need real numbers convert to `f64` internally.
- **Errors.** Each crate has its own error enum, written by hand. No crate uses
  `thiserror`, so the core crate needs no dependencies.
- **Licensing.** Dependencies must be MIT or permissively licensed, with no FFI.
  `cargo deny check` is the check; its CI job is written but not yet run. See
  `docs/DEPENDENCIES.md` in the repository.

## Design decisions

The main decisions are recorded as Architecture Decision Records in the
repository under `docs/adr/`. The table below summarises each one. The files
themselves are not part of this book.

| ADR | Decision | Status |
| --- | --- | --- |
| 001 | Pure-Rust DICOM reader, not FFI to GDCM. | Accepted |
| 002 | Diffeomorphic registration, planned on `tpt-math`. | Accepted |
| 003 | Topology-preserving mesh extraction. Its rationale is superseded by 007, and no topology-preserving extractor exists yet. | Accepted, superseded in part |
| 004 | Core design: runtime dimensions, row-major strides, hand-written errors, feature flags, RAS+ with voxel centres. | Accepted |
| 005 | Phase 5 numerics are written in-house instead of using `tpt-math`. | Accepted |
| 006 | Atlases and label data are supplied by the user by default. | Accepted, default policy |
| 007 | Correct the topology of the input mask before isosurface extraction. | Accepted, on abstract-level evidence |

Decisions are not edited once accepted. A change is recorded in a new ADR that
supersedes the old one.

## Where to look in the code

- Start with the crate-level docs (`cargo doc --workspace --no-deps --open`).
  Every public type has a runnable example.
- `docs/phase5-scope.md` lists what the surface and registration pipeline covers.
- `todo.md` in the repository root tracks status item by item, including the
  parts that are not finished.
