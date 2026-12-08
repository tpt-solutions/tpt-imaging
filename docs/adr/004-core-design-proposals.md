# ADR-004: Core design proposals

- **Status:** Accepted (maintainer decision, follow the recommendations). Kept as one record; the feature list is the target scheme, and `rayon`, `mmap` and `simd` are not implemented yet.

This ADR records four design questions from `todo.md` and the accepted answer for
each.

## 1. N-D voxel grid: const generics or runtime dimensions

**Proposal:** runtime dimensions. The grid stores `shape: Vec<usize>`, `strides`,
`spacing`, `origin`, and `direction`. The rank is not a type parameter.

**Why:** medical volumes are usually 3-D, but 4-D series (time, diffusion) and
2-D slices share the same code. Const generics would multiply the monomorphized
code and make the `no_std` API harder to use from Python. Strides are row-major
by default, with the layout documented in the type.

## 2. Error handling: `thiserror` or hand-written errors

**Proposal:** hand-written error enums in `tpt-imaging-core`, with
`core::error::Error` (stable since Rust 1.81) and no `thiserror`. Other crates may
use `thiserror` if its license is confirmed under the policy in `docs/DEPENDENCIES.md`.

**Why:** the core crate must stay `no_std`, and a hand-written enum needs no
dependency. The MSRV (see `Cargo.toml`) is 1.88, so `core::error::Error` is available.

## 3. Feature flags: `std`, `alloc`, `rayon`, `mmap`, `simd`

**Proposal:**
- `std` (default for io, process, mesh, cli): standard library and file I/O.
- `alloc` (always on in core): heap types. `std` implies `alloc`.
- `rayon`: parallel kernels in process and mesh.
- `mmap`: zero-copy NIfTI reader in io (isolated `unsafe` module, see `todo.md`).
- `simd`: `tpt-simd` kernels in process.

**Why:** the core crate builds without `std`. `mmap` is the only feature that
allows `unsafe` code, so it stays out of the default set.

## 4. Coordinate convention: RAS or LPS, voxel centre or corner

**Proposal:** world coordinates in RAS+ (NIfTI convention). Voxel coordinates are
at voxel centres, so voxel `(0, 0, 0)` maps to the centre of the first voxel.
DICOM LPS values are converted to RAS during DICOM import.

**Why:** NIfTI and FreeSurfer both use RAS-based conventions, and the neuroimaging
tools that this project replaces use the same. Centre-based indexing matches the
NIfTI sform/qform definition.
