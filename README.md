# tpt-imaging

Pure-Rust medical image analysis and neuroimaging engine. It is intended as a
zero-FFI replacement for ITK (registration, segmentation, filtering) and
FreeSurfer (cortical surface reconstruction, mesh topology, parcellation).

**Status:** early development (v0.1.0 in progress). The workspace and licensing
are in place. Functionality is being built phase by phase; see [todo.md](todo.md).
Nothing here is ready for clinical use.

## Goals

- **Permissive licensing only.** Every dependency must be MIT, BSD, Zlib, ISC,
  Unicode, or dual MIT/Apache-2.0 (used via its MIT option). GPL, LGPL, AGPL,
  MPL, and Apache-2.0-only crates are rejected. `cargo deny check` enforces this.
- **Zero FFI and memory safety.** No bindings to C or C++ medical-imaging
  libraries. The non-FFI crates forbid `unsafe` code.
- **Manifold, genus-0 surfaces by construction.** Meshes are validated by
  type-state before export.
- **`no_std` core.** `tpt-imaging-core` runs on embedded devices with `alloc`.
- **Parallel by default.** Volume processing is designed around `rayon` without
  data races.

## Workspace layout

| Crate | Role |
| --- | --- |
| [`tpt-imaging-core`](tpt-imaging-core/README.md) | `no_std` + `alloc` voxel grids, affine transforms, spatial indexing |
| [`tpt-imaging-io`](tpt-imaging-io/README.md) | NIfTI, NRRD and Analyze 7.5 readers and writers, plus DICOM reading (see `todo.md` for the gaps) |
| [`tpt-imaging-process`](tpt-imaging-process/README.md) | Filtering, morphology, labelling and thresholding |
| [`tpt-imaging-mesh`](tpt-imaging-mesh/README.md) | Isosurface extraction, mesh validation and smoothing |
| [`tpt-imaging-cli`](tpt-imaging-cli/README.md) | The `tptimg` command-line tool |
| [`bindings/tpt-imaging-py`](bindings/tpt-imaging-py/README.md) | PyO3 bindings for Python, with NumPy arrays and type stubs |

## Quick start

Command line (`tptimg`, built from `tpt-imaging-cli`):

```sh
cargo run --release -p tpt-imaging-cli -- info brain.nii.gz
cargo run --release -p tpt-imaging-cli -- filter brain.nii.gz smooth.nii.gz --gaussian 1.5
cargo run --release -p tpt-imaging-cli -- threshold smooth.nii.gz mask.nii.gz --otsu
```

Python (see [bindings/tpt-imaging-py](bindings/tpt-imaging-py/README.md) for the build):

```python
import tpt_imaging as ti

array, meta = ti.read("brain.nii.gz")
lower = ti.otsu_threshold(array)
mask = ti.threshold(array, lower, float("inf"))
```

Run `tptimg --help` or `tptimg <command> --help` for every option. The exit-code
table is shown in `tptimg --help`.

## Building

Requires a stable Rust toolchain (see `rust-toolchain.toml`). The minimum
supported Rust version is declared in `Cargo.toml`.

```sh
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
cargo deny check
```

The `no_std` core can also be built without `std`:

```sh
cargo build -p tpt-imaging-core --no-default-features --features alloc
```

## Documentation

- [spec.txt](spec.txt): design specification
- [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md): dependency and license policy
- [docs/adr/](docs/adr/): architecture decision records
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute

## License

Dual-licensed under either of

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.

Copyright (c) 2026 TPT Solutions.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
