# Dependency policy

tpt-imaging follows an MIT-first policy. The goal is that medical device
manufacturers, academic hospitals, and startups can adopt the software under
MIT without legal friction.

## Allowed licenses

- MIT
- Dual `MIT OR Apache-2.0` (the MIT option is used)
- BSD-2-Clause, BSD-3-Clause
- Zlib
- ISC
- Unicode-3.0

## Rejected licenses

- GPL-2.0, GPL-3.0, AGPL-3.0
- LGPL-2.1, LGPL-3.0
- MPL-2.0
- Apache-2.0 only (without an MIT option)
- Any unlicensed crate

`cargo deny check` enforces this policy through [deny.toml](../deny.toml).
Apache-2.0 is not on the allowlist on its own. A dual `MIT OR Apache-2.0` crate
passes because cargo-deny accepts its MIT option.

## Exceptions

Exceptions are recorded in `deny.toml` under `[[licenses.exceptions]]`. Each one
needs a reason, and the crate should be scoped as narrowly as possible.

Current exceptions:

| Crate | License | Used by | Reason |
| --- | --- | --- | --- |
| `target-lexicon` | Apache-2.0 WITH LLVM-exception | `tpt-imaging-py` (build time) | Build-time dependency of pyo3. Not shipped in the core, io, process, mesh, or cli crates. |

## Banned crates and FFI

The zero-FFI design goal (ADR-001) rules out wrappers around C or C++ libraries.
The following are banned in `deny.toml`:

- `gdcm` (LGPL, C++)
- `itk` (C++ FFI, Apache-2.0 only)
- `vtkio` (C++ FFI)
- `openblas-src` (LGPL/C)

Any `*-sys` crate that wraps a C or C++ library needs a decision recorded in
`docs/adr/` before it is added.

## Source policy

Only crates.io is an allowed registry. Git and path dependencies from outside the
workspace are denied (`[sources]` in `deny.toml`).

## Adding a dependency

1. Check the license on crates.io and in the crate's `Cargo.toml`.
2. Check that it is pure Rust, with no build script that links C/C++.
3. Add it to the crate's `Cargo.toml`. Move it to `[workspace.dependencies]` once a
   second crate needs it.
4. Run `cargo deny check`. It must pass.
5. Note the license and purpose in the PR description.

## Release checklist

Before a release, run `cargo deny check` and generate third-party notices with
`cargo-about` or `cargo-license`. The notices go in the release artifacts.
