# Contributing to tpt-imaging

Contributions are accepted through the issue tracker only. Please open an
issue to report a bug, request a feature, or suggest a change. Pull requests
are not accepted.

This project is a solo-maintainer effort in early development, so responses
may be slow.

## Licensing of contributions

tpt-imaging is dual-licensed under MIT OR Apache-2.0. By submitting a
contribution you agree that it is licensed under the same terms, and that you
have the right to license it that way. No separate CLA is required.

## Dependency policy

Read [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) before suggesting a
dependency. In short:

- The license must be MIT, BSD-2/3-Clause, Zlib, ISC, Unicode-3.0, or
  MIT OR Apache-2.0.
- No GPL, LGPL, AGPL, or MPL code, and no Apache-2.0-only crates.
- No FFI wrappers around C or C++ libraries.
- `cargo deny check` must pass.

## Source headers

SPDX file headers are **not** used. Licensing is declared once per crate in
`Cargo.toml` and in the top-level `LICENSE-*` files.

## Project conventions

- Public items need rustdoc. The public crates use `#![deny(missing_docs)]`.
- Non-FFI crates use `#![forbid(unsafe_code)]`. Do not weaken this without a
  recorded decision in `docs/adr/`.
- Do not include test data in issues or attachments. Large or licensed files
  (`*.nii`, `*.dcm`) belong in the download script described in `todo.md`.
- Do not include patient data in issues, logs, or test fixtures.
