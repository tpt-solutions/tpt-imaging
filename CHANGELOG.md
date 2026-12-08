# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- Cargo workspace with crates `tpt-imaging-core` (`no_std` + `alloc`),
  `tpt-imaging-io`, `tpt-imaging-process`, `tpt-imaging-mesh`,
  `tpt-imaging-cli` (binary `tptimg`), and the `bindings/tpt-imaging-py` PyO3 crate.
- Dual MIT OR Apache-2.0 licensing (`LICENSE-MIT`, `LICENSE-APACHE`).
- `deny.toml` for `cargo-deny` with a permissive-only license allowlist and
  banned C/C++ FFI crates.
- Project documentation: README, CONTRIBUTING (issues only), dependency policy.
- Lint and formatting configuration: `rustfmt.toml`, `clippy.toml`,
  workspace lints, and `rust-toolchain.toml`.
