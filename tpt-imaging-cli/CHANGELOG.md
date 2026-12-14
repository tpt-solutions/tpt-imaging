# Changelog

All notable changes to `tpt-imaging-cli` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate uses
[Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- `tptimg` binary with `clap`-based subcommands and a global `-v` verbosity flag.
- `tptimg doctor` (preflight report; `--strict` exits 3 on any problem) and
  `tptimg mesh report` (closed, manifold, orientable, Euler characteristic, genus,
  area, volume, convex-hull proxies).
- `tptimg info`: prints format, gzip status, shape, datatype, spacing, origin,
  and orientation code from the file header.
- `tptimg convert`: converts between NIfTI, NRRD, and Analyze, with an optional
  `--datatype` to choose the stored voxel type.
- `tptimg filter`: Gaussian (`--gaussian`), mean (`--mean`), or median
  (`--median`) filtering. Exactly one filter must be chosen.
- `tptimg threshold`: binary mask output, with `--lo` and `--hi` bounds or
  `--otsu` for an automatic lower bound.
- Exit codes: `0` success, `1` runtime error, `2` invalid arguments.
- End-to-end integration tests covering `info`, `convert`, `threshold --otsu`,
  argument validation, and missing-input handling.
