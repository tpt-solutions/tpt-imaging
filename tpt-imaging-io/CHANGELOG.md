# Changelog

All notable changes to `tpt-imaging-io` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate uses
[Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- NIfTI-1 reader and writer for `.nii` and `.nii.gz`, mapped into
  `tpt-imaging-core` types. Header fields include sform, qform, and pixdim.
- NIfTI-2 reader, and a NIfTI-2 writer exposed as `write_nifti2`.
- NRRD reader and writer for attached and detached (`.nhdr` with `.raw`)
  headers, with raw and gzip encodings.
- Analyze 7.5 reader and writer for `.hdr` and `.img` pairs.
- Unified `read_image`, `read_image_bytes`, `inspect`, and `write_image` API.
- `DataType` conversions for NIfTI, Analyze, and NRRD type codes.
- `Format` enum describing the detected on-disk format.
- Gzip support through the pure-Rust `flate2` backend, detected by magic bytes.
- Endian handling through `byteorder`.
- Round-trip tests against synthetic data.
