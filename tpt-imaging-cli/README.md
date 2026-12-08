# tpt-imaging-cli

`tptimg`, the command-line tool for tpt-imaging. It inspects, converts,
filters, and thresholds medical images from the shell, using the same
pure-Rust readers and writers as the library crates.

## Installation

From a checkout of the repository:

```sh
cargo install --path tpt-imaging-cli
```

The installed binary is named `tptimg`.

## Usage

```text
tptimg [-v...] <COMMAND>

Commands:
  info       Print header information for an image file
  convert    Convert between formats (the output extension selects the format)
  filter     Smooth or rank-filter an image (choose exactly one filter)
  threshold  Write a binary mask (1 inside the range, 0 outside)

Options:
  -v, --verbose   Increase logging detail (repeat for more)
```

### Examples

Print a file's header: format, shape, voxel type, spacing, origin, and
orientation.

```sh
tptimg info brain.nii.gz
```

Convert NIfTI to NRRD. The output extension picks the format. Add `--datatype`
to change the stored voxel type; by default the input's type is kept.

```sh
tptimg convert brain.nii.gz brain.nrrd
tptimg convert brain.nii.gz brain_f32.nrrd --datatype f32
```

Filter an image. Choose exactly one of `--gaussian`, `--mean`, or `--median`.

```sh
tptimg filter brain.nii.gz smooth.nii.gz --gaussian 1.5   # sigma in voxels
tptimg filter brain.nii.gz denoised.nii.gz --median 1     # radius in voxels
tptimg filter brain.nii.gz boxed.nii.gz --mean 2 --datatype f32
```

Threshold an image into a binary mask. The mask is stored as `u8`.

```sh
tptimg threshold brain.nii.gz mask.nii.gz --otsu          # Otsu lower bound, no upper bound
tptimg threshold brain.nii.gz mask.nii.gz --lo 100 --hi 500
tptimg threshold brain.nii.gz mask.nii.gz --lo 100        # upper bound is +infinity
```

With `--otsu`, the lower bound comes from Otsu's method and any `--hi` value is
ignored. Without `--otsu`, `--lo` is required.

## Options

| Option | Commands | Meaning |
| --- | --- | --- |
| `--datatype <TYPE>` | `convert`, `filter` | Stored voxel type: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `f32`, `f64`. `filter` defaults to `f32`. |
| `--gaussian <SIGMA>` | `filter` | Gaussian smoothing, sigma in voxels on every axis |
| `--mean <RADIUS>` | `filter` | Box mean filter, radius in voxels |
| `--median <RADIUS>` | `filter` | Median filter, radius in voxels |
| `--otsu` | `threshold` | Choose the lower bound with Otsu's method |
| `--lo <VALUE>` | `threshold` | Lower bound, inclusive |
| `--hi <VALUE>` | `threshold` | Upper bound, inclusive; defaults to +infinity |
| `-v`, `--verbose` | all | Print progress to stderr; repeat for more detail |

## Supported formats

| Format | Extensions |
| --- | --- |
| NIfTI-1 and NIfTI-2 | `.nii`, `.nii.gz` |
| NRRD | `.nrrd`, `.nhdr` (with a detached `.raw`) |
| Analyze 7.5 | `.hdr` (with a matching `.img`) |

DICOM input is not supported yet.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Runtime error, such as an unreadable file or an unsupported format |
| `2` | Invalid arguments, such as no filter or more than one filter |

## Limitations

- DICOM is not supported. Convert DICOM series to NIfTI with another tool until
  the `tpt-imaging-io` DICOM reader lands.
- The `register`, `resample`, `segment`, and `mesh extract` subcommands are
  planned but not yet implemented.
- Shell completions and man pages are not yet generated.
- Progress bars are not yet implemented.

## Status

Early development. The command set and options may change before 0.1.0 is
released.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
