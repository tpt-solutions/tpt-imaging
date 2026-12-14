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
tptimg [-v...|-q] <COMMAND>

Commands:
  info         Print header information for an image file
  convert      Convert between formats (the output extension selects the format)
  filter       Smooth or rank-filter an image (choose exactly one filter)
  threshold    Write a binary mask (1 inside the range, 0 outside)
  resample     Change voxel spacing, keeping the physical extent
  segment      Grow a connected region from a seed (0/1 mask)
  register     Align a moving image to a fixed image
  mesh extract Extract an iso-surface as .obj, .ply or .stl
  completions  Print a shell completion script
  man          Write man pages into a directory

Options:
  -v, --verbose   Show progress and informational messages on stderr (repeat for more)
  -q, --quiet     Show only errors on stderr: suppresses warnings and progress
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

Check an image before a long run. `doctor` prints the shape, spacing, orientation
and value range, and lists problems: NaN or infinite voxels, an empty or constant
volume, non-positive spacing, a non-3-D image, and spacing ratios above 4. It exits
0 even when it finds problems, unless `--strict` is given (then exit 3).

```sh
tptimg doctor brain.nii.gz
tptimg doctor brain.nii.gz --strict   # for scripts: exit 3 on any problem
```

Report on a mesh. `mesh report` prints the vertex, face and edge counts, whether
the mesh is closed, manifold and orientable, self-crossing face pairs, the Euler
characteristic, the genus (only for a closed, manifold mesh), area, enclosed volume,
and the convex-hull gyrification index and maximum sulcal depth. The last two are
proxies, not FreeSurfer's measures.

```sh
tptimg mesh report surface.obj
```

## Logging and progress

Results go to stdout; everything else goes to stderr.

- Errors always go to stderr.
- Warnings (for example, from the DICOM reader) go to stderr unless `-q` is given.
- Informational messages go to stderr only with `-v`.
- A progress bar, one line per phase, is drawn on stderr only when stderr is a
  terminal, and not with `-q` or `-v`. Progress is reported per phase
  (reading, filtering, writing, and so on), not per voxel or iteration.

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
| `-v`, `--verbose` | all | Informational messages on stderr; repeat for more detail |
| `-q`, `--quiet` | all | Only errors on stderr; conflicts with `-v` |

## Supported formats

| Format | Extensions |
| --- | --- |
| NIfTI-1 and NIfTI-2 | `.nii`, `.nii.gz` |
| NRRD | `.nrrd`, `.nhdr` (with a detached `.raw`) |
| Analyze 7.5 | `.hdr` (with a matching `.img`) |

`convert` also reads DICOM: a single file, or a directory holding one series.

## Exit codes

| Code | Class | Meaning |
| --- | --- | --- |
| `0` | Success | The command completed |
| `1` | Not used | Reserved |
| `2` | Usage | Invalid or missing arguments, such as no filter, more than one filter, `-q` with `-v`, or an unknown option |
| `3` | Input | A file is missing or unreadable, or its format is malformed or unsupported |
| `4` | Output | The result could not be written, for example because the directory does not exist |
| `5` | Numerical | The algorithm failed on valid input, for example a singular transform or a mesh that is not a closed surface |

The same table appears under `tptimg --help`.

## Shell completions

`tptimg completions <shell>` prints a completion script to stdout. The shells
are `bash`, `zsh`, `fish`, `powershell` and `elvish`. For example:

```sh
tptimg completions bash > ~/.local/share/bash-completion/completions/tptimg
tptimg completions zsh > "${fpath[1]}/_tptimg"
```

## Man pages

`tptimg man <dir>` writes `tptimg.1` and one page per command, such as
`tptimg-convert.1` and `tptimg-mesh-extract.1`, into `<dir>`. The directory is
created if needed.

## Limitations

- Progress is reported per phase only. The library crates expose no progress
  hooks, so long steps such as registration iterations show no finer detail.

## Status

Early development. The command set and options may change before 0.1.0 is
released.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
