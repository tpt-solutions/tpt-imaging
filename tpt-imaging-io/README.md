# tpt-imaging-io

Image file readers and writers for tpt-imaging. Reads and writes NIfTI-1,
NIfTI-2, NRRD, and Analyze 7.5 files, and loads them into
`tpt-imaging-core` types.

Every parser is pure Rust. No C or C++ library is linked, so there is no FFI
and no GDCM, ITK, or DCMTK dependency.

## Supported formats

| Format | Extensions | Read | Write |
| --- | --- | --- | --- |
| NIfTI-1 | `.nii`, `.nii.gz` | yes | yes |
| NIfTI-2 | `.nii`, `.nii.gz` | yes | yes (`write_nifti2`) |
| NRRD | `.nrrd` (attached), `.nhdr` with a detached `.raw` | yes | yes |
| Analyze 7.5 | `.hdr` with a matching `.img` | yes | yes |
| DICOM | | not yet | not yet |

Gzip compression is detected from the file's magic bytes, so `.nii.gz` works
regardless of how it was named. The file format itself is chosen from the file
extension.

## Quick start

```toml
[dependencies]
tpt-imaging-io = "0.1"
tpt-imaging-core = "0.1"
```

```rust
use tpt_imaging_io::{inspect, read_image, write_image, DataType};

// Read only the header; no voxel data is decoded.
let info = inspect("brain.nii.gz").unwrap();
println!("{info:?}");

// Read voxels as f32 and write them to NRRD as 32-bit floats.
let img = read_image::<f32>("brain.nii.gz").unwrap();
write_image("brain.nrrd", &img, DataType::F32).unwrap();
```

## API overview

| Function | Purpose |
| --- | --- |
| `read_image::<T>(path)` | Read a file into `Image<T>` |
| `read_image_bytes::<T>(bytes)` | Read an in-memory image |
| `inspect(path)` | Read the header only, returning `ImageInfo` |
| `write_image(path, &image, datatype)` | Write an image; the output extension selects the format |
| `write_nifti2(path, &image, datatype)` | Write NIfTI-2 explicitly |

Supporting types:

- `DataType` names the on-disk voxel type (`U8`, `I8`, `U16`, `I16`, `U32`,
  `I32`, `F32`, `F64`) and converts to and from NIfTI, Analyze, and NRRD codes.
- `Format` identifies the detected format (`Nifti1`, `Nifti2`, `Nrrd`,
  `Analyze`).
- `Error` and `Result` report I/O, header, and unsupported-format failures.

## Limitations

- **DICOM is not implemented.** The tpt-imaging roadmap lists it as Phase 1
  work.
- **Analyze orientation is not applied.** The orientation byte is ignored.
- **Whole-file reads only.** `read_image` loads the entire file into memory.
  Chunked and memory-mapped readers are planned but not implemented.

## Dependencies

- `tpt-imaging-core`: image and geometry types.
- `byteorder`: endian-aware reads and writes.
- `flate2` with the pure-Rust `rust_backend`: gzip support.
- `libm`: math routines for `no_std`-compatible numerics.

## Status

Early development. The API may change before 0.1.0 is released.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
