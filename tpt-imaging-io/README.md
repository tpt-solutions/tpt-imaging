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
| NIfTI displacement field | `.nii`, `.nii.gz` (intent `DISPVECT`, 1006) | yes | yes |
| DICOM | `.dcm` or any Part 10 file, series directories | yes (JPEG Baseline, Extended and Lossless decoded in-house) | no |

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
| `write_displacement(path, &field, &geometry)` | Write a `DisplacementField` as a NIfTI displacement file (millimetres) |
| `read_displacement(path)` | Read one back as `(DisplacementField, Geometry)` in voxel units |
| `read_dicom_series::<T>(dir, uid, &opts)` | Read one DICOM series into a RAS+ volume |
| `read_dicom_file` / `read_dicom_bytes` | Read a single DICOM object |
| `list_dicom_series(dir)` | List the series in a directory |
| `SlabReader::open(path)` | Read slabs along the last axis with bounded memory |
| `NiftiWriter::create(...)` | Write an uncompressed `.nii` one slab at a time |
| `MappedVolume::open(path)` (feature `mmap`) | Zero-copy access to uncompressed voxel bytes |

Supporting types:

- `DataType` names the on-disk voxel type (`U8`, `I8`, `U16`, `I16`, `U32`,
  `I32`, `F32`, `F64`) and converts to and from NIfTI, Analyze, and NRRD codes.
- `Format` identifies the detected format (`Nifti1`, `Nifti2`, `Nrrd`,
  `Analyze`).
- `Error` and `Result` report I/O, header, and unsupported-format failures.

## Limitations

- **DICOM codecs.** Uncompressed transfer syntaxes, RLE Lossless, JPEG
  Baseline (8 bit), JPEG Extended (8 or 12 bit, sequential Huffman) and JPEG
  Lossless (SOF3, up to 16 bit) are decoded, one sample per pixel. The JPEG
  decoders are pure Rust. The 12-bit path is tested only against a test-only
  encoder and constant-block streams, not against an external 12-bit encoder.
  Baseline chroma is upsampled by nearest neighbour, which is less smooth than
  libjpeg's default. JPEG-LS, JPEG 2000 and progressive JPEG return an error.
  Multi-frame objects are read for uncompressed and RLE Lossless data, with
  frames as slices. Multi-frame JPEG is not supported. Colour objects
  (`SamplesPerPixel` above 1) return an error rather than dropping channels.
  `MONOCHROME1` values are returned as stored.
- **Analyze orientation is not applied.** The orientation byte is ignored.
- **`read_image` loads whole files.** Use `SlabReader` for bounded-memory
  slab reads, or the `mmap` feature for zero-copy access. Both need
  uncompressed input.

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
