# Introduction

tpt-imaging is a pure-Rust library and command-line tool for medical image analysis
and neuroimaging. It covers reading and writing NIfTI, NRRD, Analyze and DICOM,
filtering, segmentation, rigid and affine registration, surface extraction, and
cortical surface measurements. It has Python bindings.

It has no foreign-function interface and no copyleft dependencies. `cargo deny`
enforces the licence policy.

> **Research use only.** Nothing here is validated for clinical use. The default
> settings are not validated against FreeSurfer or ITK. See [Limits and status](limits.md).

## Where to start

- Command line: the [tutorial](tutorial.md) walks through one complete run on
  synthetic data. The crate README lists every command and option.
- Python: `examples/python/quickstart.py` shows reading, smoothing, thresholding and
  surface extraction in a few lines.
- Rust: the rustdoc for each crate has examples for the main types.
- Coming from ITK or SimpleITK: read [Migrating from ITK or SimpleITK](migration.md)
  first. The array order and the coordinate convention differ.
