# ADR-001: Pure Rust DICOM over FFI to GDCM

- **Status:** Accepted

## Decision

Use pure Rust DICOM parsing, not a wrapper around GDCM or DCMTK.

## Rationale

GDCM is LGPL, which would contaminate the workspace. DCMTK requires C++ FFI. The
Rust `dicom` ecosystem is mature enough to handle the standard transfer syntaxes,
which keeps the project zero-FFI and MIT-compatible.
