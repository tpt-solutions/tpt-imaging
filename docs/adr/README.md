# Architecture Decision Records

Each file records one significant decision: the context, what was decided, and
why. Accepted decisions are not edited. Changes are recorded in a new ADR that
supersedes the old one.

| ADR | Title | Status |
| --- | --- | --- |
| [001](001-pure-rust-dicom.md) | Pure Rust DICOM over FFI to GDCM | Accepted |
| [002](002-diffeomorphic-registration.md) | Diffeomorphic registration via tpt-math | Accepted |
| [003](003-topology-preserving-meshes.md) | Topology-preserving mesh extraction | Accepted |
| [004](004-core-design-proposals.md) | Core design proposals (voxel grid, errors, features, coordinates) | Accepted |
| [005](005-phase5-numerics.md) | Numerics for Phase 5 (in-house, not tpt-math) | Accepted |
| [006](006-phase5-data-and-atlases.md) | Atlas and label data for Phase 5 (user-supplied by default) | Accepted (default policy) |
| [007](007-topology-correction-before-extraction.md) | Topology correction of the input before isosurface extraction | Accepted (supersedes ADR-003 rationale; full-text reading of primary sources pending) |
