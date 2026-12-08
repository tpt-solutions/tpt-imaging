# Changelog

All notable changes to `tpt-imaging-mesh` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate uses
[Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- `TriMesh`: indexed triangle mesh with validated construction, face and vertex
  normals, area, signed volume, and orientation flip.
- Type-state validation (ADR-003): `ManifoldMesh`, `ClosedMesh`, and
  `Genus0Mesh`. Each wrapper is created only from a mesh that passed its check.
- Manifold validation covering edge-manifold and vertex-manifold conditions,
  closedness, and orientability.
- `Topology` report with vertex, edge, face, and boundary-edge counts, component
  count, and Euler characteristic `V - E + F`.
- `marching_tetrahedra` isosurface extraction from any `Pixel` image, with vertex
  welding, consistent orientation, and sub-voxel placement in physical
  coordinates.
- `laplacian_smooth` and `taubin_smooth` mesh smoothing.
- OBJ reader and writer, plus ASCII PLY and ASCII STL writers.
