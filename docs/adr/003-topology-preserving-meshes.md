# ADR-003: Topology-preserving mesh extraction

- **Status:** Accepted

## Decision

`tpt-imaging-mesh` enforces manifoldness at the type-system level during and after
isosurface extraction. Surfaces are represented as type-state wrappers:
`ManifoldMesh`, `ClosedMesh`, and `Genus0Mesh`. A mesh is only exported as a
`Genus0Mesh` after it has been validated.

Use a topology-preserving variant of Marching Cubes (based on Custódio et al.)
rather than standard Marching Cubes.

## Rationale

FreeSurfer spends a large amount of compute on `mris_fix_topology` because standard
Marching Cubes produces non-manifold meshes. A topology-preserving extractor plus
half-edge validation in Rust aims to produce genus-0 surfaces on the first pass.
