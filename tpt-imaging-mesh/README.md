# tpt-imaging-mesh

Surface extraction and mesh topology for tpt-imaging. Extracts isosurfaces from
volumes, smooths and inspects triangle meshes, validates them with type-state
wrappers, and writes OBJ, ASCII PLY, and ASCII STL files.

The validation design follows ADR-003 in the workspace `docs/adr/` directory.
Export code can require a mesh to be manifold, closed, or genus 0 at compile
time, because only a mesh that passed the checks can be wrapped in the matching
type.

## Quick start

```toml
[dependencies]
tpt-imaging-mesh = "0.1"
tpt-imaging-core = "0.1"
```

Extract a surface from a binary mask, smooth it, validate it, and write it:

```rust
use std::fs::File;
use tpt_imaging_core::Image;
use tpt_imaging_mesh::{
    marching_tetrahedra, taubin_smooth, write_obj, ClosedMesh, Genus0Mesh, ManifoldMesh,
};

fn extract(mask: &Image<u8>) -> Result<(), Box<dyn std::error::Error>> {
    let mut mesh = marching_tetrahedra(mask, 0.5)?;
    taubin_smooth(&mut mesh, 10, 0.5, -0.53);

    // Each step checks more than the last. Failure returns an error.
    let manifold = ManifoldMesh::new(mesh)?;
    let closed = ClosedMesh::new(manifold)?;
    let genus0 = Genus0Mesh::new(closed)?;

    println!("Euler characteristic: {}", genus0.topology().euler);
    write_obj(&genus0.into_inner(), File::create("surface.obj")?)?;
    Ok(())
}
```

## Mesh types

- **`TriMesh`** is an indexed triangle mesh in physical coordinates. Vertices
  are `Point = [f64; 3]` and faces are `[u32; 3]` indices. `TriMesh::new`
  checks the indices. The mesh also provides `face_normals`, `vertex_normals`,
  `area`, `signed_volume`, and `flip`.
- **`ManifoldMesh`** is a mesh in which every edge is shared by at most two
  faces, and no vertex joins two separate fans of faces.
- **`ClosedMesh`** is a manifold mesh with no boundary edges.
- **`Genus0Mesh`** is a closed, connected mesh with Euler characteristic 2,
  which is topologically a sphere.
- **`Topology`** reports vertex, edge, face, and boundary-edge counts, the
  number of connected components, and the Euler characteristic. Read it from
  a `Genus0Mesh` with `topology()`.

Each wrapper exposes `into_inner` to get the `TriMesh` back.

## Operations

| Area | Functions |
| --- | --- |
| Isosurface extraction | `marching_tetrahedra(&image, iso)` |
| Smoothing | `laplacian_smooth`, `taubin_smooth` |
| OBJ | `read_obj`, `write_obj` |
| PLY | `write_ply_ascii` |
| STL | `write_stl_ascii` |

Notes:

- `marching_tetrahedra` extracts the surface at the iso-value. It works on any
  `Pixel` image. It uses marching tetrahedra, not marching cubes, because it
  needs no lookup tables and stays consistent across the grid.
- `taubin_smooth` alternates a shrinking step (`lambda`) and an inflating step
  (`mu`) to smooth without shrinking the surface. Common values are
  `lambda = 0.5` and `mu = -0.53`.
- `laplacian_smooth` is a plain Laplacian pass. It shrinks the surface as it
  smooths.
- Only OBJ can be read back. PLY and STL are write-only, and both are ASCII.

## Limitations

Not yet implemented. The roadmap is tracked in the workspace `todo.md`:

- A topology-preserving isosurface extractor. The baseline marching cubes is
  also missing.
- Topology repair: hole filling, handle removal, and self-intersection handling.
  Mesh validation reports defects but does not fix them.
- Half-edge data structures and spatial acceleration (BVH).
- Spherical (conformal) mapping and surface inflation.
- Decimation and remeshing.
- Vertex curvature, and per-vertex attribute storage.
- FreeSurfer surface and GIFTI I/O.
- Parallel extraction with `rayon`.

## Dependencies

- `tpt-imaging-core`: image and pixel types consumed by the extractor.
- `libm`: math routines.

## Status

Early development. The API may change before 0.1.0 is released. Nothing here is
ready for clinical use.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
