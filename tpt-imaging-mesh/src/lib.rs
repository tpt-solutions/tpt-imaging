//! Surface extraction and topology for tpt-imaging.
//!
//! A [`TriMesh`] is an indexed triangle mesh in physical coordinates. Validation
//! produces type-state wrappers (ADR-003):
//!
//! - [`ManifoldMesh`]: every edge is shared by at most two faces, and no vertex joins two fans.
//! - [`ClosedMesh`]: manifold with no boundary edges.
//! - [`Genus0Mesh`]: closed, connected, and with Euler characteristic 2.
//!
//! Only the wrappers that passed validation can be created, so export code can
//! require the level it needs.
//!
//! Isosurfaces come from marching cubes (generated 256-case table) or marching
//! tetrahedra (no lookup table). Other tools:
//!
//! - [`HalfEdgeMesh`]: adjacency queries (one-ring, valence, boundary loops).
//! - [`Bvh`]: ray casting and nearest-point queries over triangles.
//! - [`decimate`]: quadric edge-collapse decimation that keeps the mesh manifold.
//! - [`find_defects`], [`fill_holes`]: topology diagnostics and hole filling.
//! - [`genus`], [`self_intersections`]: handle count and triangle-pair intersections.
//! - [`spherical_map`], [`distortion`]: map a genus-0 mesh onto the unit sphere and measure the result.
//! - [`read_gifti`], [`write_gifti`]: GIFTI surface files (ASCII and Base64Binary).
//!
//! The optional `rayon` feature runs isosurface extraction over z-slabs in
//! parallel. Output is identical with and without it.
//!
//! Not yet implemented: the topology-preserving extractor (ADR-003), handle
//! removal, and self-intersection resolution. Detection is available through
//! [`self_intersections`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::fmt;

mod bvh;
mod curvature;
mod decimate;
mod gifti;
mod halfedge;
mod hull;
mod io;
mod isosurface;
mod manifold;
mod marching_cubes;
#[allow(dead_code)] // Stage 1 of ADR-007's interior-test work; not yet used by the extractor.
mod mc_decider;
mod mc_table;
mod repair;
mod smooth;
mod sparse;
mod sphere;
mod sulcal;
#[cfg(test)]
mod testutil;
mod thickness;
mod topology;
mod weld;

pub use bvh::{Bvh, NearestHit, RayHit};
pub use curvature::{gaussian_curvature, mean_curvature};
pub use decimate::decimate;
pub use gifti::{read_gifti, write_gifti, GiftiEncoding};
pub use halfedge::{HalfEdge, HalfEdgeMesh};
pub use io::{
    read_freesurfer, read_obj, read_ply, read_stl, write_freesurfer, write_obj, write_ply_ascii,
    write_ply_binary, write_stl_ascii, write_stl_binary,
};
pub use isosurface::marching_tetrahedra;
pub use manifold::{analyze, ClosedMesh, Genus0Mesh, ManifoldMesh, Topology};
pub use marching_cubes::marching_cubes;
pub use repair::{boundary_loops, fill_holes, find_defects, EdgeDefect, TopologyReport};
pub use smooth::{laplacian_smooth, taubin_smooth};
pub use sphere::{distortion, spherical_map, Distortion};
pub use sulcal::{gyrification_index, sulcal_depth};
pub use thickness::{cortical_thickness, Thickness, ThicknessMode};
pub use topology::{genus, self_intersections};

/// A point in 3-D physical space.
///
/// ```
/// use tpt_imaging_mesh::{Point, TriMesh};
/// let p: Point = [0.0, 0.0, 0.0];
/// let mesh = TriMesh::new(vec![p, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]).unwrap();
/// assert_eq!(mesh.vertices[0], p);
/// assert!((mesh.area() - 0.5).abs() < 1e-12);
/// ```
pub type Point = [f64; 3];

/// Errors from mesh construction, validation, and I/O.
///
/// ```
/// use tpt_imaging_mesh::{Error, TriMesh};
/// let err = TriMesh::new(vec![[0.0; 3]; 3], vec![[0, 1, 5]]).unwrap_err();
/// assert!(matches!(err, Error::IndexOutOfRange { face: 0, vertex: 5 }));
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A face refers to a vertex index that does not exist.
    IndexOutOfRange {
        /// Offending face index.
        face: usize,
        /// Vertex index it refers to.
        vertex: u32,
    },
    /// A face has a repeated vertex, so it has no area.
    DegenerateFace {
        /// Offending face index.
        face: usize,
    },
    /// An edge is shared by more than two faces.
    NonManifoldEdge {
        /// Endpoints of the edge.
        edge: (u32, u32),
    },
    /// A vertex's faces form more than one fan.
    NonManifoldVertex {
        /// The vertex.
        vertex: u32,
    },
    /// The mesh has boundary edges, so it is not closed.
    NotClosed {
        /// Number of boundary edges.
        boundary_edges: usize,
    },
    /// The mesh has more than one connected component.
    NotConnected {
        /// Number of connected components.
        components: usize,
    },
    /// Euler characteristic is not 2, so the mesh is not genus-0.
    NotGenusZero {
        /// Computed Euler characteristic.
        euler: i64,
    },
    /// A file could not be parsed.
    Parse(String),
    /// An I/O error while reading or writing.
    Io(std::io::Error),
    /// Invalid input to an algorithm (for example, an empty grid).
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::IndexOutOfRange { face, vertex } => {
                write!(f, "face {face} refers to missing vertex {vertex}")
            }
            Error::DegenerateFace { face } => write!(f, "face {face} has a repeated vertex"),
            Error::NonManifoldEdge { edge } => {
                write!(f, "edge {edge:?} is shared by more than two faces")
            }
            Error::NonManifoldVertex { vertex } => {
                write!(f, "vertex {vertex} has more than one fan of faces")
            }
            Error::NotClosed { boundary_edges } => {
                write!(f, "mesh has {boundary_edges} boundary edges")
            }
            Error::NotConnected { components } => {
                write!(f, "mesh has {components} connected components")
            }
            Error::NotGenusZero { euler } => {
                write!(f, "Euler characteristic is {euler}, expected 2 for genus 0")
            }
            Error::Parse(msg) => write!(f, "parse error: {msg}"),
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Invalid(msg) => write!(f, "invalid input: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Result alias for mesh operations.
///
/// ```
/// use tpt_imaging_mesh::{Error, Result, TriMesh};
/// fn build(vertices: Vec<[f64; 3]>) -> Result<TriMesh> {
///     TriMesh::new(vertices, vec![[0, 1, 2]])
/// }
/// assert!(build(vec![[0.0; 3]; 3]).is_ok());
/// assert!(matches!(build(vec![[0.0; 3]; 2]), Err(Error::IndexOutOfRange { .. })));
/// ```
pub type Result<T> = std::result::Result<T, Error>;

/// An indexed triangle mesh.
///
/// # Example
/// ```
/// use tpt_imaging_mesh::TriMesh;
/// // A tetrahedron with outward-facing faces.
/// let mesh = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// ).unwrap();
/// assert!((mesh.area() - (1.5 + 3f64.sqrt() / 2.0)).abs() < 1e-12);
/// assert!((mesh.signed_volume() - 1.0 / 6.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TriMesh {
    /// Vertex positions.
    pub vertices: Vec<Point>,
    /// Triangles as vertex indices, counter-clockwise seen from the normal side.
    pub faces: Vec<[u32; 3]>,
}

impl TriMesh {
    /// Creates a mesh, checking that every face index is in range and non-degenerate.
    pub fn new(vertices: Vec<Point>, faces: Vec<[u32; 3]>) -> Result<Self> {
        let n = vertices.len() as u32;
        for (f, tri) in faces.iter().enumerate() {
            for &v in tri {
                if v >= n {
                    return Err(Error::IndexOutOfRange { face: f, vertex: v });
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                return Err(Error::DegenerateFace { face: f });
            }
        }
        Ok(TriMesh { vertices, faces })
    }

    /// Unit normal of each face (zero for zero-area faces).
    pub fn face_normals(&self) -> Vec<Point> {
        self.faces
            .iter()
            .map(|t| {
                let (a, b, c) = self.corners(t);
                let n = cross(sub(b, a), sub(c, a));
                normalize(n).unwrap_or([0.0; 3])
            })
            .collect()
    }

    /// Area-weighted vertex normals, normalised to unit length.
    pub fn vertex_normals(&self) -> Vec<Point> {
        let mut acc = vec![[0.0f64; 3]; self.vertices.len()];
        for t in &self.faces {
            let (a, b, c) = self.corners(t);
            // Length of the cross product is twice the area, so this weights by area.
            let n = cross(sub(b, a), sub(c, a));
            for &v in t {
                let slot = &mut acc[v as usize];
                *slot = add(*slot, n);
            }
        }
        acc.into_iter()
            .map(|n| normalize(n).unwrap_or([0.0; 3]))
            .collect()
    }

    /// Total surface area.
    pub fn area(&self) -> f64 {
        self.faces
            .iter()
            .map(|t| {
                let (a, b, c) = self.corners(t);
                0.5 * length(cross(sub(b, a), sub(c, a)))
            })
            .sum()
    }

    /// Enclosed volume, from the divergence theorem. Positive for outward-facing normals.
    pub fn signed_volume(&self) -> f64 {
        self.faces
            .iter()
            .map(|t| {
                let (a, b, c) = self.corners(t);
                dot(a, cross(b, c)) / 6.0
            })
            .sum()
    }

    /// Reverses every face's winding, flipping all normals.
    pub fn flip(&mut self) {
        for t in &mut self.faces {
            t.swap(1, 2);
        }
    }

    pub(crate) fn corners(&self, t: &[u32; 3]) -> (Point, Point, Point) {
        (
            self.vertices[t[0] as usize],
            self.vertices[t[1] as usize],
            self.vertices[t[2] as usize],
        )
    }
}

pub(crate) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn scale(a: Point, s: f64) -> Point {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub(crate) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn length(a: Point) -> f64 {
    libm::sqrt(dot(a, a))
}

pub(crate) fn normalize(a: Point) -> Option<Point> {
    let l = length(a);
    (l > 1e-300).then(|| scale(a, 1.0 / l))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_tetra() -> TriMesh {
        // Outward-facing tetrahedron with vertices at the unit axes and origin.
        TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        )
        .unwrap()
    }

    #[test]
    fn tetra_area_and_volume() {
        let m = unit_tetra();
        // Three right triangles with legs 1 (area 1/2 each) plus one equilateral
        // triangle with side sqrt(2) (area sqrt(3)/2).
        assert!((m.area() - (1.5 + 3f64.sqrt() / 2.0)).abs() < 1e-12);
        assert!((m.signed_volume() - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn construction_rejects_bad_indices_and_degenerate_faces() {
        let v = vec![[0.0; 3]; 3];
        assert!(matches!(
            TriMesh::new(v.clone(), vec![[0, 1, 5]]),
            Err(Error::IndexOutOfRange { .. })
        ));
        assert!(matches!(
            TriMesh::new(v, vec![[0, 0, 1]]),
            Err(Error::DegenerateFace { .. })
        ));
    }

    #[test]
    fn flip_negates_volume() {
        let mut m = unit_tetra();
        let v = m.signed_volume();
        m.flip();
        assert!((m.signed_volume() + v).abs() < 1e-12);
    }
}
