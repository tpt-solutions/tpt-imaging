//! Half-edge adjacency for manifold triangle meshes.
//!
//! Each face `f` owns three half-edges with indices `3f`, `3f + 1` and `3f + 2`,
//! where half-edge `3f + k` runs from corner `k` to corner `k + 1`. Interior
//! edges have a twin in the neighbouring face. Boundary half-edges have none.
//!
//! Construction reuses [`ManifoldMesh`] validation, so a [`HalfEdgeMesh`] can
//! only be built from a manifold, consistently oriented mesh.

use std::collections::{HashMap, HashSet};

use crate::{ManifoldMesh, Point, Result, TriMesh};

/// One directed edge of a triangle.
///
/// ```
/// use tpt_imaging_mesh::{HalfEdgeMesh, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// let he_mesh = HalfEdgeMesh::new(tetra).unwrap();
/// let h = he_mesh.halfedge(0);
/// // The next half-edge starts where this one ends, and points back to it.
/// assert_eq!(he_mesh.halfedge(h.next).from, h.to);
/// assert_eq!(he_mesh.halfedge(h.next).prev, 0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfEdge {
    /// Vertex the half-edge leaves.
    pub from: u32,
    /// Vertex the half-edge points to.
    pub to: u32,
    /// Face that contains the half-edge.
    pub face: u32,
    /// Next half-edge around the same face.
    pub next: u32,
    /// Previous half-edge around the same face.
    pub prev: u32,
    /// Opposite half-edge in the adjacent face, or `None` on the boundary.
    pub twin: Option<u32>,
}

/// Half-edge connectivity over a validated manifold triangle mesh.
///
/// # Example
/// ```
/// use tpt_imaging_mesh::{HalfEdgeMesh, TriMesh};
/// // Two triangles that share a diagonal: a square, open along its four sides.
/// let mesh = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
///     vec![[0, 1, 2], [0, 2, 3]],
/// ).unwrap();
/// let he = HalfEdgeMesh::new(mesh).unwrap();
/// assert_eq!(he.face_count(), 2);
/// assert_eq!(he.boundary_loops().len(), 1);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct HalfEdgeMesh {
    vertices: Vec<Point>,
    halfedges: Vec<HalfEdge>,
    outgoing: Vec<Option<u32>>,
    on_boundary: Vec<bool>,
}

impl HalfEdgeMesh {
    /// Builds the half-edge structure, returning the validation error if `mesh`
    /// is not manifold or is inconsistently oriented.
    pub fn new(mesh: TriMesh) -> Result<Self> {
        let mesh = ManifoldMesh::new(mesh)?.into_inner();
        let mut halfedges = Vec::with_capacity(3 * mesh.faces.len());
        for (f, t) in mesh.faces.iter().enumerate() {
            let base = 3 * f as u32;
            for k in 0..3u32 {
                halfedges.push(HalfEdge {
                    from: t[k as usize],
                    to: t[((k + 1) % 3) as usize],
                    face: f as u32,
                    next: base + (k + 1) % 3,
                    prev: base + (k + 2) % 3,
                    twin: None,
                });
            }
        }

        let index: HashMap<(u32, u32), u32> = halfedges
            .iter()
            .enumerate()
            .map(|(i, h)| ((h.from, h.to), i as u32))
            .collect();
        for h in &mut halfedges {
            h.twin = index.get(&(h.to, h.from)).copied();
        }

        let n = mesh.vertices.len();
        let mut outgoing = vec![None; n];
        let mut on_boundary = vec![false; n];
        for (i, h) in halfedges.iter().enumerate() {
            // Prefer a boundary half-edge so that boundary vertices can be walked
            // starting from their open side.
            let slot = &mut outgoing[h.from as usize];
            let better = match *slot {
                None => true,
                Some(j) => h.twin.is_none() && halfedges[j as usize].twin.is_some(),
            };
            if better {
                *slot = Some(i as u32);
            }
            if h.twin.is_none() {
                on_boundary[h.from as usize] = true;
                on_boundary[h.to as usize] = true;
            }
        }

        Ok(HalfEdgeMesh {
            vertices: mesh.vertices,
            halfedges,
            outgoing,
            on_boundary,
        })
    }

    /// Number of vertices, including any that no face uses.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of faces.
    pub fn face_count(&self) -> usize {
        self.halfedges.len() / 3
    }

    /// Number of half-edges (three per face).
    pub fn halfedge_count(&self) -> usize {
        self.halfedges.len()
    }

    /// Position of vertex `v`.
    pub fn vertex(&self, v: u32) -> Point {
        self.vertices[v as usize]
    }

    /// The half-edge with index `h`.
    pub fn halfedge(&self, h: u32) -> HalfEdge {
        self.halfedges[h as usize]
    }

    /// The three half-edges of face `f`, in winding order.
    pub fn face_halfedges(&self, f: u32) -> [u32; 3] {
        let b = 3 * f;
        [b, b + 1, b + 2]
    }

    /// One outgoing half-edge of `v`, or `None` if no face uses `v`.
    pub fn outgoing(&self, v: u32) -> Option<u32> {
        self.outgoing[v as usize]
    }

    /// Whether `v` lies on a boundary edge.
    pub fn is_boundary_vertex(&self, v: u32) -> bool {
        self.on_boundary[v as usize]
    }

    /// Indices of all boundary half-edges (those without a twin).
    pub fn boundary_halfedges(&self) -> Vec<u32> {
        self.halfedges
            .iter()
            .enumerate()
            .filter(|(_, h)| h.twin.is_none())
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Each undirected edge once, as the half-edge that owns it. Interior edges
    /// are owned by the half-edge with the smaller `from` vertex.
    pub fn edges(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.halfedges
            .iter()
            .filter(|h| h.twin.is_none() || h.from < h.to)
            .map(|h| (h.from, h.to))
    }

    /// Boundary loops as vertex cycles. Each loop follows the orientation of the
    /// boundary half-edges, which is the winding of the adjacent faces.
    pub fn boundary_loops(&self) -> Vec<Vec<u32>> {
        let mut next_of: HashMap<u32, u32> = HashMap::new();
        for (i, h) in self.halfedges.iter().enumerate() {
            if h.twin.is_none() {
                next_of.insert(h.from, i as u32);
            }
        }
        let mut seen: HashSet<u32> = HashSet::new();
        let mut loops = Vec::new();
        let mut starts: Vec<u32> = next_of.values().copied().collect();
        starts.sort_unstable();
        for start in starts {
            if seen.contains(&start) {
                continue;
            }
            let mut cycle = Vec::new();
            let mut cur = start;
            loop {
                seen.insert(cur);
                let h = self.halfedges[cur as usize];
                cycle.push(h.from);
                match next_of.get(&h.to) {
                    Some(&n) if n != start && !seen.contains(&n) => cur = n,
                    _ => break,
                }
            }
            loops.push(cycle);
        }
        loops
    }

    /// Next outgoing half-edge of the same vertex, rotating counter-clockwise
    /// around it (through the twin of the previous half-edge).
    fn rotate_ccw(&self, h: u32) -> Option<u32> {
        let prev = self.halfedges[h as usize].prev;
        self.halfedges[prev as usize].twin
    }

    /// Neighbouring vertices of `v`, in angular order.
    ///
    /// For an interior vertex this is a cycle. For a boundary vertex it is an
    /// open chain, starting at one boundary neighbour and ending at the other.
    pub fn one_ring(&self, v: u32) -> Vec<u32> {
        let Some(start) = self.outgoing[v as usize] else {
            return Vec::new();
        };
        // For a boundary vertex, `start` is a boundary half-edge, so it sits at the
        // open end of the fan and a single counter-clockwise walk covers the chain.
        let mut ring = vec![self.halfedges[start as usize].to];
        let mut h = start;
        loop {
            match self.rotate_ccw(h) {
                Some(n) if n == start => return ring,
                Some(n) => {
                    ring.push(self.halfedges[n as usize].to);
                    h = n;
                }
                None => {
                    // The open end: the previous half-edge of `h` is a boundary edge
                    // that enters `v`, so its origin is the last neighbour.
                    let prev = self.halfedges[h as usize].prev;
                    ring.push(self.halfedges[prev as usize].from);
                    return ring;
                }
            }
        }
    }

    /// Number of edges at `v`.
    pub fn valence(&self, v: u32) -> usize {
        self.one_ring(v).len()
    }

    /// Converts back to an indexed triangle mesh, keeping vertex indices.
    pub fn into_trimesh(self) -> TriMesh {
        let faces = (0..self.face_count())
            .map(|f| {
                let h = &self.halfedges[3 * f..3 * f + 3];
                [h[0].from, h[1].from, h[2].from]
            })
            .collect();
        TriMesh {
            vertices: self.vertices,
            faces,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    fn octahedron() -> TriMesh {
        let v = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let f = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        TriMesh::new(v, f).unwrap()
    }

    /// A `n x n` grid of quads, each split into two triangles, in the xy plane.
    fn grid(n: usize) -> TriMesh {
        let mut v = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                v.push([i as f64, j as f64, 0.0]);
            }
        }
        let idx = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        let mut f = Vec::new();
        for j in 0..n {
            for i in 0..n {
                f.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                f.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
            }
        }
        TriMesh::new(v, f).unwrap()
    }

    #[test]
    fn closed_mesh_has_twins_everywhere_and_valence_four() {
        let he = HalfEdgeMesh::new(octahedron()).unwrap();
        assert_eq!(he.face_count(), 8);
        assert_eq!(he.halfedge_count(), 24);
        assert_eq!(he.boundary_halfedges(), Vec::<u32>::new());
        assert_eq!(he.boundary_loops(), Vec::<Vec<u32>>::new());
        for v in 0..6 {
            assert!(!he.is_boundary_vertex(v));
            assert_eq!(he.valence(v), 4);
            let ring = he.one_ring(v);
            assert_eq!(ring.len(), 4);
            // Consecutive ring vertices must be adjacent through a face.
            for k in 0..4 {
                let a = ring[k];
                let b = ring[(k + 1) % 4];
                assert!(he
                    .edges()
                    .any(|(x, y)| (x, y) == (a, b) || (x, y) == (b, a)));
            }
        }
        assert_eq!(he.edges().count(), 12);
    }

    #[test]
    fn next_and_prev_are_inverse_within_a_face() {
        let he = HalfEdgeMesh::new(octahedron()).unwrap();
        for h in 0..he.halfedge_count() as u32 {
            let e = he.halfedge(h);
            assert_eq!(he.halfedge(e.next).prev, h);
            assert_eq!(he.halfedge(e.next).from, e.to);
            if let Some(t) = e.twin {
                assert_eq!(he.halfedge(t).twin, Some(h));
                assert_eq!(he.halfedge(t).from, e.to);
            }
        }
    }

    #[test]
    fn open_disc_has_one_boundary_loop_and_boundary_valence() {
        let mut m = octahedron();
        m.faces.remove(0); // Remove face [0, 2, 4].
        let he = HalfEdgeMesh::new(m).unwrap();
        let loops = he.boundary_loops();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].len(), 3);
        for &v in &loops[0] {
            assert!(he.is_boundary_vertex(v));
        }
        // Vertices 0, 2 and 4 lie on the removed face, so they are on the boundary.
        assert!(he.is_boundary_vertex(0) && he.is_boundary_vertex(2) && he.is_boundary_vertex(4));
        // Vertex 1 is not on the removed face and keeps valence four.
        assert!(!he.is_boundary_vertex(1));
        assert_eq!(he.valence(1), 4);
        // Vertex 0 keeps all four neighbours, but its ring is now an open chain.
        assert_eq!(he.one_ring(0).len(), 4);
        assert!(he.outgoing(0).is_some());
    }

    #[test]
    fn grid_interior_and_boundary_valences() {
        let he = HalfEdgeMesh::new(grid(3)).unwrap();
        // Centre vertex (1.5, 1.5) is not a lattice point; take vertex (1, 1).
        let centre = 5;
        assert!(!he.is_boundary_vertex(centre));
        assert_eq!(he.valence(centre), 6);
        // A corner of the grid has valence two (one diagonal).
        assert_eq!(he.valence(0), 3);
        let loops = he.boundary_loops();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].len(), 12);
    }

    #[test]
    fn round_trip_preserves_faces() {
        let m = grid(2);
        let he = HalfEdgeMesh::new(m.clone()).unwrap();
        assert_eq!(he.into_trimesh(), m);
    }

    #[test]
    fn non_manifold_input_is_rejected() {
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let m = TriMesh::new(v, vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]]).unwrap();
        assert!(matches!(
            HalfEdgeMesh::new(m),
            Err(Error::NonManifoldEdge { .. })
        ));
    }
}
