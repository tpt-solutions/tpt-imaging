//! Topology diagnostics and hole filling.
//!
//! [`find_defects`] inspects a raw [`TriMesh`] without requiring it to be valid
//! and reports every non-manifold edge, non-manifold vertex, and edge whose two
//! faces disagree on orientation. [`boundary_loops`] and [`fill_holes`] work on
//! validated [`ManifoldMesh`] input.
//!
//! Hole filling uses a fan from the loop centroid: each boundary edge gets one
//! triangle with the centroid, which adds one vertex per hole. This is simple and
//! always produces a manifold result, but the triangles can be long and thin for
//! non-convex holes. Ear clipping would give better triangles, but it needs a
//! planar projection of each loop, so it is not implemented.
//!
//! Out of scope: handle removal (voxel-domain topology correction) and
//! self-intersection resolution.

use std::collections::{HashMap, HashSet};

use crate::{HalfEdgeMesh, ManifoldMesh, Point, Result, TriMesh};

/// An edge used by more than two faces.
///
/// ```
/// use tpt_imaging_mesh::{find_defects, EdgeDefect, TriMesh};
/// let fan = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
/// )
/// .unwrap();
/// let report = find_defects(&fan);
/// assert_eq!(report.non_manifold_edges, vec![EdgeDefect { edge: (0, 1), faces: 3 }]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeDefect {
    /// Endpoints, with the smaller index first.
    pub edge: (u32, u32),
    /// Number of faces that use the edge.
    pub faces: usize,
}

/// Structured result of [`find_defects`].
///
/// ```
/// use tpt_imaging_mesh::{find_defects, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// assert!(find_defects(&tetra).is_manifold());
/// let fan = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
/// )
/// .unwrap();
/// assert!(!find_defects(&fan).is_manifold());
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TopologyReport {
    /// Edges shared by more than two faces.
    pub non_manifold_edges: Vec<EdgeDefect>,
    /// Vertices whose faces form more than one fan, or that have more than two
    /// edges in a link (the pinch points of a bow-tie, for example).
    pub non_manifold_vertices: Vec<u32>,
    /// Directed edges that appear more than once, so two adjacent faces disagree
    /// on orientation. Reported with the repeated direction.
    pub inconsistent_edges: Vec<(u32, u32)>,
}

impl TopologyReport {
    /// True when no defects were found.
    pub fn is_manifold(&self) -> bool {
        self.non_manifold_edges.is_empty()
            && self.non_manifold_vertices.is_empty()
            && self.inconsistent_edges.is_empty()
    }
}

fn find_root(parent: &mut HashMap<u32, u32>, mut x: u32) -> u32 {
    while parent[&x] != x {
        let p = parent[&x];
        let gp = parent[&p];
        parent.insert(x, gp);
        x = gp;
    }
    x
}

/// Reports non-manifold edges and vertices, and orientation conflicts, in any triangle mesh.
pub fn find_defects(mesh: &TriMesh) -> TopologyReport {
    let mut edge_faces: HashMap<(u32, u32), usize> = HashMap::new();
    let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
    for t in &mesh.faces {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edge_faces.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            *directed.entry((a, b)).or_insert(0) += 1;
        }
    }

    let mut report = TopologyReport::default();
    let mut edges: Vec<_> = edge_faces.iter().filter(|(_, &c)| c > 2).collect();
    edges.sort_unstable();
    for (&edge, &faces) in edges {
        report.non_manifold_edges.push(EdgeDefect { edge, faces });
    }
    let mut repeated: Vec<_> = directed
        .iter()
        .filter(|(_, &c)| c > 1)
        .map(|(&d, _)| d)
        .collect();
    repeated.sort_unstable();
    report.inconsistent_edges = repeated;

    // Per-vertex link: the edges opposite the vertex in each incident face.
    let mut links: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for t in &mesh.faces {
        for i in 0..3 {
            links
                .entry(t[i])
                .or_default()
                .push((t[(i + 1) % 3], t[(i + 2) % 3]));
        }
    }
    let mut bad_vertices = Vec::new();
    for (&v, link) in &links {
        let mut degree: HashMap<u32, usize> = HashMap::new();
        let mut parent: HashMap<u32, u32> = HashMap::new();
        for &(a, b) in link {
            *degree.entry(a).or_insert(0) += 1;
            *degree.entry(b).or_insert(0) += 1;
            parent.entry(a).or_insert(a);
            parent.entry(b).or_insert(b);
        }
        let high_degree = degree.values().any(|&d| d > 2);
        for &(a, b) in link {
            let (ra, rb) = (find_root(&mut parent, a), find_root(&mut parent, b));
            if ra != rb {
                parent.insert(ra, rb);
            }
        }
        let keys: Vec<u32> = parent.keys().copied().collect();
        let roots: HashSet<u32> = keys
            .into_iter()
            .map(|x| find_root(&mut parent, x))
            .collect();
        if high_degree || roots.len() != 1 {
            bad_vertices.push(v);
        }
    }
    bad_vertices.sort_unstable();
    report.non_manifold_vertices = bad_vertices;
    report
}

/// Boundary loops of a validated mesh, each as a vertex cycle in face orientation.
pub fn boundary_loops(mesh: &ManifoldMesh) -> Result<Vec<Vec<u32>>> {
    Ok(HalfEdgeMesh::new((**mesh).clone())?.boundary_loops())
}

/// Fills every boundary loop with at most `max_loop_len` vertices.
///
/// Each loop gets a new vertex at its centroid, and one triangle per boundary
/// edge joins that edge to the centroid. Loops longer than `max_loop_len` are
/// left open. The result is validated again, so it is a [`ManifoldMesh`] whether
/// or not every hole was filled.
pub fn fill_holes(mesh: ManifoldMesh, max_loop_len: usize) -> Result<ManifoldMesh> {
    let he = HalfEdgeMesh::new(mesh.into_inner())?;
    let loops = he.boundary_loops();
    let base = he.vertex_count() as u32;
    let mut new_vertices: Vec<Point> = Vec::new();
    let mut new_faces: Vec<[u32; 3]> = Vec::new();
    for cycle in loops {
        if cycle.len() < 3 || cycle.len() > max_loop_len {
            continue;
        }
        let n = cycle.len() as f64;
        let mut centre = [0.0f64; 3];
        for &v in &cycle {
            let p = he.vertex(v);
            for k in 0..3 {
                centre[k] += p[k] / n;
            }
        }
        let c = base + new_vertices.len() as u32;
        new_vertices.push(centre);
        // The boundary edge a -> b belongs to a face, so the filling triangle uses b -> a.
        for i in 0..cycle.len() {
            let a = cycle[i];
            let b = cycle[(i + 1) % cycle.len()];
            new_faces.push([b, a, c]);
        }
    }
    let mut out = he.into_trimesh();
    out.vertices.extend(new_vertices);
    out.faces.extend(new_faces);
    ManifoldMesh::new(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ClosedMesh, Error, Genus0Mesh};

    fn octahedron() -> TriMesh {
        TriMesh::new(
            vec![
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            vec![
                [0, 2, 4],
                [2, 1, 4],
                [1, 3, 4],
                [3, 0, 4],
                [2, 0, 5],
                [1, 2, 5],
                [3, 1, 5],
                [0, 3, 5],
            ],
        )
        .unwrap()
    }

    #[test]
    fn clean_mesh_has_no_defects() {
        let r = find_defects(&octahedron());
        assert!(r.is_manifold(), "{r:?}");
    }

    #[test]
    fn three_faces_on_one_edge_are_reported() {
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let m = TriMesh::new(v, vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]]).unwrap();
        let r = find_defects(&m);
        assert_eq!(
            r.non_manifold_edges,
            vec![EdgeDefect {
                edge: (0, 1),
                faces: 3
            }]
        );
        assert!(!r.is_manifold());
    }

    #[test]
    fn bow_tie_vertex_is_reported() {
        // Two triangles touching only at vertex 0.
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        let m = TriMesh::new(v, vec![[0, 1, 2], [0, 3, 4]]).unwrap();
        let r = find_defects(&m);
        assert_eq!(r.non_manifold_vertices, vec![0]);
        assert_eq!(r.non_manifold_edges, Vec::new());
    }

    #[test]
    fn flipped_face_is_reported_as_inconsistent() {
        let mut m = octahedron();
        m.faces[0].swap(1, 2);
        let r = find_defects(&m);
        assert_ne!(r.inconsistent_edges, Vec::new());
        assert!(ManifoldMesh::new(m).is_err());
    }

    #[test]
    fn sphere_with_one_face_removed_is_filled_to_genus_zero() {
        let mut m = octahedron();
        m.faces.remove(3);
        let open = ManifoldMesh::new(m).unwrap();
        let loops = boundary_loops(&open).unwrap();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].len(), 3);

        let filled = fill_holes(open, 10).unwrap();
        let closed = ClosedMesh::new(filled).expect("hole filled, so closed");
        let genus0 = Genus0Mesh::new(closed).expect("genus zero");
        assert_eq!(genus0.topology().euler, 2);
        assert_eq!(genus0.topology().vertices, 7);
        assert!(genus0.signed_volume() > 0.0);
    }

    #[test]
    fn holes_longer_than_the_limit_are_left_open() {
        let mut m = octahedron();
        m.faces.remove(3);
        let open = ManifoldMesh::new(m).unwrap();
        let still_open = fill_holes(open, 2).unwrap();
        assert!(matches!(
            ClosedMesh::new(still_open),
            Err(Error::NotClosed { boundary_edges: 3 })
        ));
    }

    #[test]
    fn single_triangle_gets_a_fan_on_its_own_boundary() {
        // One triangle is a disc whose boundary is a three-edge hole.
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let m = ManifoldMesh::new(TriMesh::new(v, vec![[0, 1, 2]]).unwrap()).unwrap();
        let filled = fill_holes(m, 4).unwrap();
        // The boundary of a single triangle has three edges, filled with three triangles.
        assert_eq!(filled.faces.len(), 4);
        assert_eq!(filled.vertices.len(), 5);
    }
}
