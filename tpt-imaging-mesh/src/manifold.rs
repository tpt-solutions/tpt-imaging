//! Topology analysis and the validated mesh type-states (ADR-003).

use std::collections::{HashMap, HashSet};
use std::ops::Deref;

use crate::{Error, Result, TriMesh};

/// Topological summary of a mesh.
///
/// ```
/// use tpt_imaging_mesh::{analyze, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// let t = analyze(&tetra);
/// assert_eq!((t.vertices, t.edges, t.faces), (4, 6, 4));
/// assert_eq!(t.boundary_edges, 0);
/// assert_eq!(t.components, 1);
/// assert_eq!(t.euler, 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Topology {
    /// Vertices referenced by at least one face.
    pub vertices: usize,
    /// Distinct undirected edges.
    pub edges: usize,
    /// Faces.
    pub faces: usize,
    /// Edges used by exactly one face.
    pub boundary_edges: usize,
    /// Connected components, joined through shared vertices.
    pub components: usize,
    /// Euler characteristic `V - E + F`.
    pub euler: i64,
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Counts used vertices, edges, faces, boundary edges, and components.
pub fn analyze(mesh: &TriMesh) -> Topology {
    let mut used = HashSet::new();
    let mut edge_faces: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &mesh.faces {
        for &v in t {
            used.insert(v);
        }
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edge_faces.entry(ordered(a, b)).or_insert(0) += 1;
        }
    }
    let edges = edge_faces.len();
    let boundary_edges = edge_faces.values().filter(|&&c| c == 1).count();

    // Components: union faces that share a vertex.
    let mut parent: Vec<usize> = (0..mesh.faces.len()).collect();
    let mut owner: HashMap<u32, usize> = HashMap::new();
    for (f, t) in mesh.faces.iter().enumerate() {
        for &v in t {
            match owner.get(&v) {
                Some(&g) => {
                    let (a, b) = (find(&mut parent, f), find(&mut parent, g));
                    if a != b {
                        parent[a] = b;
                    }
                }
                None => {
                    owner.insert(v, f);
                }
            }
        }
    }
    let components = (0..mesh.faces.len())
        .filter(|&f| find(&mut parent, f) == f)
        .count();

    let (v, e, f) = (used.len() as i64, edges as i64, mesh.faces.len() as i64);
    Topology {
        vertices: used.len(),
        edges,
        faces: mesh.faces.len(),
        boundary_edges,
        components,
        euler: v - e + f,
    }
}

fn ordered(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Checks that each vertex's incident faces form a single fan (one cycle or one chain).
fn check_vertex_fans(mesh: &TriMesh) -> Result<()> {
    let mut links: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for t in &mesh.faces {
        for i in 0..3 {
            let v = t[i];
            let a = t[(i + 1) % 3];
            let b = t[(i + 2) % 3];
            links.entry(v).or_default().push((a, b));
        }
    }
    for (&vertex, link) in &links {
        let mut degree: HashMap<u32, u32> = HashMap::new();
        let mut ids: HashMap<u32, usize> = HashMap::new();
        for &(a, b) in link {
            *degree.entry(a).or_insert(0) += 1;
            *degree.entry(b).or_insert(0) += 1;
            let n = ids.len();
            ids.entry(a).or_insert(n);
            let n = ids.len();
            ids.entry(b).or_insert(n);
        }
        if degree.values().any(|&d| d > 2) {
            return Err(Error::NonManifoldVertex { vertex });
        }
        let mut parent: Vec<usize> = (0..ids.len()).collect();
        for &(a, b) in link {
            let (x, y) = (find(&mut parent, ids[&a]), find(&mut parent, ids[&b]));
            if x != y {
                parent[x] = y;
            }
        }
        let roots = (0..ids.len())
            .filter(|&i| find(&mut parent, i) == i)
            .count();
        if roots != 1 {
            return Err(Error::NonManifoldVertex { vertex });
        }
    }
    Ok(())
}

/// A mesh where every edge has at most two faces, every vertex has one fan, and
/// the winding is consistent. Boundary edges are allowed.
///
/// ```
/// use tpt_imaging_mesh::{ManifoldMesh, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// assert!(ManifoldMesh::new(tetra.clone()).is_ok());
/// // Three faces sharing one edge make that edge non-manifold.
/// let fan = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
/// )
/// .unwrap();
/// assert!(ManifoldMesh::new(fan).is_err());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ManifoldMesh(TriMesh);

impl ManifoldMesh {
    /// Validates `mesh` as manifold and orientable.
    pub fn new(mesh: TriMesh) -> Result<Self> {
        let mut count: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &mesh.faces {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *count.entry(ordered(a, b)).or_insert(0) += 1;
            }
        }
        if let Some((&edge, _)) = count.iter().find(|(_, &c)| c > 2) {
            return Err(Error::NonManifoldEdge { edge });
        }
        // Consistent winding: each directed edge may appear at most once.
        let mut directed: HashSet<(u32, u32)> = HashSet::new();
        for t in &mesh.faces {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if !directed.insert((a, b)) {
                    return Err(Error::Invalid(format!(
                        "inconsistent orientation: directed edge {a}->{b} appears twice"
                    )));
                }
            }
        }
        check_vertex_fans(&mesh)?;
        Ok(ManifoldMesh(mesh))
    }

    /// The underlying mesh.
    pub fn into_inner(self) -> TriMesh {
        self.0
    }
}

impl Deref for ManifoldMesh {
    type Target = TriMesh;
    fn deref(&self) -> &TriMesh {
        &self.0
    }
}

/// A manifold mesh with no boundary edges.
///
/// # Example
/// ```
/// use tpt_imaging_mesh::{analyze, ClosedMesh, ManifoldMesh, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// ).unwrap();
/// let closed = ClosedMesh::new(ManifoldMesh::new(tetra).unwrap()).unwrap();
/// let t = analyze(&closed);
/// assert_eq!(t.euler, 2);
/// assert_eq!(t.boundary_edges, 0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ClosedMesh(ManifoldMesh);

impl ClosedMesh {
    /// Accepts `mesh` only if it has no boundary edges.
    pub fn new(mesh: ManifoldMesh) -> Result<Self> {
        let boundary_edges = analyze(&mesh).boundary_edges;
        if boundary_edges > 0 {
            return Err(Error::NotClosed { boundary_edges });
        }
        Ok(ClosedMesh(mesh))
    }
}

impl Deref for ClosedMesh {
    type Target = TriMesh;
    fn deref(&self) -> &TriMesh {
        &self.0
    }
}

/// A closed, connected, manifold mesh with Euler characteristic 2 (a sphere topology).
///
/// ```
/// use tpt_imaging_mesh::{ClosedMesh, Genus0Mesh, ManifoldMesh, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// let closed = ClosedMesh::new(ManifoldMesh::new(tetra).unwrap()).unwrap();
/// let g = Genus0Mesh::new(closed).unwrap();
/// assert_eq!(g.topology().euler, 2);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Genus0Mesh {
    mesh: ClosedMesh,
    topology: Topology,
}

impl Genus0Mesh {
    /// Accepts `mesh` only if it is connected and has Euler characteristic 2.
    pub fn new(mesh: ClosedMesh) -> Result<Self> {
        let topology = analyze(&mesh);
        if topology.components != 1 {
            return Err(Error::NotConnected {
                components: topology.components,
            });
        }
        if topology.euler != 2 {
            return Err(Error::NotGenusZero {
                euler: topology.euler,
            });
        }
        Ok(Genus0Mesh { mesh, topology })
    }

    /// Topology computed during validation.
    pub fn topology(&self) -> Topology {
        self.topology
    }

    /// The underlying mesh.
    pub fn into_inner(self) -> TriMesh {
        self.mesh.0 .0
    }
}

impl Deref for Genus0Mesh {
    type Target = TriMesh;
    fn deref(&self) -> &TriMesh {
        &self.mesh
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Octahedron: closed, genus 0, consistently oriented outward.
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

    #[test]
    fn octahedron_is_genus_zero() {
        let m = Genus0Mesh::new(ClosedMesh::new(ManifoldMesh::new(octahedron()).unwrap()).unwrap())
            .unwrap();
        assert_eq!(m.topology().euler, 2);
        assert_eq!(m.topology().components, 1);
        assert!(m.signed_volume() > 0.0);
    }

    #[test]
    fn open_disc_is_not_closed() {
        let mut m = octahedron();
        m.faces.pop();
        let manifold = ManifoldMesh::new(m).unwrap();
        assert!(matches!(
            ClosedMesh::new(manifold),
            Err(Error::NotClosed { .. })
        ));
    }

    #[test]
    fn two_separate_spheres_are_not_one_genus_zero() {
        // Two disjoint octahedra: two components, so not a single genus-0 surface.
        let a = octahedron();
        let mut verts = a.vertices.clone();
        let mut faces = a.faces.clone();
        let offset = verts.len() as u32;
        verts.extend(a.vertices.iter().map(|p| [p[0] + 5.0, p[1], p[2]]));
        faces.extend(
            a.faces
                .iter()
                .map(|t| [t[0] + offset, t[1] + offset, t[2] + offset]),
        );
        let both = TriMesh::new(verts, faces).unwrap();
        let closed = ClosedMesh::new(ManifoldMesh::new(both).unwrap()).unwrap();
        assert!(matches!(
            Genus0Mesh::new(closed),
            Err(Error::NotConnected { components: 2 })
        ));
    }

    #[test]
    fn edge_shared_by_three_faces_is_rejected() {
        // Three triangles sharing edge (0,1).
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let m = TriMesh::new(v, vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]]).unwrap();
        assert!(matches!(
            ManifoldMesh::new(m),
            Err(Error::NonManifoldEdge { .. })
        ));
    }
}
