//! Mesh decimation by quadric error metric edge collapse (Garland and Heckbert, 1997).
//!
//! Each vertex carries the sum of the squared-distance quadrics of its incident
//! face planes. Collapsing an edge `(u, v)` into one point costs the quadric of
//! the merged vertex evaluated at that point. The cheapest collapse is applied
//! first, until the face count reaches the target.
//!
//! A collapse is only applied when it keeps the surface a manifold of the same
//! topology and orientation:
//!
//! - Neither endpoint is on the boundary, so boundary loops never change.
//! - The edge is interior (shared by exactly two faces).
//! - The link condition holds: the vertices adjacent to both endpoints are exactly
//!   the two apexes of the shared faces. This prevents pinched or non-manifold edges.
//! - No surviving face flips: its normal keeps a positive dot product with its
//!   normal before the collapse.
//! - At least four faces remain, so the result never degenerates into a tetrahedron
//!   with duplicated faces.
//!
//! Each popped candidate is checked afresh. A rejected edge is not retried until
//! one of its endpoints changes, so the result is a greedy approximation of the
//! optimum, not a global minimum.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::{add, cross, dot, scale, sub, ManifoldMesh, Point, Result, TriMesh};

/// Symmetric 4x4 quadric, stored in full.
type Quadric = [[f64; 4]; 4];

/// Decimates `mesh` towards `target_faces` faces by quadric edge collapse.
///
/// The result is a [`ManifoldMesh`] with the same boundary and genus as the
/// input. It may keep more faces than requested when the remaining collapses
/// are all blocked (for example, when only boundary edges are left). It never
/// goes below four faces.
///
/// ```
/// use tpt_imaging_core::{phantom, Image};
/// use tpt_imaging_mesh::{decimate, marching_cubes, ManifoldMesh};
/// let img: Image<f32> = phantom::sphere(&[16, 16, 16], &[8.0, 8.0, 8.0], 5.0, 1.0).unwrap();
/// let mesh = ManifoldMesh::new(marching_cubes(&img, 0.5).unwrap()).unwrap();
/// let before = mesh.faces.len();
/// let small = decimate(mesh, before / 2).unwrap();
/// assert!(small.faces.len() < before);
/// ```
pub fn decimate(mesh: ManifoldMesh, target_faces: usize) -> Result<ManifoldMesh> {
    let mut st = State::new(&mesh.into_inner());
    let mut heap = BinaryHeap::new();
    for (u, v) in st.unique_edges() {
        let (_, err) = st.best_position(u, v);
        heap.push(Reverse((
            cost_key(err),
            u,
            v,
            st.version[u as usize],
            st.version[v as usize],
        )));
    }

    while st.live > target_faces {
        let Some(Reverse((_, u, v, vu, vv))) = heap.pop() else {
            break;
        };
        if !st.vert_alive[u as usize]
            || !st.vert_alive[v as usize]
            || st.version[u as usize] != vu
            || st.version[v as usize] != vv
        {
            continue;
        }
        let (p, _) = st.best_position(u, v);
        if !st.collapse_is_valid(u, v, p) {
            continue;
        }
        st.collapse(u, v, p);
        for w in st.neighbours(u) {
            let (_, err) = st.best_position(u, w);
            heap.push(Reverse((
                cost_key(err),
                u,
                w,
                st.version[u as usize],
                st.version[w as usize],
            )));
        }
    }

    ManifoldMesh::new(st.into_mesh())
}

/// Orders costs in a heap. Non-negative finite floats compare correctly as their bit patterns.
fn cost_key(err: f64) -> u64 {
    if err.is_finite() {
        err.max(0.0).to_bits()
    } else {
        f64::MAX.to_bits()
    }
}

fn plane_quadric(n: Point, d: f64) -> Quadric {
    let p = [n[0], n[1], n[2], d];
    std::array::from_fn(|i| std::array::from_fn(|j| p[i] * p[j]))
}

fn add_quadric(a: &Quadric, b: &Quadric) -> Quadric {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

/// The quadric error of placing a vertex at `p`.
fn quadric_error(q: &Quadric, p: Point) -> f64 {
    let v = [p[0], p[1], p[2], 1.0];
    let mut sum = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            sum += v[i] * q[i][j] * v[j];
        }
    }
    sum
}

/// Minimiser of the quadric error, by Cramer's rule. `None` if the 3x3 system is near-singular.
fn solve_optimal(q: &Quadric) -> Option<Point> {
    let a = [
        [q[0][0], q[0][1], q[0][2]],
        [q[1][0], q[1][1], q[1][2]],
        [q[2][0], q[2][1], q[2][2]],
    ];
    let b = [-q[0][3], -q[1][3], -q[2][3]];
    let det3 = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let det = det3(&a);
    let scale_ = a.iter().flatten().fold(0.0f64, |acc, x| acc.max(x.abs()));
    if scale_ == 0.0 || det.abs() <= 1e-10 * scale_ * scale_ * scale_ {
        return None;
    }
    let mut out = [0.0; 3];
    for k in 0..3 {
        let mut m = a;
        for r in 0..3 {
            m[r][k] = b[r];
        }
        out[k] = det3(&m) / det;
    }
    Some(out)
}

/// Mutable decimation state: positions, face slots, per-vertex face lists and quadrics.
struct State {
    pos: Vec<Point>,
    quad: Vec<Quadric>,
    faces: Vec<[u32; 3]>,
    face_alive: Vec<bool>,
    vertex_faces: Vec<Vec<usize>>,
    vert_alive: Vec<bool>,
    boundary: Vec<bool>,
    version: Vec<u32>,
    live: usize,
}

impl State {
    fn new(mesh: &TriMesh) -> State {
        let n = mesh.vertices.len();
        let mut vertex_faces = vec![Vec::new(); n];
        let mut quad = vec![[[0.0; 4]; 4]; n];
        let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
        for (f, t) in mesh.faces.iter().enumerate() {
            for &c in t {
                vertex_faces[c as usize].push(f);
            }
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edge_count.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
            let (a, b, c) = mesh.corners(t);
            let nrm = cross(sub(b, a), sub(c, a));
            let len = dot(nrm, nrm).sqrt();
            if len > 0.0 {
                let unit = scale(nrm, 1.0 / len);
                let q = plane_quadric(unit, -dot(unit, a));
                for &c in t {
                    quad[c as usize] = add_quadric(&quad[c as usize], &q);
                }
            }
        }
        let mut boundary = vec![false; n];
        for (&(a, b), &count) in &edge_count {
            if count == 1 {
                boundary[a as usize] = true;
                boundary[b as usize] = true;
            }
        }
        State {
            pos: mesh.vertices.clone(),
            quad,
            faces: mesh.faces.clone(),
            face_alive: vec![true; mesh.faces.len()],
            vertex_faces,
            vert_alive: vec![true; n],
            boundary,
            version: vec![0; n],
            live: mesh.faces.len(),
        }
    }

    fn unique_edges(&self) -> Vec<(u32, u32)> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for (f, t) in self.faces.iter().enumerate() {
            if !self.face_alive[f] {
                continue;
            }
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if seen.insert((a.min(b), a.max(b))) {
                    out.push((a, b));
                }
            }
        }
        out
    }

    /// Sorted neighbouring vertices of `x`.
    fn neighbours(&self, x: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self.vertex_faces[x as usize]
            .iter()
            .flat_map(|&f| self.faces[f].iter().copied())
            .filter(|&c| c != x)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn shared_faces(&self, u: u32, v: u32) -> Vec<usize> {
        self.vertex_faces[u as usize]
            .iter()
            .copied()
            .filter(|&f| self.faces[f].contains(&v))
            .collect()
    }

    /// Best collapse position for `(u, v)` and its quadric error.
    fn best_position(&self, u: u32, v: u32) -> (Point, f64) {
        let (pu, pv) = (self.pos[u as usize], self.pos[v as usize]);
        let q = add_quadric(&self.quad[u as usize], &self.quad[v as usize]);
        let mut candidates = vec![scale(add(pu, pv), 0.5), pu, pv];
        if let Some(p) = solve_optimal(&q) {
            candidates.push(p);
        }
        candidates
            .into_iter()
            .map(|p| (p, quadric_error(&q, p).max(0.0)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("at least two candidates")
    }

    /// Whether collapsing `(u, v)` onto `p` keeps the surface a valid manifold.
    fn collapse_is_valid(&self, u: u32, v: u32, p: Point) -> bool {
        if self.boundary[u as usize] || self.boundary[v as usize] {
            return false;
        }
        let shared = self.shared_faces(u, v);
        if shared.len() != 2 || self.live < 2 + 4 {
            return false;
        }
        // Link condition: the common neighbours of u and v are exactly the two apexes.
        let nu = self.neighbours(u);
        let nv = self.neighbours(v);
        let common: Vec<u32> = nu
            .iter()
            .copied()
            .filter(|w| nv.binary_search(w).is_ok())
            .collect();
        let mut apexes: Vec<u32> = shared
            .iter()
            .map(|&f| {
                *self.faces[f]
                    .iter()
                    .find(|&&c| c != u && c != v)
                    .expect("triangle has a third vertex")
            })
            .collect();
        apexes.sort_unstable();
        if common != apexes {
            return false;
        }
        // No surviving face may flip.
        let mut touched: Vec<usize> = self.vertex_faces[u as usize]
            .iter()
            .chain(self.vertex_faces[v as usize].iter())
            .copied()
            .collect();
        touched.sort_unstable();
        touched.dedup();
        for f in touched {
            if shared.contains(&f) {
                continue;
            }
            let t = self.faces[f];
            let before = t.map(|c| self.pos[c as usize]);
            let after = t.map(|c| {
                let c = if c == v { u } else { c };
                if c == u {
                    p
                } else {
                    self.pos[c as usize]
                }
            });
            let nb = normal_raw(before);
            let na = normal_raw(after);
            if dot(nb, na) <= 0.0 {
                return false;
            }
        }
        true
    }

    /// Merges `v` into `u`, moving `u` to `p`.
    fn collapse(&mut self, u: u32, v: u32, p: Point) {
        for f in self.shared_faces(u, v) {
            self.face_alive[f] = false;
            self.live -= 1;
            let t = self.faces[f];
            for &c in &t {
                self.vertex_faces[c as usize].retain(|&g| g != f);
            }
        }
        let moved = std::mem::take(&mut self.vertex_faces[v as usize]);
        for f in moved {
            for c in &mut self.faces[f] {
                if *c == v {
                    *c = u;
                }
            }
            self.vertex_faces[u as usize].push(f);
        }
        self.vert_alive[v as usize] = false;
        self.pos[u as usize] = p;
        let qv = self.quad[v as usize];
        self.quad[u as usize] = add_quadric(&self.quad[u as usize], &qv);
        self.version[u as usize] += 1;
    }

    /// Compacts the live faces and vertices into a new triangle mesh.
    fn into_mesh(self) -> TriMesh {
        let mut remap = vec![u32::MAX; self.pos.len()];
        let mut vertices = Vec::new();
        let mut faces = Vec::with_capacity(self.live);
        for (f, t) in self.faces.iter().enumerate() {
            if !self.face_alive[f] {
                continue;
            }
            let mut out = [0u32; 3];
            for k in 0..3 {
                let c = t[k] as usize;
                if remap[c] == u32::MAX {
                    remap[c] = vertices.len() as u32;
                    vertices.push(self.pos[c]);
                }
                out[k] = remap[c];
            }
            faces.push(out);
        }
        TriMesh { vertices, faces }
    }
}

fn normal_raw(t: [Point; 3]) -> Point {
    cross(sub(t[1], t[0]), sub(t[2], t[0]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{marching_cubes, ClosedMesh, Genus0Mesh};
    use tpt_imaging_core::{phantom, Image};

    fn sphere_mesh(n: usize, radius: f64) -> TriMesh {
        let c = n as f64 / 2.0;
        let img: Image<f32> = phantom::sphere(&[n, n, n], &[c, c, c], radius, 1.0).unwrap();
        marching_cubes(&img, 0.5).unwrap()
    }

    #[test]
    fn sphere_decimates_to_target_and_stays_genus_zero() {
        let mesh = sphere_mesh(28, 9.0);
        let before = mesh.faces.len();
        let vol_before = mesh.signed_volume();
        let manifold = ManifoldMesh::new(mesh).unwrap();
        let target = before / 4;
        let small = decimate(manifold, target).unwrap();
        assert!(
            small.faces.len() <= target + 4,
            "{} > {target}",
            small.faces.len()
        );
        assert!(
            small.faces.len() * 3 < before * 2,
            "only reduced to {}",
            small.faces.len()
        );
        let closed = ClosedMesh::new(small.clone()).expect("still closed");
        let genus0 = Genus0Mesh::new(closed).expect("still genus zero");
        assert_eq!(genus0.topology().euler, 2);
        // Decimation should move the surface only slightly.
        let vol_after = small.signed_volume();
        assert!(
            (vol_after - vol_before).abs() / vol_before < 0.05,
            "{vol_after} vs {vol_before}"
        );
        assert!(vol_after > 0.0, "orientation preserved");
    }

    #[test]
    fn flat_grid_keeps_its_plane_and_area() {
        // Planar triangulated grid with boundary: collapses must not bend or fold it.
        let n = 8usize;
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
        let mesh = TriMesh::new(v, f).unwrap();
        let area = mesh.area();
        let manifold = ManifoldMesh::new(mesh).unwrap();
        let out = decimate(manifold, 60).unwrap();
        assert!(out.faces.len() < 128, "some collapses should apply");
        assert!(
            out.vertices.iter().all(|p| p[2].abs() < 1e-9),
            "plane preserved"
        );
        assert!(
            (out.area() - area).abs() < 1e-9,
            "area {} vs {area}",
            out.area()
        );
    }

    #[test]
    fn boundary_is_never_collapsed() {
        let mesh = sphere_mesh(20, 6.0);
        // Open the sphere by dropping one face; its boundary must survive decimation.
        let mut open = mesh.clone();
        open.faces.pop();
        let manifold = ManifoldMesh::new(open).unwrap();
        let boundary_before = crate::manifold::analyze(&manifold).boundary_edges;
        let out = decimate(manifold, 50).unwrap();
        assert_eq!(
            crate::manifold::analyze(&out).boundary_edges,
            boundary_before
        );
    }

    #[test]
    fn tetrahedron_is_left_alone() {
        let m = TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        )
        .unwrap();
        let out = decimate(ManifoldMesh::new(m.clone()).unwrap(), 2).unwrap();
        assert_eq!(out.faces.len(), 4);
        // Vertices are renumbered on compaction, so compare the shape rather than indices.
        assert!((out.signed_volume() - m.signed_volume()).abs() < 1e-12);
        assert!((out.area() - m.area()).abs() < 1e-12);
    }

    #[test]
    fn optimal_position_of_a_plane_quadric_lies_on_it() {
        // Two planes z = 0 and x = 0 meet along the y axis; their sum's optimum is on that line.
        let q = add_quadric(
            &plane_quadric([0.0, 0.0, 1.0], 0.0),
            &plane_quadric([1.0, 0.0, 0.0], 0.0),
        );
        // The system is singular along y, so no unique optimum exists.
        assert!(solve_optimal(&q).is_none());
        assert!(quadric_error(&q, [0.0, 5.0, 0.0]).abs() < 1e-12);
    }
}
