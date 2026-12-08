//! Handle counting and self-intersection detection.
//!
//! - [`genus`] counts the independent handles of a closed mesh from its Euler
//!   characteristic: for `c` components, `G = (2c - chi) / 2`.
//! - [`self_intersections`] lists the pairs of faces whose triangles intersect.
//!   A [`Bvh`] gives the broad phase. The narrow phase is Möller's
//!   interval test for non-coplanar triangles and a separating-axis test in the
//!   common plane for coplanar ones. Pairs that share a vertex are skipped, as
//!   are zero-area faces, which have no plane to test against.
//!
//! Handle removal is not implemented. Cutting a handle without breaking the
//! manifold needs a voxel-domain or cut-and-cap operation, and a naive edit
//! would create new defects. Use the voxel-domain topology correction instead
//! (not yet in this crate).

use crate::manifold::analyze;
use crate::{cross, dot, length, sub, Bvh, ClosedMesh, Error, Point, Result, TriMesh};

/// Number of independent handles (tunnels) of a closed mesh, summed over its
/// connected components.
///
/// Fails if the Euler characteristic is inconsistent with a closed orientable
/// surface (odd, or larger than `2c` for `c` components).
pub fn genus(mesh: &ClosedMesh) -> Result<usize> {
    let t = analyze(mesh);
    let twice = 2 * t.components as i64 - t.euler;
    if twice < 0 || twice % 2 != 0 {
        return Err(Error::Invalid(format!(
            "Euler characteristic {} is inconsistent with a closed orientable surface",
            t.euler
        )));
    }
    Ok((twice / 2) as usize)
}

/// Pairs `(f, g)` with `f < g` of faces whose triangles intersect, sorted.
///
/// Faces that share a vertex are skipped, and so are zero-area faces. An empty
/// mesh has no pairs.
pub fn self_intersections(mesh: &TriMesh) -> Vec<(usize, usize)> {
    if mesh.faces.is_empty() {
        return Vec::new();
    }
    // The BVH constructor only fails on an empty mesh, which was handled above.
    let Ok(bvh) = Bvh::new(mesh) else {
        return Vec::new();
    };
    let tri = |t: &[u32; 3]| {
        let (a, b, c) = mesh.corners(t);
        [a, b, c]
    };
    let mut pairs = Vec::new();
    let mut candidates = Vec::new();
    for (f, t) in mesh.faces.iter().enumerate() {
        let corners = tri(t);
        let (min, max) = crate::bvh::tri_bounds(&corners);
        candidates.clear();
        bvh.faces_in_box(min, max, &mut candidates);
        for &g in &candidates {
            if g <= f {
                continue;
            }
            let other = mesh.faces[g];
            if t.iter().any(|v| other.contains(v)) {
                continue;
            }
            if triangles_intersect(corners, tri(&other)) {
                pairs.push((f, g));
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

/// Scale-aware tolerance for plane distances and interval comparisons.
fn tolerance(p: &[Point; 3], q: &[Point; 3]) -> f64 {
    let m = p
        .iter()
        .chain(q)
        .flat_map(|v| v.iter())
        .fold(1.0f64, |acc, c| acc.max(c.abs()));
    1e-12 * m
}

/// Whether two non-degenerate triangles intersect (boundaries included).
fn triangles_intersect(p: [Point; 3], q: [Point; 3]) -> bool {
    let eps = tolerance(&p, &q);
    let (Some(n1), Some(n2)) = (plane_normal(&p), plane_normal(&q)) else {
        return false;
    };
    // Signed distances of p's vertices to q's plane, and vice versa.
    let dp = p.map(|v| dot(n2, sub(v, q[0])));
    if dp.iter().all(|&d| d > eps) || dp.iter().all(|&d| d < -eps) {
        return false;
    }
    let dq = q.map(|v| dot(n1, sub(v, p[0])));
    if dq.iter().all(|&d| d > eps) || dq.iter().all(|&d| d < -eps) {
        return false;
    }
    if dp.iter().all(|d| d.abs() <= eps) {
        return coplanar_overlap(p, q, n1, eps);
    }
    // Both triangles cross each other's plane, so they meet along the line
    // direction D = n1 x n2. Project onto D and compare the two intervals.
    let d = cross(n1, n2);
    if length(d) <= eps {
        return false;
    }
    let (Some(ip), Some(iq)) = (interval(p, dp, d, eps), interval(q, dq, d, eps)) else {
        return false;
    };
    ip.0 <= iq.1 + eps && iq.0 <= ip.1 + eps
}

/// Unit normal of a triangle, or `None` for zero area.
fn plane_normal(t: &[Point; 3]) -> Option<Point> {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let l = length(n);
    (l > 0.0).then(|| [n[0] / l, n[1] / l, n[2] / l])
}

/// Interval, along `axis`, of the part of triangle `t` on the other triangle's
/// plane. `dist` holds the signed distances of the vertices to that plane.
///
/// Each edge that crosses or touches the plane contributes the point where it
/// meets the plane. This is Möller's interval construction, written without
/// the case split so that vertices lying on the plane are handled too.
fn interval(t: [Point; 3], dist: [f64; 3], axis: Point, eps: f64) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
        let (di, dj) = (dist[i], dist[j]);
        if (di > eps && dj > eps) || (di < -eps && dj < -eps) || di == dj {
            continue;
        }
        let s = di / (di - dj);
        let pi = dot(axis, t[i]);
        let pj = dot(axis, t[j]);
        let x = pi + s * (pj - pi);
        lo = lo.min(x);
        hi = hi.max(x);
    }
    (lo <= hi).then_some((lo, hi))
}

/// Coplanar triangles: they overlap unless an in-plane edge normal separates them.
fn coplanar_overlap(p: [Point; 3], q: [Point; 3], normal: Point, eps: f64) -> bool {
    for tri in [p, q] {
        for k in 0..3 {
            let edge = sub(tri[(k + 1) % 3], tri[k]);
            let axis = cross(edge, normal);
            let (p_lo, p_hi) = project_range(p, axis);
            let (q_lo, q_hi) = project_range(q, axis);
            if p_hi < q_lo - eps || q_hi < p_lo - eps {
                return false;
            }
        }
    }
    true
}

fn project_range(t: [Point; 3], axis: Point) -> (f64, f64) {
    let vals = t.map(|v| dot(axis, v));
    (
        vals.iter().copied().fold(f64::INFINITY, f64::min),
        vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{icosphere, torus};
    use crate::ManifoldMesh;

    fn pt(x: f64, y: f64, z: f64) -> Point {
        [x, y, z]
    }

    #[test]
    fn triangle_pairs_cover_crossing_separated_and_coplanar_cases() {
        let base = [pt(0.0, 0.0, 0.0), pt(2.0, 0.0, 0.0), pt(0.0, 2.0, 0.0)];
        // Pierces the z = 0 plane at (0.5, 0.5, 0), inside the base triangle.
        let piercing = [pt(0.5, 0.5, -1.0), pt(0.5, 0.5, 1.0), pt(1.5, 0.5, 0.0)];
        assert!(triangles_intersect(base, piercing));
        // Pierces the plane outside the base triangle.
        let far = [pt(5.0, 5.0, -1.0), pt(5.0, 5.0, 1.0), pt(6.0, 5.0, 0.0)];
        assert!(!triangles_intersect(base, far));
        // Coplanar and overlapping.
        let overlap = [pt(0.5, 0.5, 0.0), pt(3.0, 0.5, 0.0), pt(0.5, 3.0, 0.0)];
        assert!(triangles_intersect(base, overlap));
        // Coplanar and separated.
        let apart = [pt(3.0, 3.0, 0.0), pt(4.0, 3.0, 0.0), pt(3.0, 4.0, 0.0)];
        assert!(!triangles_intersect(base, apart));
        // Touching at a single shared point counts as an intersection.
        let touch = [pt(2.0, 0.0, 0.0), pt(3.0, 0.0, 1.0), pt(3.0, -1.0, 1.0)];
        assert!(triangles_intersect(base, touch));
    }

    #[test]
    fn torus_has_genus_one() {
        let m = ManifoldMesh::new(torus(2.0, 0.6, 16, 10)).unwrap();
        let closed = ClosedMesh::new(m).unwrap();
        assert_eq!(genus(&closed).unwrap(), 1);
        assert_eq!(self_intersections(&closed), Vec::new());
    }

    #[test]
    fn sphere_has_genus_zero_and_no_self_intersections() {
        let s = icosphere(2, 1.0, [0.0; 3]);
        let closed = ClosedMesh::new(ManifoldMesh::new(s.clone()).unwrap()).unwrap();
        assert_eq!(genus(&closed).unwrap(), 0);
        assert_eq!(self_intersections(&s), Vec::new());
    }

    #[test]
    fn nested_shells_are_two_components_with_no_handles() {
        let outer = icosphere(2, 1.0, [0.0; 3]);
        let inner = icosphere(2, 0.5, [0.0; 3]);
        let mut verts = outer.vertices.clone();
        verts.extend(inner.vertices.iter().copied());
        let offset = outer.vertices.len() as u32;
        let mut faces = outer.faces.clone();
        faces.extend(
            inner
                .faces
                .iter()
                .map(|t| [t[0] + offset, t[1] + offset, t[2] + offset]),
        );
        let both = TriMesh::new(verts, faces).unwrap();
        // Concentric shells never touch, so no pair of faces intersects.
        assert_eq!(self_intersections(&both), Vec::new());
        let closed = ClosedMesh::new(ManifoldMesh::new(both).unwrap()).unwrap();
        // Two spheres: chi = 4 and c = 2, so G = (2*2 - 4) / 2 = 0.
        assert_eq!(genus(&closed).unwrap(), 0);
        assert_eq!(analyze(&closed).components, 2);
    }

    #[test]
    fn non_closed_mesh_is_rejected_by_genus_and_reports_boundary() {
        let mut open = icosphere(1, 1.0, [0.0; 3]);
        open.faces.pop();
        let manifold = ManifoldMesh::new(open.clone()).unwrap();
        assert!(matches!(
            ClosedMesh::new(manifold),
            Err(Error::NotClosed { boundary_edges: 3 })
        ));
        // The open mesh still has a well-defined (empty) self-intersection report.
        assert_eq!(self_intersections(&open), Vec::new());
    }

    #[test]
    fn overlapping_spheres_report_intersections() {
        let a = icosphere(2, 1.0, [0.0; 3]);
        let b = icosphere(2, 1.0, [0.6, 0.0, 0.0]);
        let mut verts = a.vertices.clone();
        verts.extend(b.vertices.iter().copied());
        let offset = a.vertices.len() as u32;
        let mut faces = a.faces.clone();
        faces.extend(
            b.faces
                .iter()
                .map(|t| [t[0] + offset, t[1] + offset, t[2] + offset]),
        );
        let both = TriMesh::new(verts, faces).unwrap();
        let hits = self_intersections(&both);
        assert_ne!(hits, Vec::new());
        // Every reported pair is ordered, and each face comes from one sphere.
        for &(f, g) in &hits {
            assert!(f < g);
            assert!(f < a.faces.len() && g >= a.faces.len());
        }
    }
}
