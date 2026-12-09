//! Convex hull of a point set, by incremental insertion.
//!
//! Each point is tested against every face of the current hull, so the cost is
//! O(n * f) for `n` points and `f` hull faces. That is fine for cortical surfaces
//! of up to a few hundred thousand vertices, where the hull has a few thousand
//! faces. It is not a Quickhull with conflict lists.
//!
//! Points closer than a tolerance to a face plane count as on the plane and do
//! not make that face visible. A point that lies within the tolerance outside the
//! hull is therefore dropped. The tolerance is `1e-10` of the point-set extent.

use std::collections::HashSet;

use crate::{cross, dot, sub, Error, Point, Result};

/// Relative tolerance for plane tests, as a fraction of the point-set extent.
const REL_TOL: f64 = 1e-10;

/// Returns the outward-oriented triangles of the convex hull of the finite points
/// in `points`. Indices refer to `points`. Non-finite points are ignored.
///
/// # Errors
///
/// Returns [`Error::Invalid`] if fewer than four finite points are given, or if
/// they are all coplanar or collinear.
pub(crate) fn convex_hull(points: &[Point]) -> Result<Vec<[u32; 3]>> {
    let finite: Vec<usize> = (0..points.len())
        .filter(|&i| points[i].iter().all(|c| c.is_finite()))
        .collect();
    if finite.len() < 4 {
        return Err(Error::Invalid(
            "convex hull needs at least four finite points".into(),
        ));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in &finite {
        for k in 0..3 {
            lo[k] = lo[k].min(points[i][k]);
            hi[k] = hi[k].max(points[i][k]);
        }
    }
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
    if extent <= 0.0 {
        return Err(Error::Invalid("all points coincide".into()));
    }
    let tol = REL_TOL * extent;

    let simplex = initial_simplex(points, &finite, tol)?;
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for skip in 0..4 {
        let t: Vec<usize> = (0..4).filter(|&k| k != skip).map(|k| simplex[k]).collect();
        faces.push(oriented(points, [t[0], t[1], t[2]], simplex[skip]));
    }

    for &q in &finite {
        if !simplex.contains(&q) {
            add_point(points, &mut faces, q, tol);
        }
    }

    Ok(faces
        .into_iter()
        .map(|f| [f[0] as u32, f[1] as u32, f[2] as u32])
        .collect())
}

/// Four affinely independent points: two far apart points, the point farthest
/// from their line, then the point farthest from the plane through those three.
fn initial_simplex(points: &[Point], finite: &[usize], tol: f64) -> Result<[usize; 4]> {
    let degenerate = || Error::Invalid("points are coplanar or collinear".into());
    let p = |i: usize| points[i];
    let i0 = finite
        .iter()
        .copied()
        .min_by(|&a, &b| p(a)[0].total_cmp(&p(b)[0]))
        .expect("finite is non-empty");
    let i1 = finite
        .iter()
        .copied()
        .max_by(|&a, &b| dist2(p(a), p(i0)).total_cmp(&dist2(p(b), p(i0))))
        .expect("finite is non-empty");
    if dist2(p(i1), p(i0)).sqrt() <= tol {
        return Err(degenerate());
    }
    let axis = sub(p(i1), p(i0));
    let line_dist = |q: usize| length(cross(sub(p(q), p(i0)), axis));
    let i2 = finite
        .iter()
        .copied()
        .max_by(|&a, &b| line_dist(a).total_cmp(&line_dist(b)))
        .expect("finite is non-empty");
    if line_dist(i2) / length(axis) <= tol {
        return Err(degenerate());
    }
    let n0 = unit_normal(p(i0), p(i1), p(i2)).ok_or_else(degenerate)?;
    let i3 = finite
        .iter()
        .copied()
        .max_by(|&a, &b| {
            dot(n0, sub(p(a), p(i0)))
                .abs()
                .total_cmp(&dot(n0, sub(p(b), p(i0))).abs())
        })
        .expect("finite is non-empty");
    if dot(n0, sub(p(i3), p(i0))).abs() <= tol {
        return Err(degenerate());
    }
    Ok([i0, i1, i2, i3])
}

/// Adds point `q` to the hull. If it is outside, the visible faces are replaced
/// by a fan from `q` to the horizon edges. If it is inside, nothing changes.
fn add_point(points: &[Point], faces: &mut Vec<[usize; 3]>, q: usize, tol: f64) {
    let visible: Vec<bool> = faces
        .iter()
        .map(|f| signed_distance(points, *f, points[q]) > tol)
        .collect();
    if !visible.iter().any(|&v| v) {
        return;
    }
    // Horizon: directed edges of visible faces whose reverse is not an edge of
    // another visible face.
    let mut visible_edges: HashSet<(usize, usize)> = HashSet::new();
    for (f, &v) in faces.iter().zip(&visible) {
        if v {
            for k in 0..3 {
                visible_edges.insert((f[k], f[(k + 1) % 3]));
            }
        }
    }
    let horizon: Vec<(usize, usize)> = visible_edges
        .iter()
        .copied()
        .filter(|&(u, v)| !visible_edges.contains(&(v, u)))
        .collect();
    let mut kept: Vec<[usize; 3]> = Vec::with_capacity(faces.len() + horizon.len());
    for (f, &v) in faces.iter().zip(&visible) {
        if !v {
            kept.push(*f);
        }
    }
    for (u, v) in horizon {
        kept.push([u, v, q]);
    }
    *faces = kept;
}

/// Orients triangle `t` so that `inside` lies on its negative side.
fn oriented(points: &[Point], t: [usize; 3], inside: usize) -> [usize; 3] {
    if signed_distance(points, t, points[inside]) > 0.0 {
        [t[0], t[2], t[1]]
    } else {
        t
    }
}

/// Signed distance from `q` to the plane of triangle `t`, positive on the side
/// the outward normal points to. Degenerate triangles give zero.
fn signed_distance(points: &[Point], t: [usize; 3], q: Point) -> f64 {
    match unit_normal(points[t[0]], points[t[1]], points[t[2]]) {
        Some(n) => dot(n, sub(q, points[t[0]])),
        None => 0.0,
    }
}

fn unit_normal(a: Point, b: Point, c: Point) -> Option<Point> {
    let n = cross(sub(b, a), sub(c, a));
    let len = length(n);
    if len > 0.0 && len.is_finite() {
        Some([n[0] / len, n[1] / len, n[2] / len])
    } else {
        None
    }
}

fn length(v: Point) -> f64 {
    dot(v, v).sqrt()
}

fn dist2(a: Point, b: Point) -> f64 {
    let d = sub(a, b);
    dot(d, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::icosphere;

    #[test]
    fn hull_of_a_tetrahedron_is_itself() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let faces = convex_hull(&pts).unwrap();
        assert_eq!(faces.len(), 4);
    }

    #[test]
    fn interior_points_are_excluded() {
        let mut pts = icosphere(2, 1.0, [0.0; 3]).vertices;
        let n_surface = pts.len();
        pts.push([0.0, 0.0, 0.0]);
        pts.push([0.1, -0.2, 0.3]);
        let faces = convex_hull(&pts).unwrap();
        let used: HashSet<u32> = faces.iter().flatten().copied().collect();
        assert_eq!(used.len(), n_surface);
        assert!(used.iter().all(|&i| (i as usize) < n_surface));
    }

    #[test]
    fn faces_point_outward() {
        let pts = icosphere(2, 1.0, [0.0; 3]).vertices;
        let faces = convex_hull(&pts).unwrap();
        for f in &faces {
            let (a, b, c) = (pts[f[0] as usize], pts[f[1] as usize], pts[f[2] as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let centroid = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            assert!(dot(n, centroid) > 0.0, "face {f:?} points inward");
        }
    }

    #[test]
    fn too_few_or_flat_points_are_rejected() {
        let three = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(convex_hull(&three), Err(Error::Invalid(_))));
        let square = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(convex_hull(&square), Err(Error::Invalid(_))));
    }

    #[test]
    fn every_input_point_is_on_the_inner_side_of_every_face() {
        // A fixed pseudo-random cloud (LCG), so the test is deterministic.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let pts: Vec<Point> = (0..400).map(|_| [next(), next(), next()]).collect();
        let faces = convex_hull(&pts).unwrap();
        for f in &faces {
            let t = [f[0] as usize, f[1] as usize, f[2] as usize];
            for &q in &pts {
                let d = signed_distance(&pts, t, q);
                assert!(d <= 1e-9, "point {q:?} is {d} outside face {t:?}");
            }
        }
    }

    #[test]
    fn non_finite_points_are_ignored() {
        let mut pts = icosphere(1, 1.0, [0.0; 3]).vertices;
        let n = pts.len();
        pts.push([f64::NAN, 0.0, 0.0]);
        let faces = convex_hull(&pts).unwrap();
        assert!(faces.iter().flatten().all(|&i| (i as usize) < n));
    }
}
