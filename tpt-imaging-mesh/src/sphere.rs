//! Spherical parameterisation of closed genus-0 meshes.
//!
//! [`spherical_map`] places every vertex on the unit sphere, keeping the
//! connectivity. The algorithm is:
//!
//! 1. **Cotangent weights.** For each edge `ij` with opposite angles `alpha` and
//!    `beta`, `w_ij = (cot alpha + cot beta) / 2`. Each cotangent is computed as
//!    `dot / |cross|` and clamped to `±COT_CLAMP`, so slivers and collinear
//!    corners give finite weights. The cotangent Laplace-Beltrami stiffness matrix
//!    has `K_ii = sum_j w_ij` and `K_ij = -w_ij`.
//! 2. **Non-negative weights.** The sphere solve uses `w+ = max(w, 0)`. Negative
//!    cotangent weights (obtuse triangles) make the sphere energy non-convex, so
//!    they are dropped there. This is a deliberate approximation.
//! 3. **Anchors.** The three corners of face 0 are fixed on the sphere, at the
//!    radial projection of their positions about the vertex centroid.
//! 4. **Initial guess.** Every free vertex starts at its radial projection about
//!    the centroid. (A harmonic extension from the anchors was tried first. Its
//!    values stay inside the anchors' bounding box, so it collapses after
//!    projection and was discarded.)
//! 5. **Proximal Laplace iterations.** Each iteration solves, for each coordinate,
//!    `(K+_ff + mu W) x = anchor terms + mu W x0`, with `W_i = sum_j w+_ij`,
//!    `mu = PROXIMAL_WEIGHT` and `x0` the previous iterate, using
//!    [`crate::sparse::pcg`]. Each free vertex is then projected to the unit
//!    sphere. Iteration stops when the spherical energy
//!    `E(x) = sum_ij w+_ij |x_i - x_j|^2 / 2` changes by less than `SWEEP_TOL`
//!    (relative).
//!
//! Plain energy minimisation on the sphere, without the proximal term, does not
//! work with only three anchors. Measured on an ellipsoid (axes 2, 1, 0.5, level
//! 3), the energy fell from 17.8 to 0.07 while 655 faces folded. Minimising the
//! Dirichlet energy with few fixed points lets the map concentrate onto one
//! region. The proximal term keeps each vertex near its previous position.
//!
//! This is a heuristic harmonic-type map. It is not the Gu-Wang-Yau conformal
//! algorithm, and it does not guarantee a bijection (the ellipsoid test checks
//! for folds only on its own input). [`distortion`] reports the result.

use std::collections::HashMap;

use crate::sparse::{pcg, Csr};
use crate::{
    add, cross, dot, length, normalize, scale, sub, ClosedMesh, Error, Genus0Mesh, ManifoldMesh,
    Point, Result, TriMesh,
};

/// Bound on each cotangent, so degenerate triangles give finite weights.
const COT_CLAMP: f64 = 1e3;
/// Relative tolerance of the linear solves.
const SOLVE_TOL: f64 = 1e-10;
/// Iteration stops when the spherical energy changes by less than this fraction.
const SWEEP_TOL: f64 = 1e-12;
/// Upper bound on proximal Laplace iterations.
const MAX_ITERATIONS: usize = 500;
/// Weight of the pull toward the previous iterate, relative to the cotangent weight sum.
const PROXIMAL_WEIGHT: f64 = 1.0;

/// Cotangent of the angle at `a` in the triangle `(a, b, c)`, clamped.
fn cot_clamped(a: Point, b: Point, c: Point) -> f64 {
    let u = sub(b, a);
    let v = sub(c, a);
    let sin = length(cross(u, v)).max(f64::MIN_POSITIVE);
    (dot(u, v) / sin).clamp(-COT_CLAMP, COT_CLAMP)
}

/// Signed cotangent weights keyed by the undirected edge `(min, max)`.
fn cotangent_weights(mesh: &TriMesh) -> HashMap<(u32, u32), f64> {
    let mut w: HashMap<(u32, u32), f64> = HashMap::new();
    for t in &mesh.faces {
        for k in 0..3 {
            let (a, b, c) = (
                mesh.vertices[t[k] as usize],
                mesh.vertices[t[(k + 1) % 3] as usize],
                mesh.vertices[t[(k + 2) % 3] as usize],
            );
            // The corner at t[k] faces the edge (t[k+1], t[k+2]).
            let cot = cot_clamped(a, b, c);
            let (i, j) = (t[(k + 1) % 3], t[(k + 2) % 3]);
            *w.entry((i.min(j), i.max(j))).or_insert(0.0) += 0.5 * cot;
        }
    }
    w
}

/// The full cotangent stiffness matrix `K` (positive semidefinite, rows sum to zero).
#[cfg(test)]
fn cotangent_stiffness(mesh: &TriMesh) -> Result<Csr> {
    let n = mesh.vertices.len();
    let mut triplets = Vec::new();
    for (&(i, j), &w) in &cotangent_weights(mesh) {
        let (i, j) = (i as usize, j as usize);
        triplets.push((i, i, w));
        triplets.push((j, j, w));
        triplets.push((i, j, -w));
        triplets.push((j, i, -w));
    }
    Csr::from_triplets(n, &triplets)
}

/// Quality metrics comparing a mapped mesh with its original.
///
/// ```
/// use tpt_imaging_mesh::{distortion, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// // Scaling every vertex by 2 multiplies each face area by 4 and keeps angles.
/// let mut doubled = tetra.clone();
/// for v in &mut doubled.vertices {
///     for c in v.iter_mut() {
///         *c *= 2.0;
///     }
/// }
/// let d = distortion(&tetra, &doubled).unwrap();
/// assert!((d.area_ratio_mean - 4.0).abs() < 1e-12);
/// assert!(d.max_angle_deviation < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Distortion {
    /// Smallest ratio of mapped to original face area.
    pub area_ratio_min: f64,
    /// Largest ratio of mapped to original face area.
    pub area_ratio_max: f64,
    /// Mean ratio of mapped to original face area.
    pub area_ratio_mean: f64,
    /// Largest absolute change of any face corner angle, in radians.
    pub max_angle_deviation: f64,
    /// Mean absolute change of the face corner angles, in radians.
    pub mean_angle_deviation: f64,
}

/// Interior angle at `a` of the triangle `(a, b, c)`, in radians.
fn corner_angle(a: Point, b: Point, c: Point) -> f64 {
    let u = sub(b, a);
    let v = sub(c, a);
    let denom = length(u) * length(v);
    if denom <= 0.0 {
        return 0.0;
    }
    (dot(u, v) / denom).clamp(-1.0, 1.0).acos()
}

/// Compares two meshes that share connectivity: per-face area ratios and
/// per-corner angle changes.
///
/// Fails if the faces differ, if there are no faces, or if an original face has
/// zero area.
pub fn distortion(original: &TriMesh, mapped: &TriMesh) -> Result<Distortion> {
    if original.faces != mapped.faces {
        return Err(Error::Invalid("meshes differ in connectivity".into()));
    }
    if original.faces.is_empty() {
        return Err(Error::Invalid("distortion needs at least one face".into()));
    }
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = f64::NEG_INFINITY;
    let mut ratio_sum = 0.0;
    let mut angle_max = 0.0f64;
    let mut angle_sum = 0.0;
    for (f, t) in original.faces.iter().enumerate() {
        let (a, b, c) = original.corners(t);
        let (a2, b2, c2) = mapped.corners(t);
        let area = 0.5 * length(cross(sub(b, a), sub(c, a)));
        if area <= 0.0 {
            return Err(Error::Invalid(format!("face {f} has zero area")));
        }
        let ratio = 0.5 * length(cross(sub(b2, a2), sub(c2, a2))) / area;
        ratio_min = ratio_min.min(ratio);
        ratio_max = ratio_max.max(ratio);
        ratio_sum += ratio;
        let before = [
            corner_angle(a, b, c),
            corner_angle(b, c, a),
            corner_angle(c, a, b),
        ];
        let after = [
            corner_angle(a2, b2, c2),
            corner_angle(b2, c2, a2),
            corner_angle(c2, a2, b2),
        ];
        for (p, q) in before.iter().zip(&after) {
            let dev = (p - q).abs();
            angle_max = angle_max.max(dev);
            angle_sum += dev;
        }
    }
    let faces = original.faces.len() as f64;
    Ok(Distortion {
        area_ratio_min: ratio_min,
        area_ratio_max: ratio_max,
        area_ratio_mean: ratio_sum / faces,
        max_angle_deviation: angle_max,
        mean_angle_deviation: angle_sum / (3.0 * faces),
    })
}

/// Sum over undirected edges of `w * |x_i - x_j|^2 / 2`.
fn sphere_energy(x: &[Point], weights: &HashMap<(u32, u32), f64>) -> f64 {
    weights
        .iter()
        .map(|(&(i, j), &w)| {
            let d = sub(x[i as usize], x[j as usize]);
            0.5 * w * dot(d, d)
        })
        .sum()
}

/// Maps a closed genus-0 mesh onto the unit sphere, keeping its connectivity.
///
/// Fails with the typed validation error if the mesh is open
/// ([`Error::NotClosed`]), disconnected ([`Error::NotConnected`]), or not genus 0
/// ([`Error::NotGenusZero`]). Also fails if a vertex is unused by any face, or
/// if the Laplace solve does not converge.
///
/// See the module documentation for the algorithm and its approximations.
pub fn spherical_map(mesh: &ManifoldMesh) -> Result<TriMesh> {
    let tri = Genus0Mesh::new(ClosedMesh::new(mesh.clone())?)?.into_inner();
    let n = tri.vertices.len();

    let weights: HashMap<(u32, u32), f64> = cotangent_weights(&tri)
        .into_iter()
        .map(|(e, w)| (e, w.max(0.0)))
        .collect();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (&(i, j), &w) in &weights {
        adj[i as usize].push((j as usize, w));
        adj[j as usize].push((i as usize, w));
    }
    if adj.iter().any(Vec::is_empty) {
        return Err(Error::Invalid("mesh has vertices that no face uses".into()));
    }

    let centroid = {
        let mut c = [0.0; 3];
        for p in &tri.vertices {
            c = add(c, *p);
        }
        scale(c, 1.0 / n as f64)
    };
    let radial = |i: usize| -> Result<Point> {
        normalize(sub(tri.vertices[i], centroid))
            .ok_or_else(|| Error::Invalid(format!("vertex {i} coincides with the centroid")))
    };

    // Anchors: the corners of face 0, fixed on the sphere.
    let mut anchor: Vec<Option<Point>> = vec![None; n];
    for &v in &tri.faces[0] {
        anchor[v as usize] = Some(radial(v as usize)?);
    }
    let free: Vec<usize> = (0..n).filter(|&i| anchor[i].is_none()).collect();
    let mut slot = vec![usize::MAX; n];
    for (k, &i) in free.iter().enumerate() {
        slot[i] = k;
    }

    // Free-vertex system for one proximal Laplace step. Row i encodes
    //   W_i x_i - sum_free w_ij x_j + PROX * W_i x_i = sum_anchor w_ij x_a + PROX * W_i x0_i,
    // where W_i = sum_j w_ij. The left-hand side is the Dirichlet block of K+ plus a
    // proximal term, so it is symmetric positive definite.
    let m = free.len();
    let mut triplets = Vec::new();
    let mut anchor_rhs = vec![[0.0f64; 3]; m];
    let mut wsum = vec![0.0f64; n];
    for (i, row) in adj.iter().enumerate() {
        wsum[i] = row.iter().map(|&(_, w)| w).sum();
    }
    for (&(i, j), &w) in &weights {
        for (a, b) in [(i as usize, j as usize), (j as usize, i as usize)] {
            if anchor[a].is_some() {
                continue;
            }
            triplets.push((slot[a], slot[a], w));
            match anchor[b] {
                Some(p) => anchor_rhs[slot[a]] = add(anchor_rhs[slot[a]], scale(p, w)),
                None => triplets.push((slot[a], slot[b], -w)),
            }
        }
    }
    for &i in &free {
        triplets.push((slot[i], slot[i], PROXIMAL_WEIGHT * wsum[i]));
    }
    let system = Csr::from_triplets(m, &triplets)?;

    let mut x: Vec<Point> = (0..n)
        .map(|i| match anchor[i] {
            Some(p) => Ok(p),
            None => radial(i),
        })
        .collect::<Result<_>>()?;
    let mut energy = sphere_energy(&x, &weights);
    for _ in 0..MAX_ITERATIONS {
        let x0 = x.clone();
        for d in 0..3 {
            let b: Vec<f64> = free
                .iter()
                .enumerate()
                .map(|(k, &i)| anchor_rhs[k][d] + PROXIMAL_WEIGHT * wsum[i] * x0[i][d])
                .collect();
            let mut sol: Vec<f64> = free.iter().map(|&i| x[i][d]).collect();
            let report = pcg(&system, &b, &mut sol, SOLVE_TOL, 10 * m + 100)?;
            if !report.converged {
                return Err(Error::Invalid("Laplace solve did not converge".into()));
            }
            for (k, &i) in free.iter().enumerate() {
                x[i][d] = sol[k];
            }
        }
        for &i in &free {
            x[i] = normalize(x[i]).unwrap_or(x0[i]);
        }
        let next = sphere_energy(&x, &weights);
        let drop = (energy - next).abs();
        energy = next;
        if drop <= SWEEP_TOL * energy.max(f64::MIN_POSITIVE) {
            break;
        }
    }

    Ok(TriMesh {
        vertices: x,
        faces: tri.faces,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{ellipsoid, icosphere, torus};

    fn max_norm_error(m: &TriMesh) -> f64 {
        m.vertices
            .iter()
            .map(|p| (length(*p) - 1.0).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn stiffness_is_symmetric_with_zero_row_sums() {
        let m = icosphere(1, 1.0, [0.0; 3]);
        let k = cotangent_stiffness(&m).unwrap();
        let n = m.vertices.len();
        let mut ones_k = vec![0.0; n];
        k.mul(&vec![1.0; n], &mut ones_k);
        for v in ones_k {
            assert!(v.abs() < 1e-12);
        }
        // Symmetry: x^T K y == y^T K x for two fixed vectors.
        let x: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
        let (mut kx, mut ky) = (vec![0.0; n], vec![0.0; n]);
        k.mul(&x, &mut kx);
        k.mul(&y, &mut ky);
        let a: f64 = x.iter().zip(&ky).map(|(p, q)| p * q).sum();
        let b: f64 = y.iter().zip(&kx).map(|(p, q)| p * q).sum();
        assert!((a - b).abs() < 1e-10);
    }

    #[test]
    fn clamped_cotangent_is_finite_for_degenerate_corners() {
        // Collinear corner: sin is zero, so the cotangent is clamped instead of infinite.
        let c = cot_clamped([0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]);
        assert!(c.is_finite() && c.abs() <= COT_CLAMP);
        // Right angle at the origin gives cot 0 (dot product zero).
        assert!(cot_clamped([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).abs() < 1e-12);
    }

    #[test]
    fn icosphere_maps_to_unit_sphere_with_same_connectivity() {
        let input = icosphere(3, 2.0, [1.0, 0.0, 0.0]);
        let mesh = ManifoldMesh::new(input.clone()).unwrap();
        let out = spherical_map(&mesh).unwrap();
        assert_eq!(out.faces, input.faces);
        assert_eq!(out.vertices.len(), input.vertices.len());
        assert!(max_norm_error(&out) < 1e-9);
    }

    #[test]
    fn icosphere_distortion_is_small() {
        // The input is already spherical, so the map should barely move vertices.
        // Thresholds: every face keeps 90%-110% of its area, and no corner angle
        // changes by more than 0.1 rad (about 5.7 degrees).
        let input = icosphere(3, 1.0, [0.0; 3]);
        let out = spherical_map(&ManifoldMesh::new(input.clone()).unwrap()).unwrap();
        let d = distortion(&input, &out).unwrap();
        assert!(d.area_ratio_min >= 0.9, "min ratio {}", d.area_ratio_min);
        assert!(d.area_ratio_max <= 1.1, "max ratio {}", d.area_ratio_max);
        assert!(
            d.max_angle_deviation <= 0.1,
            "max dev {}",
            d.max_angle_deviation
        );
        assert!(
            d.mean_angle_deviation <= 0.02,
            "mean dev {}",
            d.mean_angle_deviation
        );
    }

    #[test]
    fn ellipsoid_blob_maps_to_sphere_without_folds() {
        let input = ellipsoid(3, 2.0, 1.0, 0.5);
        let out = spherical_map(&ManifoldMesh::new(input.clone()).unwrap()).unwrap();
        assert!(max_norm_error(&out) < 1e-9);
        // Outward normals on the sphere: every face normal points away from the origin.
        for t in &out.faces {
            let (a, b, c) = out.corners(t);
            let n = cross(sub(b, a), sub(c, a));
            let centre = scale(add(add(a, b), c), 1.0 / 3.0);
            assert!(dot(n, centre) > 0.0, "face {t:?} is folded");
        }
        let d = distortion(&input, &out).unwrap();
        assert!(d.area_ratio_min > 0.0);
    }

    #[test]
    fn rejects_open_torus_and_disconnected_inputs() {
        let mut open = icosphere(1, 1.0, [0.0; 3]);
        open.faces.pop();
        let open = ManifoldMesh::new(open).unwrap();
        assert!(matches!(spherical_map(&open), Err(Error::NotClosed { .. })));

        let torus = ManifoldMesh::new(torus(2.0, 0.5, 12, 8)).unwrap();
        assert!(matches!(
            spherical_map(&torus),
            Err(Error::NotGenusZero { euler: 0 })
        ));

        let a = icosphere(1, 1.0, [0.0; 3]);
        let b = icosphere(1, 1.0, [5.0, 0.0, 0.0]);
        let mut verts = a.vertices.clone();
        verts.extend(b.vertices.iter().copied());
        let offset = a.vertices.len() as u32;
        let mut faces = a.faces.clone();
        faces.extend(
            b.faces
                .iter()
                .map(|t| [t[0] + offset, t[1] + offset, t[2] + offset]),
        );
        let two = ManifoldMesh::new(TriMesh::new(verts, faces).unwrap()).unwrap();
        assert!(matches!(
            spherical_map(&two),
            Err(Error::NotConnected { components: 2 })
        ));
    }
}
