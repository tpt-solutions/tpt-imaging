//! Discrete curvature on triangle meshes.
//!
//! Gaussian curvature uses the angle defect, `2 pi - sum of angles`, divided
//! by the vertex's barycentric area (one third of each incident face). Mean
//! curvature uses the cotangent Laplacian with the same area. Both are exact
//! for flat surfaces (zero) and approximate elsewhere.
//!
//! Sign convention: a sphere has positive Gaussian and mean curvature, so the
//! mean curvature is `1 / r` for a sphere of radius `r`. The mesh normals
//! must point outward for the mean curvature sign to be correct.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::{cross, dot, length, sub, Point, TriMesh};

/// Angle at `apex` in the triangle `(apex, b, c)`, in radians.
fn angle(apex: Point, b: Point, c: Point) -> f64 {
    let u = sub(b, apex);
    let v = sub(c, apex);
    let denom = length(u) * length(v);
    if denom == 0.0 {
        return 0.0;
    }
    (dot(u, v) / denom).clamp(-1.0, 1.0).acos()
}

/// Cotangent of the angle at `apex` in the triangle `(apex, b, c)`.
fn cot(apex: Point, b: Point, c: Point) -> f64 {
    let u = sub(b, apex);
    let v = sub(c, apex);
    let s = length(cross(u, v));
    if s == 0.0 {
        0.0
    } else {
        dot(u, v) / s
    }
}

fn face_points(mesh: &TriMesh, f: &[u32; 3]) -> [Point; 3] {
    [
        mesh.vertices[f[0] as usize],
        mesh.vertices[f[1] as usize],
        mesh.vertices[f[2] as usize],
    ]
}

/// Barycentric area per vertex: one third of each incident face's area.
fn vertex_areas(mesh: &TriMesh) -> Vec<f64> {
    let mut area = vec![0.0; mesh.vertices.len()];
    for f in &mesh.faces {
        let p = face_points(mesh, f);
        let a = 0.5 * length(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        for &i in f {
            area[i as usize] += a / 3.0;
        }
    }
    area
}

/// Gaussian curvature at each vertex (angle defect over barycentric area).
///
/// Vertices with zero area get zero. On a closed mesh the sum of angle
/// defects is `2 pi chi`, where `chi` is the Euler characteristic.
///
/// ```
/// use tpt_imaging_mesh::{gaussian_curvature, TriMesh};
/// // Regular tetrahedron: every vertex has three 60-degree angles.
/// let mesh = TriMesh::new(
///     vec![[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// let k = gaussian_curvature(&mesh);
/// assert!(k.iter().all(|&v| v > 0.0));
/// ```
pub fn gaussian_curvature(mesh: &TriMesh) -> Vec<f64> {
    let n = mesh.vertices.len();
    let mut angle_sum = vec![0.0; n];
    for f in &mesh.faces {
        let p = face_points(mesh, f);
        for k in 0..3 {
            angle_sum[f[k] as usize] += angle(p[k], p[(k + 1) % 3], p[(k + 2) % 3]);
        }
    }
    let area = vertex_areas(mesh);
    (0..n)
        .map(|i| {
            if area[i] > 0.0 {
                (2.0 * PI - angle_sum[i]) / area[i]
            } else {
                0.0
            }
        })
        .collect()
}

/// Mean curvature at each vertex, from the cotangent Laplacian.
///
/// Uses `Lap(x_i) = (1 / 2A_i) sum_j (cot a_ij + cot b_ij)(x_j - x_i)` and
/// `H_i = -(Lap(x_i) . n_i) / 2`, where `n_i` is the vertex normal (outward
/// for a closed surface). Vertices with zero area get zero.
///
/// Limitation: cotangent weights are very sensitive to triangle shape. On a raw
/// marching-tetrahedra mesh the values are noisy (about +/- sqrt 2 on a sphere),
/// so smooth first with [`taubin_smooth`](crate::taubin_smooth). Smoothing moves
/// the estimates toward `1 / r`, but slowly.
///
/// ```
/// use tpt_imaging_core::phantom;
/// use tpt_imaging_mesh::{marching_tetrahedra, mean_curvature, taubin_smooth};
/// let img = phantom::sphere::<f64>(&[40, 40, 40], &[20.0, 20.0, 20.0], 12.0, 1.0).unwrap();
/// let mut mesh = marching_tetrahedra(&img, 0.5).unwrap();
/// taubin_smooth(&mut mesh, 60, 0.5, -0.53);
/// let mut h = mean_curvature(&mesh);
/// h.sort_by(f64::total_cmp);
/// let median = h[h.len() / 2];
/// // The true value is 1 / 12 = 0.083; the smoothed estimate is still converging.
/// assert!(median > 0.05 && median < 0.12);
/// ```
pub fn mean_curvature(mesh: &TriMesh) -> Vec<f64> {
    let n = mesh.vertices.len();
    // Cotangent weight of each undirected edge: the two faces sharing it add theirs.
    let mut weights: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for f in &mesh.faces {
        let p = face_points(mesh, f);
        for k in 0..3 {
            // Edge opposite corner k is (f[k+1], f[k+2]).
            let (i, j) = (f[(k + 1) % 3], f[(k + 2) % 3]);
            let w = cot(p[k], p[(k + 1) % 3], p[(k + 2) % 3]);
            let key = (i.min(j), i.max(j));
            *weights.entry(key).or_insert(0.0) += w;
        }
    }
    let mut lap = vec![[0.0f64; 3]; n];
    for (&(i, j), &w) in &weights {
        let (pi, pj) = (mesh.vertices[i as usize], mesh.vertices[j as usize]);
        let dij = sub(pj, pi);
        for k in 0..3 {
            lap[i as usize][k] += w * dij[k];
            lap[j as usize][k] -= w * dij[k];
        }
    }
    let area = vertex_areas(mesh);
    let normals = mesh.vertex_normals();
    (0..n)
        .map(|i| {
            if area[i] <= 0.0 {
                return 0.0;
            }
            let l = [
                lap[i][0] / (2.0 * area[i]),
                lap[i][1] / (2.0 * area[i]),
                lap[i][2] / (2.0 * area[i]),
            ];
            -dot(l, normals[i]) / 2.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn octahedron_gaussian_curvature_is_uniform() {
        // Each vertex: four equilateral faces, angle sum 4 pi / 3, defect 2 pi / 3.
        // Barycentric area per vertex is 4 sqrt(3) / 6, so K = pi / sqrt(3).
        let k = gaussian_curvature(&octahedron());
        let expected = PI / 3.0f64.sqrt();
        for v in k {
            assert!((v - expected).abs() < 1e-9, "{v}");
        }
    }

    #[test]
    fn octahedron_mean_curvature_is_positive_and_uniform() {
        let h = mean_curvature(&octahedron());
        let first = h[0];
        assert!(first > 0.0, "{first}");
        assert!(h.iter().all(|&v| (v - first).abs() < 1e-9));
    }

    #[test]
    fn flat_patch_has_zero_curvature_in_the_interior() {
        // A flat square split into two triangles: the two interior-ish vertices have
        // zero defect only when fully surrounded, so check the Laplacian sign instead.
        let mesh = TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap();
        let h = mean_curvature(&mesh);
        assert!(h.iter().all(|v| v.abs() < 1e-9), "{h:?}");
    }
}
