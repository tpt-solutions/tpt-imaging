//! Mesh smoothing: Laplacian (umbrella) and Taubin (volume-preserving) filters.

use std::collections::HashSet;

use crate::{add, scale, sub, Point, TriMesh};

/// Vertex adjacency built from the unique edges of the mesh.
fn neighbours(mesh: &TriMesh) -> Vec<Vec<u32>> {
    let mut seen: HashSet<(u32, u32)> = HashSet::new();
    let mut adj = vec![Vec::new(); mesh.vertices.len()];
    for t in &mesh.faces {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            if seen.insert(key) {
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
    }
    adj
}

/// One step of umbrella smoothing: each vertex moves `lambda` of the way to its neighbour mean.
fn step(mesh: &mut TriMesh, adj: &[Vec<u32>], lambda: f64) {
    let old: Vec<Point> = mesh.vertices.clone();
    for (i, nbrs) in adj.iter().enumerate() {
        if nbrs.is_empty() {
            continue;
        }
        let mean = scale(
            nbrs.iter()
                .fold([0.0; 3], |acc, &j| add(acc, old[j as usize])),
            1.0 / nbrs.len() as f64,
        );
        mesh.vertices[i] = add(old[i], scale(sub(mean, old[i]), lambda));
    }
}

/// Laplacian smoothing for `iterations` steps with factor `lambda` in `(0, 1]`.
///
/// This shrinks the surface, so for volume-sensitive work use [`taubin_smooth`].
pub fn laplacian_smooth(mesh: &mut TriMesh, iterations: usize, lambda: f64) {
    let adj = neighbours(mesh);
    for _ in 0..iterations {
        step(mesh, &adj, lambda);
    }
}

/// Taubin smoothing: alternate a shrinking step (`lambda`) and an inflating step (`mu`).
///
/// Typical values are `lambda = 0.5` and `mu = -0.53` (`mu < -lambda`). Each
/// iteration removes high-frequency noise without the net shrinkage of plain Laplacian smoothing.
pub fn taubin_smooth(mesh: &mut TriMesh, iterations: usize, lambda: f64, mu: f64) {
    let adj = neighbours(mesh);
    for _ in 0..iterations {
        step(mesh, &adj, lambda);
        step(mesh, &adj, mu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bumpy_sphere() -> TriMesh {
        // Octahedron with one vertex pushed outwards to create a spike.
        let mut m = TriMesh::new(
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
        .unwrap();
        m.vertices[0] = [2.0, 0.0, 0.0];
        m
    }

    #[test]
    fn laplacian_reduces_spike_height() {
        let mut m = bumpy_sphere();
        laplacian_smooth(&mut m, 5, 0.5);
        assert!(m.vertices[0][0] < 2.0);
    }

    #[test]
    fn taubin_keeps_volume_closer_than_laplacian() {
        let base = bumpy_sphere();
        let mut lap = base.clone();
        laplacian_smooth(&mut lap, 20, 0.5);
        let mut tau = base.clone();
        taubin_smooth(&mut tau, 20, 0.5, -0.53);
        let v0 = base.signed_volume();
        assert!((tau.signed_volume() - v0).abs() < (lap.signed_volume() - v0).abs());
    }
}
