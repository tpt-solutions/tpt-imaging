//! Mesh generators shared by the unit tests of several modules.

use std::collections::HashMap;

use crate::{Point, TriMesh};

/// Icosahedron inscribed in the unit sphere, with outward winding.
fn icosahedron() -> TriMesh {
    let phi = f64::midpoint(1.0, 5f64.sqrt());
    let raw = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let vertices = raw
        .iter()
        .map(|p| {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            [p[0] / l, p[1] / l, p[2] / l]
        })
        .collect();
    let faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    orient_outward(TriMesh::new(vertices, faces).unwrap())
}

/// Flips the winding if the signed volume is negative.
fn orient_outward(mut mesh: TriMesh) -> TriMesh {
    if mesh.signed_volume() < 0.0 {
        mesh.flip();
    }
    mesh
}

/// Geodesic sphere: the icosahedron subdivided `level` times by edge midpoints,
/// scaled to `radius` and translated to `centre`.
pub(crate) fn icosphere(level: u32, radius: f64, centre: Point) -> TriMesh {
    let mut mesh = icosahedron();
    for _ in 0..level {
        let mut midpoints: HashMap<(u32, u32), u32> = HashMap::new();
        let mut faces = Vec::with_capacity(4 * mesh.faces.len());
        for t in &mesh.faces {
            let mut mid = |a: u32, b: u32, verts: &mut Vec<Point>| -> u32 {
                let key = (a.min(b), a.max(b));
                *midpoints.entry(key).or_insert_with(|| {
                    let (p, q) = (verts[a as usize], verts[b as usize]);
                    let m = [
                        f64::midpoint(p[0], q[0]),
                        f64::midpoint(p[1], q[1]),
                        f64::midpoint(p[2], q[2]),
                    ];
                    let l = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
                    verts.push([m[0] / l, m[1] / l, m[2] / l]);
                    (verts.len() - 1) as u32
                })
            };
            let ab = mid(t[0], t[1], &mut mesh.vertices);
            let bc = mid(t[1], t[2], &mut mesh.vertices);
            let ca = mid(t[2], t[0], &mut mesh.vertices);
            faces.push([t[0], ab, ca]);
            faces.push([ab, t[1], bc]);
            faces.push([ca, bc, t[2]]);
            faces.push([ab, bc, ca]);
        }
        mesh.faces = faces;
    }
    for p in &mut mesh.vertices {
        *p = [
            centre[0] + radius * p[0],
            centre[1] + radius * p[1],
            centre[2] + radius * p[2],
        ];
    }
    orient_outward(mesh)
}

/// Icosphere stretched along the three axes by `(a, b, c)`.
pub(crate) fn ellipsoid(level: u32, a: f64, b: f64, c: f64) -> TriMesh {
    let mut mesh = icosphere(level, 1.0, [0.0; 3]);
    for p in &mut mesh.vertices {
        *p = [p[0] * a, p[1] * b, p[2] * c];
    }
    mesh
}

/// Torus around the z axis with `nu` segments around and `nv` around the tube.
pub(crate) fn torus(major: f64, minor: f64, nu: usize, nv: usize) -> TriMesh {
    let idx = |i: usize, j: usize| (((i % nu) * nv) + (j % nv)) as u32;
    let mut vertices = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let u = std::f64::consts::TAU * i as f64 / nu as f64;
            let v = std::f64::consts::TAU * j as f64 / nv as f64;
            let r = major + minor * v.cos();
            vertices.push([r * u.cos(), r * u.sin(), minor * v.sin()]);
        }
    }
    let mut faces = Vec::with_capacity(2 * nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            faces.push([a, c, b]);
            faces.push([a, d, c]);
        }
    }
    orient_outward(TriMesh::new(vertices, faces).unwrap())
}
