//! Isosurface extraction by marching tetrahedra.
//!
//! Each voxel cube is split into six tetrahedra that all share the cube's main
//! diagonal. This split is the same for every cube, so neighbouring cubes agree
//! on every shared face and the surface is watertight wherever the field
//! crosses the threshold inside the grid. Vertices on grid edges are welded, so
//! the output is an indexed mesh.
//!
//! Orientation: normals point from the region `value >= iso` towards the region
//! `value < iso`. For a bright object on a dark background, the normals point
//! outward.
//!
//! Unlike Marching Cubes, this needs no 256-entry lookup table. It can produce
//! more triangles, and it does not yet have topology-preserving variants.

use tpt_imaging_core::{Image, Pixel};

use crate::weld::{map_slabs, merge, Slab};
use crate::{add, cross, dot, scale, sub, Error, Point, Result, TriMesh};

/// Tetrahedra of the Kuhn split of a cube. Corner `i` sits at
/// `(i & 1, (i >> 1) & 1, (i >> 2) & 1)`, and every tetrahedron contains corners 0 and 7.
const TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

/// Extracts the surface where the image crosses `iso`.
///
/// Vertices are in physical coordinates, using the image geometry. The image
/// must be 3-D with at least two voxels along each axis.
///
/// ```
/// use tpt_imaging_core::{phantom, Image};
/// use tpt_imaging_mesh::{marching_tetrahedra, ManifoldMesh};
/// let img: Image<f32> = phantom::sphere(&[12, 12, 12], &[6.0, 6.0, 6.0], 3.5, 1.0).unwrap();
/// let mesh = marching_tetrahedra(&img, 0.5).unwrap();
/// assert!(ManifoldMesh::new(mesh).is_ok());
/// ```
pub fn marching_tetrahedra<T: Pixel>(img: &Image<T>, iso: f64) -> Result<TriMesh> {
    marching_tetrahedra_with(img, iso, cfg!(feature = "rayon"))
}

/// Marching tetrahedra with the slab scheduling chosen by `parallel`.
///
/// Without the `rayon` feature `parallel` has no effect. Both settings give the same mesh.
fn marching_tetrahedra_with<T: Pixel>(img: &Image<T>, iso: f64, parallel: bool) -> Result<TriMesh> {
    if img.rank() != 3 {
        return Err(Error::Invalid(
            "marching tetrahedra needs a 3-D image".into(),
        ));
    }
    let shape = img.shape();
    if shape.iter().any(|&n| n < 2) {
        return Err(Error::Invalid("each axis needs at least two voxels".into()));
    }
    let strides = img.strides();
    let values: Vec<f64> = img.data().iter().map(|v| v.to_f64()).collect();
    let to_physical = img.geometry().voxel_to_physical();
    let voxel = |lin: usize| -> Point {
        [
            (lin % shape[0]) as f64,
            ((lin / strides[1]) % shape[1]) as f64,
            (lin / strides[2]) as f64,
        ]
    };

    let slab = |z: usize| -> Slab {
        let mut out = Slab::default();
        for y in 0..shape[1] - 1 {
            for x in 0..shape[0] - 1 {
                let corner: [usize; 8] = std::array::from_fn(|i| {
                    let (dx, dy, dz) = (i & 1, (i >> 1) & 1, (i >> 2) & 1);
                    (x + dx) + strides[1] * (y + dy) + strides[2] * (z + dz)
                });
                for tet in TETS {
                    let ids = tet.map(|c| corner[c]);
                    let vals = ids.map(|i| values[i]);
                    let pos = ids.map(voxel);
                    let inside = vals.map(|v| v >= iso);
                    let n_in = inside.iter().filter(|&&b| b).count();
                    if n_in == 0 || n_in == 4 {
                        continue;
                    }
                    for tri in triangles_for(inside) {
                        let mut idx = [0u32; 3];
                        for (k, &(a, b)) in tri.iter().enumerate() {
                            idx[k] = weld_edge(
                                &mut out,
                                (ids[a], ids[b]),
                                (pos[a], pos[b]),
                                (vals[a], vals[b]),
                                iso,
                                &to_physical,
                            );
                        }
                        let corners = idx.map(|v| out.point(v));
                        orient(&mut idx, inside, &pos, &to_physical, corners);
                        out.push_face(idx);
                    }
                }
            }
        }
        out
    };
    let slabs = map_slabs(shape[2] - 1, parallel, slab);
    let (vertices, faces) = merge(slabs);
    TriMesh::new(vertices, faces)
}

/// Local edges of the triangles that cover one tetrahedron's crossing.
fn triangles_for(inside: [bool; 4]) -> Vec<[(usize, usize); 3]> {
    let ins: Vec<usize> = (0..4).filter(|&i| inside[i]).collect();
    let outs: Vec<usize> = (0..4).filter(|&i| !inside[i]).collect();
    match ins.len() {
        1 => {
            let a = ins[0];
            vec![[(a, outs[0]), (a, outs[1]), (a, outs[2])]]
        }
        3 => {
            let a = outs[0];
            vec![[(a, ins[0]), (a, ins[1]), (a, ins[2])]]
        }
        2 => {
            let (p, q) = (ins[0], ins[1]);
            let (r, s) = (outs[0], outs[1]);
            vec![[(p, r), (p, s), (q, s)], [(p, r), (q, s), (q, r)]]
        }
        _ => Vec::new(),
    }
}

/// Returns the slab-local vertex on the grid edge between two corners, creating it on first use.
fn weld_edge(
    slab: &mut Slab,
    ids: (usize, usize),
    pos: (Point, Point),
    vals: (f64, f64),
    iso: f64,
    to_physical: &tpt_imaging_core::Affine,
) -> u32 {
    let key = if ids.0 < ids.1 {
        (ids.0, ids.1)
    } else {
        (ids.1, ids.0)
    };
    slab.vertex(key, || {
        let t = (iso - vals.0) / (vals.1 - vals.0);
        let p = add(pos.0, scale(sub(pos.1, pos.0), t));
        let phys = to_physical.apply(&p);
        [phys[0], phys[1], phys[2]]
    })
}

/// Flips the triangle so its normal points from the inside region to the outside region.
fn orient(
    idx: &mut [u32; 3],
    inside: [bool; 4],
    pos: &[Point; 4],
    to_physical: &tpt_imaging_core::Affine,
    [a, b, c]: [Point; 3],
) {
    let normal = cross(sub(b, a), sub(c, a));

    let centroid = |want: bool| {
        let sel: Vec<Point> = (0..4)
            .filter(|&i| inside[i] == want)
            .map(|i| pos[i])
            .collect();
        let mean = sel.iter().fold([0.0; 3], |acc, p| add(acc, *p));
        let mean = scale(mean, 1.0 / sel.len() as f64);
        let phys = to_physical.apply(&mean);
        [phys[0], phys[1], phys[2]]
    };
    let inside_c = centroid(true);
    let outside_c = centroid(false);
    if dot(normal, sub(outside_c, inside_c)) < 0.0 {
        idx.swap(1, 2);
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless)]
mod tests {
    use super::*;
    use crate::{ClosedMesh, Genus0Mesh, ManifoldMesh};
    use tpt_imaging_core::{phantom, Geometry};

    /// The slab schedule must not change the output: vertex order and faces match exactly.
    #[test]
    fn parallel_schedule_matches_serial_on_64_cubed_sphere() {
        let img: Image<f32> =
            phantom::sphere(&[64, 64, 64], &[31.5, 31.5, 31.5], 20.0, 1.0).unwrap();
        let serial = marching_tetrahedra_with(&img, 0.5, false).unwrap();
        let parallel = marching_tetrahedra_with(&img, 0.5, true).unwrap();
        assert_ne!(serial.faces.len(), 0);
        assert_eq!(serial.vertices, parallel.vertices);
        assert_eq!(serial.faces, parallel.faces);
    }

    #[test]
    fn sphere_surface_is_closed_genus_zero_and_outward() {
        let r = 6.0;
        let img: Image<f32> = phantom::sphere(&[20, 20, 20], &[10.0, 10.0, 10.0], r, 1.0).unwrap();
        let mesh = marching_tetrahedra(&img, 0.5).unwrap();
        let manifold = ManifoldMesh::new(mesh).expect("orientable and manifold");
        let closed = ClosedMesh::new(manifold).expect("closed");
        let genus0 = Genus0Mesh::new(closed).expect("genus zero");
        let vol = genus0.signed_volume();
        let analytic = 4.0 / 3.0 * core::f64::consts::PI * libm::pow(r, 3.0);
        assert!(vol > 0.0, "normals must point outward");
        assert!(
            (vol - analytic).abs() / analytic < 0.1,
            "volume {vol} vs {analytic}"
        );
    }

    #[test]
    fn surface_uses_physical_spacing() {
        let mut img: Image<f32> =
            phantom::sphere(&[16, 16, 16], &[8.0, 8.0, 8.0], 4.0, 1.0).unwrap();
        img.set_geometry(
            Geometry::new(
                vec![2.0, 2.0, 2.0],
                vec![0.0; 3],
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
        let mesh = marching_tetrahedra(&img, 0.5).unwrap();
        let max_x = mesh.vertices.iter().map(|p| p[0]).fold(f64::MIN, f64::max);
        // Centre at voxel 8 (16 mm). Voxel 12 is inside and voxel 13 outside, so the
        // 0.5 iso-surface sits midway at voxel 12.5, which is 25 mm at 2 mm spacing.
        assert!((max_x - 25.0).abs() < 1e-9, "max x {max_x}");
    }

    #[test]
    fn rejects_non_3d_input() {
        let img = Image::new(&[4, 4], 0u8).unwrap();
        assert!(marching_tetrahedra(&img, 0.5).is_err());
    }
}
