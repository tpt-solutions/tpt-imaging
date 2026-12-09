//! Isosurface extraction by marching cubes (Lorensen and Cline, 1987).
//!
//! Each voxel cube is classified into one of 256 cases by which corners are at
//! or above the threshold. The triangle table in [`mc_table`](crate) gives, for
//! each case, triangles whose vertices sit on cube edges.
//!
//! The table is generated, not typed by hand. For each case, the crossings on
//! each cube face are joined into segments, the segments form closed loops on
//! the cube boundary, and each loop is fan-triangulated. A face's segments
//! depend only on that face's corner signs (saddle faces always cut off each
//! inside corner separately). Neighbouring cubes therefore agree on every shared
//! face, and the surface is watertight in the grid interior. The generator and
//! its checks live in the tests of this module, and `mc_table.rs` is its
//! committed output.
//!
//! Orientation matches [`marching_tetrahedra`](crate::marching_tetrahedra):
//! normals point from the region `value >= iso` towards `value < iso`.

use tpt_imaging_core::{Affine, Image, Pixel};

use crate::mc_table::TRI_TABLE;
use crate::weld::{map_slabs, merge, Slab};
use crate::{Error, Point, Result, TriMesh};

/// Corner pairs of the 12 cube edges. Corner `i` sits at `(i & 1, (i >> 1) & 1, (i >> 2) & 1)`.
pub(crate) const EDGE_CORNERS: [(usize, usize); 12] = [
    (0, 1),
    (1, 3),
    (2, 3),
    (0, 2),
    (4, 5),
    (5, 7),
    (6, 7),
    (4, 6),
    (0, 4),
    (1, 5),
    (3, 7),
    (2, 6),
];

/// Extracts the surface where the image crosses `iso`, using the marching cubes table.
///
/// Vertices are in physical coordinates, using the image geometry. The image
/// must be 3-D with at least two voxels along each axis. Each grid edge that
/// crosses the threshold contributes one welded vertex, so the output is indexed.
///
/// ```
/// use tpt_imaging_core::{phantom, Image};
/// use tpt_imaging_mesh::{marching_cubes, ClosedMesh, ManifoldMesh};
/// let img: Image<f32> = phantom::sphere(&[12, 12, 12], &[6.0, 6.0, 6.0], 3.5, 1.0).unwrap();
/// let mesh = marching_cubes(&img, 0.5).unwrap();
/// assert!(ClosedMesh::new(ManifoldMesh::new(mesh).unwrap()).is_ok());
/// ```
pub fn marching_cubes<T: Pixel>(img: &Image<T>, iso: f64) -> Result<TriMesh> {
    marching_cubes_with(img, iso, cfg!(feature = "rayon"))
}

/// Marching cubes with the slab scheduling chosen by `parallel`.
///
/// Without the `rayon` feature `parallel` has no effect. Both settings give the same mesh.
fn marching_cubes_with<T: Pixel>(img: &Image<T>, iso: f64, parallel: bool) -> Result<TriMesh> {
    if img.rank() != 3 {
        return Err(Error::Invalid("marching cubes needs a 3-D image".into()));
    }
    let shape = img.shape();
    if shape.iter().any(|&n| n < 2) {
        return Err(Error::Invalid("each axis needs at least two voxels".into()));
    }
    let strides = img.strides();
    let values: Vec<f64> = img.data().iter().map(|v| v.to_f64()).collect();
    let to_physical = img.geometry().voxel_to_physical();

    let slab = |z: usize| -> Slab {
        let mut out = Slab::default();
        for y in 0..shape[1] - 1 {
            for x in 0..shape[0] - 1 {
                let corner_ids: [usize; 8] = std::array::from_fn(|i| {
                    let (dx, dy, dz) = (i & 1, (i >> 1) & 1, (i >> 2) & 1);
                    (x + dx) + strides[1] * (y + dy) + strides[2] * (z + dz)
                });
                let mut config = 0usize;
                for (i, &id) in corner_ids.iter().enumerate() {
                    if values[id] >= iso {
                        config |= 1 << i;
                    }
                }
                if config == 0 || config == 255 {
                    continue;
                }
                let corner = |i: usize| -> (usize, Point, f64) {
                    let (dx, dy, dz) = (i & 1, (i >> 1) & 1, (i >> 2) & 1);
                    let p = [(x + dx) as f64, (y + dy) as f64, (z + dz) as f64];
                    (corner_ids[i], p, values[corner_ids[i]])
                };
                for tri in TRI_TABLE[config] {
                    let mut idx = [0u32; 3];
                    for (k, &e) in tri.iter().enumerate() {
                        let (a, b) = EDGE_CORNERS[e as usize];
                        idx[k] = weld_edge(&mut out, corner(a), corner(b), iso, &to_physical);
                    }
                    out.push_face(idx);
                }
            }
        }
        out
    };
    let slabs = map_slabs(shape[2] - 1, parallel, slab);
    let (vertices, faces) = merge(slabs);
    TriMesh::new(vertices, faces)
}

/// Returns the slab-local vertex where the iso-surface crosses the grid edge between two corners.
///
/// The endpoints are ordered by global index, so every cube interpolates the
/// edge identically.
fn weld_edge(
    slab: &mut Slab,
    a: (usize, Point, f64),
    b: (usize, Point, f64),
    iso: f64,
    to_physical: &Affine,
) -> u32 {
    let (lo, hi) = if a.0 < b.0 { (a, b) } else { (b, a) };
    slab.vertex((lo.0, hi.0), || {
        let t = (iso - lo.2) / (hi.2 - lo.2);
        let p: Point = std::array::from_fn(|k| lo.1[k] + t * (hi.1[k] - lo.1[k]));
        let phys = to_physical.apply(&p);
        [phys[0], phys[1], phys[2]]
    })
}

/// Generator for the triangle table. Used by tests to check the committed table.
#[cfg(test)]
mod generator {
    use std::fmt::Write as _;

    use super::EDGE_CORNERS;
    use crate::{add, cross, dot, scale, sub, Point};

    /// One cube face: its four corners in cyclic order, and its axis and side.
    pub(super) struct Face {
        pub corners: [usize; 4],
        pub axis: usize,
        pub side: usize,
    }

    pub(super) fn faces() -> Vec<Face> {
        let mut out = Vec::new();
        for axis in 0..3 {
            for side in 0..2 {
                let (u, v) = match axis {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                let order = [(0, 0), (1, 0), (1, 1), (0, 1)];
                let corners = order.map(|(a, b)| {
                    let mut c = 0;
                    if side == 1 {
                        c |= 1 << axis;
                    }
                    if a == 1 {
                        c |= 1 << u;
                    }
                    if b == 1 {
                        c |= 1 << v;
                    }
                    c
                });
                out.push(Face {
                    corners,
                    axis,
                    side,
                });
            }
        }
        out
    }

    pub(super) fn corner_pos(c: usize) -> Point {
        [(c & 1) as f64, ((c >> 1) & 1) as f64, ((c >> 2) & 1) as f64]
    }

    pub(super) fn edge_mid(e: usize) -> Point {
        let (a, b) = EDGE_CORNERS[e];
        scale(add(corner_pos(a), corner_pos(b)), 0.5)
    }

    pub(super) fn edge_between(a: usize, b: usize) -> usize {
        EDGE_CORNERS
            .iter()
            .position(|&(x, y)| (x, y) == (a, b) || (x, y) == (b, a))
            .expect("cube corners adjacent on a face share an edge")
    }

    /// A crossing segment on one face, joining two cube-edge crossings. `corner`
    /// is an inside corner that the segment separates from the outside.
    #[derive(Clone, Copy)]
    struct Seg {
        a: usize,
        b: usize,
        face: usize,
        corner: usize,
    }

    /// The inside region of a face lies to the right of a directed cut-surface
    /// edge, seen from the cube's outward normal.
    fn right_side_ok(faces: &[Face], s: Seg, from: usize, to: usize) -> bool {
        let f = &faces[s.face];
        let mut normal = [0.0; 3];
        normal[f.axis] = if f.side == 1 { 1.0 } else { -1.0 };
        let mid = scale(add(edge_mid(from), edge_mid(to)), 0.5);
        let d = sub(edge_mid(to), edge_mid(from));
        let right = cross(d, normal);
        dot(sub(corner_pos(s.corner), mid), right) > 0.0
    }

    /// Triangles for one configuration, as cube-edge triples with normals pointing outward.
    pub(super) fn case_triangles(config: usize) -> Vec<[u8; 3]> {
        let inside = |c: usize| (config >> c) & 1 == 1;
        let faces = faces();
        let mut segs: Vec<Seg> = Vec::new();
        for (fi, f) in faces.iter().enumerate() {
            let cyc = f.corners;
            let e: [usize; 4] = std::array::from_fn(|i| edge_between(cyc[i], cyc[(i + 1) % 4]));
            let cross_at: Vec<usize> = (0..4)
                .filter(|&i| inside(cyc[i]) != inside(cyc[(i + 1) % 4]))
                .collect();
            match cross_at.len() {
                0 => {}
                2 => {
                    let corner = *cyc.iter().find(|&&c| inside(c)).expect("sign change");
                    segs.push(Seg {
                        a: e[cross_at[0]],
                        b: e[cross_at[1]],
                        face: fi,
                        corner,
                    });
                }
                4 => {
                    for k in 0..4 {
                        if inside(cyc[k]) {
                            segs.push(Seg {
                                a: e[(k + 3) % 4],
                                b: e[k],
                                face: fi,
                                corner: cyc[k],
                            });
                        }
                    }
                }
                n => panic!("face with {n} sign changes"),
            }
        }

        let mut at: Vec<Vec<usize>> = vec![Vec::new(); 12];
        for (i, s) in segs.iter().enumerate() {
            at[s.a].push(i);
            at[s.b].push(i);
        }
        for (e, list) in at.iter().enumerate() {
            assert!(
                list.is_empty() || list.len() == 2,
                "edge {e} has {} segments",
                list.len()
            );
        }

        let mut used = vec![false; segs.len()];
        let mut out = Vec::new();
        for s0 in 0..segs.len() {
            if used[s0] {
                continue;
            }
            // Walk the loop, recording each directed segment as (segment, from, to).
            let mut nodes = vec![segs[s0].a];
            let mut walk: Vec<(Seg, usize, usize)> = Vec::new();
            let mut cur = s0;
            let mut from = segs[s0].a;
            loop {
                used[cur] = true;
                let s = segs[cur];
                let to = if s.a == from { s.b } else { s.a };
                walk.push((s, from, to));
                if to == nodes[0] {
                    break;
                }
                nodes.push(to);
                from = to;
                cur = *at[to]
                    .iter()
                    .find(|&&x| x != cur)
                    .expect("two segments per node");
            }
            let forward_ok = walk.iter().all(|&(s, f, t)| right_side_ok(&faces, s, f, t));
            if !forward_ok {
                let reversed_ok = walk.iter().all(|&(s, f, t)| right_side_ok(&faces, s, t, f));
                assert!(
                    reversed_ok,
                    "loop orientation is inconsistent for config {config}"
                );
                nodes.reverse();
            }
            for k in 1..nodes.len() - 1 {
                out.push([nodes[0] as u8, nodes[k] as u8, nodes[k + 1] as u8]);
            }
        }
        out
    }

    /// Renders the table as Rust source for `mc_table.rs`.
    pub(super) fn render() -> String {
        let mut s = String::new();
        s.push_str(
            "//! Marching cubes triangle table, generated by the generator in\n\
             //! `marching_cubes.rs` (test-only `generator::render`). Do not edit by hand.\n\
             //!\n\
             //! Entry `c` lists triangles for the case where corner `i` is inside iff bit `i`\n\
             //! of `c` is set. Each triangle is three cube-edge indices in the order of\n\
             //! `EDGE_CORNERS`. Normals point from inside towards outside.\n\n\
             pub(crate) const TRI_TABLE: [&[[u8; 3]]; 256] = [\n",
        );
        for c in 0..256 {
            let tris: Vec<String> = case_triangles(c)
                .iter()
                .map(|t| format!("[{}, {}, {}]", t[0], t[1], t[2]))
                .collect();
            writeln!(s, "    &[{}],", tris.join(", ")).expect("writing to a String cannot fail");
        }
        s.push_str("];\n");
        s
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless)]
mod tests {
    use super::generator::{case_triangles, corner_pos, faces, render};
    use super::*;
    use crate::{add, cross, dot, scale, sub, ClosedMesh, Genus0Mesh, ManifoldMesh};
    use std::collections::HashMap;
    use std::collections::HashSet;
    use tpt_imaging_core::{phantom, Geometry};

    /// Deterministic generator for test fields.
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The slab schedule must not change the output: vertex order and faces match exactly.
    #[test]
    fn parallel_schedule_matches_serial_on_64_cubed_sphere() {
        let img: Image<f32> =
            phantom::sphere(&[64, 64, 64], &[31.5, 31.5, 31.5], 20.0, 1.0).unwrap();
        let serial = marching_cubes_with(&img, 0.5, false).unwrap();
        let parallel = marching_cubes_with(&img, 0.5, true).unwrap();
        assert_ne!(serial.faces.len(), 0);
        assert_eq!(serial.vertices, parallel.vertices);
        assert_eq!(serial.faces, parallel.faces);
        assert_eq!(marching_cubes(&img, 0.5).unwrap(), serial);
    }

    #[test]
    fn committed_table_matches_generator() {
        for c in 0..256 {
            let committed: Vec<[u8; 3]> = TRI_TABLE[c].to_vec();
            assert_eq!(committed, case_triangles(c), "case {c}");
        }
        assert!(render().contains("pub(crate) const TRI_TABLE"));
    }

    #[test]
    fn every_case_is_a_consistent_cut() {
        for c in 0..256usize {
            let tris = TRI_TABLE[c];
            let mut directed: HashSet<(u8, u8)> = HashSet::new();
            let mut count: HashMap<(u8, u8), usize> = HashMap::new();
            for t in tris {
                assert!(t[0] != t[1] && t[1] != t[2] && t[0] != t[2], "case {c}");
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    assert!(directed.insert((a, b)), "case {c}: directed edge repeated");
                    let key = if a < b { (a, b) } else { (b, a) };
                    *count.entry(key).or_insert(0) += 1;
                }
            }
            for (&(a, b), &n) in &count {
                assert!(n <= 2, "case {c}: edge used {n} times");
                if n == 2 {
                    assert!(directed.contains(&(a, b)) && directed.contains(&(b, a)));
                } else {
                    // A boundary edge must lie on a cube face, and the inside corners of
                    // that face must be on the right of the directed edge.
                    let face = faces().into_iter().find(|f| {
                        let on = |e: u8| {
                            let (p, q) = EDGE_CORNERS[e as usize];
                            [p, q].iter().all(|&corner| {
                                let bit = usize::from(f.side == 1);
                                (corner >> f.axis) & 1 == bit
                            })
                        };
                        on(a) && on(b)
                    });
                    let face = face.unwrap_or_else(|| panic!("case {c}: boundary edge off faces"));
                    let (u, v) = if directed.contains(&(a, b)) {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    let mut normal = [0.0; 3];
                    normal[face.axis] = if face.side == 1 { 1.0 } else { -1.0 };
                    let mid_of = |e: u8| {
                        let (p, q) = EDGE_CORNERS[e as usize];
                        scale(add(corner_pos(p), corner_pos(q)), 0.5)
                    };
                    let mid = scale(add(mid_of(u), mid_of(v)), 0.5);
                    let d = sub(mid_of(v), mid_of(u));
                    let right = cross(d, normal);
                    // On a saddle face the two inside corners lie on opposite sides of the
                    // cut, and each segment cuts off its nearest inside corner.
                    let nearest = face
                        .corners
                        .iter()
                        .copied()
                        .filter(|&corner| (c >> corner) & 1 == 1)
                        .min_by(|&p, &q| {
                            let dp = dot(sub(corner_pos(p), mid), sub(corner_pos(p), mid));
                            let dq = dot(sub(corner_pos(q), mid), sub(corner_pos(q), mid));
                            dp.total_cmp(&dq)
                        })
                        .expect("a boundary edge needs an inside corner on its face");
                    let ok = dot(sub(corner_pos(nearest), mid), right) > 0.0;
                    assert!(
                        ok,
                        "case {c}: nearest inside corner {nearest} on wrong side"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_and_full_cubes_have_no_triangles() {
        assert_eq!(TRI_TABLE[0], &[] as &[[u8; 3]]);
        assert_eq!(TRI_TABLE[255], &[] as &[[u8; 3]]);
    }

    #[test]
    fn single_corner_case_is_one_triangle_around_the_corner() {
        let tris = TRI_TABLE[1];
        assert_eq!(tris.len(), 1);
        let mut edges = tris[0].to_vec();
        edges.sort_unstable();
        // Corner 0 touches cube edges 0 (0-1), 3 (0-2) and 8 (0-4).
        assert_eq!(edges, vec![0, 3, 8]);
    }

    #[test]
    fn sphere_surface_is_closed_genus_zero_and_outward() {
        let r = 6.0;
        let img: Image<f32> = phantom::sphere(&[20, 20, 20], &[10.0, 10.0, 10.0], r, 1.0).unwrap();
        let mesh = marching_cubes(&img, 0.5).unwrap();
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
        assert_eq!(genus0.topology().euler, 2);
    }

    #[test]
    fn agrees_with_marching_tetrahedra_on_volume() {
        let img: Image<f32> =
            phantom::sphere(&[24, 24, 24], &[12.0, 12.0, 12.0], 7.0, 1.0).unwrap();
        let mc = marching_cubes(&img, 0.5).unwrap();
        let mt = crate::marching_tetrahedra(&img, 0.5).unwrap();
        let (a, b) = (mc.signed_volume(), mt.signed_volume());
        assert!((a - b).abs() / b.abs() < 0.05, "mc {a} vs mt {b}");
    }

    #[test]
    fn random_smooth_blob_is_closed_and_manifold() {
        // Sum of Gaussians at deterministic positions, well inside the grid so the
        // surface does not touch the image border.
        let shape = [30usize, 30, 30];
        let mut seed = 42u64;
        let blobs: Vec<([f64; 3], f64)> = (0..6)
            .map(|_| {
                let c = [
                    9.0 + 12.0 * lcg(&mut seed),
                    9.0 + 12.0 * lcg(&mut seed),
                    9.0 + 12.0 * lcg(&mut seed),
                ];
                (c, 2.5 + 2.0 * lcg(&mut seed))
            })
            .collect();
        let mut data = Vec::with_capacity(shape.iter().product());
        for z in 0..shape[2] {
            for y in 0..shape[1] {
                for x in 0..shape[0] {
                    let p = [x as f64, y as f64, z as f64];
                    let v: f64 = blobs
                        .iter()
                        .map(|(c, s)| {
                            let d2: f64 = (0..3).map(|k| (p[k] - c[k]).powi(2)).sum();
                            (-d2 / (2.0 * s * s)).exp()
                        })
                        .sum();
                    data.push(v as f32);
                }
            }
        }
        let img = Image::from_vec(&shape, data).unwrap();
        let mesh = marching_cubes(&img, 0.5).unwrap();
        assert_ne!(mesh.faces, Vec::<[u32; 3]>::new());
        let manifold = ManifoldMesh::new(mesh).expect("no non-manifold or inconsistent edges");
        ClosedMesh::new(manifold).expect("watertight");
    }

    #[test]
    fn output_vertices_lie_on_the_isosurface() {
        // Linear interpolation along each crossed grid edge must reproduce the threshold.
        let shape = [8usize, 8, 8];
        let mut seed = 7u64;
        let data: Vec<f32> = (0..512).map(|_| lcg(&mut seed) as f32).collect();
        let img = Image::from_vec(&shape, data.clone()).unwrap();
        let iso = 0.5;
        let mesh = marching_cubes(&img, iso).unwrap();
        assert_ne!(mesh.faces, Vec::<[u32; 3]>::new());
        let value = |x: usize, y: usize, z: usize| f64::from(data[x + 8 * y + 64 * z]);
        for p in &mesh.vertices {
            // Default geometry is identity, so physical equals voxel coordinates.
            let c: Vec<f64> = p.to_vec();
            let fractional: Vec<usize> = (0..3)
                .filter(|&k| (c[k] - c[k].round()).abs() > 1e-9)
                .collect();
            assert_eq!(fractional.len(), 1, "vertex {p:?} is not on a grid edge");
            let k = fractional[0];
            let mut lo = [
                c[0].floor() as usize,
                c[1].floor() as usize,
                c[2].floor() as usize,
            ];
            let mut hi = lo;
            lo[k] = c[k].floor() as usize;
            hi[k] = lo[k] + 1;
            let t = c[k] - lo[k] as f64;
            let v = (1.0 - t) * value(lo[0], lo[1], lo[2]) + t * value(hi[0], hi[1], hi[2]);
            assert!((v - iso).abs() < 1e-9, "interpolated {v} at {p:?}");
        }
    }

    #[test]
    fn uses_physical_spacing() {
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
        let mesh = marching_cubes(&img, 0.5).unwrap();
        let max_x = mesh.vertices.iter().map(|p| p[0]).fold(f64::MIN, f64::max);
        assert!((max_x - 25.0).abs() < 1e-9, "max x {max_x}");
    }

    #[test]
    fn rejects_non_3d_input() {
        let img = Image::new(&[4, 4], 0u8).unwrap();
        assert!(marching_cubes(&img, 0.5).is_err());
    }

    /// Regenerates `mc_table.rs`. Run with `TPT_MC_TABLE_OUT=<path>` and `--ignored`.
    #[test]
    #[ignore = "regenerates mc_table.rs; run with TPT_MC_TABLE_OUT set"]
    fn write_mc_table() {
        let path = std::env::var("TPT_MC_TABLE_OUT").expect("set TPT_MC_TABLE_OUT");
        std::fs::write(path, render()).unwrap();
    }
}
