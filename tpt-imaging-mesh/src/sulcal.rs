//! Convex-hull sulcal depth and gyrification index.
//!
//! These are geometric proxies, not FreeSurfer's `sulc` or its gyrification
//! index. Sulcal depth is the distance from each vertex to the boundary of the
//! convex hull of the surface. Vertices on the hull (gyral crowns, and any convex
//! part of the surface) have depth zero, and vertices deep in a sulcus lie far
//! inside the hull. The gyrification index is the ratio of the surface area to
//! the hull area. Both are defined only for the vertices and faces supplied, so
//! the hull is taken over the vertex set of the mesh.

use crate::bvh::Bvh;
use crate::hull::convex_hull;
use crate::{cross, length, Error, Result, TriMesh};

/// Distance from each vertex of `mesh` to the boundary of the convex hull of its
/// vertices, indexed like `mesh.vertices`.
///
/// Hull vertices get zero. Non-finite vertices get `NaN`.
///
/// # Errors
///
/// Returns [`Error::Invalid`] if the mesh has no vertices, or if its finite
/// vertices are coplanar or collinear. Returns [`Error::IndexOutOfRange`] for a
/// face that refers to a missing vertex.
pub fn sulcal_depth(mesh: &TriMesh) -> Result<Vec<f64>> {
    check_faces(mesh)?;
    let hull = hull_mesh(mesh)?;
    let bvh = Bvh::new(&hull)?;
    Ok(mesh
        .vertices
        .iter()
        .map(|&v| {
            if v.iter().all(|c| c.is_finite()) {
                bvh.nearest_point(v).distance
            } else {
                f64::NAN
            }
        })
        .collect())
}

/// Ratio of the surface area of `mesh` to the area of the boundary of the convex
/// hull of its vertices. A convex surface gives 1.
///
/// # Errors
///
/// Returns the same errors as [`sulcal_depth`].
pub fn gyrification_index(mesh: &TriMesh) -> Result<f64> {
    check_faces(mesh)?;
    let hull = hull_mesh(mesh)?;
    let hull_area = area(&hull);
    if hull_area <= 0.0 {
        return Err(Error::Invalid("convex hull has zero area".into()));
    }
    Ok(area(mesh) / hull_area)
}

fn hull_mesh(mesh: &TriMesh) -> Result<TriMesh> {
    if mesh.vertices.is_empty() {
        return Err(Error::Invalid("surface has no vertices".into()));
    }
    Ok(TriMesh {
        vertices: mesh.vertices.clone(),
        faces: convex_hull(&mesh.vertices)?,
    })
}

fn check_faces(mesh: &TriMesh) -> Result<()> {
    let n = mesh.vertices.len() as u32;
    for (f, t) in mesh.faces.iter().enumerate() {
        for &v in t {
            if v >= n {
                return Err(Error::IndexOutOfRange { face: f, vertex: v });
            }
        }
    }
    Ok(())
}

/// Total area of the triangles of `mesh`. Triangles with non-finite corners are
/// skipped.
fn area(mesh: &TriMesh) -> f64 {
    mesh.faces
        .iter()
        .map(|t| {
            let (a, b, c) = (
                mesh.vertices[t[0] as usize],
                mesh.vertices[t[1] as usize],
                mesh.vertices[t[2] as usize],
            );
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let v = cross(ab, ac);
            let s = 0.5 * length(v);
            if s.is_finite() {
                s
            } else {
                0.0
            }
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::icosphere;

    #[test]
    fn hull_vertices_have_zero_depth() {
        let sphere = icosphere(2, 1.0, [0.0; 3]);
        let depth = sulcal_depth(&sphere).unwrap();
        assert_eq!(depth.len(), sphere.vertices.len());
        assert!(
            depth.iter().all(|&d| d < 1e-9),
            "max {:?}",
            depth.iter().fold(0.0f64, |a, &b| a.max(b))
        );
    }

    #[test]
    fn interior_vertex_has_positive_depth_bounded_by_radius() {
        // Adding the centre gives an interior vertex. The hull lies inside the
        // unit sphere and its facets are close to it, so the centre's distance to
        // the hull is a little under 1.
        let mut sphere = icosphere(2, 1.0, [0.0; 3]);
        sphere.vertices.push([0.0, 0.0, 0.0]);
        let depth = sulcal_depth(&sphere).unwrap();
        let centre = depth[depth.len() - 1];
        assert!(
            centre > 0.8 && centre <= 1.0 + 1e-9,
            "centre depth {centre}"
        );
        assert!(depth[..depth.len() - 1].iter().all(|&d| d < 1e-9));
    }

    #[test]
    fn pushed_in_vertex_is_deep_and_others_are_not() {
        // Move the top vertex halfway to the centre. It stays inside the hull of
        // the other vertices, so it becomes a sulcal point, and the rest stay on
        // the hull.
        let mut sphere = icosphere(2, 1.0, [0.0; 3]);
        let top = (0..sphere.vertices.len())
            .max_by(|&a, &b| sphere.vertices[a][2].total_cmp(&sphere.vertices[b][2]))
            .unwrap();
        for c in &mut sphere.vertices[top] {
            *c *= 0.5;
        }
        let depth = sulcal_depth(&sphere).unwrap();
        assert!(depth[top] > 0.2 && depth[top] < 0.8, "depth {}", depth[top]);
        let others = depth
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != top)
            .map(|(_, &d)| d)
            .fold(0.0f64, f64::max);
        assert!(others < 1e-9, "a hull vertex has depth {others}");
    }

    #[test]
    fn convex_surface_has_gyrification_one() {
        // The icosphere is its own convex hull, so the two areas are equal.
        let sphere = icosphere(3, 2.0, [0.0; 3]);
        let g = gyrification_index(&sphere).unwrap();
        assert!((g - 1.0).abs() < 1e-9, "gyrification {g}");
    }

    #[test]
    fn non_finite_vertex_gets_nan_depth() {
        let mut sphere = icosphere(2, 1.0, [0.0; 3]);
        sphere.vertices[0] = [f64::NAN, 0.0, 0.0];
        let depth = sulcal_depth(&sphere).unwrap();
        assert!(depth[0].is_nan());
        assert!(depth[1..].iter().all(|d| d.is_finite()));
    }

    #[test]
    fn empty_and_flat_inputs_are_rejected() {
        assert!(matches!(
            sulcal_depth(&TriMesh::default()),
            Err(Error::Invalid(_))
        ));
        let flat = TriMesh {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2], [0, 2, 3]],
        };
        assert!(matches!(sulcal_depth(&flat), Err(Error::Invalid(_))));
    }

    #[test]
    fn bad_face_index_is_rejected() {
        let mut sphere = icosphere(1, 1.0, [0.0; 3]);
        sphere.faces[0] = [0, 1, 999];
        assert!(matches!(
            sulcal_depth(&sphere),
            Err(Error::IndexOutOfRange { .. })
        ));
    }
}
