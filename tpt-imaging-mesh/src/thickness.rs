//! Cortical thickness between a white surface and a pial surface.
//!
//! Thickness is an **unsigned nearest-surface distance**: for a white vertex `w`,
//! the value is the Euclidean distance from `w` to the closest point on the pial
//! triangles, found with [`Bvh::nearest_point`]. It is not the Fischl and Dale
//! (2000) streamline thickness, which integrates along normal-direction
//! streamlines between the two surfaces. The streamline method is not implemented.
//!
//! The white surface normal is not used. The unsigned distance does not depend on
//! face orientation, so inconsistent winding does not matter, and it needs no
//! offset along normals. The cost is that the nearest pial point can lie on a
//! neighbouring fold, so the estimate can be smaller than the streamline
//! thickness in deep sulci.
//!
//! Two estimates are available through [`ThicknessMode`]:
//!
//! - [`ThicknessMode::WhiteToPial`] (default): every white vertex gets the distance
//!   to the pial surface. This is the definition in the phase-5 scope, and every
//!   white vertex has a value.
//! - [`ThicknessMode::Symmetric`]: the white-to-pial value is averaged with the mean
//!   of the pial-to-white distances of the pial vertices paired with it. A pial
//!   vertex is paired with white vertex `w` when its nearest white triangle has `w`
//!   as a corner. White vertices with no pairing keep the one-way value.
//!
//! Only triangles are accepted, because [`TriMesh`] faces are triples. Faces that
//! reference a missing vertex or repeat a vertex are rejected. Faces that touch a
//! non-finite coordinate are ignored, and a white vertex with a non-finite
//! coordinate gets no value. Both count toward [`Thickness::invalid`].

use crate::bvh::Bvh;
use crate::{Error, Point, Result, TriMesh};

/// How per-vertex thickness is estimated.
///
/// # Example
/// ```
/// use tpt_imaging_mesh::ThicknessMode;
/// assert_eq!(ThicknessMode::default(), ThicknessMode::WhiteToPial);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ThicknessMode {
    /// Distance from each white vertex to the pial surface (default).
    #[default]
    WhiteToPial,
    /// Average of the white-to-pial distance and the mean distance of the paired
    /// pial vertices to the white surface.
    Symmetric,
}

/// Per-vertex cortical thickness on the white surface, with summary statistics.
///
/// ```
/// use tpt_imaging_mesh::{cortical_thickness, ThicknessMode, TriMesh};
/// let white = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]).unwrap();
/// // The pial surface is the same triangle lifted by 2 mm.
/// let pial = TriMesh::new(vec![[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]], vec![[0, 1, 2]]).unwrap();
/// let t = cortical_thickness(&white, &pial, ThicknessMode::WhiteToPial).unwrap();
/// assert!((t.mean - 2.0).abs() < 1e-9);
/// assert_eq!(t.invalid, 0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Thickness {
    /// Thickness at each white vertex, indexed like the white mesh's vertices.
    /// Vertices with no valid closest point hold `NaN`.
    pub values: Vec<f64>,
    /// Mean over the valid values. `NaN` if there are none.
    pub mean: f64,
    /// Minimum over the valid values. `NaN` if there are none.
    pub min: f64,
    /// Maximum over the valid values. `NaN` if there are none.
    pub max: f64,
    /// Number of vertices with no valid closest point (non-finite value).
    pub invalid: usize,
}

/// Computes cortical thickness at each vertex of `white`, measured to `pial`.
///
/// Both meshes are triangle meshes in physical coordinates. The result is
/// indexed by the vertices of `white`. The two meshes need not have the same
/// vertex count.
///
/// # Errors
///
/// Returns [`Error::Invalid`] if either mesh has no vertices or no usable
/// triangles, and [`Error::IndexOutOfRange`] or [`Error::DegenerateFace`] for a
/// malformed face.
pub fn cortical_thickness(
    white: &TriMesh,
    pial: &TriMesh,
    mode: ThicknessMode,
) -> Result<Thickness> {
    let white_f = usable(white, "white")?;
    let pial_f = usable(pial, "pial")?;
    let white_bvh = Bvh::new(&white_f)?;
    let pial_bvh = Bvh::new(&pial_f)?;

    let mut values: Vec<f64> = white
        .vertices
        .iter()
        .map(|&w| {
            if is_finite(w) {
                pial_bvh.nearest_point(w).distance
            } else {
                f64::NAN
            }
        })
        .collect();

    if mode == ThicknessMode::Symmetric {
        let n = white.vertices.len();
        let mut sum = vec![0.0f64; n];
        let mut count = vec![0usize; n];
        for &q in pial.vertices.iter().filter(|&&q| is_finite(q)) {
            let hit = white_bvh.nearest_point(q);
            for &corner in &white_f.faces[hit.face] {
                sum[corner as usize] += hit.distance;
                count[corner as usize] += 1;
            }
        }
        for i in 0..n {
            if count[i] > 0 && values[i].is_finite() {
                values[i] = f64::midpoint(values[i], sum[i] / count[i] as f64);
            }
        }
    }

    Ok(summarise(values))
}

/// Summary statistics over the finite entries of `values`.
fn summarise(values: Vec<f64>) -> Thickness {
    let valid: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let invalid = values.len() - valid.len();
    let (mean, min, max) = if valid.is_empty() {
        (f64::NAN, f64::NAN, f64::NAN)
    } else {
        let sum: f64 = valid.iter().sum();
        let min = valid.iter().copied().fold(f64::INFINITY, f64::min);
        let max = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (sum / valid.len() as f64, min, max)
    };
    Thickness {
        values,
        mean,
        min,
        max,
        invalid,
    }
}

/// Validates the faces of `mesh` and returns a copy that keeps only faces whose
/// corners are finite. The vertex array is kept, so face indices still refer to
/// the original vertices.
fn usable(mesh: &TriMesh, name: &str) -> Result<TriMesh> {
    if mesh.vertices.is_empty() {
        return Err(Error::Invalid(format!("{name} surface has no vertices")));
    }
    let n = mesh.vertices.len() as u32;
    for (f, t) in mesh.faces.iter().enumerate() {
        for &v in t {
            if v >= n {
                return Err(Error::IndexOutOfRange { face: f, vertex: v });
            }
        }
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            return Err(Error::DegenerateFace { face: f });
        }
    }
    let faces: Vec<[u32; 3]> = mesh
        .faces
        .iter()
        .filter(|t| t.iter().all(|&v| is_finite(mesh.vertices[v as usize])))
        .copied()
        .collect();
    if faces.is_empty() {
        return Err(Error::Invalid(format!(
            "{name} surface has no triangles with finite vertices"
        )));
    }
    Ok(TriMesh {
        vertices: mesh.vertices.clone(),
        faces,
    })
}

fn is_finite(p: Point) -> bool {
    p.iter().all(|c| c.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::icosphere;

    /// Tolerance for the distance checks, in mesh units.
    ///
    /// Both spheres are subdivision-3 icospheres (642 vertices). The angular
    /// radius of a facet's circumcircle is about 0.08 rad, so a nearest point on
    /// a radius-2 facet can fall short of the true sphere by about
    /// 2 * (1 - cos 0.08), roughly 0.006. The white vertices lie exactly on their
    /// sphere. The measured maximum deviation is 0.0045, so tolerance 0.05 is
    /// about eleven times the measured error and still far below the 1.0
    /// thickness being tested.
    const TOL: f64 = 0.05;

    #[test]
    fn concentric_spheres_give_radius_difference() {
        let white = icosphere(3, 1.0, [0.0; 3]);
        let pial = icosphere(3, 2.0, [0.0; 3]);
        let t = cortical_thickness(&white, &pial, ThicknessMode::WhiteToPial).unwrap();
        assert_eq!(t.values.len(), white.vertices.len());
        assert_eq!(t.invalid, 0);
        let dev = t.values.iter().map(|v| (v - 1.0).abs()).fold(0.0, f64::max);
        assert!(dev < TOL, "max deviation {dev} exceeds {TOL}");
        assert!((t.mean - 1.0).abs() < TOL);
        assert!((t.min - 1.0).abs() < TOL);
        assert!((t.max - 1.0).abs() < TOL);
    }

    #[test]
    fn symmetric_mode_gives_radius_difference() {
        let white = icosphere(3, 1.0, [0.0; 3]);
        let pial = icosphere(3, 2.0, [0.0; 3]);
        let t = cortical_thickness(&white, &pial, ThicknessMode::Symmetric).unwrap();
        let dev = t.values.iter().map(|v| (v - 1.0).abs()).fold(0.0, f64::max);
        assert!(dev < TOL, "max deviation {dev} exceeds {TOL}");
    }

    #[test]
    fn swapping_roles_gives_same_distances() {
        let white = icosphere(3, 1.0, [0.0; 3]);
        let pial = icosphere(3, 2.0, [0.0; 3]);
        let fwd = cortical_thickness(&white, &pial, ThicknessMode::WhiteToPial).unwrap();
        let rev = cortical_thickness(&pial, &white, ThicknessMode::WhiteToPial).unwrap();
        assert_eq!(rev.values.len(), pial.vertices.len());
        assert!((fwd.mean - rev.mean).abs() < TOL);
        // The reverse direction measures the pial vertices back to the white
        // sphere, which is also a radius difference of 1.
        let dev = rev
            .values
            .iter()
            .map(|v| (v - 1.0).abs())
            .fold(0.0, f64::max);
        assert!(dev < TOL, "reverse deviation {dev} exceeds {TOL}");
    }

    #[test]
    fn shifted_pial_gives_shifted_distance() {
        // The pial ball has centre (0.5, 0, 0) and radius 2. Every white vertex
        // lies inside it (|w - c| <= 1.5), so the nearest pial point is at
        // distance 2 - |w - c|. This holds at the +x side, where the thickness
        // is 1.5, and the -x side, where it is 0.5.
        let white = icosphere(3, 1.0, [0.0; 3]);
        let centre = [0.5, 0.0, 0.0];
        let pial = icosphere(3, 2.0, centre);
        let t = cortical_thickness(&white, &pial, ThicknessMode::WhiteToPial).unwrap();
        let mut worst = 0.0f64;
        let mut max_x_value = None;
        let mut max_x = f64::NEG_INFINITY;
        for (w, v) in white.vertices.iter().zip(&t.values) {
            let (dx, dy, dz) = (w[0] - centre[0], w[1] - centre[1], w[2] - centre[2]);
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            let expected = 2.0 - d;
            worst = worst.max((v - expected).abs());
            if w[0] > max_x {
                max_x = w[0];
                max_x_value = Some((*v, expected));
            }
        }
        assert!(worst < TOL, "max deviation {worst} exceeds {TOL}");
        let (v, expected) = max_x_value.unwrap();
        assert!((v - expected).abs() < TOL);
        assert!(
            v > 1.0,
            "+x side should be thicker than the concentric value"
        );
    }

    #[test]
    fn empty_meshes_are_rejected() {
        let pial = icosphere(1, 2.0, [0.0; 3]);
        let empty = TriMesh::default();
        assert!(matches!(
            cortical_thickness(&empty, &pial, ThicknessMode::WhiteToPial),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            cortical_thickness(&pial, &empty, ThicknessMode::WhiteToPial),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn malformed_faces_are_rejected() {
        let good = icosphere(1, 1.0, [0.0; 3]);
        let bad_index = TriMesh {
            vertices: good.vertices.clone(),
            faces: vec![[0, 1, 99]],
        };
        assert!(matches!(
            cortical_thickness(&bad_index, &good, ThicknessMode::WhiteToPial),
            Err(Error::IndexOutOfRange { .. })
        ));
        let degenerate = TriMesh {
            vertices: good.vertices.clone(),
            faces: vec![[0, 0, 1]],
        };
        assert!(matches!(
            cortical_thickness(&good, &degenerate, ThicknessMode::WhiteToPial),
            Err(Error::DegenerateFace { .. })
        ));
    }

    #[test]
    fn non_finite_white_vertex_is_counted_invalid() {
        let mut white = icosphere(2, 1.0, [0.0; 3]);
        white.vertices[0] = [f64::NAN, 0.0, 0.0];
        let pial = icosphere(2, 2.0, [0.0; 3]);
        let t = cortical_thickness(&white, &pial, ThicknessMode::WhiteToPial).unwrap();
        assert_eq!(t.invalid, 1);
        assert!(t.values[0].is_nan());
        assert!(t.mean.is_finite());
    }
}
