//! Volume-based white and pial surfaces on nested spheres (pial design draft, step 1).
//!
//! Tolerances were fixed before the run. The white sphere has radius 10 voxels and
//! the white-plus-grey sphere has radius 13, so the true thickness is 3. Masks are
//! smoothed with a 1-voxel Gaussian and extracted at iso 0.5. Pass criteria: both
//! surfaces are genus 0 and free of self-intersections, the mean thickness is
//! within 0.25 voxels of 3, and every vertex is within 0.5 voxels of 3.

use tpt_imaging_core::{BorderPolicy, Image};
use tpt_imaging_mesh::{
    cortical_thickness, marching_cubes, self_intersections, ClosedMesh, Genus0Mesh, ManifoldMesh,
    ThicknessMode, TriMesh,
};
use tpt_imaging_process::gaussian_smooth;

const N: usize = 48;
const CENTRE: f64 = 23.5;

fn ball_mask(radius: f64) -> Image<f64> {
    let mut data = vec![0.0f64; N * N * N];
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let d2 = (x as f64 - CENTRE).powi(2)
                    + (y as f64 - CENTRE).powi(2)
                    + (z as f64 - CENTRE).powi(2);
                data[x + N * (y + N * z)] = if d2 <= radius * radius { 1.0 } else { 0.0 };
            }
        }
    }
    Image::from_vec(&[N, N, N], data).unwrap()
}

fn surface(radius: f64) -> TriMesh {
    let smooth =
        gaussian_smooth(&ball_mask(radius), &[1.0, 1.0, 1.0], BorderPolicy::Clamp).unwrap();
    marching_cubes(&smooth, 0.5).unwrap()
}

#[test]
fn nested_sphere_surfaces_are_genus_zero_and_thickness_is_three() {
    let white = surface(10.0);
    let pial = surface(13.0);
    for (name, mesh) in [("white", &white), ("pial", &pial)] {
        let closed =
            ClosedMesh::new(ManifoldMesh::new(mesh.clone()).expect("manifold")).expect("closed");
        Genus0Mesh::new(closed).unwrap_or_else(|e| panic!("{name} is not genus 0: {e}"));
        assert!(
            self_intersections(mesh).is_empty(),
            "{name} self-intersects"
        );
    }
    let t = cortical_thickness(&white, &pial, ThicknessMode::WhiteToPial).unwrap();
    let max_dev = t.values.iter().map(|v| (v - 3.0).abs()).fold(0.0, f64::max);
    eprintln!(
        "nested spheres: vertices {} mean {:.4} min {:.4} max {:.4} max deviation {:.4}",
        t.values.len(),
        t.mean,
        t.min,
        t.max,
        max_dev
    );
    assert!((t.mean - 3.0).abs() <= 0.25, "mean thickness {}", t.mean);
    assert!(max_dev <= 0.5, "max deviation {max_dev}");
}
