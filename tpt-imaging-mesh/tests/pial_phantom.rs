//! Pial design steps 2 and 3: classify a tissue phantom, extract volume-based
//! surfaces, and compare them with the ground-truth labels.
//!
//! Criteria fixed before the run:
//! - Dice of white matter and of white plus grey matter against truth, each at least 0.90.
//! - Both classified surfaces are genus 0.
//! - Mean white-to-pial thickness from classified surfaces is within 0.5 voxels of
//!   the value from truth-derived surfaces.
//!
//! Uses the phantom's folded boundaries, the default classifier options, and the
//! true brain mask (labels above 0), so the test isolates classification and extraction.

use tpt_imaging_core::phantom::{tissue, TissueOptions as PhantomOptions};
use tpt_imaging_core::{BorderPolicy, Image};
use tpt_imaging_mesh::{
    cortical_thickness, marching_cubes, ClosedMesh, Genus0Mesh, ManifoldMesh, ThicknessMode,
    TriMesh,
};
use tpt_imaging_process::{classify_tissue, dice, gaussian_smooth, TissueOptions};

const N: usize = 48;

fn region(labels: &Image<u8>, keep: impl Fn(u8) -> bool) -> Image<f64> {
    let data = labels
        .data()
        .iter()
        .map(|&l| if keep(l) { 1.0 } else { 0.0 })
        .collect();
    Image::from_vec(labels.shape(), data).unwrap()
}

fn surface(mask: &Image<f64>) -> TriMesh {
    let smooth = gaussian_smooth(mask, &[1.0, 1.0, 1.0], BorderPolicy::Clamp).unwrap();
    marching_cubes(&smooth, 0.5).unwrap()
}

fn is_genus0(mesh: &TriMesh) -> Result<(), String> {
    let manifold = ManifoldMesh::new(mesh.clone()).map_err(|e| e.to_string())?;
    let closed = ClosedMesh::new(manifold).map_err(|e| e.to_string())?;
    Genus0Mesh::new(closed)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[test]
fn phantom_pipeline_matches_truth() {
    run_case(&PhantomOptions::default());
}

/// Harder case, fixed before the run: noise sigma 60 (class means 250, 600, 1000) and
/// bias strength 0.3. The same criteria apply.
#[test]
fn noisy_biased_phantom_pipeline_matches_truth() {
    let options = PhantomOptions {
        noise_sigma: 60.0,
        bias_strength: 0.3,
        ..PhantomOptions::default()
    };
    run_case(&options);
}

fn run_case(phantom: &PhantomOptions) {
    let p = tissue::<f64>(&[N, N, N], phantom).unwrap();
    let brain = p.labels.map(|v| u8::from(v > 0));
    let res = classify_tissue(&p.intensity, &brain, &TissueOptions::default()).unwrap();

    let wm_c = region(&res.labels, |l| l == 3);
    let wmgm_c = region(&res.labels, |l| l == 2 || l == 3);
    let wm_t = region(&p.labels, |l| l == 3);
    let wmgm_t = region(&p.labels, |l| l == 2 || l == 3);

    let d_wm = dice(&wm_c, &wm_t).unwrap();
    let d_wmgm = dice(&wmgm_c, &wmgm_t).unwrap();

    let white_c = surface(&wm_c);
    let pial_c = surface(&wmgm_c);
    let white_t = surface(&wm_t);
    let pial_t = surface(&wmgm_t);

    let g_white = is_genus0(&white_c);
    let g_pial = is_genus0(&pial_c);
    let t_c = cortical_thickness(&white_c, &pial_c, ThicknessMode::WhiteToPial).unwrap();
    let t_t = cortical_thickness(&white_t, &pial_t, ThicknessMode::WhiteToPial).unwrap();

    eprintln!(
        "phantom: dice WM {d_wm:.4}, WM+GM {d_wmgm:.4}; genus white {:?} pial {:?}; \
         thickness classified {:.4} (min {:.3} max {:.3}) truth {:.4} (min {:.3} max {:.3})",
        g_white, g_pial, t_c.mean, t_c.min, t_c.max, t_t.mean, t_t.min, t_t.max
    );
    assert!(d_wm >= 0.90, "WM Dice {d_wm}");
    assert!(d_wmgm >= 0.90, "WM+GM Dice {d_wmgm}");
    assert!(g_white.is_ok(), "white surface: {g_white:?}");
    assert!(g_pial.is_ok(), "pial surface: {g_pial:?}");
    assert!(
        (t_c.mean - t_t.mean).abs() <= 0.5,
        "mean thickness {} vs truth {}",
        t_c.mean,
        t_t.mean
    );
}
