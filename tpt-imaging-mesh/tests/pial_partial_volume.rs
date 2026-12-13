//! Partial-volume bias of the volume-based pial pipeline.
//!
//! The phantom is generated at three times the working resolution and averaged
//! down by blocks, so boundary voxels carry real mixed intensities. The classifier
//! has no partial-volume model. The reference thickness comes from fine-resolution
//! masks (smoothed with the same physical width) and is divided by the factor 3.
//!
//! Criteria fixed before the run (default phantom options, no noise):
//! - Dice of white matter and white plus grey matter against the block-majority
//!   truth, each at least 0.90.
//! - Both classified surfaces are genus 0.
//! - |mean thickness - reference| at most 0.5 working voxels.
//!
//! The signed bias is reported as the measured quantity.

use tpt_imaging_core::phantom::{tissue, TissueOptions as PhantomOptions};
use tpt_imaging_core::{BorderPolicy, Image};
use tpt_imaging_mesh::{
    cortical_thickness, marching_cubes, ClosedMesh, Genus0Mesh, ManifoldMesh, ThicknessMode,
    TriMesh,
};
use tpt_imaging_process::{classify_tissue, dice, gaussian_smooth, TissueOptions};

const N: usize = 48;
const F: usize = 3;
const NF: usize = N * F;

/// Averages a fine grid down by blocks of `F^3`, indexed with the first axis fastest.
fn block_mean(fine: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; N * N * N];
    let norm = (F * F * F) as f64;
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let mut s = 0.0;
                for dz in 0..F {
                    for dy in 0..F {
                        for dx in 0..F {
                            s += fine[(x * F + dx) + NF * ((y * F + dy) + NF * (z * F + dz))];
                        }
                    }
                }
                out[x + N * (y + N * z)] = s / norm;
            }
        }
    }
    out
}

/// Majority label of each block, with zero when background is the majority.
fn block_majority(fine: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; N * N * N];
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let mut counts = [0usize; 4];
                for dz in 0..F {
                    for dy in 0..F {
                        for dx in 0..F {
                            let l = fine[(x * F + dx) + NF * ((y * F + dy) + NF * (z * F + dz))];
                            counts[usize::from(l)] += 1;
                        }
                    }
                }
                let best = (0..4)
                    .max_by_key(|&l| (counts[l], std::cmp::Reverse(l)))
                    .unwrap();
                out[x + N * (y + N * z)] = best as u8;
            }
        }
    }
    out
}

fn region<T: Copy>(labels: &[T], keep: impl Fn(T) -> bool, shape: &[usize]) -> Image<f64> {
    let data = labels
        .iter()
        .map(|&l| if keep(l) { 1.0 } else { 0.0 })
        .collect();
    Image::from_vec(shape, data).unwrap()
}

fn surface(mask: &Image<f64>, sigma: f64) -> TriMesh {
    let smooth = gaussian_smooth(mask, &[sigma; 3], BorderPolicy::Clamp).unwrap();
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
fn partial_volume_bias_is_within_half_a_voxel() {
    let shape = [N, N, N];
    let fine = tissue::<f64>(&[NF, NF, NF], &PhantomOptions::default()).unwrap();
    let intensity = Image::from_vec(&shape, block_mean(fine.intensity.data())).unwrap();
    let truth_lo = block_majority(fine.labels.data());
    let brain =
        Image::from_vec(&shape, truth_lo.iter().map(|&l| u8::from(l > 0)).collect()).unwrap();
    let res = classify_tissue(&intensity, &brain, &TissueOptions::default()).unwrap();

    let wm_c = region(res.labels.data(), |l| l == 3, &shape);
    let wmgm_c = region(res.labels.data(), |l| l == 2 || l == 3, &shape);
    let wm_t = region(&truth_lo, |l| l == 3, &shape);
    let wmgm_t = region(&truth_lo, |l| l == 2 || l == 3, &shape);
    let d_wm = dice(&wm_c, &wm_t).unwrap();
    let d_wmgm = dice(&wmgm_c, &wmgm_t).unwrap();

    let white_c = surface(&wm_c, 1.0);
    let pial_c = surface(&wmgm_c, 1.0);
    let g_white = is_genus0(&white_c);
    let g_pial = is_genus0(&pial_c);
    let t_c = cortical_thickness(&white_c, &pial_c, ThicknessMode::WhiteToPial).unwrap();

    // Reference from fine masks, with the same physical smoothing (1 working voxel = 3 fine).
    let fine_shape = [NF, NF, NF];
    let wm_f = region(fine.labels.data(), |l| l == 3, &fine_shape);
    let wmgm_f = region(fine.labels.data(), |l| l == 2 || l == 3, &fine_shape);
    let white_f = surface(&wm_f, F as f64);
    let pial_f = surface(&wmgm_f, F as f64);
    let t_f = cortical_thickness(&white_f, &pial_f, ThicknessMode::WhiteToPial).unwrap();
    let reference = t_f.mean / F as f64;

    let bias = t_c.mean - reference;
    eprintln!(
        "partial volume: dice WM {d_wm:.4}, WM+GM {d_wmgm:.4}; genus white {:?} pial {:?}; \
         thickness classified {:.4} reference {:.4} bias {bias:+.4} voxels",
        g_white, g_pial, t_c.mean, reference
    );
    assert!(d_wm >= 0.90, "WM Dice {d_wm}");
    assert!(d_wmgm >= 0.90, "WM+GM Dice {d_wmgm}");
    assert!(g_white.is_ok(), "white surface: {g_white:?}");
    assert!(g_pial.is_ok(), "pial surface: {g_pial:?}");
    assert!(bias.abs() <= 0.5, "thickness bias {bias} voxels");
}
