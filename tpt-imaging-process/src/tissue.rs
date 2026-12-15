//! Tissue classification into CSF, grey matter and white matter.
//!
//! The pipeline is:
//!
//! 1. optional N4 bias correction of the masked voxels ([`n4_bias_correct`]),
//! 2. expectation-maximisation of a three-component one-dimensional Gaussian
//!    mixture. The means start at the 1/6, 1/2 and 5/6 quantiles of the masked
//!    intensities. EM stops when the mean log-likelihood per voxel changes by
//!    less than the tolerance, or after the iteration cap,
//! 3. optional iterated conditional modes (ICM) on the hard labels, with a Potts
//!    prior over the face neighbourhood (6-connected in 3-D).
//!
//! Classes are sorted by fitted mean, so class 1 is the darkest and class 3 the
//! brightest. This matches T1-like contrast, where CSF < GM < WM. The hard labels
//! use the same convention as `tpt_imaging_core::phantom::tissue`: 0 outside the
//! mask, 1 CSF, 2 grey matter, 3 white matter.
//!
//! **Partial volume estimation is not performed.** Each voxel is modelled as
//! belonging to one tissue class. The posterior maps are a soft approximation
//! that comes from Gaussian overlap, not estimated tissue fractions. Boundary
//! voxels that contain a mixture of tissues are not modelled. The MRF prior
//! changes only the hard labels; the posterior maps are the EM posteriors.

use tpt_imaging_core::{Error, Image, Pixel, Result};

use crate::{from_f64s, n4_bias_correct, to_f64s, N4Options};

/// Number of tissue classes: CSF, grey matter, white matter.
const K: usize = 3;

/// Settings for [`classify_tissue`].
///
/// ```
/// use tpt_imaging_process::TissueOptions;
/// let opts = TissueOptions { mrf_beta: 0.5, ..TissueOptions::default() };
/// assert_eq!(opts.max_iterations, 100);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TissueOptions {
    /// N4 settings for bias correction before classification. `None` skips it.
    pub bias_correction: Option<N4Options>,
    /// Maximum number of EM iterations.
    pub max_iterations: usize,
    /// EM stops when the mean log-likelihood per voxel changes by less than this.
    pub tolerance: f64,
    /// Potts weight `beta` on disagreeing neighbours. Zero disables the MRF prior.
    pub mrf_beta: f64,
    /// Maximum number of ICM sweeps. Zero disables the MRF prior.
    pub mrf_sweeps: usize,
}

impl Default for TissueOptions {
    fn default() -> Self {
        TissueOptions {
            bias_correction: Some(N4Options::default()),
            max_iterations: 100,
            tolerance: 1e-6,
            mrf_beta: 0.0,
            mrf_sweeps: 10,
        }
    }
}

/// Output of [`classify_tissue`]. Index 0 is CSF, 1 grey matter and 2 white matter.
///
/// ```
/// use tpt_imaging_core::phantom::{sphere, tissue, TissueOptions as PhantomOptions};
/// use tpt_imaging_process::{classify_tissue, TissueOptions};
/// let phantom_options = PhantomOptions { bias_strength: 0.0, ..Default::default() };
/// let p = tissue::<f64>(&[24, 24, 24], &phantom_options).unwrap();
/// let mask = sphere::<u8>(&[24, 24, 24], &[12.0, 12.0, 12.0], 8.0, 1.0).unwrap();
/// let r = classify_tissue(&p.intensity, &mask, &TissueOptions::default()).unwrap();
/// // Centre voxel is white matter; voxels outside the mask are unlabelled.
/// assert_eq!(r.labels.get(&[12, 12, 12]).unwrap(), 3);
/// assert_eq!(r.labels.get(&[0, 0, 0]).unwrap(), 0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TissueResult {
    /// Posterior probability of each class, zero outside the mask.
    pub posteriors: [Image<f64>; K],
    /// Hard labels: 0 outside the mask, 1 CSF, 2 grey matter, 3 white matter.
    pub labels: Image<u8>,
    /// Fitted class means, in the units of the (possibly bias-corrected) intensities.
    pub means: [f64; K],
    /// Fitted class variances.
    pub variances: [f64; K],
    /// Fitted mixing proportions over the masked voxels.
    pub weights: [f64; K],
    /// Number of EM iterations run.
    pub iterations: usize,
    /// Whether EM met the tolerance before the iteration cap.
    pub converged: bool,
    /// Mean log-likelihood per masked voxel at the final parameters.
    pub log_likelihood: f64,
    /// Number of ICM sweeps run (zero when the MRF prior is off).
    pub mrf_sweeps: usize,
}

/// Classifies the voxels of `mask` into CSF, grey matter and white matter.
///
/// `mask` is typically the output of [`crate::brain_mask`]. Every voxel with a
/// non-zero mask value is classified. When bias correction is on, N4 works in
/// the log domain, so the mask should not include voxels with values `<= 0`.
///
/// Returns [`Error::LengthMismatch`] if the mask and image have different
/// numbers of voxels, and [`Error::EmptyShape`] if the mask is empty.
///
/// ```
/// use tpt_imaging_core::phantom::{tissue, TissueOptions as PhantomOptions};
/// use tpt_imaging_process::{classify_tissue, TissueOptions};
/// let p = tissue::<f64>(&[24, 24, 24], &PhantomOptions::default()).unwrap();
/// let mask = p.labels.map(|v| u8::from(v > 0));
/// let res = classify_tissue(&p.intensity, &mask, &TissueOptions::default()).unwrap();
/// assert_eq!(res.labels.get(&[12, 12, 12]).unwrap(), 3);
/// ```
pub fn classify_tissue<T: Pixel>(
    img: &Image<T>,
    mask: &Image<u8>,
    options: &TissueOptions,
) -> Result<TissueResult> {
    let n = img.len();
    if mask.len() != n {
        return Err(Error::LengthMismatch {
            expected: n,
            actual: mask.len(),
        });
    }
    let inside: Vec<usize> = (0..n).filter(|&i| mask.data()[i] != 0).collect();
    if inside.is_empty() {
        return Err(Error::EmptyShape);
    }
    let values: Vec<f64> = match &options.bias_correction {
        Some(n4) => n4_bias_correct(img, Some(mask), n4)?.corrected.into_vec(),
        None => to_f64s(img),
    };
    let x: Vec<f64> = inside.iter().map(|&i| values[i]).collect();
    let m = x.len() as f64;

    let floor = variance_floor(&x);
    let (mut means, mut vars, mut weights) = initial_parameters(&x, floor);
    let mut prev_ll = f64::NEG_INFINITY;
    let mut iterations = 0;
    let mut converged = false;
    for it in 1..=options.max_iterations {
        iterations = it;
        let (post, ll) = e_step(&x, &means, &vars, &weights);
        m_step(&x, &post, &mut means, &mut vars, &mut weights, floor);
        let change = (ll - prev_ll).abs() / m;
        prev_ll = ll;
        if change < options.tolerance {
            converged = true;
            break;
        }
    }

    // Sort classes by mean (CSF, GM, WM on T1-like data) and refresh the E-step.
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| means[a].total_cmp(&means[b]));
    means = order.map(|k| means[k]);
    vars = order.map(|k| vars[k]);
    weights = order.map(|k| weights[k]);
    let (post, ll) = e_step(&x, &means, &vars, &weights);

    let mut assign: Vec<usize> = post.iter().map(argmax).collect();
    let mut mrf_sweeps = 0;
    if options.mrf_beta > 0.0 && options.mrf_sweeps > 0 {
        let neighbours = masked_neighbours(img.shape(), img.strides(), &inside);
        mrf_sweeps = icm(
            &x,
            &means,
            &vars,
            &weights,
            &neighbours,
            &mut assign,
            options.mrf_beta,
            options.mrf_sweeps,
        );
    }

    let mut maps = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut labels = vec![0.0; n];
    for (p, &i) in inside.iter().enumerate() {
        for k in 0..K {
            maps[k][i] = post[p][k];
        }
        labels[i] = (assign[p] + 1) as f64;
    }
    let [m0, m1, m2] = maps;
    let shape = img.shape();
    Ok(TissueResult {
        posteriors: [
            from_f64s::<T, f64>(img, shape, m0)?,
            from_f64s::<T, f64>(img, shape, m1)?,
            from_f64s::<T, f64>(img, shape, m2)?,
        ],
        labels: from_f64s::<T, u8>(img, shape, labels)?,
        means,
        variances: vars,
        weights,
        iterations,
        converged,
        log_likelihood: ll / m,
        mrf_sweeps,
    })
}

fn global_variance(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n
}

/// Lower bound on each class variance, so a collapsed class cannot give infinite density.
fn variance_floor(x: &[f64]) -> f64 {
    (1e-6 * global_variance(x)).max(1e-12)
}

/// Quantile means, with the global variance split evenly across the classes.
fn initial_parameters(x: &[f64], floor: f64) -> ([f64; K], [f64; K], [f64; K]) {
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = (sorted.len() - 1) as f64;
    let q = |p: f64| sorted[(last * p).round() as usize];
    let means = [q(1.0 / 6.0), q(0.5), q(5.0 / 6.0)];
    let var0 = (global_variance(x) / (K * K) as f64).max(floor);
    (
        [means[0], means[1], means[2]],
        [var0; K],
        [1.0 / K as f64; K],
    )
}

/// Posterior probabilities per voxel and the total log-likelihood.
fn e_step(
    x: &[f64],
    means: &[f64; K],
    vars: &[f64; K],
    weights: &[f64; K],
) -> (Vec<[f64; K]>, f64) {
    let mut total = 0.0;
    let mut post = Vec::with_capacity(x.len());
    for &v in x {
        let mut lp = [0.0; K];
        for k in 0..K {
            let d = v - means[k];
            lp[k] = libm::log(weights[k])
                - 0.5 * libm::log(2.0 * core::f64::consts::PI * vars[k])
                - d * d / (2.0 * vars[k]);
        }
        let mx = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = lp.iter().map(|&l| libm::exp(l - mx)).sum();
        let lse = mx + libm::log(s);
        total += lse;
        post.push(lp.map(|l| libm::exp(l - lse)));
    }
    (post, total)
}

/// Weighted means, variances and proportions. Empty classes keep their old values.
fn m_step(
    x: &[f64],
    post: &[[f64; K]],
    means: &mut [f64; K],
    vars: &mut [f64; K],
    weights: &mut [f64; K],
    floor: f64,
) {
    let m = x.len() as f64;
    for k in 0..K {
        let nk: f64 = post.iter().map(|p| p[k]).sum();
        if nk <= f64::MIN_POSITIVE {
            continue;
        }
        let mu: f64 = post.iter().zip(x).map(|(p, &v)| p[k] * v).sum::<f64>() / nk;
        let var: f64 = post
            .iter()
            .zip(x)
            .map(|(p, &v)| p[k] * (v - mu) * (v - mu))
            .sum::<f64>()
            / nk;
        means[k] = mu;
        vars[k] = var.max(floor);
        weights[k] = nk / m;
    }
}

fn argmax(p: &[f64; K]) -> usize {
    let mut best = 0;
    for k in 1..K {
        if p[k] > p[best] {
            best = k;
        }
    }
    best
}

/// For each masked voxel (by position in `inside`), its masked face neighbours.
fn masked_neighbours(shape: &[usize], strides: &[usize], inside: &[usize]) -> Vec<Vec<usize>> {
    let n: usize = shape.iter().product();
    let mut pos = vec![usize::MAX; n];
    for (p, &i) in inside.iter().enumerate() {
        pos[i] = p;
    }
    inside
        .iter()
        .map(|&lin| {
            let mut out = Vec::new();
            for k in 0..shape.len() {
                let c = (lin / strides[k]) % shape[k];
                if c > 0 && pos[lin - strides[k]] != usize::MAX {
                    out.push(pos[lin - strides[k]]);
                }
                if c + 1 < shape[k] && pos[lin + strides[k]] != usize::MAX {
                    out.push(pos[lin + strides[k]]);
                }
            }
            out
        })
        .collect()
}

/// Iterated conditional modes on hard labels with a Potts prior.
///
/// Each voxel takes the class that minimises its negative log-likelihood under the
/// fitted Gaussian, minus the log weight, plus `beta` for each neighbour that
/// disagrees. Returns the number of sweeps run, including the final sweep with no
/// change.
fn icm(
    x: &[f64],
    means: &[f64; K],
    vars: &[f64; K],
    weights: &[f64; K],
    neighbours: &[Vec<usize>],
    assign: &mut [usize],
    beta: f64,
    max_sweeps: usize,
) -> usize {
    let nll: Vec<[f64; K]> = x
        .iter()
        .map(|&v| {
            let mut e = [0.0; K];
            for k in 0..K {
                let d = v - means[k];
                e[k] = -libm::log(weights[k])
                    + 0.5 * libm::log(2.0 * core::f64::consts::PI * vars[k])
                    + d * d / (2.0 * vars[k]);
            }
            e
        })
        .collect();
    let mut sweeps = 0;
    for _ in 0..max_sweeps {
        sweeps += 1;
        let mut changed = false;
        for p in 0..assign.len() {
            let mut best = 0;
            let mut best_e = f64::INFINITY;
            for k in 0..K {
                let disagree = neighbours[p].iter().filter(|&&q| assign[q] != k).count();
                let e = nll[p][k] + beta * disagree as f64;
                if e < best_e {
                    best_e = e;
                    best = k;
                }
            }
            if best != assign[p] {
                assign[p] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    sweeps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{brain_mask, dice_label, BrainMaskOptions};
    use tpt_imaging_core::phantom::{tissue, TissueOptions as PhantomOptions, TissuePhantom};

    fn phantom(shape: &[usize], noise_sigma: f64, bias_strength: f64) -> TissuePhantom<f64> {
        let opts = PhantomOptions {
            noise_sigma,
            bias_strength,
            ..PhantomOptions::default()
        };
        tissue::<f64>(shape, &opts).unwrap()
    }

    /// Per-class Dice (CSF, GM, WM) of `res` against the phantom ground truth.
    fn class_dice(res: &TissueResult, truth: &Image<u8>) -> [f64; 3] {
        [1, 2, 3].map(|l| dice_label(&res.labels, truth, l).unwrap())
    }

    // Thresholds below were fixed before the first run. The phantom is
    // noise-free and its tissue means are 250, 600 and 1000 before the bias
    // field. After N4 the classes are separated by hundreds of units, so only
    // the bias residual and the boundary staircase limit the overlap.
    const MIN_DICE_CSF: f64 = 0.95;
    const MIN_DICE_GM: f64 = 0.95;
    const MIN_DICE_WM: f64 = 0.95;

    #[test]
    fn noise_free_phantom_per_class_dice_meets_thresholds() {
        let p = phantom(&[48, 48, 48], 0.0, 0.3);
        let mask = brain_mask(&p.intensity, &BrainMaskOptions::default()).unwrap();
        let res = classify_tissue(&p.intensity, &mask, &TissueOptions::default()).unwrap();
        let d = class_dice(&res, &p.labels);
        eprintln!("tissue Dice (CSF, GM, WM), N4 + EM: {d:?}");
        assert!(
            d[0] >= MIN_DICE_CSF,
            "CSF Dice {} below {MIN_DICE_CSF}",
            d[0]
        );
        assert!(d[1] >= MIN_DICE_GM, "GM Dice {} below {MIN_DICE_GM}", d[1]);
        assert!(d[2] >= MIN_DICE_WM, "WM Dice {} below {MIN_DICE_WM}", d[2]);
    }

    #[test]
    fn em_converges_and_fitted_means_are_ordered() {
        let p = phantom(&[48, 48, 48], 0.0, 0.3);
        let mask = p.labels.map(|v| u8::from(v > 0));
        let res = classify_tissue(&p.intensity, &mask, &TissueOptions::default()).unwrap();
        assert!(res.converged, "EM did not converge");
        assert!(res.iterations < 100, "EM used all iterations");
        eprintln!("EM: {} iterations, means {:?}", res.iterations, res.means);
        let mut sorted = res.means;
        sorted.sort_by(f64::total_cmp);
        assert_eq!(sorted, res.means, "classes are not sorted by mean");
        assert!(res.means[0] < res.means[1] && res.means[1] < res.means[2]);
    }

    #[test]
    fn fitted_means_recover_tissue_means_without_bias() {
        // Without bias or noise each tissue has one exact intensity, so EM should
        // recover the phantom means to within 1 percent. This is the check that
        // the ordering is CSF < GM < WM with the right values.
        let p = phantom(&[48, 48, 48], 0.0, 0.0);
        let mask = p.labels.map(|v| u8::from(v > 0));
        let opts = TissueOptions {
            bias_correction: None,
            ..TissueOptions::default()
        };
        let res = classify_tissue(&p.intensity, &mask, &opts).unwrap();
        for (fitted, expected) in res.means.iter().zip([250.0, 600.0, 1000.0]) {
            assert!(
                (fitted - expected).abs() <= 0.01 * expected,
                "fitted mean {fitted} vs expected {expected}"
            );
        }
        assert_eq!(class_dice(&res, &p.labels), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn posteriors_sum_to_one_inside_the_mask() {
        let p = phantom(&[24, 24, 24], 0.0, 0.3);
        let mask = p.labels.map(|v| u8::from(v > 0));
        let res = classify_tissue(&p.intensity, &mask, &TissueOptions::default()).unwrap();
        for i in 0..p.labels.len() {
            let s: f64 = res.posteriors.iter().map(|m| m.data()[i]).sum();
            if mask.data()[i] != 0 {
                assert!((s - 1.0).abs() < 1e-9, "posterior sum {s} at voxel {i}");
            } else {
                assert_eq!(s, 0.0, "posterior outside the mask at voxel {i}");
            }
        }
    }

    #[test]
    fn mrf_prior_on_noisy_phantom_meets_threshold() {
        // Threshold fixed before the run: noise sigma 60 against class means
        // 250, 600 and 1000 gives small overlap. A floor of 0.90 per class allows
        // for N4 and EM errors on noisy data. The ground-truth mask is used here
        // so that the test does not depend on the intensity mask.
        const MIN_DICE: f64 = 0.90;
        let p = phantom(&[48, 48, 48], 60.0, 0.3);
        let mask = p.labels.map(|v| u8::from(v > 0));
        let opts = TissueOptions {
            mrf_beta: 0.5,
            ..TissueOptions::default()
        };
        let res = classify_tissue(&p.intensity, &mask, &opts).unwrap();
        let d = class_dice(&res, &p.labels);
        eprintln!(
            "noisy tissue Dice with MRF (beta 0.5, {} sweeps): {d:?}",
            res.mrf_sweeps
        );
        for (name, v) in ["CSF", "GM", "WM"].iter().zip(d) {
            assert!(v >= MIN_DICE, "{name} Dice {v} below {MIN_DICE}");
        }
    }

    #[test]
    fn empty_mask_and_length_mismatch_are_errors() {
        let img = Image::new(&[4, 4, 4], 1.0f64).unwrap();
        let empty = Image::new(&[4, 4, 4], 0u8).unwrap();
        assert!(matches!(
            classify_tissue(&img, &empty, &TissueOptions::default()),
            Err(Error::EmptyShape)
        ));
        let short = Image::new(&[2, 2, 2], 1u8).unwrap();
        assert!(matches!(
            classify_tissue(&img, &short, &TissueOptions::default()),
            Err(Error::LengthMismatch { .. })
        ));
    }
}
