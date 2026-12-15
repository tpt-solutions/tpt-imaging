//! N4 bias field correction (Tustison et al., 2010).
//!
//! The image is modelled as `observed = bias * true`, so `log(observed) =
//! log(bias) + log(true)`. Each iteration:
//!
//! 1. the current correction is applied in the log domain,
//! 2. the histogram of the corrected log intensities is sharpened (a Wiener
//!    deconvolution, then a posterior-mean mapping, after Sled et al., 1998),
//! 3. the residual between the corrected values and their sharpened values is
//!    fitted with a tensor-product cubic B-spline, and the fit is added to the
//!    log bias estimate.
//!
//! The B-spline least-squares problem is solved with a dense Cholesky
//! factorisation, which is fine for the small control lattices used here
//! (for example `4^3` or `6^3` control points). The solve is in-house and has
//! no dependencies. The B-spline is evaluated on the full grid, and the fit uses
//! the masked voxels on a grid subsampled by the shrink factor.
//!
//! Differences from the reference implementation: there is no multi-resolution
//! pyramid, no convergence test (a fixed iteration count is used), and no
//! regularisation of the B-spline fit.

use tpt_imaging_core::{Error, Image, Pixel, Result};

use crate::{from_f64s, to_f64s};

/// Settings for [`n4_bias_correct`].
///
/// ```
/// use tpt_imaging_process::N4Options;
/// let opts = N4Options { iterations: 8, ..N4Options::default() };
/// assert_eq!(opts.control_points, 4);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct N4Options {
    /// Fit only on masked voxels whose indices are multiples of this factor on
    /// every axis. Values below 1 are treated as 1.
    pub shrink_factor: usize,
    /// B-spline control points per axis. Values below 4 are raised to 4.
    pub control_points: usize,
    /// Number of sharpen-and-fit iterations.
    pub iterations: usize,
    /// Histogram bins used by the sharpening step. Values below 8 are raised to 8.
    pub histogram_bins: usize,
    /// Full width at half maximum of the assumed Gaussian noise, in log units.
    pub noise_fwhm: f64,
    /// Wiener filter noise term for the histogram deconvolution.
    pub wiener_noise: f64,
}

impl Default for N4Options {
    fn default() -> Self {
        N4Options {
            shrink_factor: 4,
            control_points: 4,
            iterations: 5,
            histogram_bins: 200,
            noise_fwhm: 0.15,
            wiener_noise: 0.01,
        }
    }
}

/// Output of [`n4_bias_correct`].
///
/// ```
/// use tpt_imaging_core::phantom::{tissue, TissueOptions};
/// use tpt_imaging_process::{n4_bias_correct, N4Options};
/// let p = tissue::<f64>(&[24, 24, 24], &TissueOptions::default()).unwrap();
/// let res = n4_bias_correct(&p.intensity, None, &N4Options::default()).unwrap();
/// // The bias field is defined on every voxel, and corrected = observed / bias.
/// assert_eq!(res.bias.shape(), p.intensity.shape());
/// let c = res.corrected.get(&[12, 12, 12]).unwrap();
/// let b = res.bias.get(&[12, 12, 12]).unwrap();
/// let observed = p.intensity.get(&[12, 12, 12]).unwrap();
/// assert!((c * b - observed).abs() < 1e-6 * observed.abs());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct N4Result {
    /// The corrected image, `observed / bias`. Voxels with value `<= 0` are kept as zero.
    pub corrected: Image<f64>,
    /// The estimated multiplicative bias field, defined on every voxel.
    pub bias: Image<f64>,
}

/// Corrects a smooth multiplicative intensity bias with N4.
///
/// Voxels with value `<= 0` are excluded from the fit, because the method works
/// on logarithms. If `mask` is given, only voxels with a non-zero mask value
/// are also used. A mask is strongly recommended, for example a brain mask,
/// because background voxels would otherwise bias the histogram.
///
/// If no voxel is in the mask, the input is returned unchanged with a unit bias.
/// Returns [`Error::LengthMismatch`] if the mask has a different number of voxels
/// from the image.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::{n4_bias_correct, N4Options};
/// let flat = Image::new(&[8, 8, 8], 100.0f64).unwrap();
/// let out = n4_bias_correct(&flat, None, &N4Options::default()).unwrap();
/// assert!((out.corrected.get(&[4, 4, 4]).unwrap() - 100.0).abs() < 1e-6);
/// ```
pub fn n4_bias_correct<T: Pixel>(
    img: &Image<T>,
    mask: Option<&Image<u8>>,
    options: &N4Options,
) -> Result<N4Result> {
    let shape = img.shape().to_vec();
    let n = img.len();
    if let Some(m) = mask {
        if m.len() != n {
            return Err(Error::LengthMismatch {
                expected: n,
                actual: m.len(),
            });
        }
    }
    let v = to_f64s(img);
    let in_mask: Vec<bool> = (0..n)
        .map(|i| v[i] > 0.0 && mask.is_none_or(|m| m.data()[i] != 0))
        .collect();
    let masked: Vec<usize> = (0..n).filter(|&i| in_mask[i]).collect();
    if masked.is_empty() {
        return Ok(N4Result {
            corrected: from_f64s(img, &shape, v)?,
            bias: from_f64s(img, &shape, vec![1.0; n])?,
        });
    }

    let shrink = options.shrink_factor.max(1);
    let coords_of = |lin: usize| -> Vec<usize> {
        let mut rem = lin;
        shape
            .iter()
            .map(|&s| {
                let c = rem % s;
                rem /= s;
                c
            })
            .collect()
    };
    let mut fit: Vec<usize> = masked
        .iter()
        .copied()
        .filter(|&lin| coords_of(lin).iter().all(|c| c % shrink == 0))
        .collect();
    if fit.is_empty() {
        fit.clone_from(&masked);
    }

    let grid = BSplineGrid::new(&shape, options.control_points.max(4));
    let logv: Vec<f64> = v
        .iter()
        .map(|&x| if x > 0.0 { libm::log(x) } else { 0.0 })
        .collect();
    let all_coords: Vec<Vec<usize>> = (0..n).map(coords_of).collect();
    let mut log_bias = vec![0.0; n];
    let mut entries = Vec::new();

    for _ in 0..options.iterations {
        // Corrected log intensities on the masked voxels.
        let corrected: Vec<f64> = masked.iter().map(|&i| logv[i] - log_bias[i]).collect();
        let sharp = sharpen(&corrected, options);
        // Residual between corrected and sharpened values, on the fitting voxels.
        let mut residual_at = vec![0.0; n];
        for (pos, &i) in masked.iter().enumerate() {
            residual_at[i] = corrected[pos] - sharp[pos];
        }
        let Some(delta) = grid.fit(&fit, &all_coords, &residual_at, &mut entries) else {
            break;
        };
        for (i, lb) in log_bias.iter_mut().enumerate() {
            *lb += grid.evaluate(&delta, &all_coords[i]);
        }
    }

    let mut corr = Vec::with_capacity(n);
    let mut bias = Vec::with_capacity(n);
    for i in 0..n {
        let b = libm::exp(log_bias[i]);
        bias.push(b);
        corr.push(if v[i] > 0.0 { v[i] / b } else { 0.0 });
    }
    Ok(N4Result {
        corrected: from_f64s(img, &shape, corr)?,
        bias: from_f64s(img, &shape, bias)?,
    })
}

/// Sharpens a set of log intensities. Returns the posterior-mean value for each
/// input, in the same order.
fn sharpen(values: &[f64], options: &N4Options) -> Vec<f64> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in values {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if hi - lo <= 1e-12 || hi.is_nan() {
        return values.to_vec();
    }
    let b = options.histogram_bins.max(8);
    let delta = (hi - lo) / (b - 1) as f64;

    // Linearly split histogram of the corrected values.
    let mut hist = vec![0.0; b];
    for &x in values {
        let pos = (x - lo) / delta;
        let i0 = (libm::floor(pos) as usize).min(b - 2);
        let w = pos - i0 as f64;
        hist[i0] += 1.0 - w;
        hist[i0 + 1] += w;
    }
    let total: f64 = hist.iter().sum();
    for h in &mut hist {
        *h /= total;
    }

    // Wiener deconvolution by the Gaussian noise kernel, zero-padded to 2b and
    // evaluated with a direct DFT.
    let sigma = options.noise_fwhm / (2.0 * libm::sqrt(2.0 * libm::log(2.0)));
    let sigma_bins = (sigma / delta).max(1e-6);
    let len = 2 * b;
    let mut v_pad = vec![0.0; len];
    v_pad[..b].copy_from_slice(&hist);
    let mut kernel = vec![0.0; len];
    for (k, kv) in kernel.iter_mut().enumerate() {
        let d = k.min(len - k) as f64;
        *kv = libm::exp(-d * d / (2.0 * sigma_bins * sigma_bins));
    }
    let ksum: f64 = kernel.iter().sum();
    for kv in &mut kernel {
        *kv /= ksum;
    }
    let zeros = vec![0.0; len];
    let (vr, vi) = dft(&v_pad, &zeros, false);
    let (kr, ki) = dft(&kernel, &zeros, false);
    let mut dr = vec![0.0; len];
    let mut di = vec![0.0; len];
    for k in 0..len {
        // V * conj(K) / (|K|^2 + noise)
        let power = kr[k] * kr[k] + ki[k] * ki[k] + options.wiener_noise;
        let re = vr[k] * kr[k] + vi[k] * ki[k];
        let im = vi[k] * kr[k] - vr[k] * ki[k];
        dr[k] = re / power;
        di[k] = im / power;
    }
    let (prior, _) = dft(&dr, &di, true);
    let prior: Vec<f64> = prior[..b].iter().map(|&p| p.max(0.0)).collect();

    // Posterior mean of the true value for each histogram bin centre.
    let mut table = vec![0.0; b];
    for (m, t) in table.iter_mut().enumerate() {
        let mut num = 0.0;
        let mut den = 0.0;
        for (j, &p) in prior.iter().enumerate() {
            let d = m as f64 - j as f64;
            let w = p * libm::exp(-d * d / (2.0 * sigma_bins * sigma_bins));
            num += w * (lo + j as f64 * delta);
            den += w;
        }
        *t = if den > 1e-300 {
            num / den
        } else {
            lo + m as f64 * delta
        };
    }

    values
        .iter()
        .map(|&x| {
            let pos = (x - lo) / delta;
            let i0 = (libm::floor(pos) as usize).min(b - 2);
            let w = pos - i0 as f64;
            table[i0] * (1.0 - w) + table[i0 + 1] * w
        })
        .collect()
}

/// Naive discrete Fourier transform of a complex sequence `(re, im)`. The
/// inverse is scaled by `1/n`. Returns the real and imaginary parts.
fn dft(x_re: &[f64], x_im: &[f64], inverse: bool) -> (Vec<f64>, Vec<f64>) {
    let n = x_re.len();
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    for k in 0..n {
        let (mut sr, mut si) = (0.0, 0.0);
        for j in 0..n {
            let ang = sign * 2.0 * core::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
            let (c, s) = (libm::cos(ang), libm::sin(ang));
            sr += x_re[j] * c - x_im[j] * s;
            si += x_re[j] * s + x_im[j] * c;
        }
        if inverse {
            re[k] = sr / n as f64;
            im[k] = si / n as f64;
        } else {
            re[k] = sr;
            im[k] = si;
        }
    }
    (re, im)
}

/// Tensor-product cubic B-spline lattice over an image grid.
struct BSplineGrid {
    shape: Vec<usize>,
    cp: usize,
    /// Number of control points, `cp^rank`.
    m: usize,
    cstride: Vec<usize>,
}

impl BSplineGrid {
    fn new(shape: &[usize], cp: usize) -> Self {
        let mut cstride = Vec::with_capacity(shape.len());
        let mut acc = 1;
        for _ in shape {
            cstride.push(acc);
            acc *= cp;
        }
        BSplineGrid {
            shape: shape.to_vec(),
            cp,
            m: acc,
            cstride,
        }
    }

    /// Fills `out` with `(control index, weight)` pairs for a voxel.
    fn weights(&self, idx: &[usize], out: &mut Vec<(usize, f64)>) {
        let r = self.shape.len();
        let mut bases = Vec::with_capacity(r);
        for k in 0..r {
            bases.push(axis_basis(idx[k], self.shape[k], self.cp));
        }
        out.clear();
        for combo in 0..(1usize << (2 * r)) {
            let mut lin = 0;
            let mut w = 1.0;
            for (k, (span, wk)) in bases.iter().enumerate() {
                let j = (combo >> (2 * k)) & 3;
                lin += (span + j) * self.cstride[k];
                w *= wk[j];
            }
            out.push((lin, w));
        }
    }

    /// Value of the spline with coefficients `coef` at a voxel.
    fn evaluate(&self, coef: &[f64], idx: &[usize]) -> f64 {
        let mut buf = Vec::new();
        self.weights(idx, &mut buf);
        buf.iter().map(|&(c, w)| coef[c] * w).sum()
    }

    /// Least-squares fit of the residual at the fitting voxels. Returns `None`
    /// if the normal equations cannot be solved.
    fn fit(
        &self,
        fit: &[usize],
        coords: &[Vec<usize>],
        residual_at: &[f64],
        buf: &mut Vec<(usize, f64)>,
    ) -> Option<Vec<f64>> {
        let m = self.m;
        let mut a = vec![0.0; m * m];
        let mut b = vec![0.0; m];
        for &lin in fit {
            self.weights(&coords[lin], buf);
            let r = residual_at[lin];
            for &(p, wp) in buf.iter() {
                b[p] += wp * r;
                for &(q, wq) in buf.iter() {
                    a[p * m + q] += wp * wq;
                }
            }
        }
        let max_diag = (0..m).map(|i| a[i * m + i]).fold(0.0, f64::max);
        // Only guards against exact singularity (control points with no data).
        let ridge = 1e-12 * max_diag + 1e-300;
        for i in 0..m {
            a[i * m + i] += ridge;
        }
        if solve_spd(&mut a, &mut b, m) {
            Some(b)
        } else {
            None
        }
    }
}

/// Cubic B-spline basis at local parameter `u` in `[0, 1]`.
fn cubic_basis(u: f64) -> [f64; 4] {
    let u2 = u * u;
    let u3 = u2 * u;
    [
        (1.0 - u) * (1.0 - u) * (1.0 - u) / 6.0,
        (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
        (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
        u3 / 6.0,
    ]
}

/// First control index and the four basis weights for one axis.
fn axis_basis(x: usize, n: usize, cp: usize) -> (usize, [f64; 4]) {
    let segments = (cp - 3) as f64;
    let t = if n > 1 {
        x as f64 / (n - 1) as f64 * segments
    } else {
        0.0
    };
    let span = (libm::floor(t) as usize).min(cp - 4);
    let u = t - span as f64;
    (span, cubic_basis(u))
}

/// Solves `A x = b` for symmetric positive definite `A` (row-major, `m x m`)
/// by Cholesky factorisation. `A` is overwritten, and `b` holds the solution on
/// success. Returns `false` if a pivot is not positive.
fn solve_spd(a: &mut [f64], b: &mut [f64], m: usize) -> bool {
    for j in 0..m {
        let mut d = a[j * m + j];
        for k in 0..j {
            d -= a[j * m + k] * a[j * m + k];
        }
        if d.is_nan() || d <= 0.0 {
            return false;
        }
        let ljj = libm::sqrt(d);
        a[j * m + j] = ljj;
        for i in j + 1..m {
            let mut s = a[i * m + j];
            for k in 0..j {
                s -= a[i * m + k] * a[j * m + k];
            }
            a[i * m + j] = s / ljj;
        }
    }
    for i in 0..m {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * m + k] * b[k];
        }
        b[i] = s / a[i * m + i];
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in i + 1..m {
            s -= a[k * m + i] * b[k];
        }
        b[i] = s / a[i * m + i];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_imaging_core::phantom::{tissue, TissueOptions, TissuePhantom};

    #[test]
    fn cubic_basis_is_a_partition_of_unity() {
        for step in 0..=10 {
            let u = f64::from(step) / 10.0;
            let s: f64 = cubic_basis(u).iter().sum();
            assert!((s - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn spline_reproduces_a_linear_field_exactly() {
        // The cubic B-spline space contains linear functions, so a least-squares
        // fit to a linear residual must be exact.
        let shape = [9usize, 7, 6];
        let grid = BSplineGrid::new(&shape, 4);
        let n: usize = shape.iter().product();
        let coords: Vec<Vec<usize>> = (0..n)
            .map(|mut lin| {
                shape
                    .iter()
                    .map(|&s| {
                        let c = lin % s;
                        lin /= s;
                        c
                    })
                    .collect()
            })
            .collect();
        let target: Vec<f64> = coords
            .iter()
            .map(|c| 0.1 * c[0] as f64 - 0.05 * c[1] as f64 + 0.2 * c[2] as f64 + 1.0)
            .collect();
        let fit: Vec<usize> = (0..n).collect();
        let mut buf = Vec::new();
        let coef = grid.fit(&fit, &coords, &target, &mut buf).unwrap();
        for (i, c) in coords.iter().enumerate() {
            assert!(
                (grid.evaluate(&coef, c) - target[i]).abs() < 1e-6,
                "voxel {i}"
            );
        }
    }

    fn tissue_phantom_for_tests(n: usize, bias: f64, noise: f64, seed: u64) -> TissuePhantom<f64> {
        let opts = TissueOptions {
            bias_strength: bias,
            noise_sigma: noise,
            seed,
            ..TissueOptions::default()
        };
        tissue::<f64>(&[n, n, n], &opts).unwrap()
    }

    fn coefficient_of_variation(values: &[f64], labels: &[u8], label: u8) -> f64 {
        let vals: Vec<f64> = values
            .iter()
            .zip(labels)
            .filter(|(_, &l)| l == label)
            .map(|(&v, _)| v)
            .collect();
        let m = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / vals.len() as f64;
        libm::sqrt(var) / m
    }

    fn pearson(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            sab += (x - ma) * (y - mb);
            saa += (x - ma) * (x - ma);
            sbb += (y - mb) * (y - mb);
        }
        sab / libm::sqrt(saa * sbb)
    }

    #[test]
    fn n4_reduces_within_tissue_variation_on_phantom() {
        let p = tissue_phantom_for_tests(32, 0.3, 10.0, 3);
        let mask = p.labels.map(|l| u8::from(l > 0));
        let res = n4_bias_correct(&p.intensity, Some(&mask), &N4Options::default()).unwrap();
        let input = p.intensity.data();
        let corrected = res.corrected.data();
        for label in 1..=3u8 {
            let before = coefficient_of_variation(input, p.labels.data(), label);
            let after = coefficient_of_variation(corrected, p.labels.data(), label);
            assert!(after < before, "label {label}: {after} !< {before}");
        }
        let inside: Vec<usize> = (0..p.labels.len())
            .filter(|&i| p.labels.data()[i] > 0)
            .collect();
        let est: Vec<f64> = inside
            .iter()
            .map(|&i| libm::log(res.bias.data()[i]))
            .collect();
        let truth: Vec<f64> = inside
            .iter()
            .map(|&i| libm::log(p.bias.data()[i]))
            .collect();
        let r = pearson(&est, &truth);
        assert!(r > 0.9, "correlation {r}");
    }

    #[test]
    fn dft_round_trip() {
        let x = [1.0, -2.0, 0.5, 3.0, 0.0];
        let zeros = [0.0; 5];
        let (re, im) = dft(&x, &zeros, false);
        let (back, _) = dft(&re, &im, true);
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn cholesky_solves_small_spd_system() {
        // [[4, 1], [1, 3]] x = [1, 2] gives x = [1/11, 7/11].
        let mut a = vec![4.0, 1.0, 1.0, 3.0];
        let mut b = vec![1.0, 2.0];
        assert!(solve_spd(&mut a, &mut b, 2));
        assert!((b[0] - 1.0 / 11.0).abs() < 1e-12);
        assert!((b[1] - 7.0 / 11.0).abs() < 1e-12);
    }
}
