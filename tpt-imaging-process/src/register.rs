//! Rigid-family and affine registration of two images.
//!
//! The fixed image is the reference. [`register`] finds a transform that maps
//! physical points of the fixed image onto the moving image. Optimisation is
//! derivative-free (in-house Nelder-Mead simplex) and runs coarse to fine over
//! a pyramid of the fixed image.
//!
//! Transform families, from fewest to most degrees of freedom: translation,
//! rigid (rotation), similarity (rotation and one isotropic scale) and affine
//! (any linear map). Similarity measures: mean squared difference; mutual
//! information with 32-bin histograms; Mattes mutual information, which uses a
//! Parzen window with a cubic B-spline kernel and a configurable bin count;
//! normalised mutual information; and correlation.
//!
//! Limitation: every voxel of each pyramid level is evaluated on every metric
//! evaluation, and there is no voxel subsampling yet, so large volumes are
//! slow. The `rayon` feature splits the per-sample work across threads.

use tpt_imaging_core::{
    resample, Affine, BorderPolicy, Coords, Error, Geometry, Image, Interpolator, Pixel, Result,
};

use crate::{gaussian_smooth, map_indexed, to_f64s};

/// Which family of transforms to search over.
///
/// ```
/// use tpt_imaging_process::TransformKind;
/// assert_eq!(TransformKind::default(), TransformKind::Rigid);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TransformKind {
    /// Translation only (`rank` parameters).
    Translation,
    /// Translation plus rotation about the fixed image centre (3 degrees of
    /// freedom in 2-D, 6 in 3-D).
    #[default]
    Rigid,
    /// Rigid plus one isotropic scale factor about the fixed image centre
    /// (4 degrees of freedom in 2-D, 7 in 3-D).
    Similarity,
    /// Translation plus a general linear map about the fixed image centre
    /// (6 degrees of freedom in 2-D, 12 in 3-D).
    Affine,
}

/// Similarity measure to minimise.
///
/// ```
/// use tpt_imaging_process::Metric;
/// assert_eq!(Metric::default(), Metric::MeanSquares);
/// let mattes = Metric::MattesMutualInformation { bins: 24 };
/// assert_ne!(mattes, Metric::MutualInformation);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Metric {
    /// Mean of squared intensity differences over the overlap.
    #[default]
    MeanSquares,
    /// Negative mutual information over the overlap, from 32-bin histograms.
    MutualInformation,
    /// Negative normalised mutual information `(H(F) + H(M)) / H(F, M)`
    /// over the overlap, from 32-bin histograms (Studholme et al.).
    NormalizedMutualInformation,
    /// Negative Pearson correlation coefficient over the overlap.
    NormalizedCrossCorrelation,
    /// Negative Mattes mutual information (Mattes et al. 2003): a joint
    /// histogram of `bins` x `bins` cells, filled with a cubic B-spline
    /// Parzen window. `bins` must be at least 8.
    MattesMutualInformation {
        /// Histogram bins per image.
        bins: usize,
    },
}

/// Which fixed-image voxels the similarity metric uses, at each pyramid level.
///
/// Fewer samples make each evaluation faster and the cost noisier. The cost is
/// still a deterministic function of the parameters, so the optimiser stays repeatable.
///
/// # Example
/// ```
/// use tpt_imaging_process::{RegistrationOptions, Sampling};
/// // Use about one voxel in ten. The same seed gives the same voxels.
/// let options = RegistrationOptions {
///     sampling: Sampling::Random { fraction: 0.1, seed: 42 },
///     ..Default::default()
/// };
/// assert_eq!(options.sampling, Sampling::Random { fraction: 0.1, seed: 42 });
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Sampling {
    /// Every voxel of the level (the default).
    #[default]
    Dense,
    /// Every `step`-th voxel along each axis of the level grid. `step` must be at least 1.
    Regular {
        /// Stride along each axis, in voxels of the level grid.
        step: usize,
    },
    /// Each voxel is kept with probability `fraction`, chosen by a hash of `seed` and the
    /// voxel index. `fraction` must be in `(0, 1]`. The kept count is close to
    /// `fraction` times the voxel count, not exact.
    Random {
        /// Expected fraction of voxels kept.
        fraction: f64,
        /// Seed for the hash that chooses the voxels.
        seed: u64,
    },
}

/// Settings for [`register`].
///
/// Start from [`Default::default`] and override the fields you need.
///
/// ```
/// use tpt_imaging_process::{Metric, RegistrationOptions, TransformKind};
/// let options = RegistrationOptions {
///     transform: TransformKind::Affine,
///     metric: Metric::NormalizedCrossCorrelation,
///     shrink: vec![4, 2, 1],
///     ..Default::default()
/// };
/// assert_eq!(options.max_iterations, 300);
/// assert!(options.centre_init);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RegistrationOptions {
    /// Transform family.
    pub transform: TransformKind,
    /// Similarity measure.
    pub metric: Metric,
    /// Downsampling factor per pyramid level, coarse to fine. The last entry should be 1.
    pub shrink: Vec<usize>,
    /// Iteration limit per pyramid level.
    pub max_iterations: usize,
    /// Stop when the simplex's metric spread falls below this value.
    pub tolerance: f64,
    /// Start from the difference of intensity-weighted centroids.
    pub centre_init: bool,
    /// Which fixed-image voxels the metric samples at each level.
    pub sampling: Sampling,
}

impl Default for RegistrationOptions {
    fn default() -> Self {
        RegistrationOptions {
            transform: TransformKind::Rigid,
            metric: Metric::MeanSquares,
            shrink: vec![2, 1],
            max_iterations: 300,
            tolerance: 1e-9,
            centre_init: true,
            sampling: Sampling::Dense,
        }
    }
}

/// Result of [`register`].
///
/// `params` is laid out by transform family, in this order:
///
/// - translation: `t` (`rank` values);
/// - rigid: `t`, then rotation angles (one in 2-D; `x`, `y`, `z` in 3-D,
///   applied as `Rz * Ry * Rx`);
/// - similarity: `t`, the rotation angles, then `ln(scale)`;
/// - affine: `t`, then the `rank x rank` linear map in row-major order.
///
/// ```
/// use tpt_imaging_core::{Coords, Image};
/// use tpt_imaging_process::{register, RegistrationOptions};
/// let data: Vec<f64> = Coords::new(&[16, 16])
///     .map(|i| (i[0] + 2 * i[1]) as f64)
///     .collect();
/// let img = Image::from_vec(&[16, 16], data).unwrap();
/// // Default options: rigid family, so 2 translations and 1 rotation.
/// let reg = register(&img, &img, &RegistrationOptions::default()).unwrap();
/// assert_eq!(reg.params.len(), 3);
/// assert_eq!(reg.transform.rank(), 2);
/// assert!(reg.evaluations > 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Registration {
    /// Parameters of the chosen family, as described above.
    pub params: Vec<f64>,
    /// Map from fixed physical coordinates to moving physical coordinates.
    pub transform: Affine,
    /// Metric value at the solution (lower is better).
    pub cost: f64,
    /// Number of metric evaluations over all pyramid levels.
    pub evaluations: usize,
}

const HIST_BINS: usize = 32;
/// Overlaps smaller than this fraction of the level's voxels are rejected.
const MIN_OVERLAP: f64 = 0.1;
/// Histogram bins kept free at each end of a Mattes histogram, so that every
/// cubic B-spline support lies inside the histogram.
const MATTES_PAD: f64 = 2.0;
/// Smallest Mattes histogram accepted by [`register`].
const MATTES_MIN_BINS: usize = 8;

/// Number of parameters of `kind` in `rank` dimensions. Shared with the
/// transform file format.
pub(crate) fn param_count(kind: TransformKind, rank: usize) -> usize {
    let rotation = if rank == 2 { 1 } else { 3 };
    match kind {
        TransformKind::Translation => rank,
        TransformKind::Rigid => rank + rotation,
        TransformKind::Similarity => rank + rotation + 1,
        TransformKind::Affine => rank + rank * rank,
    }
}

/// Starting parameters: zero translation and rotation, identity linear map.
fn initial_params(kind: TransformKind, rank: usize) -> Vec<f64> {
    let mut params = vec![0.0; param_count(kind, rank)];
    if kind == TransformKind::Affine {
        for i in 0..rank {
            params[rank + i * rank + i] = 1.0;
        }
    }
    params
}

/// Rotation matrix (row-major) for `angles`.
fn rotation(rank: usize, angles: &[f64]) -> Vec<f64> {
    if rank == 2 {
        let (s, c) = angles[0].sin_cos();
        return vec![c, -s, s, c];
    }
    let (sa, ca) = angles[0].sin_cos();
    let (sb, cb) = angles[1].sin_cos();
    let (sg, cg) = angles[2].sin_cos();
    // Rz * Ry * Rx
    let rx = [1.0, 0.0, 0.0, 0.0, ca, -sa, 0.0, sa, ca];
    let ry = [cb, 0.0, sb, 0.0, 1.0, 0.0, -sb, 0.0, cb];
    let rz = [cg, -sg, 0.0, sg, cg, 0.0, 0.0, 0.0, 1.0];
    mat_mul(&mat_mul(&rz, &ry, 3), &rx, 3)
}

fn identity(rank: usize) -> Vec<f64> {
    let mut id = vec![0.0; rank * rank];
    for i in 0..rank {
        id[i * rank + i] = 1.0;
    }
    id
}

fn mat_mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
        }
    }
    out
}

/// Builds `p -> M (p - c) + c + t` as an affine map, where `M` is the linear
/// part of `kind` described by `params`.
fn build_transform(kind: TransformKind, rank: usize, params: &[f64], centre: &[f64]) -> Affine {
    let t = &params[..rank];
    let rest = &params[rank..];
    let m = match kind {
        TransformKind::Translation => identity(rank),
        TransformKind::Rigid => rotation(rank, rest),
        TransformKind::Similarity => {
            let angles = param_count(TransformKind::Rigid, rank) - rank;
            let scale = libm::exp(rest[angles]);
            rotation(rank, &rest[..angles])
                .into_iter()
                .map(|v| scale * v)
                .collect()
        }
        TransformKind::Affine => rest.to_vec(),
    };
    let b: Vec<f64> = (0..rank)
        .map(|i| {
            let mc: f64 = (0..rank).map(|j| m[i * rank + j] * centre[j]).sum();
            centre[i] + t[i] - mc
        })
        .collect();
    // Dimensions were checked by the caller, so construction cannot fail.
    Affine::new(rank, m, b).expect("transform dimensions are consistent")
}

/// Nelder-Mead simplex minimisation. Returns `(best point, best value, evaluations)`.
fn nelder_mead(
    f: &mut dyn FnMut(&[f64]) -> f64,
    x0: &[f64],
    step: &[f64],
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, f64, usize) {
    let n = x0.len();
    let mut pts: Vec<Vec<f64>> = vec![x0.to_vec()];
    for i in 0..n {
        let mut p = x0.to_vec();
        p[i] += step[i];
        pts.push(p);
    }
    let mut vals: Vec<f64> = pts.iter().map(|p| f(p)).collect();
    let mut evals = n + 1;

    for _ in 0..max_iter {
        let mut order: Vec<usize> = (0..=n).collect();
        order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
        pts = order.iter().map(|&i| pts[i].clone()).collect();
        vals = order.iter().map(|&i| vals[i]).collect();

        let spread = vals[n] - vals[0];
        let size = pts[1..]
            .iter()
            .flat_map(|p| p.iter().zip(&pts[0]).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max);
        if spread.abs() < tol && size < 1e-7 {
            break;
        }

        let centroid: Vec<f64> = (0..n)
            .map(|k| pts[..n].iter().map(|p| p[k]).sum::<f64>() / n as f64)
            .collect();
        let along = |t: f64| -> Vec<f64> {
            (0..n)
                .map(|k| centroid[k] + t * (centroid[k] - pts[n][k]))
                .collect()
        };

        let xr = along(1.0);
        let fr = f(&xr);
        evals += 1;
        if fr < vals[0] {
            let xe = along(2.0);
            let fe = f(&xe);
            evals += 1;
            if fe < fr {
                pts[n] = xe;
                vals[n] = fe;
            } else {
                pts[n] = xr;
                vals[n] = fr;
            }
        } else if fr < vals[n - 1] {
            pts[n] = xr;
            vals[n] = fr;
        } else {
            let outside = fr < vals[n];
            let xc: Vec<f64> = if outside {
                (0..n)
                    .map(|k| centroid[k] + 0.5 * (xr[k] - centroid[k]))
                    .collect()
            } else {
                (0..n)
                    .map(|k| centroid[k] - 0.5 * (centroid[k] - pts[n][k]))
                    .collect()
            };
            let fc = f(&xc);
            evals += 1;
            let accept = if outside { fc <= fr } else { fc < vals[n] };
            if accept {
                pts[n] = xc;
                vals[n] = fc;
            } else {
                for i in 1..=n {
                    let shrunk: Vec<f64> = (0..n)
                        .map(|k| pts[0][k] + 0.5 * (pts[i][k] - pts[0][k]))
                        .collect();
                    vals[i] = f(&shrunk);
                    pts[i] = shrunk;
                    evals += 1;
                }
            }
        }
    }
    let best = (0..=n)
        .min_by(|&a, &b| vals[a].total_cmp(&vals[b]))
        .unwrap_or(0);
    (pts[best].clone(), vals[best], evals)
}

/// For each voxel of a grid of `shape` (in linear order), whether the sampling keeps it.
fn selected_voxels(shape: &[usize], sampling: Sampling) -> Vec<bool> {
    let n: usize = shape.iter().product();
    match sampling {
        Sampling::Dense => vec![true; n],
        Sampling::Regular { step } => Coords::new(shape)
            .map(|index| index.iter().all(|&i| i % step == 0))
            .collect(),
        Sampling::Random { fraction, seed } => (0..n)
            .map(|i| unit_hash(seed, i as u64) < fraction)
            .collect(),
    }
}

/// A value in `[0, 1)` from `seed` and `index`, by the SplitMix64 finaliser.
fn unit_hash(seed: u64, index: u64) -> f64 {
    let mut z = seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The fixed level's values and physical sample positions, at the voxels the sampling keeps.
fn sampled_level(level: &Image<f64>, sampling: Sampling) -> (Vec<f64>, Vec<f64>) {
    let all_values = to_f64s(level);
    let affine = level.geometry().voxel_to_physical();
    let kept = selected_voxels(level.shape(), sampling);
    let rank = level.rank();
    let mut values = Vec::with_capacity(kept.len());
    let mut points = Vec::with_capacity(kept.len() * rank);
    for (linear, index) in Coords::new(level.shape()).enumerate() {
        if !kept[linear] {
            continue;
        }
        values.push(all_values[linear]);
        let idx: Vec<f64> = index.iter().map(|&i| i as f64).collect();
        points.extend(affine.apply(&idx));
    }
    (values, points)
}

/// Fixed-level samples and the moving image they are compared with.
struct Problem<'a> {
    kind: TransformKind,
    metric: Metric,
    rank: usize,
    centre: Vec<f64>,
    /// Physical position of each fixed sample, flattened (`rank` values each).
    points: Vec<f64>,
    fixed_values: Vec<f64>,
    fixed_range: (f64, f64),
    /// Moving image as `f64` samples on its own grid.
    moving: &'a Image<f64>,
    moving_to_voxel: Affine,
    moving_range: (f64, f64),
}

impl Problem<'_> {
    fn cost(&self, params: &[f64]) -> f64 {
        let t = build_transform(self.kind, self.rank, params, &self.centre);
        let shape = self.moving.shape();
        // Each sample is independent, and `map_indexed` keeps the order, so the
        // sums below are the same with or without the `rayon` feature.
        let samples = map_indexed(self.fixed_values.len(), |k| {
            let p = &self.points[k * self.rank..(k + 1) * self.rank];
            let q = self.moving_to_voxel.apply(&t.apply(p));
            let inside = q
                .iter()
                .zip(shape)
                .all(|(&v, &n)| v >= 0.0 && v <= (n - 1) as f64);
            inside.then(|| {
                let m = self
                    .moving
                    .sample(&q, Interpolator::Linear, BorderPolicy::Clamp);
                (self.fixed_values[k], m)
            })
        });
        let pairs: Vec<(f64, f64)> = samples.into_iter().flatten().collect();
        let needed = (MIN_OVERLAP * self.fixed_values.len() as f64).max(10.0);
        if (pairs.len() as f64) < needed {
            return f64::MAX;
        }
        match self.metric {
            Metric::MeanSquares => {
                pairs.iter().map(|&(f, m)| (f - m) * (f - m)).sum::<f64>() / pairs.len() as f64
            }
            Metric::MutualInformation => {
                -histogram_stats(&pairs, self.fixed_range, self.moving_range).mutual_information()
            }
            Metric::NormalizedMutualInformation => {
                -histogram_stats(&pairs, self.fixed_range, self.moving_range)
                    .normalized_mutual_information()
            }
            Metric::NormalizedCrossCorrelation => -correlation(&pairs),
            Metric::MattesMutualInformation { bins } => {
                -mattes_mutual_information(&pairs, self.fixed_range, self.moving_range, bins)
            }
        }
    }
}

fn bin_of(v: f64, (lo, hi): (f64, f64)) -> usize {
    if hi <= lo {
        return 0;
    }
    let b = ((v - lo) / (hi - lo) * HIST_BINS as f64).floor();
    b.clamp(0.0, (HIST_BINS - 1) as f64) as usize
}

/// Marginal and joint entropies (in nats) of the binned overlap.
struct HistogramStats {
    fixed: f64,
    moving: f64,
    joint: f64,
}

impl HistogramStats {
    fn mutual_information(&self) -> f64 {
        self.fixed + self.moving - self.joint
    }

    fn normalized_mutual_information(&self) -> f64 {
        if self.joint <= 0.0 {
            // A single joint bin carries no information; treat as no overlap gain.
            return 1.0;
        }
        (self.fixed + self.moving) / self.joint
    }
}

fn histogram_stats(pairs: &[(f64, f64)], fr: (f64, f64), mr: (f64, f64)) -> HistogramStats {
    let mut counts = vec![0.0f64; HIST_BINS * HIST_BINS];
    for &(f, m) in pairs {
        counts[bin_of(f, fr) * HIST_BINS + bin_of(m, mr)] += 1.0;
    }
    let total = pairs.len() as f64;
    let mut pf = [0.0f64; HIST_BINS];
    let mut pm = [0.0f64; HIST_BINS];
    let mut joint = 0.0;
    for i in 0..HIST_BINS {
        for j in 0..HIST_BINS {
            let p = counts[i * HIST_BINS + j] / total;
            pf[i] += p;
            pm[j] += p;
            if p > 0.0 {
                joint -= p * libm::log(p);
            }
        }
    }
    let entropy = |marginal: &[f64; HIST_BINS]| -> f64 {
        marginal
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * libm::log(p))
            .sum()
    };
    HistogramStats {
        fixed: entropy(&pf),
        moving: entropy(&pm),
        joint,
    }
}

/// Cubic B-spline Parzen window `B3(x)`. Its integer shifts sum to one.
fn cubic_bspline(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        2.0 / 3.0 - a * a + a * a * a / 2.0
    } else if a < 2.0 {
        let t = 2.0 - a;
        t * t * t / 6.0
    } else {
        0.0
    }
}

/// Continuous histogram position of intensity `v`, in `[MATTES_PAD, bins - 1 - MATTES_PAD]`.
fn mattes_position(v: f64, (lo, hi): (f64, f64), bins: usize) -> f64 {
    let top = (bins - 1) as f64 - MATTES_PAD;
    if hi <= lo {
        return f64::midpoint(MATTES_PAD, top);
    }
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    MATTES_PAD + t * (top - MATTES_PAD)
}

/// Mattes mutual information `H(F) + H(M) - H(F, M)` in nats, from a joint
/// histogram filled with a cubic B-spline Parzen window (Mattes et al. 2003).
fn mattes_mutual_information(
    pairs: &[(f64, f64)],
    fr: (f64, f64),
    mr: (f64, f64),
    bins: usize,
) -> f64 {
    let mut joint = vec![0.0f64; bins * bins];
    for &(f, m) in pairs {
        let x = mattes_position(f, fr, bins);
        let y = mattes_position(m, mr, bins);
        let x0 = x.floor() as isize - 1;
        let y0 = y.floor() as isize - 1;
        for i in 0..4isize {
            let bi = x0 + i;
            if bi < 0 || bi >= bins as isize {
                continue;
            }
            let wx = cubic_bspline(x - bi as f64);
            for j in 0..4isize {
                let bj = y0 + j;
                if bj < 0 || bj >= bins as isize {
                    continue;
                }
                joint[bi as usize * bins + bj as usize] += wx * cubic_bspline(y - bj as f64);
            }
        }
    }
    let total: f64 = joint.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut pf = vec![0.0f64; bins];
    let mut pm = vec![0.0f64; bins];
    let mut h_joint = 0.0;
    for i in 0..bins {
        for j in 0..bins {
            let p = joint[i * bins + j] / total;
            pf[i] += p;
            pm[j] += p;
            if p > 0.0 {
                h_joint -= p * libm::log(p);
            }
        }
    }
    let entropy = |marginal: &[f64]| -> f64 {
        marginal
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * libm::log(p))
            .sum()
    };
    entropy(&pf) + entropy(&pm) - h_joint
}

/// Pearson correlation of the overlap pairs; `0` when either side is constant.
fn correlation(pairs: &[(f64, f64)]) -> f64 {
    let n = pairs.len() as f64;
    let mean_f = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let mean_m = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut cov, mut var_f, mut var_m) = (0.0, 0.0, 0.0);
    for &(f, m) in pairs {
        let (df, dm) = (f - mean_f, m - mean_m);
        cov += df * dm;
        var_f += df * df;
        var_m += dm * dm;
    }
    let denom = libm::sqrt(var_f * var_m);
    if denom <= f64::EPSILON {
        0.0
    } else {
        cov / denom
    }
}

fn range_of(v: &[f64]) -> (f64, f64) {
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lo, hi)
}

/// Builds an `f64` image from `data` and sets its geometry.
fn with_geometry(shape: &[usize], data: Vec<f64>, geometry: &Geometry) -> Result<Image<f64>> {
    let mut img = Image::from_vec(shape, data)?;
    img.set_geometry(geometry.clone())?;
    Ok(img)
}

/// Fixed image at pyramid factor `s`: smoothed with sigma `s / 2` voxels, then
/// resampled on a grid `s` times coarser. Factor 1 returns the image unchanged.
fn pyramid_level(
    shape: &[usize],
    geometry: &Geometry,
    values: &[f64],
    s: usize,
) -> Result<Image<f64>> {
    let base = with_geometry(shape, values.to_vec(), geometry)?;
    if s == 1 {
        return Ok(base);
    }
    let rank = base.rank();
    let smooth = gaussian_smooth(&base, &vec![s as f64 / 2.0; rank], BorderPolicy::Clamp)?;
    let coarse_shape: Vec<usize> = shape.iter().map(|&n| n.div_ceil(s)).collect();
    let spacing: Vec<f64> = geometry.spacing().iter().map(|&v| v * s as f64).collect();
    let coarse = Geometry::new(
        spacing,
        geometry.origin().to_vec(),
        geometry.direction().to_vec(),
    )?;
    resample(
        &smooth,
        &coarse_shape,
        &coarse,
        Interpolator::Linear,
        BorderPolicy::Clamp,
    )
}

/// Physical centre of a grid: the physical position of its middle index.
fn grid_centre(shape: &[usize], geometry: &Geometry) -> Vec<f64> {
    let mid: Vec<f64> = shape.iter().map(|&n| (n as f64 - 1.0) / 2.0).collect();
    geometry.voxel_to_physical().apply(&mid)
}

/// Intensity-weighted centroid in physical space of an image.
fn centroid<T: Pixel>(img: &Image<T>) -> Vec<f64> {
    let rank = img.rank();
    let values = to_f64s(img);
    let (lo, _) = range_of(&values);
    let affine = img.geometry().voxel_to_physical();
    let mut sum = vec![0.0; rank];
    let mut total = 0.0;
    for (lin, index) in Coords::new(img.shape()).enumerate() {
        let w = values[lin] - lo;
        let p = affine.apply(&index.iter().map(|&i| i as f64).collect::<Vec<_>>());
        for k in 0..rank {
            sum[k] += w * p[k];
        }
        total += w;
    }
    if total > 0.0 {
        sum.iter().map(|s| s / total).collect()
    } else {
        grid_centre(img.shape(), img.geometry())
    }
}

/// Finds the transform that aligns `moving` to `fixed`.
///
/// Both images must have the same rank, 2 or 3. Returns an error otherwise.
/// A Mattes metric with fewer than 8 bins, or a zero shrink factor, is also
/// rejected.
///
/// ```
/// use tpt_imaging_core::{Coords, Image};
/// use tpt_imaging_process::{register, RegistrationOptions, TransformKind};
///
/// // A smooth blob, and a copy shifted by (2, -1) voxels.
/// let blob = |c: [f64; 2]| {
///     let data: Vec<f64> = Coords::new(&[32, 32])
///         .map(|i| {
///             let d2 = (i[0] as f64 - c[0]).powi(2) + (i[1] as f64 - c[1]).powi(2);
///             (-d2 / 18.0).exp()
///         })
///         .collect();
///     Image::from_vec(&[32, 32], data).unwrap()
/// };
/// let fixed = blob([15.0, 15.0]);
/// let moving = blob([17.0, 14.0]);
/// let options = RegistrationOptions { transform: TransformKind::Translation, ..Default::default() };
/// let reg = register(&fixed, &moving, &options).unwrap();
/// assert!((reg.params[0] - 2.0).abs() < 0.5);
/// assert!((reg.params[1] + 1.0).abs() < 0.5);
/// ```
pub fn register<T: Pixel, U: Pixel>(
    fixed: &Image<T>,
    moving: &Image<U>,
    options: &RegistrationOptions,
) -> Result<Registration> {
    let rank = fixed.rank();
    if moving.rank() != rank {
        return Err(Error::RankMismatch {
            expected: rank,
            actual: moving.rank(),
        });
    }
    if rank != 2 && rank != 3 {
        return Err(Error::RankMismatch {
            expected: 3,
            actual: rank,
        });
    }
    if options.shrink.is_empty() || options.shrink.contains(&0) {
        return Err(Error::EmptyShape);
    }
    if let Metric::MattesMutualInformation { bins } = options.metric {
        if bins < MATTES_MIN_BINS {
            return Err(Error::EmptyShape);
        }
    }
    match options.sampling {
        Sampling::Dense => {}
        Sampling::Regular { step } if step >= 1 => {}
        Sampling::Random { fraction, .. } if fraction > 0.0 && fraction <= 1.0 => {}
        _ => return Err(Error::EmptyShape),
    }

    let kind = options.transform;
    let n_params = param_count(kind, rank);
    let mut params = initial_params(kind, rank);
    let full_centre = grid_centre(fixed.shape(), fixed.geometry());
    if options.centre_init {
        let cf = centroid(fixed);
        let cm = centroid(moving);
        for k in 0..rank {
            params[k] = cm[k] - cf[k];
        }
    }

    let moving_values = to_f64s(moving);
    let moving_range = range_of(&moving_values);
    let moving_image = with_geometry(moving.shape(), moving_values, moving.geometry())?;
    let moving_to_voxel = moving.geometry().physical_to_voxel()?;
    let fixed_full = to_f64s(fixed);

    let mut evaluations = 0usize;
    let mut cost = f64::MAX;
    for &s in &options.shrink {
        // Pyramid level: smooth with sigma = s / 2 voxels, then sample on a grid s times coarser.
        let level = pyramid_level(fixed.shape(), fixed.geometry(), &fixed_full, s)?;

        let level_geometry = level.geometry().clone();
        let (level_values, points) = sampled_level(&level, options.sampling);
        let problem = Problem {
            kind,
            metric: options.metric,
            rank,
            centre: full_centre.clone(),
            points,
            fixed_range: range_of(&level_values),
            fixed_values: level_values,
            moving: &moving_image,
            moving_to_voxel: moving_to_voxel.clone(),
            moving_range,
        };

        // Translations move by about two voxels; rotation, scale and matrix
        // entries move by 0.05 (radians, log-scale or unit-free).
        let spacing_mean: f64 = level_geometry.spacing().iter().sum::<f64>() / rank as f64;
        let mut step = vec![spacing_mean * 2.0; n_params];
        for s in step.iter_mut().skip(rank) {
            *s = 0.05;
        }
        let mut count = 0usize;
        let mut f = |p: &[f64]| {
            count += 1;
            problem.cost(p)
        };
        let (best, best_cost, _) = nelder_mead(
            &mut f,
            &params,
            &step,
            options.max_iterations,
            options.tolerance,
        );
        evaluations += count;
        params = best;
        cost = best_cost;
    }

    let transform = build_transform(kind, rank, &params, &full_centre);
    Ok(Registration {
        params,
        transform,
        cost,
        evaluations,
    })
}

/// Resamples `moving` onto the grid described by `shape` and `geometry`, using `reg`.
///
/// Each fixed voxel is mapped to moving space and sampled with `method`.
/// Samples outside the moving image take `border`'s value.
///
/// ```
/// use tpt_imaging_core::{Affine, BorderPolicy, Image, Interpolator};
/// use tpt_imaging_process::{apply_registration, Registration};
/// let img = Image::from_vec(&[3], vec![1.0f64, 2.0, 3.0]).unwrap();
/// // The identity transform resamples the moving image unchanged.
/// let reg = Registration {
///     params: vec![0.0],
///     transform: Affine::identity(1).unwrap(),
///     cost: 0.0,
///     evaluations: 0,
/// };
/// let out = apply_registration(
///     &img,
///     img.shape(),
///     img.geometry(),
///     &reg,
///     Interpolator::Linear,
///     BorderPolicy::Zero,
/// )
/// .unwrap();
/// assert_eq!(out.data(), img.data());
/// ```
pub fn apply_registration<U: Pixel>(
    moving: &Image<U>,
    shape: &[usize],
    geometry: &Geometry,
    reg: &Registration,
    method: Interpolator,
    border: BorderPolicy,
) -> Result<Image<U>> {
    if shape.len() != moving.rank() {
        return Err(Error::RankMismatch {
            expected: moving.rank(),
            actual: shape.len(),
        });
    }
    let to_voxel = moving.geometry().physical_to_voxel()?;
    let fixed_to_phys = geometry.voxel_to_physical();
    let data: Vec<U> = Coords::new(shape)
        .map(|index| {
            let idx: Vec<f64> = index.iter().map(|&i| i as f64).collect();
            let p = fixed_to_phys.apply(&idx);
            let q = to_voxel.apply(&reg.transform.apply(&p));
            U::from_f64(moving.sample(&q, method, border))
        })
        .collect();
    let mut out = Image::from_vec(shape, data)?;
    out.set_geometry(geometry.clone())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(shape: &[usize], centre: &[f64], sigma: f64) -> Image<f64> {
        let data: Vec<f64> = Coords::new(shape)
            .map(|i| {
                let d2: f64 = i
                    .iter()
                    .zip(centre)
                    .map(|(&a, &c)| (a as f64 - c).powi(2))
                    .sum();
                (-d2 / (2.0 * sigma * sigma)).exp()
            })
            .collect();
        Image::from_vec(shape, data).unwrap()
    }

    #[test]
    fn nelder_mead_finds_a_quadratic_minimum() {
        let mut f = |p: &[f64]| (p[0] - 1.5).powi(2) + 2.0 * (p[1] + 0.5).powi(2);
        let (x, v, _) = nelder_mead(&mut f, &[0.0, 0.0], &[1.0, 1.0], 500, 1e-12);
        assert!(
            (x[0] - 1.5).abs() < 1e-3 && (x[1] + 0.5).abs() < 1e-3,
            "{x:?}"
        );
        assert!(v < 1e-6);
    }

    #[test]
    fn translation_is_recovered_with_mean_squares() {
        let shape = [40, 40];
        let fixed = blob(&shape, &[18.0, 20.0], 4.0);
        let moving = blob(&shape, &[21.0, 17.0], 4.0);
        let opts = RegistrationOptions {
            transform: TransformKind::Translation,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        assert!((reg.params[0] - 3.0).abs() < 0.3, "{:?}", reg.params);
        assert!((reg.params[1] + 3.0).abs() < 0.3, "{:?}", reg.params);
    }

    fn sampled_translation(sampling: Sampling) -> Registration {
        let shape = [40, 40];
        let fixed = blob(&shape, &[18.0, 20.0], 4.0);
        let moving = blob(&shape, &[21.0, 17.0], 4.0);
        let opts = RegistrationOptions {
            transform: TransformKind::Translation,
            sampling,
            ..Default::default()
        };
        register(&fixed, &moving, &opts).unwrap()
    }

    #[test]
    fn regular_sampling_recovers_the_same_translation() {
        let dense = sampled_translation(Sampling::Dense);
        let sparse = sampled_translation(Sampling::Regular { step: 2 });
        assert!((sparse.params[0] - 3.0).abs() < 0.3, "{:?}", sparse.params);
        assert!((sparse.params[1] + 3.0).abs() < 0.3, "{:?}", sparse.params);
        for (a, b) in dense.params.iter().zip(&sparse.params) {
            assert!(
                (a - b).abs() < 0.3,
                "dense {:?} sparse {:?}",
                dense.params,
                sparse.params
            );
        }
    }

    #[test]
    fn random_sampling_is_repeatable_and_recovers_the_translation() {
        let a = sampled_translation(Sampling::Random {
            fraction: 0.25,
            seed: 7,
        });
        let b = sampled_translation(Sampling::Random {
            fraction: 0.25,
            seed: 7,
        });
        assert_eq!(a.params, b.params, "same seed must give the same result");
        assert!((a.params[0] - 3.0).abs() < 0.5, "{:?}", a.params);
        assert!((a.params[1] + 3.0).abs() < 0.5, "{:?}", a.params);
    }

    #[test]
    fn selected_voxels_keeps_the_expected_share() {
        let dense = selected_voxels(&[10, 10], Sampling::Dense);
        assert!(dense.iter().all(|&k| k));
        let reg = selected_voxels(&[10, 10], Sampling::Regular { step: 3 });
        // Indices 0, 3, 6, 9 along each axis: 4 x 4 = 16 voxels.
        assert_eq!(reg.iter().filter(|&&k| k).count(), 16);
        let rnd = selected_voxels(
            &[100, 100],
            Sampling::Random {
                fraction: 0.2,
                seed: 1,
            },
        );
        let share = rnd.iter().filter(|&&k| k).count() as f64 / 10_000.0;
        assert!((share - 0.2).abs() < 0.02, "share {share}");
    }

    #[test]
    fn invalid_sampling_is_rejected() {
        let img = blob(&[20, 20], &[10.0, 10.0], 3.0);
        for sampling in [
            Sampling::Regular { step: 0 },
            Sampling::Random {
                fraction: 0.0,
                seed: 0,
            },
            Sampling::Random {
                fraction: 1.5,
                seed: 0,
            },
            Sampling::Random {
                fraction: f64::NAN,
                seed: 0,
            },
        ] {
            let opts = RegistrationOptions {
                sampling,
                ..Default::default()
            };
            assert!(register(&img, &img, &opts).is_err(), "{sampling:?}");
        }
    }

    #[test]
    fn translation_is_recovered_with_mutual_information_on_inverted_contrast() {
        let shape = [40, 40];
        let fixed = blob(&shape, &[18.0, 20.0], 4.0);
        let inverted: Vec<f64> = blob(&shape, &[21.0, 17.0], 4.0)
            .data()
            .iter()
            .map(|v| 1.0 - v)
            .collect();
        let moving = Image::from_vec(&shape, inverted).unwrap();
        let opts = RegistrationOptions {
            transform: TransformKind::Translation,
            metric: Metric::MutualInformation,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        assert!((reg.params[0] - 3.0).abs() < 0.5, "{:?}", reg.params);
        assert!((reg.params[1] + 3.0).abs() < 0.5, "{:?}", reg.params);
    }

    #[test]
    fn translation_is_recovered_with_nmi_and_ncc() {
        let shape = [40, 40];
        let fixed = blob(&shape, &[18.0, 20.0], 4.0);
        let moving = blob(&shape, &[21.0, 17.0], 4.0);
        for metric in [
            Metric::NormalizedMutualInformation,
            Metric::NormalizedCrossCorrelation,
        ] {
            let opts = RegistrationOptions {
                transform: TransformKind::Translation,
                metric,
                ..Default::default()
            };
            let reg = register(&fixed, &moving, &opts).unwrap();
            assert!(
                (reg.params[0] - 3.0).abs() < 0.5,
                "{metric:?} {:?}",
                reg.params
            );
            assert!(
                (reg.params[1] + 3.0).abs() < 0.5,
                "{metric:?} {:?}",
                reg.params
            );
        }
    }

    #[test]
    fn correlation_is_one_for_affine_copies_and_minus_one_for_negatives() {
        let pairs: Vec<(f64, f64)> = (0..20_i32)
            .map(|i| (f64::from(i), 3.0 * f64::from(i) + 7.0))
            .collect();
        assert!((correlation(&pairs) - 1.0).abs() < 1e-12);
        let negated: Vec<(f64, f64)> = pairs.iter().map(|&(f, m)| (f, -m)).collect();
        assert!((correlation(&negated) + 1.0).abs() < 1e-12);
        let flat: Vec<(f64, f64)> = (0..20_i32).map(|i| (f64::from(i), 5.0)).collect();
        assert_eq!(correlation(&flat), 0.0);
    }

    #[test]
    fn nmi_of_identical_uniform_content_is_two() {
        // With identical, uniformly spread pairs, H(F) = H(M) = H(F, M) = ln(32),
        // so NMI = (H(F) + H(M)) / H(F, M) = 2.
        let same: Vec<(f64, f64)> = (0..1024)
            .map(|i| {
                let v = f64::from(i % 32);
                (v, v)
            })
            .collect();
        let stats = histogram_stats(&same, (0.0, 31.0), (0.0, 31.0));
        let nmi = stats.normalized_mutual_information();
        assert!((nmi - 2.0).abs() < 1e-9, "{nmi}");
        assert!(stats.mutual_information() > 0.0);
    }

    #[test]
    fn identical_images_need_no_correction() {
        let shape = [24, 24, 12];
        let img = blob(&shape, &[10.0, 12.0, 6.0], 3.0);
        let reg = register(&img, &img, &RegistrationOptions::default()).unwrap();
        assert!(
            reg.params.iter().all(|p| p.abs() < 0.05),
            "{:?}",
            reg.params
        );
    }

    #[test]
    fn apply_registration_moves_the_content_back() {
        let shape = [40, 40];
        let fixed = blob(&shape, &[18.0, 20.0], 4.0);
        let moving = blob(&shape, &[21.0, 17.0], 4.0);
        let opts = RegistrationOptions {
            transform: TransformKind::Translation,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        let aligned = apply_registration(
            &moving,
            &shape,
            fixed.geometry(),
            &reg,
            Interpolator::Linear,
            BorderPolicy::Zero,
        )
        .unwrap();
        let err: f64 = aligned
            .data()
            .iter()
            .zip(fixed.data())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / fixed.len() as f64;
        assert!(err < 1e-3, "mean squared error {err}");
    }

    #[test]
    fn unsupported_rank_and_mismatch_are_rejected() {
        let four = Image::from_vec(&[2, 2, 2, 2], vec![0.0f64; 16]).unwrap();
        assert!(register(&four, &four, &RegistrationOptions::default()).is_err());
        let two = Image::from_vec(&[4, 4], vec![0.0f64; 16]).unwrap();
        assert!(register(&two, &four, &RegistrationOptions::default()).is_err());
    }

    #[test]
    fn parameter_counts_match_the_degrees_of_freedom() {
        assert_eq!(param_count(TransformKind::Translation, 2), 2);
        assert_eq!(param_count(TransformKind::Rigid, 2), 3);
        assert_eq!(param_count(TransformKind::Rigid, 3), 6);
        assert_eq!(param_count(TransformKind::Similarity, 2), 4);
        assert_eq!(param_count(TransformKind::Similarity, 3), 7);
        assert_eq!(param_count(TransformKind::Affine, 2), 6);
        assert_eq!(param_count(TransformKind::Affine, 3), 12);
    }

    #[test]
    fn similarity_parameters_build_scaled_rotations() {
        // Scale e^0.5 with a 90 degree rotation, about the origin, shifted by (1, 2).
        let params = [1.0, 2.0, std::f64::consts::FRAC_PI_2, 0.5];
        let t = build_transform(TransformKind::Similarity, 2, &params, &[0.0, 0.0]);
        let s = 0.5f64.exp();
        let m = t.matrix();
        assert!(
            (m[0] - 0.0).abs() < 1e-12 && (m[1] + s).abs() < 1e-12,
            "{m:?}"
        );
        assert!((m[2] - s).abs() < 1e-12 && (m[3]).abs() < 1e-12, "{m:?}");
        assert_eq!(t.translation().len(), 2);
        assert!((t.translation()[0] - 1.0).abs() < 1e-12);
        assert!((t.translation()[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn affine_parameters_are_the_linear_map() {
        let params = [0.5, -0.5, 1.0, 0.2, -0.1, 0.9];
        let t = build_transform(TransformKind::Affine, 2, &params, &[0.0, 0.0]);
        assert_eq!(t.matrix(), &[1.0, 0.2, -0.1, 0.9]);
        assert_eq!(t.translation(), &[0.5, -0.5]);
    }

    #[test]
    fn mattes_bspline_is_a_partition_of_unity() {
        for k in 0..10 {
            let x = f64::from(k) / 10.0;
            let total: f64 = (-3..=3).map(|i| cubic_bspline(x - f64::from(i))).sum();
            assert!((total - 1.0).abs() < 1e-12, "x={x} sum={total}");
        }
    }

    #[test]
    fn mattes_mutual_information_prefers_aligned_content() {
        let aligned: Vec<(f64, f64)> = (0..400)
            .map(|i| {
                let v = f64::from(i % 50);
                (v, v)
            })
            .collect();
        // Moving values from a multiplicative hash of the index: no relation to the fixed values.
        let shuffled: Vec<(f64, f64)> = (0u64..400)
            .map(|i| {
                let m = ((i * 2_654_435_761) >> 9) % 50;
                (f64::from((i % 50) as u32), f64::from(m as u32))
            })
            .collect();
        let bins = 16;
        let mi_aligned = mattes_mutual_information(&aligned, (0.0, 49.0), (0.0, 49.0), bins);
        let mi_shuffled = mattes_mutual_information(&shuffled, (0.0, 49.0), (0.0, 49.0), bins);
        assert!(mi_aligned > mi_shuffled + 0.5, "{mi_aligned} {mi_shuffled}");
        assert!(mi_shuffled >= -1e-9);
    }

    #[test]
    fn mattes_rejects_too_few_bins() {
        let img = blob(&[16, 16], &[8.0, 8.0], 3.0);
        let opts = RegistrationOptions {
            metric: Metric::MattesMutualInformation { bins: 4 },
            ..Default::default()
        };
        assert!(register(&img, &img, &opts).is_err());
    }

    #[test]
    fn mattes_recovers_translation_on_inverted_contrast() {
        let shape = [40, 40];
        let fixed = blob(&shape, &[18.0, 20.0], 4.0);
        let inverted: Vec<f64> = blob(&shape, &[21.0, 17.0], 4.0)
            .data()
            .iter()
            .map(|v| 1.0 - v)
            .collect();
        let moving = Image::from_vec(&shape, inverted).unwrap();
        let opts = RegistrationOptions {
            transform: TransformKind::Translation,
            metric: Metric::MattesMutualInformation { bins: 32 },
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        assert!((reg.params[0] - 3.0).abs() < 0.5, "{:?}", reg.params);
        assert!((reg.params[1] + 3.0).abs() < 0.5, "{:?}", reg.params);
    }

    /// Three Gaussian blobs of different widths at asymmetric positions. A single
    /// isotropic blob is invariant under rotation about its own centre, so the
    /// constellation is needed to make rotation, scale and shear observable.
    /// Each entry is `(centre, sigma, amplitude)`.
    const BLOBS: [([f64; 2], f64, f64); 3] = [
        ([14.0, 16.0], 3.0, 1.0),
        ([30.0, 12.0], 4.5, 0.7),
        ([24.0, 31.0], 2.5, 0.9),
    ];

    /// Image of [`BLOBS`] after the warp `warp`, evaluated analytically:
    /// `moving(q) = fixed(warp^-1 q)`, so `moving(T(p)) == fixed(p)` exactly.
    /// No interpolation error enters the comparison.
    fn synth(shape: &[usize], warp: &Affine) -> Image<f64> {
        let inv = warp.inverse().expect("test transform is invertible");
        let data: Vec<f64> = Coords::new(shape)
            .map(|j| {
                let jf: Vec<f64> = j.iter().map(|&v| v as f64).collect();
                let p = inv.apply(&jf);
                BLOBS
                    .iter()
                    .map(|&(c, sigma, amp)| {
                        let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
                        amp * (-d2 / (2.0 * sigma * sigma)).exp()
                    })
                    .sum()
            })
            .collect();
        Image::from_vec(shape, data).unwrap()
    }

    /// Affine map `x -> M (x - c) + c + t` with `c` the grid centre.
    fn about_centre(m: [f64; 4], t: [f64; 2], c: [f64; 2]) -> Affine {
        let b = vec![
            c[0] + t[0] - (m[0] * c[0] + m[1] * c[1]),
            c[1] + t[1] - (m[2] * c[0] + m[3] * c[1]),
        ];
        Affine::new(2, m.to_vec(), b).unwrap()
    }

    /// Largest distance between `a` and `b` over a grid of sample points.
    fn max_transform_error(a: &Affine, b: &Affine, shape: &[usize]) -> f64 {
        Coords::new(shape)
            .step_by(7)
            .map(|i| {
                let p: Vec<f64> = i.iter().map(|&v| v as f64).collect();
                let pa = a.apply(&p);
                let pb = b.apply(&p);
                pa.iter()
                    .zip(&pb)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn similarity_is_recovered_on_synthetic_blobs() {
        let shape = [48, 48];
        let fixed = synth(&shape, &Affine::identity(2).unwrap());
        // Scale 1.1, rotation 0.2 rad and shift (2, -1), about the grid centre.
        let (s, angle) = (1.1f64, 0.2f64);
        let (sa, ca) = angle.sin_cos();
        let truth = about_centre([s * ca, -s * sa, s * sa, s * ca], [2.0, -1.0], [23.5, 23.5]);
        let moving = synth(&shape, &truth);
        let opts = RegistrationOptions {
            transform: TransformKind::Similarity,
            max_iterations: 1500,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        let err = max_transform_error(&reg.transform, &truth, &shape);
        assert!(err < 0.5, "max displacement error {err} {:?}", reg.params);
    }

    #[test]
    fn affine_is_recovered_on_synthetic_blobs() {
        let shape = [48, 48];
        let fixed = synth(&shape, &Affine::identity(2).unwrap());
        // Anisotropic scale, shear and shift, about the grid centre.
        let truth = about_centre([1.05, 0.06, -0.04, 0.95], [1.5, -1.0], [23.5, 23.5]);
        let moving = synth(&shape, &truth);
        let opts = RegistrationOptions {
            transform: TransformKind::Affine,
            max_iterations: 3000,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        let err = max_transform_error(&reg.transform, &truth, &shape);
        assert!(err < 0.5, "max displacement error {err} {:?}", reg.params);
    }

    #[test]
    fn similarity_is_recovered_with_mattes_on_inverted_contrast() {
        let shape = [48, 48];
        let fixed = synth(&shape, &Affine::identity(2).unwrap());
        let (s, angle) = (1.1f64, 0.15f64);
        let (sa, ca) = angle.sin_cos();
        let truth = about_centre([s * ca, -s * sa, s * sa, s * ca], [2.0, -1.0], [23.5, 23.5]);
        let inverted: Vec<f64> = synth(&shape, &truth)
            .data()
            .iter()
            .map(|v| 1.0 - v)
            .collect();
        let moving = Image::from_vec(&shape, inverted).unwrap();
        let opts = RegistrationOptions {
            transform: TransformKind::Similarity,
            metric: Metric::MattesMutualInformation { bins: 32 },
            max_iterations: 1500,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        let err = max_transform_error(&reg.transform, &truth, &shape);
        assert!(err < 1.0, "max displacement error {err} {:?}", reg.params);
    }

    /// Four Gaussian blobs in a 3-D volume, at asymmetric positions with
    /// different widths and amplitudes. Each entry is `(centre, sigma, amplitude)`.
    const BLOBS_3D: [([f64; 3], f64, f64); 4] = [
        ([10.0, 12.0, 11.0], 3.0, 1.0),
        ([21.0, 9.0, 14.0], 2.5, 0.8),
        ([17.0, 21.0, 9.0], 3.5, 0.9),
        ([12.0, 20.0, 22.0], 2.0, 0.7),
    ];

    /// The 3-D constellation after `warp`, evaluated analytically:
    /// `moving(q) = fixed(warp^-1 q)`.
    fn synth_3d(shape: &[usize], warp: &Affine) -> Image<f64> {
        let inv = warp.inverse().expect("test transform is invertible");
        let data: Vec<f64> = Coords::new(shape)
            .map(|j| {
                let jf: Vec<f64> = j.iter().map(|&v| v as f64).collect();
                let p = inv.apply(&jf);
                BLOBS_3D
                    .iter()
                    .map(|&(c, sigma, amp)| {
                        let d2: f64 = p.iter().zip(&c).map(|(a, b)| (a - b).powi(2)).sum();
                        amp * (-d2 / (2.0 * sigma * sigma)).exp()
                    })
                    .sum()
            })
            .collect();
        Image::from_vec(shape, data).unwrap()
    }

    /// Largest distance between `a` and `b` over a sparse grid of 3-D sample points.
    fn max_transform_error_3d(a: &Affine, b: &Affine, shape: &[usize]) -> f64 {
        Coords::new(shape)
            .step_by(37)
            .map(|i| {
                let p: Vec<f64> = i.iter().map(|&v| v as f64).collect();
                a.apply(&p)
                    .iter()
                    .zip(&b.apply(&p))
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn similarity_is_recovered_on_synthetic_blobs_3d() {
        let shape = [32, 32, 32];
        let fixed = synth_3d(&shape, &Affine::identity(3).unwrap());
        // Scale 1.1, rotations (0.1, -0.15, 0.2) rad and shift (2, -1, 0.5), about the grid centre.
        let centre = [15.5; 3];
        let params = [2.0, -1.0, 0.5, 0.1, -0.15, 0.2, 1.1f64.ln()];
        let truth = build_transform(TransformKind::Similarity, 3, &params, &centre);
        let moving = synth_3d(&shape, &truth);
        let opts = RegistrationOptions {
            transform: TransformKind::Similarity,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        let err = max_transform_error_3d(&reg.transform, &truth, &shape);
        assert!(err < 0.5, "max displacement error {err} {:?}", reg.params);
    }

    #[test]
    fn affine_is_recovered_on_synthetic_blobs_3d() {
        let shape = [32, 32, 32];
        let fixed = synth_3d(&shape, &Affine::identity(3).unwrap());
        // Anisotropic scale, shear and shift, about the grid centre.
        let centre = [15.5; 3];
        let params = [
            1.5, -1.0, 0.5, //
            1.05, 0.06, -0.03, //
            -0.04, 0.95, 0.05, //
            0.02, -0.06, 1.1,
        ];
        let truth = build_transform(TransformKind::Affine, 3, &params, &centre);
        let moving = synth_3d(&shape, &truth);
        let opts = RegistrationOptions {
            transform: TransformKind::Affine,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        let err = max_transform_error_3d(&reg.transform, &truth, &shape);
        assert!(err < 0.5, "max displacement error {err} {:?}", reg.params);
    }
    /// The same 3-D affine recovery at 64 cubed, a size closer to brain-scan grids.
    /// Ignored by default because it is slow in debug builds. Run with
    /// `cargo test --release -p tpt-imaging-process -- --ignored affine_is_recovered_on_64_cubed`.
    #[test]
    #[ignore = "64-cubed registration; run in release mode with --ignored"]
    fn affine_is_recovered_on_64_cubed_blobs_3d() {
        let shape = [64, 64, 64];
        let fixed = synth_3d(&shape, &Affine::identity(3).unwrap());
        let centre = [31.5; 3];
        let params = [
            1.5, -1.0, 0.5, //
            1.05, 0.06, -0.03, //
            -0.04, 0.95, 0.05, //
            0.02, -0.06, 1.1,
        ];
        let truth = build_transform(TransformKind::Affine, 3, &params, &centre);
        let moving = synth_3d(&shape, &truth);
        let opts = RegistrationOptions {
            transform: TransformKind::Affine,
            ..Default::default()
        };
        let reg = register(&fixed, &moving, &opts).unwrap();
        let err = max_transform_error_3d(&reg.transform, &truth, &shape);
        assert!(err < 0.5, "max displacement error {err} {:?}", reg.params);
    }
}
