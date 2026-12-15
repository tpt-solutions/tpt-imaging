//! Intensity normalisation: white-matter peak matching and histogram matching.

use tpt_imaging_core::{Error, Image, Pixel, Result};

use crate::{from_f64s, to_f64s};

/// Result of [`wm_peak_match`].
///
/// ```
/// use tpt_imaging_core::phantom::{tissue, TissueOptions};
/// use tpt_imaging_process::wm_peak_match;
/// let img = tissue::<f64>(&[24, 24, 24], &TissueOptions::default()).unwrap().intensity;
/// let r = wm_peak_match(&img, 100.0, 1000.0, 64).unwrap();
/// // The scale maps the fitted peak onto the target.
/// assert!((r.scale * r.peak - 1000.0).abs() < 1e-9);
/// assert_eq!(r.image.shape(), img.shape());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PeakMatch {
    /// The rescaled image, `input * scale`.
    pub image: Image<f64>,
    /// Estimated white-matter peak in the input units.
    pub peak: f64,
    /// Multiplicative factor applied, `target / peak`.
    pub scale: f64,
}

/// Rescales an image so that its white-matter peak maps to `target`.
///
/// The peak is the mode of the histogram of voxels above `threshold`. The
/// histogram has `bins` bins over the range of those voxels, and its mode is
/// found after a 5-bin moving average. The mode is taken as the bin centre. In
/// a T1-weighted brain, white matter is the largest tissue above the background
/// threshold, so its peak is usually the mode. The threshold should therefore
/// exclude background and most CSF.
///
/// If no voxel is above `threshold`, or the peak is not positive, the image is
/// returned unchanged with `peak == 0.0` and `scale == 1.0`.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::wm_peak_match;
/// let img = Image::from_vec(&[4], vec![0.0f64, 500.0, 500.0, 900.0]).unwrap();
/// let m = wm_peak_match(&img, 100.0, 1000.0, 64).unwrap();
/// assert!((m.image.get(&[1]).unwrap() - 1000.0 * 500.0 / m.peak).abs() < 1e-9);
/// ```
pub fn wm_peak_match<T: Pixel>(
    img: &Image<T>,
    threshold: f64,
    target: f64,
    bins: usize,
) -> Result<PeakMatch> {
    let v = to_f64s(img);
    let above: Vec<f64> = v.iter().copied().filter(|&x| x > threshold).collect();
    let unchanged = |img: &Image<T>| -> Result<PeakMatch> {
        Ok(PeakMatch {
            image: from_f64s(img, img.shape(), v.clone())?,
            peak: 0.0,
            scale: 1.0,
        })
    };
    if above.is_empty() {
        return unchanged(img);
    }
    let lo = above.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = above.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let peak = if hi > lo {
        let b = bins.max(8);
        let width = (hi - lo) / b as f64;
        let mut hist = vec![0.0; b];
        for &x in &above {
            let i = ((x - lo) / width) as usize;
            hist[i.min(b - 1)] += 1.0;
        }
        let smooth: Vec<f64> = (0..b)
            .map(|i| {
                let a = i.saturating_sub(2);
                let z = (i + 2).min(b - 1);
                hist[a..=z].iter().sum::<f64>() / (z - a + 1) as f64
            })
            .collect();
        // Mode: the mean index of the bins that attain the maximum, so a flat
        // top is centred rather than taken from its first bin.
        let top = smooth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let at_top: Vec<usize> = (0..b).filter(|&i| smooth[i] == top).collect();
        let mean_bin = at_top.iter().sum::<usize>() as f64 / at_top.len() as f64;
        lo + (mean_bin + 0.5) * width
    } else {
        lo
    };
    if peak.is_nan() || peak <= 0.0 {
        return unchanged(img);
    }
    let scale = target / peak;
    let out: Vec<f64> = v.iter().map(|&x| x * scale).collect();
    Ok(PeakMatch {
        image: from_f64s(img, img.shape(), out)?,
        peak,
        scale,
    })
}

/// Maps the intensities of `img` so that their distribution matches `reference`.
///
/// This is quantile matching, which is histogram matching with one bin per
/// voxel. Each voxel's mid-rank in `img` is mapped to the same fractional rank
/// in the sorted reference values, with linear interpolation between them. Ties
/// share their mean rank, so a scaled copy of the reference maps back onto it
/// exactly. The output has the geometry of `img`.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::histogram_match;
/// let reference = Image::from_vec(&[4], vec![1.0f64, 2.0, 3.0, 4.0]).unwrap();
/// let source = Image::from_vec(&[4], vec![10.0f64, 30.0, 20.0, 40.0]).unwrap();
/// let out = histogram_match(&source, &reference).unwrap();
/// assert_eq!(out.data(), &[1.0, 3.0, 2.0, 4.0]);
/// ```
pub fn histogram_match<T: Pixel, U: Pixel>(
    img: &Image<T>,
    reference: &Image<U>,
) -> Result<Image<f64>> {
    let src = to_f64s(img);
    let mut sorted_src = src.clone();
    sorted_src.sort_by(f64::total_cmp);
    let mut sorted_ref = to_f64s(reference);
    sorted_ref.sort_by(f64::total_cmp);
    let (ns, nr) = (sorted_src.len(), sorted_ref.len());
    if ns == 0 || nr == 0 {
        return Err(Error::EmptyShape);
    }
    let scale = if ns > 1 {
        (nr - 1) as f64 / (ns - 1) as f64
    } else {
        0.0
    };
    let out: Vec<f64> = src
        .iter()
        .map(|&x| {
            let lo = sorted_src.partition_point(|&s| s < x);
            let hi = sorted_src.partition_point(|&s| s <= x);
            // Mean 0-based rank of the tied values.
            let rank = (lo + hi - 1) as f64 / 2.0;
            let pos = (rank * scale).clamp(0.0, (nr - 1) as f64);
            let i0 = libm::floor(pos) as usize;
            let i1 = (i0 + 1).min(nr - 1);
            let t = pos - i0 as f64;
            sorted_ref[i0] * (1.0 - t) + sorted_ref[i1] * t
        })
        .collect();
    from_f64s(img, img.shape(), out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_match_recovers_scale_of_a_known_peak() {
        // Most voxels sit at 500, a few at 800 and 300.
        let mut data = vec![500.0f64; 60];
        data.extend(vec![800.0; 10]);
        data.extend(vec![300.0; 10]);
        let img = Image::from_vec(&[80], data).unwrap();
        let m = wm_peak_match(&img, 100.0, 1000.0, 128).unwrap();
        let width = (800.0 - 300.0) / 128.0;
        assert!((m.peak - 500.0).abs() <= width, "peak {}", m.peak);
        assert!((m.image.get(&[0]).unwrap() - 1000.0).abs() <= 1000.0 * width / 500.0);
    }

    #[test]
    fn peak_match_without_foreground_is_identity() {
        let img = Image::from_vec(&[3], vec![0.0f64, 1.0, 2.0]).unwrap();
        let m = wm_peak_match(&img, 10.0, 1000.0, 16).unwrap();
        assert_eq!(m.scale, 1.0);
        assert_eq!(m.peak, 0.0);
        assert_eq!(m.image.data(), &[0.0, 1.0, 2.0]);
    }

    #[test]
    fn histogram_match_maps_a_scaled_copy_back_onto_the_reference() {
        let reference = Image::from_vec(
            &[20],
            (0..20)
                .map(|i| f64::from(i * i) * 0.7 + 3.0)
                .collect::<Vec<f64>>(),
        )
        .unwrap();
        let scaled = reference.map(|v| v * 2.5 - 11.0);
        let out = histogram_match(&scaled, &reference).unwrap();
        for (a, b) in out.data().iter().zip(reference.data()) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn histogram_match_keeps_ties_on_one_value() {
        let reference = Image::from_vec(&[4], vec![0.0f64, 0.0, 10.0, 10.0]).unwrap();
        let source = Image::from_vec(&[4], vec![5.0f64, 5.0, 5.0, 5.0]).unwrap();
        let out = histogram_match(&source, &reference).unwrap();
        // Every voxel has the same mid-rank, which maps inside the reference range.
        assert!(out.data().iter().all(|&v| v == out.data()[0]));
        assert!((0.0..=10.0).contains(&out.data()[0]));
    }

    #[test]
    fn peak_match_brings_scaled_phantom_wm_to_target() {
        use tpt_imaging_core::phantom::{tissue, TissueOptions};
        let p = tissue::<f64>(
            &[32, 32, 32],
            &TissueOptions {
                bias_strength: 0.0,
                noise_sigma: 5.0,
                seed: 9,
                ..TissueOptions::default()
            },
        )
        .unwrap();
        let scaled = p.intensity.map(|v| 2.5 * v);
        // Background is zero plus noise, so a threshold at 40% of the WM mean removes it.
        let m = wm_peak_match(&scaled, 0.4 * 2.5 * 1000.0, 1000.0, 512).unwrap();
        let wm: Vec<f64> = m
            .image
            .data()
            .iter()
            .zip(p.labels.data())
            .filter(|(_, &l)| l == 3)
            .map(|(&v, _)| v)
            .collect();
        let mean = wm.iter().sum::<f64>() / wm.len() as f64;
        assert!((mean - 1000.0).abs() / 1000.0 < 0.02, "WM mean {mean}");
    }

    #[test]
    fn histogram_match_maps_scaled_phantom_onto_reference() {
        use tpt_imaging_core::phantom::{tissue, TissueOptions};
        let p = tissue::<f64>(&[24, 24, 24], &TissueOptions::default()).unwrap();
        let scaled = p.intensity.map(|v| 0.5 * v + 40.0);
        let out = histogram_match(&scaled, &p.intensity).unwrap();
        let worst = out
            .data()
            .iter()
            .zip(p.intensity.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-6, "worst absolute error {worst}");
    }
}
