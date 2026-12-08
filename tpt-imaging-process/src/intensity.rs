//! Intensity operations: rescaling, thresholding and Otsu's method.

use tpt_imaging_core::{Image, Pixel, Result};

use crate::to_f64s;

/// Linearly maps the intensity range of `img` onto `[out_min, out_max]`.
///
/// A constant image maps to `out_min`. The output type is chosen by the caller.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::rescale;
/// let img = Image::from_vec(&[3], vec![0.0f32, 5.0, 10.0]).unwrap();
/// let out: Image<u8> = rescale(&img, 0.0, 255.0).unwrap();
/// assert_eq!(out.data(), &[0, 128, 255]);
/// ```
pub fn rescale<T: Pixel, U: Pixel>(img: &Image<T>, out_min: f64, out_max: f64) -> Result<Image<U>> {
    let v = to_f64s(img);
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = if hi > lo {
        (out_max - out_min) / (hi - lo)
    } else {
        0.0
    };
    let data: Vec<U> = v
        .into_iter()
        .map(|x| U::from_f64(out_min + (x - lo) * scale))
        .collect();
    let mut out = Image::from_vec(img.shape(), data)?;
    out.set_geometry(img.geometry().clone())?;
    Ok(out)
}

/// Binary threshold: 1 where `lo <= value <= hi`, otherwise 0.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::threshold;
/// let img = Image::from_vec(&[4], vec![1u16, 5, 9, 12]).unwrap();
/// let mask = threshold(&img, 5.0, 10.0).unwrap();
/// assert_eq!(mask.data(), &[0, 1, 1, 0]);
/// ```
pub fn threshold<T: Pixel>(img: &Image<T>, lo: f64, hi: f64) -> Result<Image<u8>> {
    let data: Vec<u8> = to_f64s(img)
        .into_iter()
        .map(|v| u8::from(v >= lo && v <= hi))
        .collect();
    let mut out = Image::from_vec(img.shape(), data)?;
    out.set_geometry(img.geometry().clone())?;
    Ok(out)
}

/// Otsu's threshold: the cut that maximises between-class variance.
///
/// Uses a 256-bin histogram over the image range, so the result is accurate to
/// about one bin width. Returns the lower edge of the first bin in the upper class.
/// A constant image returns its single value.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::{otsu_threshold, threshold};
/// let img = Image::from_vec(&[6], vec![0.0f32, 1.0, 0.5, 10.0, 9.0, 10.0]).unwrap();
/// let t = otsu_threshold(&img);
/// let mask = threshold(&img, t, f64::MAX).unwrap();
/// assert_eq!(mask.data(), &[0, 0, 0, 1, 1, 1]);
/// ```
pub fn otsu_threshold<T: Pixel>(img: &Image<T>) -> f64 {
    const BINS: usize = 256;
    let v = to_f64s(img);
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hi <= lo {
        return lo;
    }
    let width = (hi - lo) / BINS as f64;
    let mut hist = [0u64; BINS];
    for &x in &v {
        let b = (((x - lo) / width) as usize).min(BINS - 1);
        hist[b] += 1;
    }
    let total = v.len() as f64;
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();

    let mut w0 = 0.0;
    let mut sum0 = 0.0;
    let mut best = (f64::NEG_INFINITY, 0usize);
    for (t, &c) in hist.iter().enumerate().take(BINS - 1) {
        w0 += c as f64;
        sum0 += t as f64 * c as f64;
        let w1 = total - w0;
        if w0 == 0.0 || w1 == 0.0 {
            continue;
        }
        let m0 = sum0 / w0;
        let m1 = (sum_all - sum0) / w1;
        let between = w0 * w1 * (m0 - m1) * (m0 - m1);
        if between > best.0 {
            best = (between, t);
        }
    }
    lo + (best.1 + 1) as f64 * width
}

/// Histogram equalisation onto `[out_min, out_max]`.
///
/// Intensities are mapped through their cumulative histogram (256 bins over
/// the image range), which spreads contrast across the output range. A
/// constant image maps to `out_min`.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::histogram_equalize;
/// let img = Image::from_vec(&[4], vec![0.0f64, 1.0, 1.0, 1.0]).unwrap();
/// let out: Image<f64> = histogram_equalize(&img, 0.0, 1.0).unwrap();
/// assert_eq!(out.data(), &[0.0, 1.0, 1.0, 1.0]);
/// ```
pub fn histogram_equalize<T: Pixel, U: Pixel>(
    img: &Image<T>,
    out_min: f64,
    out_max: f64,
) -> Result<Image<U>> {
    const BINS: usize = 256;
    let v = to_f64s(img);
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let bin_of = |x: f64| -> usize {
        if hi <= lo {
            0
        } else {
            (((x - lo) / (hi - lo)) * BINS as f64).min((BINS - 1) as f64) as usize
        }
    };
    let mut hist = [0usize; BINS];
    for &x in &v {
        hist[bin_of(x)] += 1;
    }
    // Cumulative counts and the count of the lowest occupied bin.
    let mut cum = [0usize; BINS];
    let mut running = 0usize;
    for (c, h) in cum.iter_mut().zip(hist) {
        running += h;
        *c = running;
    }
    let cdf_min = cum
        .iter()
        .zip(hist)
        .find(|(_, h)| *h > 0)
        .map_or(0, |(c, _)| *c);
    let total = v.len();
    let span = out_max - out_min;
    let data: Vec<U> = v
        .iter()
        .map(|&x| {
            let value = if hi <= lo || total <= cdf_min {
                out_min
            } else {
                let frac = (cum[bin_of(x)] - cdf_min) as f64 / (total - cdf_min) as f64;
                out_min + span * frac
            };
            U::from_f64(value)
        })
        .collect();
    let mut out = Image::from_vec(img.shape(), data)?;
    out.set_geometry(img.geometry().clone())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otsu_separates_two_clusters() {
        let mut v = vec![10.0f64; 50];
        v.extend(vec![200.0f64; 50]);
        let img = Image::from_vec(&[100], v).unwrap();
        let t = otsu_threshold(&img);
        assert!(t > 10.0 && t < 200.0, "threshold {t}");
        let mask = threshold(&img, t, f64::INFINITY).unwrap();
        assert_eq!(mask.data().iter().map(|&m| m as usize).sum::<usize>(), 50);
    }

    #[test]
    fn rescale_handles_constant_image() {
        let img = Image::from_vec(&[2], vec![4.0f64, 4.0]).unwrap();
        let out: Image<f64> = rescale(&img, -1.0, 1.0).unwrap();
        assert_eq!(out.data(), &[-1.0, -1.0]);
    }
}
