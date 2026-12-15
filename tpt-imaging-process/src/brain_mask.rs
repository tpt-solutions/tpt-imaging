//! Brain extraction without an atlas, and atlas-based mask resampling.
//!
//! [`brain_mask`] is an intensity baseline. It thresholds the image (Otsu or a
//! fixed value), applies a morphological opening and then a closing with a ball
//! of the given radius, fills background holes that do not reach the border, and
//! keeps the largest face-connected component. It assumes the head is brighter
//! than a roughly uniform background. It does not remove the skull or dura, and
//! it will include background noise that lies above the threshold.
//!
//! [`atlas_brain_mask`] does not register anything. The caller supplies a
//! user-computed atlas brain mask and a transform that maps subject voxel
//! indices to atlas voxel indices. The atlas is sampled with nearest-neighbour
//! interpolation on the subject grid. Atlas data is not bundled (see ADR-006).

use tpt_imaging_core::{
    Affine, BorderPolicy, DisplacementField, Error, Image, Interpolator, Pixel, Result,
};

use crate::{close, fill_holes, label_components, open, otsu_threshold, threshold, to_f64s};

/// How [`brain_mask`] chooses its intensity threshold.
///
/// # Example
/// ```
/// use tpt_imaging_process::{BrainMaskOptions, MaskThreshold};
/// let options = BrainMaskOptions { threshold: MaskThreshold::Value(100.0), ..Default::default() };
/// assert_eq!(options.threshold, MaskThreshold::Value(100.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaskThreshold {
    /// The valley after the background peak. The background is the most
    /// frequent intensity bin of a 256-bin histogram. The threshold is the upper
    /// edge of the first bin of the decreasing run that follows it. This works
    /// when the background is the dominant mode and tissue starts after a dip.
    Valley,
    /// Otsu's method over the whole image (see [`otsu_threshold`]). It can split
    /// the head into classes when the background holds most of the voxels and
    /// the head has several tissue intensities. On the synthetic tissue phantom
    /// it places the cut inside the head, between CSF and grey matter.
    Otsu,
    /// A fixed threshold: voxels with value `>=` this are head.
    Value(f64),
}

/// Settings for [`brain_mask`].
///
/// ```
/// use tpt_imaging_process::{BrainMaskOptions, MaskThreshold};
/// let opts = BrainMaskOptions { threshold: MaskThreshold::Value(50.0), ..Default::default() };
/// assert_eq!(opts.open_radius, 1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrainMaskOptions {
    /// Intensity threshold. Defaults to [`MaskThreshold::Otsu`].
    pub threshold: MaskThreshold,
    /// Radius of the opening that removes thin protrusions. Zero disables it.
    pub open_radius: usize,
    /// Radius of the closing that fills small gaps. Zero disables it.
    pub close_radius: usize,
}

impl Default for BrainMaskOptions {
    fn default() -> Self {
        BrainMaskOptions {
            threshold: MaskThreshold::Valley,
            open_radius: 1,
            close_radius: 1,
        }
    }
}

/// Estimates a brain mask from intensities alone.
///
/// The steps are: threshold, opening, closing, hole filling, and then the
/// largest face-connected foreground component. The mask is returned as `u8`
/// (1 for brain), on the input geometry. If nothing is above the threshold, or
/// the image is constant (so it has no contrast to separate head from
/// background), the mask is empty. A [`MaskThreshold::Value`] on a constant
/// image is applied as given.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::{brain_mask, BrainMaskOptions};
/// let mut data = vec![0.0f64; 8 * 8];
/// for y in 2..6 {
///     for x in 2..6 {
///         data[y * 8 + x] = 100.0;
///     }
/// }
/// let img = Image::from_vec(&[8, 8], data).unwrap();
/// // The cross-shaped opening would round the square's corners, so disable it here.
/// let opts = BrainMaskOptions { open_radius: 0, close_radius: 0, ..Default::default() };
/// let mask = brain_mask(&img, &opts).unwrap();
/// assert_eq!(mask.data().iter().map(|&v| u32::from(v)).sum::<u32>(), 16);
/// ```
pub fn brain_mask<T: Pixel>(img: &Image<T>, options: &BrainMaskOptions) -> Result<Image<u8>> {
    let Some(lo) = choose_threshold(img, options.threshold) else {
        return empty_like(img);
    };
    let above = threshold(img, lo, f64::MAX)?;
    let opened = open(&above, options.open_radius, true)?;
    let closed = close(&opened, options.close_radius, true)?;
    let filled = fill_holes(&closed, |v| v > 0.5)?;
    largest_component(&filled)
}

/// The threshold for `method`, or `None` when the image has no contrast to use.
fn choose_threshold<T: Pixel>(img: &Image<T>, method: MaskThreshold) -> Option<f64> {
    match method {
        MaskThreshold::Value(v) => Some(v),
        MaskThreshold::Otsu => (!is_constant(img)).then(|| otsu_threshold(img)),
        MaskThreshold::Valley => valley_threshold(img),
    }
}

fn is_constant<T: Pixel>(img: &Image<T>) -> bool {
    let v = to_f64s(img);
    v.iter().all(|&x| x == v[0])
}

/// Upper edge of the first bin after the background peak, where the histogram
/// stops falling. The walk is over a 256-bin histogram of the image range.
fn valley_threshold<T: Pixel>(img: &Image<T>) -> Option<f64> {
    const BINS: usize = 256;
    let v = to_f64s(img);
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hi <= lo {
        return None;
    }
    let width = (hi - lo) / BINS as f64;
    let mut hist = [0u64; BINS];
    for &x in &v {
        hist[(((x - lo) / width) as usize).min(BINS - 1)] += 1;
    }
    let mut peak = 0;
    for b in 1..BINS {
        if hist[b] > hist[peak] {
            peak = b;
        }
    }
    let mut b = peak;
    while b + 1 < BINS && hist[b + 1] < hist[b] {
        b += 1;
    }
    Some(lo + (b + 1) as f64 * width)
}

/// An all-zero mask on the geometry of `img`.
fn empty_like<T: Pixel>(img: &Image<T>) -> Result<Image<u8>> {
    let mut out = Image::new(img.shape(), 0u8)?;
    out.set_geometry(img.geometry().clone())?;
    Ok(out)
}

/// Keeps the largest face-connected foreground component. Ties go to the lowest label.
fn largest_component(mask: &Image<u8>) -> Result<Image<u8>> {
    let (labels, count) = label_components(mask, |v| v > 0.5)?;
    let mut sizes = vec![0usize; count as usize + 1];
    for &l in labels.data() {
        sizes[l as usize] += 1;
    }
    let mut best = 0usize;
    let mut best_size = 0usize;
    for (label, &size) in sizes.iter().enumerate().skip(1) {
        if size > best_size {
            best = label;
            best_size = size;
        }
    }
    let data: Vec<u8> = labels
        .data()
        .iter()
        .map(|&l| u8::from(best != 0 && l as usize == best))
        .collect();
    let mut out = Image::from_vec(mask.shape(), data)?;
    out.set_geometry(mask.geometry().clone())?;
    Ok(out)
}

/// A transform from subject voxel indices to atlas voxel indices.
///
/// Both variants are in index units, not physical units. The caller computes the
/// transform (for example with [`crate::register`] or [`crate::diffeomorphic_demons`])
/// and must give it in this direction. Invert a registration that maps the
/// other way.
///
/// ```
/// use tpt_imaging_core::{phantom, Affine};
/// use tpt_imaging_process::{atlas_brain_mask, AtlasTransform};
/// let atlas = phantom::sphere::<u8>(&[16, 16, 16], &[8.0, 8.0, 8.0], 4.0, 1.0).unwrap();
/// let subject = phantom::sphere::<f32>(&[16, 16, 16], &[8.0, 8.0, 8.0], 4.0, 1.0).unwrap();
/// // The identity map puts the atlas on the subject grid unchanged.
/// let id = Affine::identity(3).unwrap();
/// let mask = atlas_brain_mask(&subject, &atlas, AtlasTransform::Affine(&id)).unwrap();
/// assert_eq!(mask.get(&[8, 8, 8]).unwrap(), 1);
/// assert_eq!(mask.get(&[0, 0, 0]).unwrap(), 0);
/// ```
#[derive(Debug, Clone, Copy)]
pub enum AtlasTransform<'a> {
    /// Affine map `x -> M x + t` on voxel indices.
    Affine(&'a Affine),
    /// Dense field on the subject grid: `x -> x + u(x)`.
    Displacement(&'a DisplacementField),
}

/// Resamples an atlas brain mask onto the subject grid with nearest-neighbour
/// interpolation.
///
/// Each subject voxel index `x` is mapped to atlas index `T(x)`, and the atlas
/// value there is read with nearest-neighbour interpolation. Points outside the
/// atlas count as background. A voxel is brain (1) when its atlas value is
/// non-zero. The output is `u8` on the subject's geometry. The subject's pixel
/// values are not used, only its shape and geometry.
///
/// Returns [`Error::RankMismatch`] if the ranks of the subject, atlas or
/// transform differ. For a displacement field, the field shape must equal the
/// subject shape, and [`Error::LengthMismatch`] is returned otherwise.
///
/// ```
/// use tpt_imaging_core::{Affine, Image};
/// use tpt_imaging_process::{atlas_brain_mask, AtlasTransform};
/// let subject = Image::new(&[4, 4], 0.0f64).unwrap();
/// let atlas = Image::from_vec(&[4, 4], (0..16).map(|i| u8::from(i < 8)).collect()).unwrap();
/// let id = Affine::identity(2).unwrap();
/// let out = atlas_brain_mask(&subject, &atlas, AtlasTransform::Affine(&id)).unwrap();
/// assert_eq!(out.data(), atlas.data());
/// ```
pub fn atlas_brain_mask<T: Pixel>(
    subject: &Image<T>,
    atlas_mask: &Image<u8>,
    transform: AtlasTransform<'_>,
) -> Result<Image<u8>> {
    let rank = subject.rank();
    if atlas_mask.rank() != rank {
        return Err(Error::RankMismatch {
            expected: rank,
            actual: atlas_mask.rank(),
        });
    }
    match transform {
        AtlasTransform::Affine(a) => {
            if a.rank() != rank {
                return Err(Error::RankMismatch {
                    expected: rank,
                    actual: a.rank(),
                });
            }
        }
        AtlasTransform::Displacement(f) => {
            if f.rank() != rank {
                return Err(Error::RankMismatch {
                    expected: rank,
                    actual: f.rank(),
                });
            }
            if f.shape() != subject.shape() {
                return Err(Error::LengthMismatch {
                    expected: subject.len(),
                    actual: f.len(),
                });
            }
        }
    }

    let shape = subject.shape();
    let strides = subject.strides();
    let mut data = Vec::with_capacity(subject.len());
    for lin in 0..subject.len() {
        let point: Vec<f64> = (0..rank)
            .map(|k| ((lin / strides[k]) % shape[k]) as f64)
            .collect();
        let source = match transform {
            AtlasTransform::Affine(a) => a.apply(&point),
            AtlasTransform::Displacement(f) => f.warp_point(&point),
        };
        let v = atlas_mask.sample(&source, Interpolator::Nearest, BorderPolicy::Zero);
        data.push(u8::from(v != 0.0));
    }
    let mut out = Image::from_vec(shape, data)?;
    out.set_geometry(subject.geometry().clone())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dice;
    use tpt_imaging_core::phantom::{tissue, TissueOptions};

    /// Noise-free phantom: the background is exactly 0, so tissue is well separated.
    fn noise_free_phantom() -> tpt_imaging_core::phantom::TissuePhantom<f64> {
        let opts = TissueOptions {
            noise_sigma: 0.0,
            ..TissueOptions::default()
        };
        tissue::<f64>(&[48, 48, 48], &opts).unwrap()
    }

    fn head_mask_from_labels(labels: &Image<u8>) -> Image<u8> {
        labels.map(|v| u8::from(v > 0))
    }

    #[test]
    fn phantom_mask_dice_meets_threshold() {
        // Threshold chosen before the run: the phantom is noise-free and its
        // background is exactly 0, so the expected Dice is close to 1. The floor
        // of 0.98 allows for voxels at the staircase boundary that the opening
        // and closing remove or restore.
        const MIN_DICE: f64 = 0.98;
        let p = noise_free_phantom();
        let mask = brain_mask(&p.intensity, &BrainMaskOptions::default()).unwrap();
        let d = dice(&mask, &head_mask_from_labels(&p.labels)).unwrap();
        eprintln!("brain mask Dice (default options): {d:.6}");
        assert!(d >= MIN_DICE, "brain mask Dice {d} below {MIN_DICE}");
    }

    #[test]
    fn otsu_splits_the_head_on_the_phantom() {
        // Documents why the default is Valley: Otsu places the cut inside the
        // head (between CSF and grey matter), so its mask misses the CSF shell.
        let p = noise_free_phantom();
        let opts = BrainMaskOptions {
            threshold: MaskThreshold::Otsu,
            open_radius: 0,
            close_radius: 0,
        };
        let mask = brain_mask(&p.intensity, &opts).unwrap();
        let d = dice(&mask, &head_mask_from_labels(&p.labels)).unwrap();
        assert!(d < 0.98, "Otsu unexpectedly matched the head, Dice {d}");
    }

    #[test]
    fn valley_threshold_sits_after_the_background_peak() {
        let p = noise_free_phantom();
        let t = choose_threshold(&p.intensity, MaskThreshold::Valley).unwrap();
        // The background is exactly 0 and the darkest tissue is about 185, so
        // the cut must lie between them.
        assert!(t > 0.0 && t < 185.0, "valley threshold {t}");
    }

    #[test]
    fn threshold_alone_recovers_the_head_exactly() {
        // With no morphology, the threshold, hole filling and largest component
        // should reproduce the head exactly on this phantom.
        let p = noise_free_phantom();
        let opts = BrainMaskOptions {
            open_radius: 0,
            close_radius: 0,
            ..BrainMaskOptions::default()
        };
        let mask = brain_mask(&p.intensity, &opts).unwrap();
        let d = dice(&mask, &head_mask_from_labels(&p.labels)).unwrap();
        assert_eq!(d, 1.0);
    }

    #[test]
    fn keeps_only_the_largest_component() {
        let mut data = vec![0.0f64; 12 * 12];
        for y in 1..6 {
            for x in 1..6 {
                data[y * 12 + x] = 100.0; // 25 voxels
            }
        }
        data[10 * 12 + 10] = 100.0; // isolated speck
        data[10 * 12 + 9] = 100.0; // two-voxel island
        let img = Image::from_vec(&[12, 12], data).unwrap();
        let opts = BrainMaskOptions {
            open_radius: 0,
            close_radius: 0,
            threshold: MaskThreshold::Value(50.0),
        };
        let mask = brain_mask(&img, &opts).unwrap();
        assert_eq!(mask.data()[2 * 12 + 2], 1);
        assert_eq!(mask.data()[10 * 12 + 10], 0);
        assert_eq!(mask.data()[10 * 12 + 9], 0);
        assert_eq!(mask.data().iter().map(|&v| u32::from(v)).sum::<u32>(), 25);
    }

    #[test]
    fn fills_holes_inside_the_head() {
        let mut data = vec![0.0f64; 10 * 10];
        for y in 1..9 {
            for x in 1..9 {
                data[y * 10 + x] = 100.0;
            }
        }
        data[5 * 10 + 5] = 0.0; // dark interior voxel
        let img = Image::from_vec(&[10, 10], data).unwrap();
        let opts = BrainMaskOptions {
            open_radius: 0,
            close_radius: 0,
            threshold: MaskThreshold::Value(50.0),
        };
        let mask = brain_mask(&img, &opts).unwrap();
        assert_eq!(mask.data()[5 * 10 + 5], 1);
    }

    #[test]
    fn empty_image_gives_empty_mask() {
        let img = Image::new(&[4, 4], 0.0f64).unwrap();
        let mask = brain_mask(&img, &BrainMaskOptions::default()).unwrap();
        assert!(mask.data().iter().all(|&v| v == 0));
    }

    #[test]
    fn atlas_identity_transform_reproduces_the_phantom_mask() {
        let p = noise_free_phantom();
        let atlas = head_mask_from_labels(&p.labels);
        let id = Affine::identity(3).unwrap();
        let out = atlas_brain_mask(&p.intensity, &atlas, AtlasTransform::Affine(&id)).unwrap();
        assert_eq!(dice(&out, &atlas).unwrap(), 1.0);
        assert_eq!(out.data(), atlas.data());
    }

    #[test]
    fn atlas_zero_displacement_reproduces_the_phantom_mask() {
        let p = noise_free_phantom();
        let atlas = head_mask_from_labels(&p.labels);
        let field = DisplacementField::zeros(p.intensity.shape()).unwrap();
        let out =
            atlas_brain_mask(&p.intensity, &atlas, AtlasTransform::Displacement(&field)).unwrap();
        assert_eq!(dice(&out, &atlas).unwrap(), 1.0);
    }

    #[test]
    fn atlas_far_translation_gives_empty_mask() {
        let p = noise_free_phantom();
        let atlas = head_mask_from_labels(&p.labels);
        let shift = Affine::new(
            3,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![1000.0, 0.0, 0.0],
        )
        .unwrap();
        let out = atlas_brain_mask(&p.intensity, &atlas, AtlasTransform::Affine(&shift)).unwrap();
        assert!(out.data().iter().all(|&v| v == 0));
    }

    #[test]
    fn atlas_rejects_rank_and_shape_mismatches() {
        let subject = Image::new(&[4, 4], 0.0f64).unwrap();
        let atlas_3d = Image::new(&[4, 4, 4], 1u8).unwrap();
        let id2 = Affine::identity(2).unwrap();
        assert!(matches!(
            atlas_brain_mask(&subject, &atlas_3d, AtlasTransform::Affine(&id2)),
            Err(Error::RankMismatch { .. })
        ));
        let id3 = Affine::identity(3).unwrap();
        assert!(matches!(
            atlas_brain_mask(
                &subject,
                &Image::new(&[4, 4], 1u8).unwrap(),
                AtlasTransform::Affine(&id3)
            ),
            Err(Error::RankMismatch { .. })
        ));
        let field = DisplacementField::zeros(&[5, 4]).unwrap();
        assert!(matches!(
            atlas_brain_mask(
                &subject,
                &Image::new(&[4, 4], 1u8).unwrap(),
                AtlasTransform::Displacement(&field)
            ),
            Err(Error::LengthMismatch { .. })
        ));
    }
}
