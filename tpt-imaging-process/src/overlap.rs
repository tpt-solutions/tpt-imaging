//! Overlap between two label images, measured with the Dice coefficient.

use tpt_imaging_core::{Error, Image, Pixel, Result};

use crate::to_f64s;

/// Dice coefficient of two binary masks, where every non-zero voxel is foreground.
///
/// The coefficient is `2 |A ∩ B| / (|A| + |B|)`, which is 1 for identical masks
/// and 0 for disjoint ones. Two empty masks have no foreground to disagree on, so
/// their coefficient is defined as 1.
///
/// Returns [`Error::RankMismatch`] if the ranks differ, and
/// [`Error::LengthMismatch`] if the shapes differ.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::dice;
/// let a = Image::from_vec(&[4], vec![1u8, 1, 0, 0]).unwrap();
/// let b = Image::from_vec(&[4], vec![1u8, 0, 1, 0]).unwrap();
/// assert!((dice(&a, &b).unwrap() - 0.5).abs() < 1e-12);
/// ```
pub fn dice<A: Pixel, B: Pixel>(a: &Image<A>, b: &Image<B>) -> Result<f64> {
    dice_where(a, b, |v| v != 0.0)
}

/// Dice coefficient for one label: voxels equal to `label` are foreground.
///
/// Empty-empty is defined as 1, as in [`dice`]. For example, with tissue labels
/// 0 background, 1 CSF, 2 grey matter and 3 white matter, `dice_label(a, b, 3)`
/// scores white matter. The errors are the same as for [`dice`].
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::dice_label;
/// let a = Image::from_vec(&[4], vec![1u8, 2, 2, 0]).unwrap();
/// let b = Image::from_vec(&[4], vec![1u8, 2, 0, 0]).unwrap();
/// assert!((dice_label(&a, &b, 2).unwrap() - 2.0 / 3.0).abs() < 1e-12);
/// ```
pub fn dice_label<A: Pixel, B: Pixel>(a: &Image<A>, b: &Image<B>, label: u32) -> Result<f64> {
    let target = f64::from(label);
    dice_where(a, b, |v| v == target)
}

fn dice_where<A: Pixel, B: Pixel>(
    a: &Image<A>,
    b: &Image<B>,
    is_foreground: impl Fn(f64) -> bool,
) -> Result<f64> {
    if a.rank() != b.rank() {
        return Err(Error::RankMismatch {
            expected: a.rank(),
            actual: b.rank(),
        });
    }
    if a.shape() != b.shape() {
        return Err(Error::LengthMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut in_a = 0usize;
    let mut in_b = 0usize;
    let mut both = 0usize;
    for (x, y) in to_f64s(a).into_iter().zip(to_f64s(b)) {
        let fa = is_foreground(x);
        let fb = is_foreground(y);
        in_a += usize::from(fa);
        in_b += usize::from(fb);
        both += usize::from(fa && fb);
    }
    let total = in_a + in_b;
    if total == 0 {
        return Ok(1.0);
    }
    Ok(2.0 * both as f64 / total as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_masks_give_one() {
        let a = Image::from_vec(&[2, 3], vec![1u8, 0, 1, 1, 0, 0]).unwrap();
        assert_eq!(dice(&a, &a).unwrap(), 1.0);
    }

    #[test]
    fn disjoint_masks_give_zero() {
        let a = Image::from_vec(&[4], vec![1u8, 1, 0, 0]).unwrap();
        let b = Image::from_vec(&[4], vec![0u8, 0, 1, 1]).unwrap();
        assert_eq!(dice(&a, &b).unwrap(), 0.0);
    }

    #[test]
    fn empty_masks_give_one_by_definition() {
        let a = Image::new(&[3, 3], 0u8).unwrap();
        let b = Image::new(&[3, 3], 0u16).unwrap();
        assert_eq!(dice(&a, &b).unwrap(), 1.0);
    }

    #[test]
    fn partial_overlap_matches_the_formula() {
        // |A| = 3, |B| = 2, |A ∩ B| = 1, so Dice = 2 / 5.
        let a = Image::from_vec(&[5], vec![1u8, 1, 1, 0, 0]).unwrap();
        let b = Image::from_vec(&[5], vec![0u8, 0, 1, 1, 0]).unwrap();
        assert!((dice(&a, &b).unwrap() - 0.4).abs() < 1e-12);
    }

    #[test]
    fn label_variant_scores_one_label_only() {
        let a = Image::from_vec(&[6], vec![1u8, 2, 2, 3, 3, 3]).unwrap();
        let b = Image::from_vec(&[6], vec![1u8, 2, 3, 3, 3, 0]).unwrap();
        assert_eq!(dice_label(&a, &b, 1).unwrap(), 1.0);
        // Grey matter: |A| = 2, |B| = 1, overlap 1, so 2 / 3.
        assert!((dice_label(&a, &b, 2).unwrap() - 2.0 / 3.0).abs() < 1e-12);
        // Label absent from both images is an empty-empty comparison.
        assert_eq!(dice_label(&a, &b, 7).unwrap(), 1.0);
    }

    #[test]
    fn mismatched_shapes_are_rejected() {
        let a = Image::new(&[4], 1u8).unwrap();
        let b = Image::new(&[2, 2], 1u8).unwrap();
        assert!(matches!(
            dice(&a, &b),
            Err(Error::RankMismatch {
                expected: 1,
                actual: 2
            })
        ));
        let c = Image::new(&[5], 1u8).unwrap();
        assert!(matches!(dice(&a, &c), Err(Error::LengthMismatch { .. })));
    }
}
