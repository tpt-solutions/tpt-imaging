//! Out-of-bounds handling for sampling and filtering.

/// What to return for voxel indices outside the image.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image, Interpolator};
/// let img = Image::from_vec(&[2], vec![4.0f64, 8.0]).unwrap();
/// // Sampling just past the last voxel repeats it under `Clamp`.
/// let clamped = img.sample(&[1.5], Interpolator::Nearest, BorderPolicy::Clamp);
/// let zeroed = img.sample(&[1.5], Interpolator::Nearest, BorderPolicy::Zero);
/// assert_eq!((clamped, zeroed), (8.0, 0.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BorderPolicy {
    /// Treat outside voxels as zero.
    #[default]
    Zero,
    /// Treat outside voxels as the given constant.
    Constant(f64),
    /// Reflect at the edge without repeating the edge voxel: `... 2 1 0 1 2 ...`.
    Mirror,
    /// Repeat the edge voxel: `... 0 0 0 1 2 ...`.
    Clamp,
}

impl BorderPolicy {
    /// Maps a possibly out-of-range index on an axis of length `n` to an
    /// in-range index.
    ///
    /// Returns `None` when the policy supplies a constant value instead
    /// (`Zero` and `Constant`). Returns `None` for every index when `n == 0`.
    ///
    /// ```
    /// use tpt_imaging_core::BorderPolicy;
    /// assert_eq!(BorderPolicy::Mirror.resolve(-1, 4), Some(1));
    /// assert_eq!(BorderPolicy::Clamp.resolve(7, 4), Some(3));
    /// assert_eq!(BorderPolicy::Zero.resolve(-1, 4), None);
    /// ```
    pub fn resolve(self, index: isize, n: usize) -> Option<usize> {
        if n == 0 {
            return None;
        }
        let last = n as isize - 1;
        if (0..=last).contains(&index) {
            return Some(index as usize);
        }
        match self {
            BorderPolicy::Zero | BorderPolicy::Constant(_) => None,
            BorderPolicy::Clamp => Some(index.clamp(0, last) as usize),
            BorderPolicy::Mirror => {
                if n == 1 {
                    return Some(0);
                }
                let period = 2 * last;
                let mut i = index.rem_euclid(period);
                if i > last {
                    i = period - i;
                }
                Some(i as usize)
            }
        }
    }

    /// The value used for voxels the policy does not map back into the image.
    pub fn fill_value(self) -> f64 {
        match self {
            BorderPolicy::Constant(v) => v,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use proptest::prelude::*;

    #[test]
    fn mirror_reflects_without_repeating_edge() {
        let m = BorderPolicy::Mirror;
        let mapped: Vec<_> = (-3..=6).map(|i| m.resolve(i, 4).unwrap()).collect();
        // Indices -3..=6 on an axis of length 4.
        assert_eq!(mapped, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
    }

    #[test]
    fn single_voxel_axis_is_always_zero_for_mirror_and_clamp() {
        for i in -5..5 {
            assert_eq!(BorderPolicy::Mirror.resolve(i, 1), Some(0));
            assert_eq!(BorderPolicy::Clamp.resolve(i, 1), Some(0));
        }
    }

    #[test]
    fn constant_policies_report_fill_value() {
        assert_eq!(BorderPolicy::Constant(9.0).resolve(-1, 3), None);
        assert_eq!(BorderPolicy::Constant(9.0).fill_value(), 9.0);
        assert_eq!(BorderPolicy::Zero.fill_value(), 0.0);
    }

    proptest! {
        // File-based failure persistence calls `current_dir()`, which Miri's
        // isolation rejects. Disable it so the test runs under `cargo miri test`.
        #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]

        #[test]
        fn mirror_and_clamp_always_land_in_range(i in -1000isize..1000, n in 1usize..64) {
            let m = BorderPolicy::Mirror.resolve(i, n).unwrap();
            let c = BorderPolicy::Clamp.resolve(i, n).unwrap();
            prop_assert!(m < n);
            prop_assert!(c < n);
        }
    }
}
