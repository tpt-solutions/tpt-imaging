//! Sampling images at continuous voxel positions.

use alloc::vec;
use alloc::vec::Vec;

use crate::border::BorderPolicy;
use crate::image::Image;
use crate::pixel::Pixel;

/// Interpolation method for continuous-index sampling.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image, Interpolator};
/// let img = Image::from_vec(&[3], vec![0.0f64, 10.0, 0.0]).unwrap();
/// let at = |m| img.sample(&[0.25], m, BorderPolicy::Clamp);
/// assert_eq!(at(Interpolator::Nearest), 0.0);
/// assert!((at(Interpolator::Linear) - 2.5).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolator {
    /// Value of the nearest voxel.
    Nearest,
    /// Multilinear interpolation over the 2^N neighbours.
    #[default]
    Linear,
    /// Separable Catmull-Rom cubic convolution over the 4^N neighbours.
    Cubic,
}

/// Catmull-Rom weights for the four neighbours at offsets -1, 0, 1, 2
/// around a fractional position `t` in `[0, 1)`.
pub(crate) fn cubic_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

impl<T: Pixel> Image<T> {
    /// Samples the image at a continuous voxel index.
    ///
    /// Voxel `i` is centred on the integer index `i`. Out-of-range neighbours
    /// are resolved by `border`.
    ///
    /// # Panics
    ///
    /// Panics if `index.len() != self.rank()`.
    ///
    /// ```
    /// use tpt_imaging_core::{BorderPolicy, Image, Interpolator};
    /// let img = Image::from_vec(&[2, 2], vec![0.0f64, 10.0, 20.0, 30.0]).unwrap();
    /// let v = img.sample(&[0.5, 0.5], Interpolator::Linear, BorderPolicy::Clamp);
    /// assert!((v - 15.0).abs() < 1e-12);
    /// ```
    pub fn sample(&self, index: &[f64], method: Interpolator, border: BorderPolicy) -> f64 {
        assert_eq!(index.len(), self.rank(), "index rank must match image rank");
        match method {
            Interpolator::Nearest => {
                let idx: Vec<isize> = index.iter().map(|&x| libm::round(x) as isize).collect();
                self.fetch(&idx, border)
            }
            Interpolator::Linear => {
                self.sample_weighted(index, border, 2, |t| [1.0 - t, t, 0.0, 0.0])
            }
            Interpolator::Cubic => self.sample_weighted(index, border, 4, cubic_weights),
        }
    }

    /// Reads the voxel at a signed index, applying the border policy.
    fn fetch(&self, idx: &[isize], border: BorderPolicy) -> f64 {
        let mut off = 0usize;
        for (axis, &i) in idx.iter().enumerate() {
            match border.resolve(i, self.shape()[axis]) {
                Some(r) => off += r * self.strides()[axis],
                None => return border.fill_value(),
            }
        }
        self.data()[off].to_f64()
    }

    /// Tensor-product interpolation with `taps` neighbours per axis.
    ///
    /// `weights` returns the per-axis weights for a fractional offset, and
    /// its first tap is at base index `floor(x) - (taps/2 - 1)`.
    fn sample_weighted(
        &self,
        index: &[f64],
        border: BorderPolicy,
        taps: usize,
        weights: impl Fn(f64) -> [f64; 4],
    ) -> f64 {
        let n = self.rank();
        let mut base = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for &x in index {
            let f = libm::floor(x);
            base.push(f as isize - (taps as isize / 2 - 1));
            w.push(weights(x - f));
        }

        let total = taps.pow(n as u32);
        let mut counter = vec![0usize; n];
        let mut idx = vec![0isize; n];
        let mut acc = 0.0;
        for _ in 0..total {
            let mut weight = 1.0;
            for axis in 0..n {
                idx[axis] = base[axis] + counter[axis] as isize;
                weight *= w[axis][counter[axis]];
            }
            if weight != 0.0 {
                acc += weight * self.fetch(&idx, border);
            }
            // Advance the mixed-radix counter over `taps` digits per axis.
            for axis in 0..n {
                counter[axis] += 1;
                if counter[axis] < taps {
                    break;
                }
                counter[axis] = 0;
            }
        }
        acc
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;

    fn ramp_1d() -> Image<f64> {
        Image::from_vec(&[5], (0..5).map(|v| 2.0 * v as f64 + 1.0).collect()).unwrap()
    }

    #[test]
    fn cubic_weights_form_partition_of_unity() {
        for k in 0..10 {
            let t = k as f64 / 10.0;
            let s: f64 = cubic_weights(t).iter().sum();
            assert!((s - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn nearest_rounds_to_closest_voxel() {
        let img = ramp_1d();
        assert_eq!(
            img.sample(&[1.4], Interpolator::Nearest, BorderPolicy::Zero),
            3.0
        );
        assert_eq!(
            img.sample(&[1.6], Interpolator::Nearest, BorderPolicy::Zero),
            5.0
        );
    }

    #[test]
    fn linear_and_cubic_reproduce_linear_functions() {
        let img = ramp_1d();
        for &x in &[0.25, 1.5, 3.75] {
            let expected = 2.0 * x + 1.0;
            let lin = img.sample(&[x], Interpolator::Linear, BorderPolicy::Clamp);
            assert!((lin - expected).abs() < 1e-12, "linear at {x}");
        }
        // Cubic reads two neighbours on each side, so stay away from the edges
        // where clamping would break linearity.
        for &x in &[1.5, 2.25, 2.75] {
            let expected = 2.0 * x + 1.0;
            let cub = img.sample(&[x], Interpolator::Cubic, BorderPolicy::Clamp);
            assert!((cub - expected).abs() < 1e-12, "cubic at {x}");
        }
    }

    #[test]
    fn border_policy_controls_out_of_range_samples() {
        let img = ramp_1d();
        assert_eq!(
            img.sample(&[-1.0], Interpolator::Nearest, BorderPolicy::Zero),
            0.0
        );
        assert_eq!(
            img.sample(&[-1.0], Interpolator::Nearest, BorderPolicy::Constant(-7.0)),
            -7.0
        );
        assert_eq!(
            img.sample(&[-1.0], Interpolator::Nearest, BorderPolicy::Clamp),
            1.0
        );
        assert_eq!(
            img.sample(&[-1.0], Interpolator::Nearest, BorderPolicy::Mirror),
            3.0
        );
    }

    #[test]
    fn trilinear_is_exact_on_corner_values() {
        let img = Image::from_vec(&[2, 2, 2], (0..8).map(|v| v as f32).collect()).unwrap();
        let v = img.sample(&[1.0, 1.0, 1.0], Interpolator::Linear, BorderPolicy::Zero);
        assert_eq!(v, 7.0);
        let mid = img.sample(&[0.5, 0.5, 0.5], Interpolator::Linear, BorderPolicy::Zero);
        assert!((mid - 3.5).abs() < 1e-6);
    }
}
