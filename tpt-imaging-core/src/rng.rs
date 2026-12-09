//! Deterministic pseudo-random numbers for synthetic data.
//!
//! The generator is xorshift64* (Vigna, 2016) with Box-Muller normal deviates.
//! It is written in-house so that a given seed produces the same sequence on
//! every platform and every crate version.

/// A seeded xorshift64* generator with Gaussian deviates.
///
/// ```
/// use tpt_imaging_core::Rng;
/// let mut a = Rng::new(42);
/// let mut b = Rng::new(42);
/// assert_eq!(a.next_u64(), b.next_u64());
/// let u = a.next_f64();
/// assert!((0.0..1.0).contains(&u));
/// ```
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    /// Creates a generator. Seed 0 is replaced by a fixed non-zero constant,
    /// because the xorshift state must not be zero.
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Rng { state, spare: None }
    }

    /// Next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform deviate in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal deviate (mean 0, variance 1) by the Box-Muller transform.
    ///
    /// Each transform produces two deviates; the second is cached for the next call.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        // u1 in (0, 1] so that the logarithm is finite.
        let u1 = 1.0 - self.next_f64();
        let u2 = self.next_f64();
        let r = libm::sqrt(-2.0 * libm::log(u1));
        let theta = 2.0 * core::f64::consts::PI * u2;
        self.spare = Some(r * libm::sin(theta));
        r * libm::cos(theta)
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn zero_seed_is_usable() {
        let mut r = Rng::new(0);
        assert_ne!(r.next_u64(), 0);
    }

    #[test]
    fn normal_deviates_have_expected_moments() {
        let mut r = Rng::new(7);
        let n = 200_000;
        let xs: Vec<f64> = (0..n).map(|_| r.next_normal()).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
        assert!(libm::fabs(mean) < 0.01, "mean {mean}");
        assert!(libm::fabs(var - 1.0) < 0.02, "variance {var}");
    }

    #[test]
    fn uniform_deviates_stay_in_unit_interval() {
        let mut r = Rng::new(99);
        assert!((0..10_000).all(|_| {
            let u = r.next_f64();
            (0.0..1.0).contains(&u)
        }));
    }
}
