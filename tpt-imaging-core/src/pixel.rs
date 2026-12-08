//! Pixel and voxel element types.

use core::fmt::Debug;

/// A scalar or colour element that can be stored in an image.
///
/// Every conversion goes through `f64`, which is enough precision for the
/// integer and single-precision types supported here.
///
/// ```
/// use tpt_imaging_core::{Image, Pixel};
/// assert_eq!(u8::from_f64(254.6), 255);
/// assert_eq!(u8::from_f64(-1.0), 0);
/// let bright = Image::from_vec(&[2], vec![100u16, 65535]).unwrap();
/// assert_eq!(bright.map(|v| v.to_f64() / 2.0).data(), &[50.0, 32767.5]);
/// ```
pub trait Pixel: Copy + Default + PartialEq + Debug + Send + Sync + 'static {
    /// Converts the element to `f64`.
    fn to_f64(self) -> f64;

    /// Converts from `f64`. Integer types round to nearest and saturate at
    /// their bounds; NaN becomes zero.
    fn from_f64(value: f64) -> Self;
}

macro_rules! impl_int_pixel {
    ($($t:ty),*) => {$(
        impl Pixel for $t {
            #[inline]
            fn to_f64(self) -> f64 {
                f64::from(self)
            }
            #[inline]
            fn from_f64(value: f64) -> Self {
                // Rust float-to-int casts saturate and map NaN to zero.
                libm::round(value) as $t
            }
        }
    )*};
}

impl_int_pixel!(u8, i8, u16, i16, u32, i32);

impl Pixel for f32 {
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

impl Pixel for f64 {
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }
}

/// An 8-bit RGB colour pixel.
///
/// Its scalar value (used by filters and thresholds) is the ITU-R BT.601
/// luminance. Converting a scalar back produces a grey pixel.
///
/// ```
/// use tpt_imaging_core::{Image, Rgb8};
/// let red = Rgb8 { r: 255, g: 0, b: 0 };
/// let img = Image::from_vec(&[1], vec![red]).unwrap();
/// let grey: Image<Rgb8> = img.cast();
/// assert_eq!(grey.get(&[0]).unwrap(), Rgb8 { r: 76, g: 76, b: 76 });
/// ```
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Rgb8 {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
}

impl Pixel for Rgb8 {
    fn to_f64(self) -> f64 {
        0.299 * f64::from(self.r) + 0.587 * f64::from(self.g) + 0.114 * f64::from(self.b)
    }

    fn from_f64(value: f64) -> Self {
        let v = u8::from_f64(value);
        Rgb8 { r: v, g: v, b: v }
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;

    #[test]
    fn integer_conversion_rounds_and_saturates() {
        assert_eq!(u8::from_f64(2.5), 3);
        assert_eq!(u8::from_f64(-4.0), 0);
        assert_eq!(u8::from_f64(300.0), 255);
        assert_eq!(i16::from_f64(-32768.4), -32768);
        assert_eq!(u8::from_f64(f64::NAN), 0);
    }

    #[test]
    fn float_conversion_is_exact_for_f64() {
        assert_eq!(f64::from_f64(1.25), 1.25);
        assert_eq!(f32::from_f64(0.5).to_f64(), 0.5);
    }

    #[test]
    fn rgb_luminance_and_grey_round_trip() {
        let white = Rgb8 {
            r: 255,
            g: 255,
            b: 255,
        };
        assert!((white.to_f64() - 255.0).abs() < 1e-9);
        assert_eq!(
            Rgb8::from_f64(128.0),
            Rgb8 {
                r: 128,
                g: 128,
                b: 128
            }
        );
    }
}
