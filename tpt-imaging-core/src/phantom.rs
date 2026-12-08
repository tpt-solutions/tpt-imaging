//! Synthetic test phantoms with known geometry.
//!
//! These generators need no external data, so they can drive unit tests and
//! accuracy checks for filters, registration, and meshing.

use alloc::vec::Vec;

use crate::coords::Coords;
use crate::error::{Error, Result};
use crate::image::Image;
use crate::pixel::Pixel;

/// Fills a ball of `radius` voxels centred at `center` (voxel coordinates).
///
/// Voxels inside the ball (boundary included) get `value`; the rest are zero.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::sphere::<f32>(&[9, 9, 9], &[4.0, 4.0, 4.0], 2.0, 1.0).unwrap();
/// assert_eq!(img.get(&[4, 4, 4]).unwrap(), 1.0);
/// assert_eq!(img.get(&[0, 0, 0]).unwrap(), 0.0);
/// ```
pub fn sphere<T: Pixel>(
    shape: &[usize],
    center: &[f64],
    radius: f64,
    value: f64,
) -> Result<Image<T>> {
    check_center(shape, center)?;
    let r2 = radius * radius;
    fill_by(shape, value, |p| {
        let mut d2 = 0.0;
        for k in 0..p.len() {
            let d = p[k] - center[k];
            d2 += d * d;
        }
        d2 <= r2
    })
}

/// Fills an axis-aligned box with half-extents `half_size` (voxels) at `center`.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::cuboid::<u8>(&[5, 5, 5], &[2.0, 2.0, 2.0], &[1.0, 1.0, 1.0], 1.0).unwrap();
/// assert_eq!(img.get(&[2, 2, 2]).unwrap(), 1);
/// assert_eq!(img.get(&[0, 0, 0]).unwrap(), 0);
/// ```
pub fn cuboid<T: Pixel>(
    shape: &[usize],
    center: &[f64],
    half_size: &[f64],
    value: f64,
) -> Result<Image<T>> {
    check_center(shape, center)?;
    if half_size.len() != shape.len() {
        return Err(Error::RankMismatch {
            expected: shape.len(),
            actual: half_size.len(),
        });
    }
    fill_by(shape, value, |p| {
        (0..p.len()).all(|k| libm::fabs(p[k] - center[k]) <= half_size[k])
    })
}

/// Fills a solid torus whose symmetry axis is z (3-D shapes only).
///
/// `major` is the distance from the z axis to the tube centre, and `minor` is
/// the tube radius. Both are in voxels.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::torus::<f32>(&[21, 21, 9], &[10.0, 10.0, 4.0], 6.0, 2.0, 1.0).unwrap();
/// assert_eq!(img.get(&[16, 10, 4]).unwrap(), 1.0); // on the tube
/// assert_eq!(img.get(&[10, 10, 4]).unwrap(), 0.0); // in the hole
/// ```
pub fn torus<T: Pixel>(
    shape: &[usize],
    center: &[f64],
    major: f64,
    minor: f64,
    value: f64,
) -> Result<Image<T>> {
    if shape.len() != 3 {
        return Err(Error::RankMismatch {
            expected: 3,
            actual: shape.len(),
        });
    }
    check_center(shape, center)?;
    fill_by(shape, value, |p| {
        let x = p[0] - center[0];
        let y = p[1] - center[1];
        let z = p[2] - center[2];
        let rho = libm::sqrt(x * x + y * y);
        let q = rho - major;
        q * q + z * z <= minor * minor
    })
}

/// The Shepp-Logan head phantom (modified intensities), `n x n` pixels.
///
/// Ten ellipses are added together. The image covers `[-1, 1]^2` in
/// physical units, with the first axis as x.
///
/// ```
/// use tpt_imaging_core::phantom;
/// let img = phantom::shepp_logan::<f32>(64).unwrap();
/// assert_eq!(img.shape(), &[64, 64]);
/// ```
pub fn shepp_logan<T: Pixel>(n: usize) -> Result<Image<T>> {
    // (intensity, semi-axis a, semi-axis b, x0, y0, rotation in degrees)
    const ELLIPSES: [(f64, f64, f64, f64, f64, f64); 10] = [
        (1.0, 0.69, 0.92, 0.0, 0.0, 0.0),
        (-0.8, 0.6624, 0.874, 0.0, -0.0184, 0.0),
        (-0.2, 0.11, 0.31, 0.22, 0.0, -18.0),
        (-0.2, 0.16, 0.41, -0.22, 0.0, 18.0),
        (0.1, 0.21, 0.25, 0.0, 0.35, 0.0),
        (0.1, 0.046, 0.046, 0.0, 0.1, 0.0),
        (0.1, 0.046, 0.046, 0.0, -0.1, 0.0),
        (0.1, 0.046, 0.023, -0.08, -0.605, 0.0),
        (0.1, 0.023, 0.023, 0.0, -0.606, 0.0),
        (0.1, 0.023, 0.046, 0.06, -0.605, 0.0),
    ];
    if n == 0 {
        return Err(Error::EmptyShape);
    }
    let mut data: Vec<f64> = alloc::vec![0.0; n * n];
    for j in 0..n {
        // Row j runs from the top (y = 1) to the bottom (y = -1).
        let y = 1.0 - (j as f64 + 0.5) * 2.0 / n as f64;
        for i in 0..n {
            let x = -1.0 + (i as f64 + 0.5) * 2.0 / n as f64;
            let mut v = 0.0;
            for &(a_val, a, b, x0, y0, deg) in &ELLIPSES {
                let phi = deg * core::f64::consts::PI / 180.0;
                let (s, c) = (libm::sin(phi), libm::cos(phi));
                let dx = x - x0;
                let dy = y - y0;
                let xr = dx * c + dy * s;
                let yr = -dx * s + dy * c;
                if (xr / a) * (xr / a) + (yr / b) * (yr / b) <= 1.0 {
                    v += a_val;
                }
            }
            data[j * n + i] = v;
        }
    }
    let values: Vec<T> = data.into_iter().map(T::from_f64).collect();
    Image::from_vec(&[n, n], values)
}

fn check_center(shape: &[usize], center: &[f64]) -> Result<()> {
    if center.len() != shape.len() {
        return Err(Error::RankMismatch {
            expected: shape.len(),
            actual: center.len(),
        });
    }
    Ok(())
}

/// Sets voxels for which `inside(voxel_coords)` holds to `value`.
fn fill_by<T: Pixel>(
    shape: &[usize],
    value: f64,
    inside: impl Fn(&[f64]) -> bool,
) -> Result<Image<T>> {
    let total: usize = shape.iter().product();
    let mut data = Vec::with_capacity(total);
    let inside_value = T::from_f64(value);
    for idx in Coords::new(shape) {
        let p: Vec<f64> = idx.iter().map(|&i| i as f64).collect();
        data.push(if inside(&p) {
            inside_value
        } else {
            T::default()
        });
    }
    Image::from_vec(shape, data)
}

#[cfg(test)]
#[allow(
    clippy::cast_lossless,
    clippy::unreadable_literal,
    clippy::naive_bytecount,
    clippy::cloned_instead_of_copied
)]
mod tests {
    use super::*;

    #[test]
    fn sphere_volume_is_close_to_analytic() {
        let r = 6.0;
        let img = sphere::<u8>(&[20, 20, 20], &[10.0, 10.0, 10.0], r, 1.0).unwrap();
        let count = img.data().iter().filter(|&&v| v == 1).count() as f64;
        let analytic = 4.0 / 3.0 * core::f64::consts::PI * libm::pow(r, 3.0);
        assert!(libm::fabs(count - analytic) / analytic < 0.05);
    }

    #[test]
    fn torus_has_hole_on_axis() {
        let img = torus::<u8>(&[21, 21, 9], &[10.0, 10.0, 4.0], 6.0, 2.0, 1.0).unwrap();
        assert_eq!(img.get(&[10, 10, 4]).unwrap(), 0);
        assert_eq!(img.get(&[16, 10, 4]).unwrap(), 1);
    }

    #[test]
    fn shepp_logan_has_expected_extremes() {
        let img = shepp_logan::<f64>(128).unwrap();
        // Skull ring is near 1.0 inside the outer ellipse but outside the brain.
        let max = img.data().iter().cloned().fold(f64::MIN, f64::max);
        assert!((max - 1.0).abs() < 1e-9);
        // Outside the head everything is zero.
        assert_eq!(img.get(&[0, 0]).unwrap(), 0.0);
    }

    #[test]
    fn cuboid_mismatched_rank_is_rejected() {
        assert!(cuboid::<u8>(&[4, 4], &[2.0, 2.0], &[1.0], 1.0).is_err());
    }
}
