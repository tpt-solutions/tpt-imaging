//! Euclidean distance transform in physical units.

use tpt_imaging_core::{Coords, Image, Pixel, Result};

use crate::{from_f64s, to_f64s};

/// Large squared distance used for "no background on this line".
const INF: f64 = 1e30;

/// 1-D squared-distance transform of `f` with sample spacing `s`
/// (Felzenszwalb and Huttenlocher lower envelope of parabolas).
fn edt_1d(f: &[f64], s: f64) -> Vec<f64> {
    let n = f.len();
    let x = |q: usize| q as f64 * s;
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        loop {
            let p = v[k];
            let inter = ((f[q] + x(q) * x(q)) - (f[p] + x(p) * x(p))) / (2.0 * (x(q) - x(p)));
            if inter <= z[k] {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = ((f[q] + x(q) * x(q)) - (f[v[k - 1]] + x(v[k - 1]) * x(v[k - 1])))
            / (2.0 * (x(q) - x(v[k - 1])));
        z[k + 1] = f64::INFINITY;
    }
    let mut d = vec![0.0; n];
    k = 0;
    for (q, out) in d.iter_mut().enumerate() {
        while z[k + 1] < x(q) {
            k += 1;
        }
        let p = v[k];
        *out = (x(q) - x(p)) * (x(q) - x(p)) + f[p];
    }
    d
}

/// Distance from each foreground voxel to the nearest background voxel.
///
/// A voxel is foreground when `fg(value)` is true. Background voxels get 0.
/// Distances are in millimetres (or the image's physical units), using the
/// geometry spacing along each axis. Foreground voxels with no background at
/// all keep a very large value.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::distance_transform;
/// let img = Image::from_vec(&[5], vec![1u8, 1, 1, 1, 0]).unwrap();
/// let d = distance_transform(&img, |v| v > 0.0).unwrap();
/// assert_eq!(d.data()[0], 4.0);
/// ```
pub fn distance_transform<T: Pixel>(
    img: &Image<T>,
    fg: impl Fn(f64) -> bool,
) -> Result<Image<f64>> {
    let shape = img.shape().to_vec();
    let strides = img.strides().to_vec();
    let spacing = img.geometry().spacing().to_vec();
    let mut buf: Vec<f64> = to_f64s(img)
        .into_iter()
        .map(|v| if fg(v) { INF } else { 0.0 })
        .collect();

    for axis in 0..shape.len() {
        let n = shape[axis];
        let stride = strides[axis];
        let mut line = vec![0.0; n];
        // Visit each line along `axis` once, identified by its base offset.
        for base_coords in Coords::new(&shape) {
            if base_coords[axis] != 0 {
                continue;
            }
            let base: usize = base_coords.iter().zip(&strides).map(|(c, s)| c * s).sum();
            for (q, slot) in line.iter_mut().enumerate() {
                *slot = buf[base + q * stride];
            }
            let d = edt_1d(&line, spacing[axis]);
            for (q, v) in d.into_iter().enumerate() {
                buf[base + q * stride] = v;
            }
        }
    }

    let dist: Vec<f64> = buf.into_iter().map(libm::sqrt).collect();
    from_f64s(img, &shape, dist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_imaging_core::Geometry;

    #[test]
    fn distance_in_a_line() {
        let img = Image::from_vec(&[7], vec![1u8, 1, 1, 1, 1, 1, 0]).unwrap();
        let d = distance_transform(&img, |v| v > 0.0).unwrap();
        for (i, v) in d.data().iter().enumerate() {
            assert!((v - (6 - i) as f64).abs() < 1e-9, "index {i}");
        }
    }

    #[test]
    fn respects_anisotropic_spacing() {
        let mut img = Image::from_vec(&[3, 1], vec![1u8, 1, 0]).unwrap();
        img.set_geometry(
            Geometry::new(vec![2.0, 1.0], vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
        let d = distance_transform(&img, |v| v > 0.0).unwrap();
        assert!((d.data()[0] - 4.0).abs() < 1e-9);
        assert!((d.data()[1] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn two_dimensional_corner_distance() {
        // A 9x9 block of ones with one background voxel at the corner.
        let mut v = vec![1u8; 81];
        v[0] = 0; // corner background
        let img = Image::from_vec(&[9, 9], v).unwrap();
        let d = distance_transform(&img, |x| x > 0.0).unwrap();
        // (1,0) is next to the background corner; (8,0) is eight voxels away.
        assert!((d.get(&[1, 0]).unwrap() - 1.0).abs() < 1e-9);
        assert!((d.get(&[8, 0]).unwrap() - 8.0).abs() < 1e-9);
        // The diagonal neighbour (1,1) is sqrt(2) from the corner.
        assert!((d.get(&[1, 1]).unwrap() - 2f64.sqrt()).abs() < 1e-9);
    }
}
