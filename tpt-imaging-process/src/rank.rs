//! Rank filters.

use tpt_imaging_core::{BorderPolicy, Coords, Image, Pixel, Result};

use crate::{fill_indexed, from_f64s, to_f64s};

/// Median filter over a cubic neighbourhood of the given radius.
///
/// This is a direct implementation, costing `O((2r+1)^N)` work per voxel. It is
/// fine for small radii. Out-of-range neighbours follow `border`.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::median_filter;
/// // The spike at index 1 is removed; edges use clamped neighbours.
/// let img = Image::from_vec(&[5], vec![1.0f64, 100.0, 2.0, 3.0, 4.0]).unwrap();
/// let out = median_filter(&img, 1, BorderPolicy::Clamp).unwrap();
/// assert_eq!(out.data(), &[1.0, 2.0, 3.0, 3.0, 4.0]);
/// ```
pub fn median_filter<T: Pixel>(
    img: &Image<T>,
    radius: usize,
    border: BorderPolicy,
) -> Result<Image<T>> {
    let shape = img.shape().to_vec();
    let strides = img.strides().to_vec();
    let src = to_f64s(img);
    let offs: Vec<Vec<isize>> = Coords::new(&vec![2 * radius + 1; shape.len()])
        .map(|c| c.iter().map(|&i| i as isize - radius as isize).collect())
        .collect();
    let mut out = vec![0.0; src.len()];
    fill_indexed(
        &mut out,
        || Vec::with_capacity(offs.len()),
        |window: &mut Vec<f64>, lin| {
            let coords: Vec<usize> = (0..shape.len())
                .map(|k| (lin / strides[k]) % shape[k])
                .collect();
            window.clear();
            for d in &offs {
                let mut off = 0;
                let mut ok = true;
                for k in 0..shape.len() {
                    let Some(p) = border.resolve(coords[k] as isize + d[k], shape[k]) else {
                        ok = false;
                        break;
                    };
                    off += p * strides[k];
                }
                window.push(if ok { src[off] } else { border.fill_value() });
            }
            window.sort_by(f64::total_cmp);
            window[window.len() / 2]
        },
    );
    from_f64s(img, &shape, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_removes_salt_noise() {
        let mut v = vec![5.0f64; 9];
        v[4] = 1000.0;
        let img = Image::from_vec(&[3, 3], v).unwrap();
        let out = median_filter(&img, 1, BorderPolicy::Clamp).unwrap();
        assert_eq!(out.get(&[1, 1]).unwrap(), 5.0);
    }
}
