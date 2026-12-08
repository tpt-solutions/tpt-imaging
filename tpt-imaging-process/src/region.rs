//! Seeded region growing.

use tpt_imaging_core::{Image, Pixel, Result};

use crate::to_f64s;

/// Grows the face-connected region that contains `seed` and holds values in `[lo, hi]`.
///
/// Returns a 0/1 mask on the input geometry. If the seed lies outside the
/// intensity range, the mask is empty. Connectivity is face (6-neighbour in
/// 3-D, 4-neighbour in 2-D). Returns an error if `seed` is not a valid index.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::connected_threshold;
/// let img = Image::from_vec(&[5], vec![1u8, 1, 0, 1, 1]).unwrap();
/// let mask = connected_threshold(&img, &[0], 1.0, 1.0).unwrap();
/// assert_eq!(mask.data(), &[1, 1, 0, 0, 0]);
/// ```
pub fn connected_threshold<T: Pixel>(
    img: &Image<T>,
    seed: &[usize],
    lo: f64,
    hi: f64,
) -> Result<Image<u8>> {
    let start = img.offset_of(seed)?;
    let shape = img.shape();
    let strides = img.strides();
    let values = to_f64s(img);
    let inside = |i: usize| values[i] >= lo && values[i] <= hi;

    let mut mask = vec![0u8; values.len()];
    if !inside(start) {
        let mut out = Image::from_vec(shape, mask)?;
        out.set_geometry(img.geometry().clone())?;
        return Ok(out);
    }

    let mut stack = vec![start];
    mask[start] = 1;
    while let Some(i) = stack.pop() {
        for axis in 0..shape.len() {
            let c = (i / strides[axis]) % shape[axis];
            let mut try_push = |n: usize| {
                if mask[n] == 0 && inside(n) {
                    mask[n] = 1;
                    stack.push(n);
                }
            };
            if c > 0 {
                try_push(i - strides[axis]);
            }
            if c + 1 < shape[axis] {
                try_push(i + strides[axis]);
            }
        }
    }

    let mut out = Image::from_vec(shape, mask)?;
    out.set_geometry(img.geometry().clone())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grows_only_the_seeded_component() {
        // Two bright columns separated by a dark column; the seed selects the left one.
        let img = Image::from_vec(&[3, 2], vec![1u8, 0, 1, 1, 0, 1]).unwrap();
        let mask = connected_threshold(&img, &[0, 0], 1.0, 1.0).unwrap();
        assert_eq!(mask.data(), &[1, 0, 0, 1, 0, 0]);
    }

    #[test]
    fn seed_outside_range_gives_empty_mask() {
        let img = Image::from_vec(&[3], vec![0u8, 5, 0]).unwrap();
        let mask = connected_threshold(&img, &[0], 1.0, 9.0).unwrap();
        assert!(mask.data().iter().all(|&v| v == 0));
    }

    #[test]
    fn invalid_seed_is_an_error() {
        let img = Image::from_vec(&[3], vec![1u8, 1, 1]).unwrap();
        assert!(connected_threshold(&img, &[7], 0.0, 9.0).is_err());
    }
}
