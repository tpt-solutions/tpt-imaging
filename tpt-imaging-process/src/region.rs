//! Seeded region growing.

use tpt_imaging_core::{Coords, Image, Pixel, Result};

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

/// Iterative confidence-connected region growing (Yoo et al., as in ITK).
///
/// Starts from the statistics of the seed's neighbourhood (Chebyshev radius
/// `radius`, in voxels). Each round grows the face-connected region whose
/// values lie within `mean ± multiplier * std` of those statistics, then
/// recomputes the mean and standard deviation over the grown region. After
/// `iterations` rounds the last region is returned as a 0/1 mask.
///
/// Returns an error if `seed` is not a valid index.
///
/// ```
/// use tpt_imaging_core::Image;
/// use tpt_imaging_process::confidence_connected;
/// let img = Image::from_vec(&[6], vec![0u8, 9, 10, 11, 10, 0]).unwrap();
/// let mask = confidence_connected(&img, &[2], 2.5, 3, 1).unwrap();
/// assert_eq!(mask.data(), &[0, 1, 1, 1, 1, 0]);
/// ```
pub fn confidence_connected<T: Pixel>(
    img: &Image<T>,
    seed: &[usize],
    multiplier: f64,
    iterations: usize,
    radius: usize,
) -> Result<Image<u8>> {
    img.offset_of(seed)?;
    let values = to_f64s(img);
    let shape = img.shape();

    // Initial members: the seed's neighbourhood.
    let mut members: Vec<usize> = Coords::new(shape)
        .enumerate()
        .filter(|(_, idx)| idx.iter().zip(seed).all(|(&a, &s)| a.abs_diff(s) <= radius))
        .map(|(lin, _)| lin)
        .collect();

    let mut mask = Image::from_vec(shape, vec![0u8; values.len()])?;
    for _ in 0..=iterations {
        let (mean, std) = mean_and_std(&values, &members);
        let lo = mean - multiplier * std;
        let hi = mean + multiplier * std;
        mask = connected_threshold(img, seed, lo, hi)?;
        members = mask
            .data()
            .iter()
            .enumerate()
            .filter(|(_, &m)| m != 0)
            .map(|(lin, _)| lin)
            .collect();
    }
    Ok(mask)
}

fn mean_and_std(values: &[f64], members: &[usize]) -> (f64, f64) {
    if members.is_empty() {
        return (0.0, 0.0);
    }
    let n = members.len() as f64;
    let mean = members.iter().map(|&i| values[i]).sum::<f64>() / n;
    let var = members
        .iter()
        .map(|&i| (values[i] - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean, libm::sqrt(var))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confidence_grows_over_a_homogeneous_square() {
        let shape = [10, 10];
        let data: Vec<u8> = Coords::new(&shape)
            .map(|i| {
                if (2..6).contains(&i[0]) && (3..7).contains(&i[1]) {
                    100
                } else {
                    0
                }
            })
            .collect();
        let img = Image::from_vec(&shape, data.clone()).unwrap();
        let mask = confidence_connected(&img, &[3, 4], 2.5, 4, 1).unwrap();
        let expected: Vec<u8> = data.iter().map(|&v| u8::from(v == 100)).collect();
        assert_eq!(mask.data(), expected.as_slice());
    }

    #[test]
    fn confidence_rejects_an_invalid_seed() {
        let img = Image::from_vec(&[3], vec![1u8, 1, 1]).unwrap();
        assert!(confidence_connected(&img, &[9], 2.0, 2, 1).is_err());
    }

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
