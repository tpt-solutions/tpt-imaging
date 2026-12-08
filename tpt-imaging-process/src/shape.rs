//! Padding with a border policy and geometry-aware origin updates.

use tpt_imaging_core::{BorderPolicy, Coords, Error, Geometry, Image, Pixel, Result};

/// Pads an image by `before` and `after` voxels on each axis.
///
/// Padding voxels are filled according to `border`: a constant, zero, edge
/// replication (`Clamp`), or reflection (`Mirror`). The origin moves so that
/// existing voxels keep their physical positions.
///
/// ```
/// use tpt_imaging_core::{BorderPolicy, Image};
/// use tpt_imaging_process::pad;
/// let img = Image::from_vec(&[2], vec![1u8, 2]).unwrap();
/// let out = pad(&img, &[1], &[1], BorderPolicy::Clamp).unwrap();
/// assert_eq!(out.data(), &[1, 1, 2, 2]);
/// ```
pub fn pad<T: Pixel>(
    img: &Image<T>,
    before: &[usize],
    after: &[usize],
    border: BorderPolicy,
) -> Result<Image<T>> {
    let rank = img.rank();
    if before.len() != rank || after.len() != rank {
        return Err(Error::RankMismatch {
            expected: rank,
            actual: before.len().max(after.len()),
        });
    }
    let new_shape: Vec<usize> = (0..rank)
        .map(|k| img.shape()[k] + before[k] + after[k])
        .collect();
    let strides = img.strides();
    let mut data = Vec::with_capacity(new_shape.iter().product());
    let fill = T::from_f64(border.fill_value());
    for idx in Coords::new(&new_shape) {
        let mut off = 0;
        let mut ok = true;
        for k in 0..rank {
            let p = idx[k] as isize - before[k] as isize;
            let Some(c) = border.resolve(p, img.shape()[k]) else {
                ok = false;
                break;
            };
            off += c * strides[k];
        }
        data.push(if ok { img.data()[off] } else { fill });
    }

    let g = img.geometry();
    let n = rank;
    let mut origin = g.origin().to_vec();
    for k in 0..n {
        let shift = -(before[k] as f64) * g.spacing()[k];
        for r in 0..n {
            origin[r] += shift * g.direction()[r * n + k];
        }
    }
    let geometry = Geometry::new(g.spacing().to_vec(), origin, g.direction().to_vec())?;
    let mut out = Image::from_vec(&new_shape, data)?;
    out.set_geometry(geometry)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_padding_moves_origin() {
        let mut img = Image::from_vec(&[2, 1], vec![1.0f64, 2.0]).unwrap();
        img.set_geometry(
            Geometry::new(vec![2.0, 1.0], vec![10.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
        let out = pad(&img, &[1, 0], &[0, 0], BorderPolicy::Zero).unwrap();
        assert_eq!(out.shape(), &[3, 1]);
        assert_eq!(out.data(), &[0.0, 1.0, 2.0]);
        // Voxel 1 of the padded image is the old voxel 0, still at x = 10.
        assert!((out.geometry().origin()[0] - 8.0).abs() < 1e-12);
    }

    #[test]
    fn mirror_padding_reflects() {
        let img = Image::from_vec(&[3], vec![1u8, 2, 3]).unwrap();
        let out = pad(&img, &[2], &[0], BorderPolicy::Mirror).unwrap();
        assert_eq!(out.data(), &[3, 2, 1, 2, 3]);
    }
}
