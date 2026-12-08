//! Owned N-dimensional images and borrowed sub-volume views.
//!
//! Storage is row-major with the first axis varying fastest, which matches the
//! NIfTI and NRRD on-disk layout for `x, y, z, ...` volumes.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::geometry::Geometry;
use crate::pixel::Pixel;

/// Computes row-major strides with the first axis fastest.
fn strides_for(shape: &[usize]) -> Vec<usize> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut acc = 1usize;
    for &n in shape {
        strides.push(acc);
        acc *= n;
    }
    strides
}

fn validate_shape(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(Error::EmptyShape);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &n| acc.checked_mul(n))
        .ok_or(Error::EmptyShape)
}

/// An owned N-dimensional image with physical geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Image<T: Pixel> {
    shape: Vec<usize>,
    strides: Vec<usize>,
    data: Vec<T>,
    geometry: Geometry,
}

impl<T: Pixel> Image<T> {
    /// Creates an image filled with `fill`, with identity geometry.
    ///
    /// ```
    /// use tpt_imaging_core::Image;
    /// let img: Image<u8> = Image::new(&[4, 3], 7).unwrap();
    /// assert_eq!(img.get(&[3, 2]).unwrap(), 7);
    /// ```
    pub fn new(shape: &[usize], fill: T) -> Result<Self> {
        let len = validate_shape(shape)?;
        let geometry = Geometry::identity(shape.len())?;
        Ok(Image {
            shape: shape.to_vec(),
            strides: strides_for(shape),
            data: vec![fill; len],
            geometry,
        })
    }

    /// Creates an image from a flat buffer in first-axis-fastest order.
    ///
    /// ```
    /// use tpt_imaging_core::Image;
    /// let img = Image::from_vec(&[2, 2], vec![1i16, 2, 3, 4]).unwrap();
    /// assert_eq!(img.get(&[0, 1]).unwrap(), 3);
    /// ```
    pub fn from_vec(shape: &[usize], data: Vec<T>) -> Result<Self> {
        let len = validate_shape(shape)?;
        if data.len() != len {
            return Err(Error::LengthMismatch {
                expected: len,
                actual: data.len(),
            });
        }
        let geometry = Geometry::identity(shape.len())?;
        Ok(Image {
            shape: shape.to_vec(),
            strides: strides_for(shape),
            data,
            geometry,
        })
    }

    /// Number of axes.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Size of each axis.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Strides in elements, first axis fastest.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Total number of voxels.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Always `false`: images cannot have zero voxels.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Physical geometry of the grid.
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// Replaces the physical geometry. Its rank must match the image.
    pub fn set_geometry(&mut self, geometry: Geometry) -> Result<()> {
        if geometry.rank() != self.rank() {
            return Err(Error::RankMismatch {
                expected: self.rank(),
                actual: geometry.rank(),
            });
        }
        self.geometry = geometry;
        Ok(())
    }

    /// Voxel data as a flat slice.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Mutable voxel data as a flat slice.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consumes the image and returns its flat buffer.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Converts a voxel index to a flat offset, checking every axis.
    pub fn offset_of(&self, index: &[usize]) -> Result<usize> {
        offset_checked(&self.shape, &self.strides, index)
    }

    /// Returns the voxel at `index`.
    pub fn get(&self, index: &[usize]) -> Result<T> {
        Ok(self.data[self.offset_of(index)?])
    }

    /// Sets the voxel at `index`.
    pub fn set(&mut self, index: &[usize], value: T) -> Result<()> {
        let off = self.offset_of(index)?;
        self.data[off] = value;
        Ok(())
    }

    /// Borrowed view of the whole image.
    pub fn view(&self) -> ImageView<'_, T> {
        ImageView {
            data: &self.data,
            offset: 0,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            geometry: self.geometry.clone(),
        }
    }

    /// Mutable borrowed view of the whole image.
    ///
    /// ```
    /// use tpt_imaging_core::Image;
    /// let mut img = Image::new(&[2, 2], 0u8).unwrap();
    /// img.view_mut().set(&[1, 0], 9).unwrap();
    /// assert_eq!(img.get(&[1, 0]).unwrap(), 9);
    /// ```
    pub fn view_mut(&mut self) -> ImageViewMut<'_, T> {
        ImageViewMut {
            data: &mut self.data,
            offset: 0,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            geometry: self.geometry.clone(),
        }
    }

    /// Copies a sub-volume starting at `start` with extent `size`.
    ///
    /// The geometry is updated so that voxel positions are unchanged.
    pub fn crop(&self, start: &[usize], size: &[usize]) -> Result<Image<T>> {
        self.view().sub_view(start, size)?.to_image()
    }

    /// Applies `f` to every voxel, keeping the geometry.
    pub fn map<U: Pixel>(&self, f: impl Fn(T) -> U) -> Image<U> {
        Image {
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            data: self.data.iter().map(|&v| f(v)).collect(),
            geometry: self.geometry.clone(),
        }
    }

    /// Converts to another pixel type through `f64`, keeping the geometry.
    pub fn cast<U: Pixel>(&self) -> Image<U> {
        self.map(|v| U::from_f64(v.to_f64()))
    }
}

/// Offset of `index` in a strided buffer, checking rank and bounds.
pub(crate) fn offset_checked(shape: &[usize], strides: &[usize], index: &[usize]) -> Result<usize> {
    if index.len() != shape.len() {
        return Err(Error::RankMismatch {
            expected: shape.len(),
            actual: index.len(),
        });
    }
    let mut off = 0;
    for (axis, ((&i, &n), &s)) in index.iter().zip(shape).zip(strides).enumerate() {
        if i >= n {
            return Err(Error::IndexOutOfBounds {
                axis,
                index: i as isize,
                size: n,
            });
        }
        off += i * s;
    }
    Ok(off)
}

/// A borrowed, strided view of an image or sub-volume.
///
/// Views share the parent's buffer, so creating one does not copy voxels.
#[derive(Debug, Clone)]
pub struct ImageView<'a, T: Pixel> {
    data: &'a [T],
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
    geometry: Geometry,
}

impl<'a, T: Pixel> ImageView<'a, T> {
    /// Size of each axis of the view.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Physical geometry of the view.
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// Returns the voxel at `index`, relative to the view's origin.
    pub fn get(&self, index: &[usize]) -> Result<T> {
        let off = offset_checked(&self.shape, &self.strides, index)?;
        Ok(self.data[self.offset + off])
    }

    /// Borrows a sub-volume of this view. No voxels are copied.
    pub fn sub_view(&self, start: &[usize], size: &[usize]) -> Result<ImageView<'a, T>> {
        check_box(&self.shape, start, size)?;
        Ok(ImageView {
            data: self.data,
            offset: self.offset + box_offset(&self.strides, start),
            shape: size.to_vec(),
            strides: self.strides.clone(),
            geometry: box_geometry(&self.geometry, start)?,
        })
    }

    /// Copies the view into an owned image.
    pub fn to_image(&self) -> Result<Image<T>> {
        let total: usize = self.shape.iter().product();
        let mut data = Vec::with_capacity(total);
        for idx in crate::coords::Coords::new(&self.shape) {
            data.push(self.get(&idx)?);
        }
        let mut img = Image::from_vec(&self.shape, data)?;
        img.set_geometry(self.geometry.clone())?;
        Ok(img)
    }
}

/// Checks that `start` and `size` describe a non-empty box inside `shape`.
fn check_box(shape: &[usize], start: &[usize], size: &[usize]) -> Result<()> {
    if start.len() != shape.len() || size.len() != shape.len() {
        return Err(Error::RankMismatch {
            expected: shape.len(),
            actual: start.len(),
        });
    }
    validate_shape(size)?;
    for axis in 0..shape.len() {
        let end = start[axis] + size[axis];
        if end > shape[axis] {
            return Err(Error::IndexOutOfBounds {
                axis,
                index: end as isize - 1,
                size: shape[axis],
            });
        }
    }
    Ok(())
}

/// Flat offset of the voxel at `start` in a buffer with `strides`.
fn box_offset(strides: &[usize], start: &[usize]) -> usize {
    start.iter().zip(strides).map(|(s, st)| s * st).sum()
}

/// Geometry of a sub-volume whose first voxel is `start` in `geometry`'s grid.
///
/// The origin moves to the voxel at `start`, so voxel positions are unchanged.
fn box_geometry(geometry: &Geometry, start: &[usize]) -> Result<Geometry> {
    let shifted = geometry
        .voxel_to_physical()
        .apply(&start.iter().map(|&s| s as f64).collect::<Vec<_>>());
    Geometry::new(
        geometry.spacing().to_vec(),
        shifted,
        geometry.direction().to_vec(),
    )
}

/// A mutable, strided view of an image or sub-volume.
///
/// The view borrows the parent's buffer exclusively, so writes go straight to
/// the image. Sub-views borrow from this view and cannot outlive it.
#[derive(Debug)]
pub struct ImageViewMut<'a, T: Pixel> {
    data: &'a mut [T],
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
    geometry: Geometry,
}

impl<T: Pixel> ImageViewMut<'_, T> {
    /// Size of each axis of the view.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Physical geometry of the view.
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// Returns the voxel at `index`, relative to the view's origin.
    pub fn get(&self, index: &[usize]) -> Result<T> {
        let off = offset_checked(&self.shape, &self.strides, index)?;
        Ok(self.data[self.offset + off])
    }

    /// Sets the voxel at `index`, relative to the view's origin.
    pub fn set(&mut self, index: &[usize], value: T) -> Result<()> {
        let off = offset_checked(&self.shape, &self.strides, index)?;
        self.data[self.offset + off] = value;
        Ok(())
    }

    /// Read-only view of the same voxels.
    pub fn as_view(&self) -> ImageView<'_, T> {
        ImageView {
            data: self.data,
            offset: self.offset,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            geometry: self.geometry.clone(),
        }
    }

    /// Borrows a mutable sub-volume of this view. No voxels are copied.
    pub fn sub_view_mut(&mut self, start: &[usize], size: &[usize]) -> Result<ImageViewMut<'_, T>> {
        check_box(&self.shape, start, size)?;
        Ok(ImageViewMut {
            data: &mut *self.data,
            offset: self.offset + box_offset(&self.strides, start),
            shape: size.to_vec(),
            strides: self.strides.clone(),
            geometry: box_geometry(&self.geometry, start)?,
        })
    }

    /// Copies the view into an owned image.
    pub fn to_image(&self) -> Result<Image<T>> {
        self.as_view().to_image()
    }
}

#[cfg(test)]
#[allow(clippy::cast_lossless, clippy::unreadable_literal)]
mod tests {
    use super::*;

    #[test]
    fn first_axis_is_fastest() {
        let img = Image::from_vec(&[3, 2], (0..6).map(|v| v as u8).collect()).unwrap();
        assert_eq!(img.strides(), &[1, 3]);
        assert_eq!(img.get(&[0, 1]).unwrap(), 3);
        assert_eq!(img.get(&[2, 1]).unwrap(), 5);
    }

    #[test]
    fn bounds_and_length_are_checked() {
        let img = Image::new(&[2, 2], 0.0f32).unwrap();
        assert_eq!(
            img.get(&[2, 0]),
            Err(Error::IndexOutOfBounds {
                axis: 0,
                index: 2,
                size: 2
            })
        );
        assert_eq!(
            img.get(&[0]),
            Err(Error::RankMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            Image::from_vec(&[2, 2], vec![0u8; 3]),
            Err(Error::LengthMismatch {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(Image::new(&[2, 0], 0u8), Err(Error::EmptyShape));
    }

    #[test]
    fn crop_keeps_voxel_positions() {
        let mut img = Image::from_vec(&[4, 4], (0..16).map(|v| v as f64).collect()).unwrap();
        img.set_geometry(
            Geometry::new(
                alloc::vec![2.0, 2.0],
                alloc::vec![0.0, 0.0],
                crate::transform::identity_matrix(2),
            )
            .unwrap(),
        )
        .unwrap();
        let sub = img.crop(&[1, 2], &[2, 2]).unwrap();
        assert_eq!(sub.get(&[0, 0]).unwrap(), img.get(&[1, 2]).unwrap());
        assert_eq!(sub.get(&[1, 1]).unwrap(), img.get(&[2, 3]).unwrap());
        // Voxel (0,0) of the crop sits at physical (2, 4) in the parent.
        assert_eq!(sub.geometry().origin(), &[2.0, 4.0]);
    }

    #[test]
    fn cast_rounds_through_f64() {
        let img = Image::from_vec(&[3], alloc::vec![-1.4f64, 2.6, 300.0]).unwrap();
        let u: Image<u8> = img.cast();
        assert_eq!(u.data(), &[0, 3, 255]);
    }

    #[test]
    fn mutable_view_writes_through_to_the_image() {
        let mut img = Image::from_vec(&[4, 3], (0..12).collect::<Vec<i32>>()).unwrap();
        {
            let mut view = img.view_mut();
            assert_eq!(view.shape(), &[4, 3]);
            assert_eq!(view.get(&[3, 2]).unwrap(), 11);
            view.set(&[1, 1], -5).unwrap();
            assert_eq!(
                view.set(&[4, 0], 0),
                Err(Error::IndexOutOfBounds {
                    axis: 0,
                    index: 4,
                    size: 4
                })
            );
        }
        assert_eq!(img.get(&[1, 1]).unwrap(), -5);
        assert_eq!(img.data()[5], -5);
    }

    #[test]
    fn mutable_sub_view_is_offset_and_shifted() {
        let mut img = Image::from_vec(&[4, 4], (0..16).map(|v| v as f64).collect()).unwrap();
        {
            let mut view = img.view_mut();
            let mut sub = view.sub_view_mut(&[1, 2], &[2, 2]).unwrap();
            assert_eq!(sub.get(&[0, 0]).unwrap(), 9.0);
            sub.set(&[1, 1], 100.0).unwrap();
            assert_eq!(sub.as_view().get(&[1, 1]).unwrap(), 100.0);
            assert!(sub.sub_view_mut(&[1, 1], &[2, 1]).is_err());
            let copy = sub.to_image().unwrap();
            assert_eq!(copy.data(), &[9.0, 10.0, 13.0, 100.0]);
        }
        assert_eq!(img.get(&[2, 3]).unwrap(), 100.0);
        assert_eq!(img.get(&[0, 0]).unwrap(), 0.0);
    }

    #[test]
    fn mutable_sub_view_keeps_geometry_of_the_crop() {
        let mut img = Image::new(&[4, 4], 0.0f32).unwrap();
        img.set_geometry(
            Geometry::new(
                alloc::vec![2.0, 2.0],
                alloc::vec![0.0, 0.0],
                crate::transform::identity_matrix(2),
            )
            .unwrap(),
        )
        .unwrap();
        let mut view = img.view_mut();
        let sub = view.sub_view_mut(&[1, 2], &[2, 2]).unwrap();
        assert_eq!(sub.geometry().origin(), &[2.0, 4.0]);
        assert_eq!(sub.as_view().shape(), &[2, 2]);
    }
}
