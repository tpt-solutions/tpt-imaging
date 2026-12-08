//! `read`, `write` and `info` for NIfTI, NRRD and Analyze files.

use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use tpt_imaging_core::{Image, Pixel};
use tpt_imaging_io::{inspect, read_image, write_image, DataType};

use crate::array::{
    build_geometry, datatype_from_name, geometry_to_dict, image_from_array, name_from_datatype,
    AnyImage,
};
use crate::errors::io_err;

/// Reads `path` with element type `T` and wraps it for Python.
fn read_typed<T: Pixel>(path: &PathBuf) -> PyResult<Image<T>> {
    read_image::<T>(path).map_err(io_err)
}

/// Reads an image file.
///
/// Returns `(array, metadata)`. The array has the image's shape in crate order
/// (x first) and is Fortran-ordered. The metadata dict has keys `spacing`,
/// `origin` (tuples per axis, x first) and `direction` (a tuple of row tuples).
///
/// `dtype` selects the element type of the returned array. The default is the
/// type stored in the file. Values are rounded and saturated into the requested
/// type, so for NIfTI files with a scale factor, pass `dtype="float32"` to keep
/// the scaled values.
#[pyfunction]
#[pyo3(signature = (path, *, dtype=None))]
fn read<'py>(
    py: Python<'py>,
    path: PathBuf,
    dtype: Option<&str>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let info = inspect(&path).map_err(io_err)?;
    let target = match dtype {
        Some(name) => datatype_from_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("unsupported dtype '{name}'")))?,
        None => info.datatype,
    };
    let img = match target {
        DataType::U8 => AnyImage::U8(read_typed::<u8>(&path)?),
        DataType::I8 => AnyImage::I8(read_typed::<i8>(&path)?),
        DataType::U16 => AnyImage::U16(read_typed::<u16>(&path)?),
        DataType::I16 => AnyImage::I16(read_typed::<i16>(&path)?),
        DataType::U32 => AnyImage::U32(read_typed::<u32>(&path)?),
        DataType::I32 => AnyImage::I32(read_typed::<i32>(&path)?),
        DataType::F32 => AnyImage::F32(read_typed::<f32>(&path)?),
        DataType::F64 => AnyImage::F64(read_typed::<f64>(&path)?),
    };
    let meta = geometry_to_dict(py, &info.geometry)?;
    Ok((img.into_py(py)?, meta))
}

/// Writes a NumPy array as an image file. The format follows the extension:
/// `.nii`, `.nii.gz`, `.nrrd`, `.nhdr` (with a detached `.raw`), or `.hdr`
/// (Analyze, with an `.img` beside it).
///
/// `spacing`, `origin` and `direction` describe the array's axes in the same
/// order as the array's shape (x first). Defaults are unit spacing, zero origin
/// and identity direction. `dtype` sets the on-disk type. The default is the
/// array's own dtype. Values are rounded and saturated into it.
#[pyfunction]
#[pyo3(signature = (path, array, *, spacing=None, origin=None, direction=None, dtype=None))]
fn write(
    path: PathBuf,
    array: &Bound<'_, PyAny>,
    spacing: Option<Vec<f64>>,
    origin: Option<Vec<f64>>,
    direction: Option<Bound<'_, PyAny>>,
    dtype: Option<&str>,
) -> PyResult<()> {
    let mut img = image_from_array(array)?;
    let rank = img.shape().len();
    let geometry = build_geometry(rank, spacing, origin, direction.as_ref())?;
    img.set_geometry(geometry)?;
    let dt = match dtype {
        Some(name) => datatype_from_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("unsupported dtype '{name}'")))?,
        None => img.datatype(),
    };
    write_any(&path, &img, dt)
}

/// Dispatches `write_image` over the element type.
fn write_any(path: &PathBuf, img: &AnyImage, dt: DataType) -> PyResult<()> {
    crate::array::with_any!(img, |i| write_image(path, i, dt).map_err(io_err))
}

/// Reads only the header of an image file, without decoding voxels.
///
/// Returns a dict with keys `format`, `shape` (tuple, x first), `dtype` (the
/// NumPy name of the stored type), `spacing`, `origin`, `direction`,
/// `description` and `gzip`.
#[pyfunction]
fn info(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let info = inspect(&path).map_err(io_err)?;
    let dict = geometry_to_dict(py, &info.geometry)?;
    dict.set_item("format", info.format.to_string())?;
    dict.set_item("shape", PyTuple::new(py, &info.shape)?)?;
    dict.set_item("dtype", name_from_datatype(info.datatype))?;
    dict.set_item("description", info.description)?;
    dict.set_item("gzip", info.gzip)?;
    Ok(dict)
}

/// Registers the I/O functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    Ok(())
}
