//! NumPy <-> core image conversion and geometry helpers.
//!
//! Arrays are read as borrowed NumPy buffers. Fortran-ordered inputs are copied
//! with one `memcpy`, and other layouts are gathered element by element. The
//! core filters take owned `Image`s, so one copy into the core is unavoidable.
//! Results are moved into NumPy without another copy.

use numpy::ndarray::{ArrayD, IxDyn, ShapeBuilder};
use numpy::{Element, PyArray, PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use tpt_imaging_core::{Geometry, Image, Pixel};
use tpt_imaging_io::DataType;

use crate::errors::core_err;

/// An image whose element type is chosen at runtime from the NumPy dtype.
#[derive(Debug)]
pub enum AnyImage {
    U8(Image<u8>),
    I8(Image<i8>),
    U16(Image<u16>),
    I16(Image<i16>),
    U32(Image<u32>),
    I32(Image<i32>),
    F32(Image<f32>),
    F64(Image<f64>),
}

/// Runs `$body` with `$i` bound to the typed image inside `$img` (a `&AnyImage`).
/// The body must produce the same type for every variant.
macro_rules! with_any {
    ($img:expr, |$i:ident| $body:expr) => {
        match $img {
            $crate::array::AnyImage::U8($i) => $body,
            $crate::array::AnyImage::I8($i) => $body,
            $crate::array::AnyImage::U16($i) => $body,
            $crate::array::AnyImage::I16($i) => $body,
            $crate::array::AnyImage::U32($i) => $body,
            $crate::array::AnyImage::I32($i) => $body,
            $crate::array::AnyImage::F32($i) => $body,
            $crate::array::AnyImage::F64($i) => $body,
        }
    };
}

/// Like `with_any!`, but the body yields a `Result<Image<T>, E>` and the
/// result is re-wrapped in the same `AnyImage` variant.
macro_rules! map_any {
    ($img:expr, |$i:ident| $body:expr) => {
        match $img {
            $crate::array::AnyImage::U8($i) => ($body).map($crate::array::AnyImage::U8),
            $crate::array::AnyImage::I8($i) => ($body).map($crate::array::AnyImage::I8),
            $crate::array::AnyImage::U16($i) => ($body).map($crate::array::AnyImage::U16),
            $crate::array::AnyImage::I16($i) => ($body).map($crate::array::AnyImage::I16),
            $crate::array::AnyImage::U32($i) => ($body).map($crate::array::AnyImage::U32),
            $crate::array::AnyImage::I32($i) => ($body).map($crate::array::AnyImage::I32),
            $crate::array::AnyImage::F32($i) => ($body).map($crate::array::AnyImage::F32),
            $crate::array::AnyImage::F64($i) => ($body).map($crate::array::AnyImage::F64),
        }
    };
}

pub(crate) use map_any;
pub(crate) use with_any;

impl AnyImage {
    /// The on-disk type that matches this image's element type.
    pub fn datatype(&self) -> DataType {
        match self {
            AnyImage::U8(_) => DataType::U8,
            AnyImage::I8(_) => DataType::I8,
            AnyImage::U16(_) => DataType::U16,
            AnyImage::I16(_) => DataType::I16,
            AnyImage::U32(_) => DataType::U32,
            AnyImage::I32(_) => DataType::I32,
            AnyImage::F32(_) => DataType::F32,
            AnyImage::F64(_) => DataType::F64,
        }
    }

    /// Image shape, in the crate's axis order.
    pub fn shape(&self) -> Vec<usize> {
        with_any!(self, |i| i.shape().to_vec())
    }

    /// A copy of the physical geometry.
    pub fn geometry(&self) -> Geometry {
        with_any!(self, |i| i.geometry().clone())
    }

    /// Replaces the physical geometry.
    pub fn set_geometry(&mut self, geometry: Geometry) -> PyResult<()> {
        macro_rules! set {
            ($($v:ident),*) => {
                match self { $(AnyImage::$v(i) => i.set_geometry(geometry).map_err(core_err)),* }
            };
        }
        set!(U8, I8, U16, I16, U32, I32, F32, F64)
    }

    /// Converts every voxel to `f64`, keeping the geometry.
    pub fn to_f64(&self) -> Image<f64> {
        with_any!(self, |i| i.map(Pixel::to_f64))
    }

    /// Converts to a Python NumPy array, Fortran-ordered, without copying the data.
    pub fn into_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        match self {
            AnyImage::U8(i) => image_to_py(py, i),
            AnyImage::I8(i) => image_to_py(py, i),
            AnyImage::U16(i) => image_to_py(py, i),
            AnyImage::I16(i) => image_to_py(py, i),
            AnyImage::U32(i) => image_to_py(py, i),
            AnyImage::I32(i) => image_to_py(py, i),
            AnyImage::F32(i) => image_to_py(py, i),
            AnyImage::F64(i) => image_to_py(py, i),
        }
    }
}

/// Maps a NumPy dtype name to the on-disk type. Returns `None` for unsupported names.
pub fn datatype_from_name(name: &str) -> Option<DataType> {
    Some(match name {
        "uint8" => DataType::U8,
        "int8" => DataType::I8,
        "uint16" => DataType::U16,
        "int16" => DataType::I16,
        "uint32" => DataType::U32,
        "int32" => DataType::I32,
        "float32" => DataType::F32,
        "float64" => DataType::F64,
        _ => return None,
    })
}

/// The NumPy dtype name for an on-disk type.
pub fn name_from_datatype(dt: DataType) -> &'static str {
    match dt {
        DataType::U8 => "uint8",
        DataType::I8 => "int8",
        DataType::U16 => "uint16",
        DataType::I16 => "int16",
        DataType::U32 => "uint32",
        DataType::I32 => "int32",
        DataType::F32 => "float32",
        DataType::F64 => "float64",
    }
}

/// Copies a NumPy array into a core image. The array's shape becomes the image shape.
pub fn image_from_array(arr: &Bound<'_, PyAny>) -> PyResult<AnyImage> {
    macro_rules! try_dtype {
        ($t:ty, $variant:ident) => {
            if let Ok(a) = arr.extract::<PyReadonlyArrayDyn<'_, $t>>() {
                return Ok(AnyImage::$variant(to_image(&a)?));
            }
        };
    }
    try_dtype!(u8, U8);
    try_dtype!(i8, I8);
    try_dtype!(u16, U16);
    try_dtype!(i16, I16);
    try_dtype!(u32, U32);
    try_dtype!(i32, I32);
    try_dtype!(f32, F32);
    try_dtype!(f64, F64);
    Err(PyTypeError::new_err(
        "expected a numpy array of dtype uint8, int8, uint16, int16, uint32, int32, float32 or float64",
    ))
}

/// Builds a core image from a borrowed array view.
fn to_image<T: Element + Pixel>(a: &PyReadonlyArrayDyn<'_, T>) -> PyResult<Image<T>> {
    let view = a.as_array();
    let shape = view.shape().to_vec();
    // Crate order is x-fastest, so for a Fortran-contiguous array the memory
    // is already the crate's flat layout. Any other layout is gathered in
    // that order by iterating the transposed view.
    let data: Vec<T> = match (view.is_standard_layout(), view.as_slice_memory_order()) {
        (false, Some(slice)) => slice.to_vec(),
        _ => view.t().iter().copied().collect(),
    };
    Image::from_vec(&shape, data).map_err(core_err)
}

/// Moves a core image into a Fortran-ordered NumPy array without copying.
pub fn image_to_py<T: Element + Pixel>(
    py: Python<'_>,
    img: Image<T>,
) -> PyResult<Bound<'_, PyAny>> {
    let shape = img.shape().to_vec();
    let data = img.into_vec();
    let arr: ArrayD<T> = ArrayD::from_shape_vec(IxDyn(&shape).f(), data)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray::from_owned_array(py, arr).into_any())
}

/// Builds a Fortran-ordered `(rows, cols)` NumPy array from row-major data.
pub fn array2_to_py<T: Element>(
    py: Python<'_>,
    rows: usize,
    cols: usize,
    data: Vec<T>,
) -> PyResult<Bound<'_, PyArrayDyn<T>>> {
    let arr = ArrayD::from_shape_vec(IxDyn(&[rows, cols]), data)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray::from_owned_array(py, arr))
}

/// Accepts a flat `rank*rank` sequence or a nested `rank x rank` sequence and returns it flat, row-major.
pub fn flatten_matrix(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(flat) = value.extract::<Vec<f64>>() {
        return Ok(flat);
    }
    let rows: Vec<Vec<f64>> = value.extract()?;
    Ok(rows.into_iter().flatten().collect())
}

/// Builds a geometry for an image of `rank` axes. Missing parts take defaults:
/// unit spacing, zero origin and identity direction.
pub fn build_geometry(
    rank: usize,
    spacing: Option<Vec<f64>>,
    origin: Option<Vec<f64>>,
    direction: Option<&Bound<'_, PyAny>>,
) -> PyResult<Geometry> {
    let spacing = spacing.unwrap_or_else(|| vec![1.0; rank]);
    let origin = origin.unwrap_or_else(|| vec![0.0; rank]);
    let direction = if let Some(d) = direction {
        flatten_matrix(d)?
    } else {
        let mut m = vec![0.0; rank * rank];
        for k in 0..rank {
            m[k * rank + k] = 1.0;
        }
        m
    };
    if spacing.len() != rank {
        return Err(core_err(tpt_imaging_core::Error::RankMismatch {
            expected: rank,
            actual: spacing.len(),
        }));
    }
    Geometry::new(spacing, origin, direction).map_err(core_err)
}

/// Reads a geometry from a metadata dict (as returned by `read`), with defaults for missing keys.
pub fn geometry_from_dict(meta: Option<&Bound<'_, PyDict>>, rank: usize) -> PyResult<Geometry> {
    let Some(d) = meta else {
        return build_geometry(rank, None, None, None);
    };
    let spacing = d
        .get_item("spacing")?
        .map(|v| v.extract::<Vec<f64>>())
        .transpose()?;
    let origin = d
        .get_item("origin")?
        .map(|v| v.extract::<Vec<f64>>())
        .transpose()?;
    let direction = d.get_item("direction")?;
    build_geometry(rank, spacing, origin, direction.as_ref())
}

/// Builds the metadata dict returned by `read` and `info`.
pub fn geometry_to_dict<'py>(py: Python<'py>, g: &Geometry) -> PyResult<Bound<'py, PyDict>> {
    let rank = g.rank();
    let dict = PyDict::new(py);
    dict.set_item("spacing", PyTuple::new(py, g.spacing())?)?;
    dict.set_item("origin", PyTuple::new(py, g.origin())?)?;
    let rows: Vec<Bound<'py, PyTuple>> = (0..rank)
        .map(|r| PyTuple::new(py, &g.direction()[r * rank..(r + 1) * rank]))
        .collect::<PyResult<_>>()?;
    dict.set_item("direction", PyTuple::new(py, rows)?)?;
    Ok(dict)
}

/// Reads a per-axis value that may be a scalar (broadcast to `rank`) or a sequence.
pub fn per_axis_f64(value: &Bound<'_, PyAny>, rank: usize) -> PyResult<Vec<f64>> {
    if let Ok(v) = value.extract::<f64>() {
        return Ok(vec![v; rank]);
    }
    value.extract::<Vec<f64>>()
}

/// The shape of a NumPy array-like object, without requiring a dtype.
pub fn shape_of(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    value.getattr("shape")?.extract::<Vec<usize>>()
}
