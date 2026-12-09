//! Isosurface extraction, mesh file input and output, and nearest-point queries.
//!
//! Meshes cross the boundary as a `float64 (n, 3)` vertex array and a
//! `uint32 (m, 3)` face array of zero-based indices, the same layout that
//! `marching_tetrahedra` returns.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;

use numpy::{PyArray1, PyArrayDyn, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tpt_imaging_mesh::{
    cortical_thickness, gyrification_index, marching_cubes, marching_tetrahedra, read_freesurfer,
    read_obj, read_ply, read_stl, sulcal_depth, write_freesurfer, write_obj, write_ply_binary,
    write_stl_binary, Bvh, ThicknessMode, TriMesh,
};

use crate::array::{array2_to_py, geometry_from_dict, image_from_array, with_any, AnyImage};
use crate::errors::mesh_err;

/// Vertex and face arrays of a triangle mesh.
type MeshArrays<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<u32>>);

/// Opens a file for buffered reading, mapping OS errors to `TptImagingIoError`.
fn open_read(path: &PathBuf) -> PyResult<BufReader<File>> {
    File::open(path)
        .map(BufReader::new)
        .map_err(|e| mesh_err(tpt_imaging_mesh::Error::Io(e)))
}

/// Creates a file for buffered writing, mapping OS errors to `TptImagingIoError`.
fn create_write(path: &PathBuf) -> PyResult<BufWriter<File>> {
    File::create(path)
        .map(BufWriter::new)
        .map_err(|e| mesh_err(tpt_imaging_mesh::Error::Io(e)))
}

/// Flushes a buffered writer, mapping OS errors to `TptImagingIoError`.
fn finish_write(mut w: BufWriter<File>) -> PyResult<()> {
    w.flush()
        .map_err(|e| mesh_err(tpt_imaging_mesh::Error::Io(e)))
}

/// Builds a `TriMesh` from `(n, 3)` vertices and `(m, 3)` faces, checking the shapes.
fn mesh_from_arrays(
    vertices: &PyReadonlyArray2<'_, f64>,
    faces: &PyReadonlyArray2<'_, u32>,
) -> PyResult<TriMesh> {
    let v = vertices.as_array();
    let f = faces.as_array();
    if v.ncols() != 3 || f.ncols() != 3 {
        return Err(PyValueError::new_err(
            "vertices and faces must have shape (n, 3)",
        ));
    }
    let verts: Vec<[f64; 3]> = v.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let tris: Vec<[u32; 3]> = f.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    TriMesh::new(verts, tris).map_err(mesh_err)
}

/// Converts a `TriMesh` to the `(vertices, faces)` NumPy pair.
fn mesh_arrays<'py>(py: Python<'py>, mesh: &TriMesh) -> PyResult<MeshArrays<'py>> {
    let verts: Vec<f64> = mesh.vertices.iter().flatten().copied().collect();
    let faces: Vec<u32> = mesh.faces.iter().flatten().copied().collect();
    let vert_arr = array2_to_py(py, mesh.vertices.len(), 3, verts)?;
    let face_arr = array2_to_py(py, mesh.faces.len(), 3, faces)?;
    Ok((vert_arr, face_arr))
}

/// Copies a 3-D array into an image and applies the optional geometry dict.
fn isosurface_input(
    array: &Bound<'_, PyAny>,
    geometry: Option<&Bound<'_, PyDict>>,
) -> PyResult<AnyImage> {
    let mut img = image_from_array(array)?;
    let geom = geometry_from_dict(geometry, img.shape().len())?;
    img.set_geometry(geom)?;
    Ok(img)
}

/// Extracts the isosurface `value == iso` from a 3-D array.
///
/// Uses marching tetrahedra, which needs no lookup tables and gives a
/// consistent triangulation across the grid. Returns `(vertices, faces)`.
/// `vertices` is a `float64` `(n, 3)` array of physical `(x, y, z)` points,
/// using the `geometry` dict as in `register` (default: unit spacing).
/// `faces` is a `uint32` `(m, 3)` array of vertex indices, wound consistently.
#[pyfunction(name = "marching_tetrahedra")]
#[pyo3(signature = (array, iso, *, geometry=None))]
fn marching_tetrahedra_py<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    iso: f64,
    geometry: Option<&Bound<'py, PyDict>>,
) -> PyResult<MeshArrays<'py>> {
    let img = isosurface_input(array, geometry)?;
    let mesh = with_any!(&img, |i| marching_tetrahedra(i, iso)).map_err(mesh_err)?;
    mesh_arrays(py, &mesh)
}

/// Extracts the isosurface `value == iso` from a 3-D array by marching cubes.
///
/// Same inputs and outputs as `marching_tetrahedra`. Marching cubes uses a
/// 256-entry case table, so the triangles are smaller and more regular for
/// smooth fields. The table can leave ambiguous cases, so the surface is not
/// guaranteed to be manifold.
#[pyfunction(name = "marching_cubes")]
#[pyo3(signature = (array, iso, *, geometry=None))]
fn marching_cubes_py<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    iso: f64,
    geometry: Option<&Bound<'py, PyDict>>,
) -> PyResult<MeshArrays<'py>> {
    let img = isosurface_input(array, geometry)?;
    let mesh = with_any!(&img, |i| marching_cubes(i, iso)).map_err(mesh_err)?;
    mesh_arrays(py, &mesh)
}

/// Reads a Wavefront `.obj` file. Returns `(vertices, faces)` as in `marching_tetrahedra`.
#[pyfunction(name = "read_obj")]
fn read_obj_py(py: Python<'_>, path: PathBuf) -> PyResult<MeshArrays<'_>> {
    let mesh = read_obj(open_read(&path)?).map_err(mesh_err)?;
    mesh_arrays(py, &mesh)
}

/// Reads a PLY file, ASCII or binary. Returns `(vertices, faces)`.
#[pyfunction(name = "read_ply")]
fn read_ply_py(py: Python<'_>, path: PathBuf) -> PyResult<MeshArrays<'_>> {
    let mesh = read_ply(open_read(&path)?).map_err(mesh_err)?;
    mesh_arrays(py, &mesh)
}

/// Reads an STL file, ASCII or binary. Shared vertices are welded, so the
/// result has one row per distinct position. Returns `(vertices, faces)`.
#[pyfunction(name = "read_stl")]
fn read_stl_py(py: Python<'_>, path: PathBuf) -> PyResult<MeshArrays<'_>> {
    let mesh = read_stl(open_read(&path)?).map_err(mesh_err)?;
    mesh_arrays(py, &mesh)
}

/// Reads a FreeSurfer triangle surface (`lh.pial`, `rh.white`, ...). Returns
/// `(vertices, faces)`. Coordinates are as stored in the file (millimetres, RAS).
#[pyfunction(name = "read_freesurfer")]
fn read_freesurfer_py(py: Python<'_>, path: PathBuf) -> PyResult<MeshArrays<'_>> {
    let mesh = read_freesurfer(open_read(&path)?).map_err(mesh_err)?;
    mesh_arrays(py, &mesh)
}

/// Writes a triangle mesh to `.obj`, `.ply` (binary) or `.stl` (binary).
///
/// `vertices` must be a `float64` `(n, 3)` array and `faces` a `uint32`
/// `(m, 3)` array of zero-based indices. The format follows the extension.
#[pyfunction]
fn write_mesh(
    path: PathBuf,
    vertices: PyReadonlyArray2<'_, f64>,
    faces: PyReadonlyArray2<'_, u32>,
) -> PyResult<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !matches!(ext.as_str(), "obj" | "ply" | "stl") {
        return Err(PyValueError::new_err(format!(
            "unsupported mesh extension '.{ext}': expected .obj, .ply or .stl"
        )));
    }
    let mesh = mesh_from_arrays(&vertices, &faces)?;
    let mut w = create_write(&path)?;
    let result = match ext.as_str() {
        "obj" => write_obj(&mesh, &mut w),
        "ply" => write_ply_binary(&mesh, &mut w),
        _ => write_stl_binary(&mesh, "tpt_imaging", &mut w),
    };
    result.map_err(mesh_err)?;
    finish_write(w)
}

/// Writes a triangle mesh as a FreeSurfer triangle surface.
///
/// `comment` is stored in the file header and must be a single line. Inputs
/// are as for `write_mesh`. The file name is not checked, so use the
/// conventional surface names (`lh.pial`, `rh.white`, ...) if other tools expect them.
#[pyfunction(name = "write_freesurfer")]
#[pyo3(signature = (path, vertices, faces, *, comment=""))]
fn write_freesurfer_py(
    path: PathBuf,
    vertices: PyReadonlyArray2<'_, f64>,
    faces: PyReadonlyArray2<'_, u32>,
    comment: &str,
) -> PyResult<()> {
    let mesh = mesh_from_arrays(&vertices, &faces)?;
    let mut w = create_write(&path)?;
    write_freesurfer(&mesh, comment, &mut w).map_err(mesh_err)?;
    finish_write(w)
}

/// Converts a 3-element sequence to a physical point.
fn point3(value: &[f64]) -> PyResult<[f64; 3]> {
    match value {
        [x, y, z] => Ok([*x, *y, *z]),
        _ => Err(PyValueError::new_err("a point must have 3 coordinates")),
    }
}

/// Bounding-volume hierarchy over the faces of a triangle mesh.
///
/// Build it once from `(vertices, faces)`, then query closest points. Queries
/// cost O(log n) on average instead of a scan over all faces.
#[pyclass(name = "Bvh", module = "tpt_imaging._native", frozen)]
#[derive(Debug)]
pub struct PyBvh {
    inner: Bvh,
}

#[pymethods]
impl PyBvh {
    /// Builds the hierarchy from `float64 (n, 3)` vertices and `uint32 (m, 3)` faces.
    #[new]
    fn new(
        vertices: PyReadonlyArray2<'_, f64>,
        faces: PyReadonlyArray2<'_, u32>,
    ) -> PyResult<Self> {
        let mesh = mesh_from_arrays(&vertices, &faces)?;
        let inner = Bvh::new(&mesh).map_err(mesh_err)?;
        Ok(PyBvh { inner })
    }

    /// Number of faces in the hierarchy.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Closest point on the surface to `point` (a 3-element sequence).
    ///
    /// Returns `(distance, face, closest_point)`: the Euclidean distance, the
    /// index of the face holding the closest point, and that point as a tuple of three floats.
    fn nearest_point(&self, point: Vec<f64>) -> PyResult<(f64, usize, (f64, f64, f64))> {
        let hit = self.inner.nearest_point(point3(&point)?);
        Ok((
            hit.distance,
            hit.face,
            (hit.point[0], hit.point[1], hit.point[2]),
        ))
    }

    fn __repr__(&self) -> String {
        format!("Bvh(faces={})", self.inner.len())
    }
}

/// Cortical thickness from a white surface to a pial surface.
///
/// Each white vertex gets the unsigned distance to the nearest point of the pial
/// surface. This is not the Fischl-Dale streamline thickness. With
/// `symmetric=True`, the value is averaged with the mean distance of the pial
/// vertices paired with it. Returns a dict with `values` (float64, one per white
/// vertex, NaN where no value exists), `mean`, `min`, `max` and `invalid`.
#[pyfunction(name = "cortical_thickness")]
#[pyo3(signature = (white_vertices, white_faces, pial_vertices, pial_faces, *, symmetric=false))]
fn cortical_thickness_py<'py>(
    py: Python<'py>,
    white_vertices: PyReadonlyArray2<'py, f64>,
    white_faces: PyReadonlyArray2<'py, u32>,
    pial_vertices: PyReadonlyArray2<'py, f64>,
    pial_faces: PyReadonlyArray2<'py, u32>,
    symmetric: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let white = mesh_from_arrays(&white_vertices, &white_faces)?;
    let pial = mesh_from_arrays(&pial_vertices, &pial_faces)?;
    let mode = if symmetric {
        ThicknessMode::Symmetric
    } else {
        ThicknessMode::WhiteToPial
    };
    let t = cortical_thickness(&white, &pial, mode).map_err(mesh_err)?;
    let out = PyDict::new(py);
    out.set_item("values", PyArray1::from_vec(py, t.values))?;
    out.set_item("mean", t.mean)?;
    out.set_item("min", t.min)?;
    out.set_item("max", t.max)?;
    out.set_item("invalid", t.invalid)?;
    Ok(out)
}

/// Distance from each vertex to the boundary of the convex hull of the surface.
///
/// A convex-hull proxy, not FreeSurfer's `sulc`. Hull vertices give 0. Returns a
/// float64 array with one value per vertex.
#[pyfunction(name = "sulcal_depth")]
fn sulcal_depth_py<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, u32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mesh = mesh_from_arrays(&vertices, &faces)?;
    let depth = sulcal_depth(&mesh).map_err(mesh_err)?;
    Ok(PyArray1::from_vec(py, depth))
}

/// Surface area divided by the area of the convex hull. A convex surface gives 1.
///
/// A convex-hull proxy, not FreeSurfer's gyrification index.
#[pyfunction(name = "gyrification_index")]
fn gyrification_index_py(
    vertices: PyReadonlyArray2<'_, f64>,
    faces: PyReadonlyArray2<'_, u32>,
) -> PyResult<f64> {
    let mesh = mesh_from_arrays(&vertices, &faces)?;
    gyrification_index(&mesh).map_err(mesh_err)
}

/// Registers the mesh functions and the `Bvh` class on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBvh>()?;
    m.add_function(wrap_pyfunction!(marching_tetrahedra_py, m)?)?;
    m.add_function(wrap_pyfunction!(marching_cubes_py, m)?)?;
    m.add_function(wrap_pyfunction!(cortical_thickness_py, m)?)?;
    m.add_function(wrap_pyfunction!(sulcal_depth_py, m)?)?;
    m.add_function(wrap_pyfunction!(gyrification_index_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_obj_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_ply_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_stl_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_freesurfer_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(write_freesurfer_py, m)?)?;
    Ok(())
}
