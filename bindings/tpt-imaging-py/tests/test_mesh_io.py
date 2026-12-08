"""Mesh file round trips, marching cubes and the closest-point BVH."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")

RADIUS = 3.5
CENTRE = 6.0


def sphere_volume(n=12):
    """Distance from the centre. Its isosurface at RADIUS is a sphere."""
    axis = np.arange(n, dtype=np.float64) - CENTRE
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.asfortranarray(np.sqrt(x * x + y * y + z * z))


def triangle_set(vertices, faces):
    """Sorted, rounded coordinates of every triangle, independent of vertex order."""
    tris = []
    for f in faces:
        pts = [tuple(np.round(vertices[i], 4)) for i in f]
        tris.append(tuple(sorted(pts)))
    return sorted(tris)


@pytest.fixture(scope="module")
def sphere_mesh():
    return tpt.marching_tetrahedra(sphere_volume(), RADIUS)


@pytest.fixture
def mesh_dir(tmp_path):
    return tmp_path


# Marching cubes ---------------------------------------------------------------


def test_marching_cubes_sphere_vertices_near_surface():
    vertices, faces = tpt.marching_cubes(sphere_volume(), RADIUS)
    assert vertices.dtype == np.float64 and vertices.shape[1] == 3
    assert faces.dtype == np.uint32 and faces.shape[1] == 3
    assert len(faces) > 0
    radii = np.linalg.norm(vertices - CENTRE, axis=1)
    assert np.all(np.abs(radii - RADIUS) < 0.8)


def test_marching_cubes_matches_tetrahedra_surface_area():
    # Both methods approximate the same sphere, so their surface areas agree to a few percent.
    def area(vertices, faces):
        a = vertices[faces[:, 0]]
        b = vertices[faces[:, 1]]
        c = vertices[faces[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()

    v_mc, f_mc = tpt.marching_cubes(sphere_volume(), RADIUS)
    v_mt, f_mt = tpt.marching_tetrahedra(sphere_volume(), RADIUS)
    expected = 4 * np.pi * RADIUS**2
    assert area(v_mc, f_mc) == pytest.approx(expected, rel=0.08)
    assert area(v_mt, f_mt) == pytest.approx(expected, rel=0.08)


def test_marching_cubes_geometry_scales_vertices():
    v_unit, _ = tpt.marching_cubes(sphere_volume(), RADIUS)
    v_scaled, _ = tpt.marching_cubes(
        sphere_volume(), RADIUS, geometry={"spacing": (2.0, 2.0, 2.0)}
    )
    np.testing.assert_allclose(v_scaled, 2.0 * v_unit, rtol=1e-9, atol=1e-9)


def test_marching_cubes_needs_3d():
    with pytest.raises(ValueError):
        tpt.marching_cubes(np.zeros((4, 4)), 0.5)


# Round trips through files ----------------------------------------------------


def test_obj_round_trip_is_exact(mesh_dir, sphere_mesh):
    vertices, faces = sphere_mesh
    path = mesh_dir / "sphere.obj"
    tpt.write_mesh(path, vertices, faces)
    v2, f2 = tpt.read_obj(path)
    np.testing.assert_allclose(v2, vertices, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(f2, faces)
    assert v2.dtype == np.float64 and f2.dtype == np.uint32


def test_ply_round_trip(mesh_dir, sphere_mesh):
    vertices, faces = sphere_mesh
    path = mesh_dir / "sphere.ply"
    tpt.write_mesh(path, vertices, faces)
    v2, f2 = tpt.read_ply(path)
    np.testing.assert_allclose(v2, vertices, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(f2, faces)


def test_stl_round_trip_keeps_triangles(mesh_dir, sphere_mesh):
    # STL has no shared vertices, and the reader welds them. Compare triangles
    # by coordinate instead of index. STL stores float32, so round to 4 places.
    vertices, faces = sphere_mesh
    path = mesh_dir / "sphere.stl"
    tpt.write_mesh(path, vertices, faces)
    v2, f2 = tpt.read_stl(path)
    assert len(f2) == len(faces)
    assert len(v2) <= 3 * len(faces)
    assert triangle_set(v2, f2) == triangle_set(vertices, faces)


def test_freesurfer_round_trip(mesh_dir, sphere_mesh):
    vertices, faces = sphere_mesh
    path = mesh_dir / "lh.test"
    tpt.write_freesurfer(path, vertices, faces, comment="tpt test surface")
    v2, f2 = tpt.read_freesurfer(path)
    # FreeSurfer stores float32 coordinates and int32 indices.
    np.testing.assert_allclose(v2, vertices, rtol=0, atol=1e-4)
    np.testing.assert_array_equal(f2, faces)


def test_freesurfer_comment_must_be_one_line(mesh_dir, sphere_mesh):
    vertices, faces = sphere_mesh
    with pytest.raises(ValueError):
        tpt.write_freesurfer(mesh_dir / "bad", vertices, faces, comment="two\nlines")


def test_freesurfer_reader_rejects_other_files(mesh_dir, sphere_mesh):
    vertices, faces = sphere_mesh
    path = mesh_dir / "not_surface.obj"
    tpt.write_mesh(path, vertices, faces)
    with pytest.raises(ValueError):
        tpt.read_freesurfer(path)


def test_missing_mesh_file_raises_os_error(mesh_dir):
    with pytest.raises(OSError):
        tpt.read_obj(mesh_dir / "missing.obj")


def test_write_freesurfer_checks_shapes(mesh_dir):
    with pytest.raises(ValueError):
        tpt.write_freesurfer(
            mesh_dir / "x",
            np.zeros((3, 2), dtype=np.float64),
            np.zeros((1, 3), dtype=np.uint32),
        )


# Closest-point BVH ------------------------------------------------------------


def test_bvh_single_triangle_is_exact():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    bvh = tpt.Bvh(vertices, faces)
    assert len(bvh) == 1
    distance, face, point = bvh.nearest_point([0.25, 0.25, 2.0])
    assert distance == pytest.approx(2.0)
    assert face == 0
    np.testing.assert_allclose(point, (0.25, 0.25, 0.0), atol=1e-12)


def test_bvh_on_sphere_gives_distance_to_surface(sphere_mesh):
    vertices, faces = sphere_mesh
    bvh = tpt.Bvh(vertices, faces)
    assert len(bvh) == len(faces)
    query = np.array([CENTRE + 10.0, CENTRE, CENTRE])
    distance, face, point = bvh.nearest_point(query)
    assert 0 <= face < len(faces)
    assert distance == pytest.approx(10.0 - RADIUS, abs=0.8)
    assert np.linalg.norm(np.asarray(point) - CENTRE) == pytest.approx(RADIUS, abs=0.8)


def test_bvh_rejects_empty_mesh():
    with pytest.raises(ValueError):
        tpt.Bvh(np.zeros((3, 3)), np.zeros((0, 3), dtype=np.uint32))


def test_bvh_rejects_bad_point_length(sphere_mesh):
    vertices, faces = sphere_mesh
    bvh = tpt.Bvh(vertices, faces)
    with pytest.raises(ValueError):
        bvh.nearest_point([1.0, 2.0])
