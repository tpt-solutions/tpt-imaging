"""Isosurface extraction on a sphere, and mesh file output."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")

RADIUS = 3.5
CENTRE = 6.0


def sphere_volume(n=12):
    """A 3-D field whose value is the distance from the centre. Its isosurface at RADIUS is a sphere."""
    axis = np.arange(n, dtype=np.float64) - CENTRE
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    dist = np.sqrt(x * x + y * y + z * z)
    return np.asfortranarray(dist)


def edge_counts(faces):
    counts = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            counts[key] = counts.get(key, 0) + 1
    return counts


@pytest.fixture(scope="module")
def sphere_mesh():
    vertices, faces = tpt.marching_tetrahedra(sphere_volume(), RADIUS)
    return vertices, faces


def test_sphere_mesh_is_closed_and_manifold(sphere_mesh):
    vertices, faces = sphere_mesh
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert vertices.dtype == np.float64
    assert faces.dtype == np.uint32
    assert len(faces) > 0
    counts = edge_counts(faces.tolist())
    # Closed: every edge is shared by exactly two faces.
    assert set(counts.values()) == {2}
    # Euler characteristic 2 for a genus-0 surface (V - E + F).
    n_edges = len(counts)
    assert len(vertices) - n_edges + len(faces) == 2


def test_sphere_vertices_lie_near_the_sphere(sphere_mesh):
    vertices, _ = sphere_mesh
    # Vertices are in voxel coordinates here (unit spacing, origin 0).
    radii = np.linalg.norm(vertices - CENTRE, axis=1)
    assert np.all(np.abs(radii - RADIUS) < 0.8)


def test_geometry_scales_vertices():
    geom = {"spacing": (2.0, 2.0, 2.0)}
    v_unit, _ = tpt.marching_tetrahedra(sphere_volume(), RADIUS)
    v_scaled, _ = tpt.marching_tetrahedra(sphere_volume(), RADIUS, geometry=geom)
    np.testing.assert_allclose(v_scaled, 2.0 * v_unit, rtol=1e-9, atol=1e-9)


def test_marching_tetrahedra_needs_3d():
    with pytest.raises(ValueError):
        tpt.marching_tetrahedra(np.zeros((4, 4)), 0.5)


def test_write_obj_ply_stl(tmp_path, sphere_mesh):
    vertices, faces = sphere_mesh
    n_v, n_f = len(vertices), len(faces)

    obj = tmp_path / "sphere.obj"
    tpt.write_mesh(obj, vertices, faces)
    lines = obj.read_text().splitlines()
    assert sum(1 for line in lines if line.startswith("v ")) == n_v
    assert sum(1 for line in lines if line.startswith("f ")) == n_f

    stl = tmp_path / "sphere.stl"
    tpt.write_mesh(stl, vertices, faces)
    # Binary STL: 80-byte header, 4-byte count, 50 bytes per triangle.
    assert stl.stat().st_size == 84 + 50 * n_f

    ply = tmp_path / "sphere.ply"
    tpt.write_mesh(ply, vertices, faces)
    head = ply.read_bytes()[:400]
    assert b"element vertex %d" % n_v in head
    assert b"element face %d" % n_f in head


def test_write_mesh_rejects_unknown_extension(tmp_path, sphere_mesh):
    vertices, faces = sphere_mesh
    with pytest.raises(ValueError):
        tpt.write_mesh(tmp_path / "sphere.off", vertices, faces)
