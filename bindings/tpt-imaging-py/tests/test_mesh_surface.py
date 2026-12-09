"""Cortical thickness, sulcal depth and gyrification index on UV spheres."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


def uv_sphere(radius, centre=(0.0, 0.0, 0.0), n_lat=48, n_lon=96):
    """A latitude-longitude sphere with two pole vertices.

    Returns float64 vertices (n, 3) and uint32 faces (m, 3), the layout the
    bindings use.
    """
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append(
                [
                    radius * np.sin(theta) * np.cos(phi),
                    radius * np.sin(theta) * np.sin(phi),
                    radius * np.cos(theta),
                ]
            )
    verts.append([0.0, 0.0, -radius])
    v = np.asarray(verts, dtype=np.float64) + np.asarray(centre, dtype=np.float64)

    south = len(verts) - 1
    faces = []

    def ring(i, j):
        return 1 + (i - 1) * n_lon + (j % n_lon)

    for j in range(n_lon):
        faces.append([0, ring(1, j), ring(1, j + 1)])
        faces.append([south, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b = ring(i, j), ring(i, j + 1)
            c, d = ring(i + 1, j), ring(i + 1, j + 1)
            faces.append([a, c, d])
            faces.append([a, d, b])
    return v, np.asarray(faces, dtype=np.uint32)


def test_thickness_of_concentric_spheres_is_radius_difference():
    wv, wf = uv_sphere(1.0)
    pv, pf = uv_sphere(2.0)
    out = tpt.cortical_thickness(wv, wf, pv, pf)
    assert out["values"].shape == (len(wv),)
    assert out["invalid"] == 0
    # Faceting pulls the nearest point slightly inside the true sphere. With this
    # tessellation the error is well under 0.05, against a thickness of 1.
    assert np.max(np.abs(out["values"] - 1.0)) < 0.05
    assert abs(out["mean"] - 1.0) < 0.05


def test_symmetric_thickness_is_close_to_radius_difference():
    wv, wf = uv_sphere(1.0)
    pv, pf = uv_sphere(2.0)
    out = tpt.cortical_thickness(wv, wf, pv, pf, symmetric=True)
    assert np.max(np.abs(out["values"] - 1.0)) < 0.05


def test_thickness_follows_a_shifted_pial_surface():
    wv, wf = uv_sphere(1.0)
    pv, pf = uv_sphere(2.0, centre=(0.5, 0.0, 0.0))
    out = tpt.cortical_thickness(wv, wf, pv, pf)
    # The pial ball contains every white vertex, so the nearest pial point is at
    # distance 2 - |w - c|.
    expected = 2.0 - np.linalg.norm(wv - np.array([0.5, 0.0, 0.0]), axis=1)
    assert np.max(np.abs(out["values"] - expected)) < 0.05


def test_sulcal_depth_is_zero_on_a_convex_surface():
    v, f = uv_sphere(1.0)
    depth = tpt.sulcal_depth(v, f)
    assert depth.shape == (len(v),)
    assert np.max(depth) < 1e-9


def test_sulcal_depth_is_positive_for_a_pushed_in_vertex():
    v, f = uv_sphere(1.0)
    top = int(np.argmax(v[:, 2]))
    v[top] *= 0.5
    depth = tpt.sulcal_depth(v, f)
    assert 0.2 < depth[top] < 0.8
    others = np.delete(depth, top)
    assert np.max(others) < 1e-9


def test_gyrification_index_of_a_sphere_is_close_to_one():
    v, f = uv_sphere(1.0)
    g = tpt.gyrification_index(v, f)
    # The quadrilateral split of a UV sphere is not exactly the hull, so the
    # ratio is close to, not exactly, 1.
    assert abs(g - 1.0) < 0.02


def test_flat_surface_is_rejected():
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    with pytest.raises(tpt.TptImagingError):
        tpt.sulcal_depth(v, f)
    with pytest.raises(tpt.TptImagingError):
        tpt.gyrification_index(v, f)


def test_empty_pial_surface_is_rejected():
    wv, wf = uv_sphere(1.0)
    empty_v = np.zeros((0, 3), dtype=np.float64)
    empty_f = np.zeros((0, 3), dtype=np.uint32)
    with pytest.raises(tpt.TptImagingError):
        tpt.cortical_thickness(wv, wf, empty_v, empty_f)
