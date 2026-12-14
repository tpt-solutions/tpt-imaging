"""Surface checks on synthetic spheres: area, closedness, Euler characteristic and thickness.

Runs offline. Nothing is downloaded.

    python examples/python/mesh_topology.py            # writes to test-data/examples/
    python examples/python/mesh_topology.py --out DIR

What it does:

1. Makes a filled ball of radius 12 voxels, smooths it lightly, and extracts its surface
   with marching cubes.
2. Computes the surface area in numpy from the triangles and compares it with the
   analytic area 4 pi r^2.
3. Checks that the mesh is closed (every edge is shared by exactly two faces) and that
   its Euler characteristic V - E + F is 2, the value for a sphere.
4. Reports the gyrification index (surface area over convex-hull area, 1 for a convex
   surface) and the maximum sulcal depth (distance to the convex hull, 0 for a convex
   surface).
5. Writes the surface as OBJ, reads it back, and checks that the counts survive.
6. Makes two concentric balls (radius 12 and 15, a 3-voxel shell), extracts both
   surfaces, and compares the mean white-to-pial thickness with 3 voxels.

The tolerances are fixed in the code before the run:

- area within 5 per cent of 4 pi r^2
- closed mesh with Euler characteristic 2
- gyrification index within 0.03 of 1, and maximum sulcal depth below 0.5 voxels
- thickness within 0.25 voxels of 3

Exit status is 0 if every check passes and 1 otherwise. These are checks on idealised
shapes. They show the surface tools agree with closed-form answers. They do not show
accuracy on real cortex. See docs/synthetic-data.md.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

import tpt_imaging as ti

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "test-data" / "examples"

SHAPE = (40, 40, 40)
CENTER = (20.0, 20.0, 20.0)
RADIUS = 12.0
SHELL_OUTER = 15.0
AREA_TOL = 0.05  # relative
GYRI_TOL = 0.03
SULCAL_MAX = 0.5  # voxels
THICKNESS_TOL = 0.25  # voxels


def ball(radius: float) -> np.ndarray:
    """A filled ball as a smoothed float array, ready for marching cubes."""
    mask = ti.sphere(SHAPE, CENTER, radius, value=1.0)
    return ti.gaussian_smooth(np.asfortranarray(mask), 1.0)


def surface(radius: float) -> tuple[np.ndarray, np.ndarray]:
    return ti.marching_cubes(ball(radius), 0.5)


def area(vertices: np.ndarray, faces: np.ndarray) -> float:
    a = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    b = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    return float(0.5 * np.linalg.norm(np.cross(a, b), axis=1).sum())


def closed_and_euler(faces: np.ndarray, n_vertices: int) -> tuple[bool, int]:
    """Return (every edge in exactly two faces, V - E + F)."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    closed = bool(np.all(counts == 2))
    euler = n_vertices - len(counts) + len(faces)
    return closed, euler


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Surface checks on synthetic spheres.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder for the OBJ file")
    args = parser.parse_args(argv[1:])
    args.out.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    # 1-3. One sphere: area, closedness, Euler characteristic.
    v, f = surface(RADIUS)
    analytic = 4.0 * math.pi * RADIUS**2
    measured = area(v, f)
    rel = abs(measured - analytic) / analytic
    print(f"sphere r={RADIUS}: {len(v)} vertices, {len(f)} faces; area {measured:.1f} "
          f"against {analytic:.1f} ({100 * rel:.2f} per cent off, tolerance {100 * AREA_TOL:.0f})")
    if rel > AREA_TOL:
        failures.append("area")

    closed, euler = closed_and_euler(f, len(v))
    print(f"closed (every edge in two faces): {closed}; Euler characteristic {euler} (sphere: 2)")
    if not (closed and euler == 2):
        failures.append("closed or Euler characteristic")

    # 4. Convexity proxies.
    gyri = ti.gyrification_index(v, f)
    depth = ti.sulcal_depth(v, f)
    print(f"gyrification index {gyri:.4f} (convex: 1, tolerance {GYRI_TOL}); "
          f"max sulcal depth {depth.max():.3f} voxels (tolerance {SULCAL_MAX})")
    if abs(gyri - 1.0) > GYRI_TOL or depth.max() > SULCAL_MAX:
        failures.append("convexity proxies")

    # 5. Write and read back.
    path = args.out / "sphere.obj"
    ti.write_mesh(path, v, f)
    v2, f2 = ti.read_obj(path)
    same = len(v2) == len(v) and len(f2) == len(f)
    print(f"wrote {path}; read back {len(v2)} vertices, {len(f2)} faces (match: {same})")
    if not same:
        failures.append("OBJ round trip")

    # 6. Thickness of a 3-voxel shell.
    white = surface(RADIUS)
    pial = surface(SHELL_OUTER)
    thick = float(ti.cortical_thickness(white[0], white[1], pial[0], pial[1])["mean"])
    print(f"shell thickness {thick:.3f} voxels against 3.0 (tolerance {THICKNESS_TOL})")
    if abs(thick - 3.0) > THICKNESS_TOL:
        failures.append("thickness")

    if failures:
        print("checks FAILED: " + ", ".join(failures))
        return 1
    print("checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
