"""Quick start for the tpt_imaging Python package, on synthetic data.

Runs offline. No downloads are needed.

    python examples/python/quickstart.py [OUTPUT_DIR]

It writes a noisy sphere as NIfTI, reads it back, smooths it, thresholds it with
Otsu's method, and extracts the surface as an OBJ mesh. Output goes to
``test-data/examples/`` unless OUTPUT_DIR is given. That folder is git-ignored.

Array convention: the first axis is x and varies fastest, so ``array[x, y, z]`` is
the voxel at ``(x, y, z)``. Arrays are Fortran-ordered to avoid a copy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tpt_imaging as ti

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "test-data" / "examples"


def make_phantom(n: int = 48, radius: float = 12.0, seed: int = 0) -> np.ndarray:
    """A bright sphere on a dark background, with Gaussian noise."""
    centre = (n - 1) / 2.0
    x, y, z = np.meshgrid(*(np.arange(n, dtype=np.float64),) * 3, indexing="ij")
    inside = (x - centre) ** 2 + (y - centre) ** 2 + (z - centre) ** 2 <= radius**2
    rng = np.random.default_rng(seed)
    clean = np.where(inside, 100.0, 20.0)
    noisy = clean + rng.normal(0.0, 5.0, size=clean.shape)
    return np.asfortranarray(noisy.astype(np.float32))


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)

    # 1. Make data and write it as NIfTI with anisotropic spacing.
    image = make_phantom()
    spacing = (1.0, 1.0, 1.5)
    nifti = out / "phantom.nii.gz"
    ti.write(nifti, image, spacing=spacing)
    print(f"wrote {nifti} ({image.shape}, float32)")

    # 2. Read it back and check the geometry survived.
    array, meta = ti.read(nifti)
    assert array.shape == image.shape
    assert tuple(meta["spacing"]) == spacing, meta["spacing"]
    print(f"read back: shape {array.shape}, spacing {tuple(meta['spacing'])}")

    # 3. Smooth, then threshold with Otsu's method.
    smooth = ti.gaussian_smooth(array, 1.0)
    level = ti.otsu_threshold(smooth)
    mask = ti.threshold(smooth, level, float("inf"))
    print(f"Otsu level {level:.1f}; foreground voxels {int(mask.sum())}")

    # 4. Extract the isosurface and write it as OBJ.
    vertices, faces = ti.marching_cubes(smooth, level, geometry=meta)
    obj = out / "phantom_surface.obj"
    ti.write_mesh(obj, vertices, faces)
    print(f"wrote {obj} ({len(vertices)} vertices, {len(faces)} faces)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
