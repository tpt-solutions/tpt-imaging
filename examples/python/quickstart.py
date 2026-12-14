"""Quick start for the tpt_imaging Python package, on synthetic data.

Runs offline. No downloads are needed.

    python examples/python/quickstart.py                       # synthetic phantom
    python examples/python/quickstart.py --input MY_IMAGE.nii.gz   # your own 3-D image
    python examples/python/quickstart.py --out DIR                 # choose the output folder

Without --input it writes a synthetic head (from ``tpt_imaging.head``) as NIfTI,
reads it back, smooths it, thresholds it with Otsu's method, and extracts the surface
as an OBJ mesh. With
--input it runs the same processing on your image. Output goes to
``test-data/examples/`` unless --out is given. That folder is git-ignored.

Array convention: the first axis is x and varies fastest, so ``array[x, y, z]`` is
the voxel at ``(x, y, z)``. Arrays are Fortran-ordered to avoid a copy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import tpt_imaging as ti

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "test-data" / "examples"


def make_head(shape: tuple[int, int, int] = (64, 64, 64)) -> np.ndarray:
    """A synthetic head with noise, as float32. See docs/synthetic-data.md for its limits."""
    head = ti.head(shape, seed=1, noise_sigma=10.0)
    return np.asfortranarray(head["intensity"])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="tpt_imaging quick start (synthetic data by default).")
    parser.add_argument("--input", type=Path, help="your own 3-D image; omit to use the synthetic phantom")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    args = parser.parse_args(argv[1:])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.input is not None:
        # Your own image: read it and go straight to the processing steps.
        array, meta = ti.read(args.input)
        if array.ndim != 3:
            print(f"expected a 3-D image, got shape {array.shape}", file=sys.stderr)
            return 3
        stem = args.input.name.split(".")[0]
        print(f"read {args.input}: shape {array.shape}, spacing {tuple(meta['spacing'])}")
    else:
        # 1. Make data and write it as NIfTI with anisotropic spacing.
        image = make_head()
        spacing = (1.0, 1.0, 1.5)
        nifti = out / "phantom.nii.gz"
        ti.write(nifti, image, spacing=spacing)
        print(f"wrote {nifti} ({image.shape}, float32)")

        # 2. Read it back and check the geometry survived.
        array, meta = ti.read(nifti)
        assert array.shape == image.shape
        assert tuple(meta["spacing"]) == spacing, meta["spacing"]
        print(f"read back: shape {array.shape}, spacing {tuple(meta['spacing'])}")
        stem = "phantom"

    # 3. Smooth, then threshold with Otsu's method.
    smooth = ti.gaussian_smooth(array, 1.0)
    level = ti.otsu_threshold(smooth)
    mask = ti.threshold(smooth, level, float("inf"))
    print(f"Otsu level {level:.1f}; foreground voxels {int(mask.sum())}")

    # 4. Extract the isosurface and write it as OBJ.
    vertices, faces = ti.marching_cubes(smooth, level, geometry=meta)
    obj = out / f"{stem}_surface.obj"
    ti.write_mesh(obj, vertices, faces)
    print(f"wrote {obj} ({len(vertices)} vertices, {len(faces)} faces)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
