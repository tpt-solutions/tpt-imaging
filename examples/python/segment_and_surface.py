"""Segment a synthetic head, extract white and pial surfaces, and check them against truth.

Runs offline on the built-in head phantom. Nothing is downloaded.

    python examples/python/segment_and_surface.py            # writes to test-data/examples/
    python examples/python/segment_and_surface.py --out DIR

What it does:

1. Makes a head with ground-truth labels (``ti.head``).
2. Segments white matter and white plus grey matter by intensity thresholds on a
   lightly smoothed image, keeping the largest connected component. This is a simple
   example classifier written for this script, not a validated segmentation method.
3. Extracts the white surface and the pial surface (the outer surface of white plus
   grey matter) with marching cubes.
4. Compares the result with the truth: Dice overlap of each mask, and the mean
   white-to-pial thickness from the classified surfaces against the same measure
   from the true labels.

The checks are fixed before the run:

- Dice of white matter and of white plus grey matter must each be at least 0.90.
- The classified thickness must be within 0.5 voxels of the thickness from the true labels.

Exit status is 0 if both checks pass and 1 otherwise. The synthetic checks show that
the pipeline runs and agrees with a known answer on idealised data. They do not show
accuracy on real anatomy. See docs/synthetic-data.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import tpt_imaging as ti

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "test-data" / "examples"

SHAPE = (96, 96, 96)
WM_MIN = 800.0  # white matter is near 1000; grey matter is near 600
BRAIN_MIN = 425.0  # between CSF (250) and grey matter (600)
DICE_MIN = 0.90
THICKNESS_TOL = 0.5  # voxels


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else 2.0 * np.logical_and(a, b).sum() / total


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ti.label_components(mask)
    if count == 0:
        return np.zeros(mask.shape, dtype=np.uint8)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (labels == int(np.argmax(sizes))).astype(np.uint8)


def surface(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Marching cubes on a lightly smoothed mask, at the half-way level."""
    smooth = ti.gaussian_smooth(mask.astype(np.float64), 1.0)
    return ti.marching_cubes(smooth, 0.5)


def thickness(white: np.ndarray, pial: np.ndarray) -> float:
    (wv, wf), (pv, pf) = white, pial
    return float(ti.cortical_thickness(wv, wf, pv, pf)["mean"])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Segment a synthetic head and check the surfaces.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder for the OBJ files")
    args = parser.parse_args(argv[1:])
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. A head with known labels. Mild bias and noise, so the example stays easy to follow.
    head = ti.head(SHAPE, seed=1, bias_strength=0.1, noise_sigma=10.0)
    intensity = np.asfortranarray(head["intensity"])
    labels = head["labels"]
    print(f"head {SHAPE}: intensity range {intensity.min():.0f} to {intensity.max():.0f}")

    # 2. Classify by intensity on a smoothed image, keeping the largest component.
    smooth = ti.gaussian_smooth(intensity, 1.0)
    wm = largest_component(ti.threshold(smooth, WM_MIN, float("inf")))
    wmgm = largest_component(ti.threshold(smooth, BRAIN_MIN, float("inf")))
    truth_wm = labels == 3
    truth_wmgm = (labels == 2) | (labels == 3)
    d_wm = dice(wm, truth_wm)
    d_wmgm = dice(wmgm, truth_wmgm)
    print(f"Dice white matter {d_wm:.4f}, white plus grey {d_wmgm:.4f} (need at least {DICE_MIN})")

    # 3. Surfaces from the classified masks and from the true labels.
    white = surface(wm)
    pial = surface(wmgm)
    white_true = surface(truth_wm)
    pial_true = surface(truth_wmgm)
    t_classified = thickness(white, pial)
    t_truth = thickness(white_true, pial_true)
    print(
        f"white surface {len(white[0])} vertices, pial surface {len(pial[0])} vertices; "
        f"mean thickness {t_classified:.3f} voxels (true labels {t_truth:.3f}, "
        f"tolerance {THICKNESS_TOL})"
    )

    for name, (v, f) in (("white", white), ("pial", pial)):
        path = args.out / f"head_{name}.obj"
        ti.write_mesh(path, v, f)
        print(f"wrote {path}")

    # 4. The checks, fixed before the run.
    ok = d_wm >= DICE_MIN and d_wmgm >= DICE_MIN and abs(t_classified - t_truth) <= THICKNESS_TOL
    print("checks passed" if ok else "checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
