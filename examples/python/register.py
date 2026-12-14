"""Register a moved copy of a synthetic head back to the original, with a known truth.

Runs offline. Nothing is downloaded. Takes about two minutes.

    python examples/python/register.py

It makes two moved copies of the head phantom. The truth is known, so the example
can measure how well registration recovers the motion.

1. A rigid motion: a shift of (2, -1, 1) voxels and a rotation of 0.05 rad about z.
   Registration should recover the inverse motion, (-2, 1, -1) voxels and -0.05 rad.
   The check is fixed before the run: each translation component within 0.25 voxels,
   and the rotation within 0.01 rad. The residual intensity error is printed for
   information only. It has a floor set by interpolation: the moved copy is already
   interpolated once, and aligning it interpolates again.
2. A smooth random deformation with a known field. The package's registration is
   rigid, affine or similarity only, so this case is reported, not checked. It shows
   how much error a global transform leaves behind. Non-rigid registration is not in
   the Python package yet.

Errors are root-mean-square intensity differences inside a margin of 8 voxels, against
the original image. See docs/synthetic-data.md for what synthetic checks do and do not show.
"""

from __future__ import annotations

import sys

import numpy as np

import tpt_imaging as ti

SHAPE = (64, 64, 64)
MARGIN = 8
RIGID_TRANSLATION = [2.0, -1.0, 1.0]  # voxels
RIGID_ROTATION = [0.0, 0.0, 0.05]  # radians, about z
TRANSLATION_TOL = 0.25  # voxels, per component
ROTATION_TOL = 0.01  # radians


def rms(a: np.ndarray, b: np.ndarray) -> float:
    """RMS difference inside the margin."""
    crop = (slice(MARGIN, -MARGIN),) * 3
    diff = (a - b)[crop]
    return float(np.sqrt(np.mean(diff * diff)))


def main() -> int:
    # The reference: a head without noise, so only the motion differs.
    fixed = np.asfortranarray(ti.head(SHAPE, noise_sigma=0.0, bias_strength=0.1)["intensity"])
    fixed = fixed.astype(np.float64)

    # 1. Rigid motion with a known answer.
    rigid = ti.rigid_pair(fixed, translation=RIGID_TRANSLATION, rotation=RIGID_ROTATION)
    moved = rigid["moving"]
    before = rms(moved, fixed)
    reg = ti.register(fixed, moved, transform="rigid", metric="mean_squares")
    after = rms(ti.apply_registration(moved, reg, fixed), fixed)
    params = np.asarray(reg.params)
    expected_t = -np.asarray(RIGID_TRANSLATION)
    expected_r = -np.asarray(RIGID_ROTATION)
    t_err = float(np.max(np.abs(params[:3] - expected_t)))
    r_err = float(np.max(np.abs(params[3:] - expected_r)))
    print("rigid motion (applied: translation 2, -1, 1 voxels; rotation 0.05 rad about z)")
    print(f"  recovered: translation {np.round(params[:3], 3).tolist()}, "
          f"rotation {np.round(params[3:], 4).tolist()}")
    print(f"  largest error: translation {t_err:.3f} voxels (need <= {TRANSLATION_TOL}), "
          f"rotation {r_err:.4f} rad (need <= {ROTATION_TOL})")
    print(f"  intensity error before {before:.1f}, after {after:.1f} (information only)")
    rigid_ok = t_err <= TRANSLATION_TOL and r_err <= ROTATION_TOL

    # 2. A smooth deformation with a known field. Reported only.
    deformed = ti.deformed_pair(fixed, 2.0, 4.0, seed=3)
    moved_d = deformed["moving"]
    truth_mag = np.sqrt(sum(c * c for c in deformed["truth"]))
    before_d = rms(moved_d, fixed)
    reg_d = ti.register(fixed, moved_d, transform="rigid", metric="mean_squares")
    after_d = rms(ti.apply_registration(moved_d, reg_d, fixed), fixed)
    print(f"smooth deformation (known truth; peak displacement {float(truth_mag.max()):.2f} "
          "voxels, not checked)")
    print(f"  intensity error before {before_d:.1f}, after a rigid fit {after_d:.1f}")
    print("  A global transform cannot undo a local deformation. Non-rigid registration is not")
    print("  in the Python package yet.")

    print("checks passed" if rigid_ok else "checks FAILED")
    return 0 if rigid_ok else 1


if __name__ == "__main__":
    sys.exit(main())
