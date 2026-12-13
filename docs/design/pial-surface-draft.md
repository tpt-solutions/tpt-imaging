# Pial surface generation: draft design

- **Status:** Draft. The recommended choices in section 6 were adopted on the
  maintainer's instruction to follow recommendations. Not an ADR.
- **Scope:** Target A (`docs/phase5-scope.md`). Produces a pial surface from a
  white surface and a tissue segmentation. Parcellation, inflation and
  sphere registration are out of scope.
- **Written for:** the maintainer, to choose between approaches before code is written.

## 1. Goal and outputs

Input: a T1-like volume, a brain mask, and the tissue posteriors from
`classify_tissue`. The white surface comes from the same segmentation after
mask topology correction (`correct_mask_topology`, ADR-007).

Output: a pial triangle mesh that is closed, manifold and genus 0, with each
vertex on or near the grey matter / CSF boundary. Thickness is then computed
with `cortical_thickness` (already implemented).

## 2. What exists

| Need | Available now | Gap |
|---|---|---|
| Tissue posteriors | `classify_tissue` (CSF, GM, WM) | No partial-volume model |
| Mask topology | `correct_mask_topology` (fills cavities, cuts one-voxel handles) | Thick handles are reported, not removed |
| Isosurface extraction | `marching_cubes`, `marching_tetrahedra` | Staircase on binary masks unless smoothed first |
| Smoothing | `gaussian_smooth`, `laplacian_smooth`, `taubin_smooth` | None |
| Checks | `genus`, `self_intersections`, `ManifoldMesh` checks | None |
| Thickness | `cortical_thickness` | None |
| Ground truth | `phantom::tissue` (labels for CSF, GM, WM) | Phantom is spheres and blobs, not folded cortex |

## 3. Candidate approaches

**A. Volume-based boundaries (recommended first).** Pial and white surfaces are
both isosurfaces of smoothed binary masks:

- white = boundary of the WM region;
- pial = boundary of the WM plus GM region (the outer boundary of the brain
  tissue, which is the GM/CSF interface).

Steps: smooth each binary region with a Gaussian, extract at iso 0.5 with
marching cubes, then check genus, manifoldness and self-intersection. Both
surfaces come from the same grid, so they are consistent by construction.

- Strengths: no deformation or collision logic; genus follows from the mask
  topology step; simple to test on phantoms with known geometry.
- Weaknesses: the result depends on smoothing width and on posterior threshold;
  sulcal depths are limited by voxel size; the partial-volume gap (below) biases
  the pial surface outward or inward.

**B. Deformation of the white surface.** Move each white vertex along its outward
normal until the intensity or GM posterior reaches a boundary, with Laplacian or
Taubin regularisation and a self-intersection check.

- Strengths: vertex correspondence with the white surface; sub-voxel placement.
- Weaknesses: collisions in sulci need explicit handling; stopping rule and step
  size need tuning; more code and more failure modes.

**C. Level-set expansion from the white surface.** Evolve a level set on the
posterior field. Handles topology in the volume, but needs a level-set solver,
and the topology changes it can make need separate checks.

**Recommendation:** implement A first. Use B only if A's pial surface is
measurably worse than the reference on the phantom or on the user's FreeSurfer
comparison. Defer C.

## 4. Partial volume

`classify_tissue` does not model partial volume. Voxels on the GM/CSF boundary
are assigned to one class or the other, which biases the pial surface by up to
about half a voxel. Options:

1. Accept the bias, report it, and validate against FreeSurfer with a stated
   tolerance.
2. Add a partial-volume estimate (for example, a mixture fraction per voxel) before
   extraction. This is a new model and needs its own tests and ADR.

Option 1 is the cheaper path and is consistent with the current scope.

## 5. Tests

- **Analytic phantom:** nested spheres with radii `r_wm` and `r_pial`. The
  expected thickness is `r_pial - r_wm`, and the existing thickness tests
  already check this measure.
- **Phantom labels:** `phantom::tissue` gives ground-truth labels, so the pial
  surface can be compared with the true GM/CSF boundary. Tolerance to be set
  before the run.
- **Structural checks:** genus 0, manifold, no self-intersections, for every
  test volume.
- **Failure cases:** a mask with thick handles returns the topology error and no
  surface; an empty GM region returns an error.

Validation against FreeSurfer stays with the user (see phase5-scope section
on validation), since its outputs can't be redistributed.

## 6. Decisions needed

1. **Approach.** A first (volume-based, recommended), or B from the start?
2. **Partial volume.** Accept the bias and validate (recommended), or add a
   partial-volume model now?
3. **Thick handles.** Pial generation inherits the white surface's topology.
   Until thick handles can be removed, a mask with one fails. Is it acceptable to
   report those subjects as failures for now?
4. **Tolerance.** What pial error counts as acceptable on the phantom, and against
   FreeSurfer?
5. **Smoothing width and iso level.** Fixed defaults, chosen on the phantom, or
   chosen per dataset?

## 6a. Decisions adopted

1. Approach A, volume-based boundaries.
2. Partial volume: accept the bias, report it, validate against FreeSurfer locally.
3. Masks with thick handles are reported as failures for now.
4. Tolerances are set before each run. Step 1 uses mean thickness within 0.25 voxels of the analytic value, and every vertex within 0.5.
5. Smoothing (1 voxel Gaussian) and iso level (0.5) are fixed defaults, chosen on the phantom.

## 7. Steps

Steps 2 and 3 are done on the tissue phantom (`tpt-imaging-mesh/tests/pial_phantom.rs`). Default phantom: Dice 1.000 for white matter and for white plus grey matter; mean thickness 2.884 voxels, the same as truth. Noisy, biased phantom (noise 60, bias 0.3): Dice 0.999 and 0.999; thickness 2.887 against 2.884. Both surfaces are genus 0. This is an easy test: the phantom has no partial volume, and its cortex is about 3 voxels wide, so the partial-volume bias is not exercised. Real-data validation is still open.

Partial-volume test (`tpt-imaging-mesh/tests/pial_partial_volume.rs`): the phantom is generated at 3x resolution and block-averaged, so boundary voxels carry mixed intensities. Reference thickness comes from the fine masks with the same physical smoothing. Criteria were fixed before the run: Dice at least 0.90, both surfaces genus 0, and absolute thickness bias at most 0.5 working voxels. Result: Dice WM 0.968, WM+GM 0.986; both surfaces genus 0; thickness 3.343 against reference 2.903, a signed bias of +0.44 voxels (about 15% overestimate). The test passes, but the bias is close to the tolerance and comes from one synthetic case. Decision: accept the bias, report it, and validate against FreeSurfer locally (the recommended option in section 6). A partial-volume model is deferred until real-data validation shows the bias matters.

Step 1 is done: `tpt-imaging-mesh/tests/pial_nested_spheres.rs` (nested spheres, radii 10 and 13). Mean thickness 3.023 voxels, max deviation 0.244, both surfaces genus 0 and free of self-intersections. This checks the mechanics on a sphere only.


1. Phantom test for the nested-sphere case with the analytic thickness.
2. Smoothed-mask marching cubes for WM and WM+GM, with the structural checks.
3. Thickness against the phantom labels.
4. Record results and open items in `todo.md` and the changelog.
