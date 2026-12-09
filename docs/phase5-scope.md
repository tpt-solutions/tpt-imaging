# Phase 5 scope: full cortical reconstruction

Status: decisions recorded (ADR-005, ADR-006). Work on 5.0 and 5.1 has started. No surface, registration or segmentation code exists yet.

Phase 5 is the cortical reconstruction pipeline: T1 MRI in, white and pial
surfaces, thickness, curvature and parcellation out. It is milestone 5 in
`todo.md` and section 7 of `spec.txt`. This document lists what it needs, what
the repository already has, what blocks it, the order to build it in, and the
decisions that need an owner before work starts.

## 1. Definition of done

The spec's milestone is "full cortical surface reconstruction from a T1 MRI,
with parcellation and thickness maps, validated against FreeSurfer". Read
literally that is a multi-year research programme. For a first release I
propose a narrower, testable target:

- **Target A (proposed):** `tptimg recon` takes a T1 volume and writes white and
  pial surfaces (closed, genus 0, manifold), per-vertex thickness, curvature and
  sulcal depth. Validation is by quantitative comparison with FreeSurfer outputs
  that the user generates locally.
- **Target B (later):** spherical inflation and sphere registration, then
  parcellation and per-parcel statistics.

Target A is useful on its own for research and is the basis for B. Target B
depends on a conformal mapping that is not Gu-Wang-Yau yet (see section 3).

The pipeline is for research use only unless and until it is validated for a
specific clinical claim. The docs must say so (todo, Phase 5, last item).

## 2. Current baseline

What already exists and can be reused:

| Area | Existing | Gap for Phase 5 |
| --- | --- | --- |
| I/O | NIfTI, NRRD, Analyze, DICOM (incl. multi-frame), JPEG in DICOM, mesh I/O (OBJ, PLY, STL, FreeSurfer, GIFTI) | No `.mgz`/MGH (backlog). Displacement-field I/O missing. |
| Intensity | rescale, Otsu, histogram equalisation, thresholding | N4 bias correction, WM-peak normalisation |
| Filters | Gaussian, mean, median, bilateral, Perona-Malik, curvature flow, morphology, distance transform | Non-local means |
| Registration | rigid, affine, similarity; MSE, MI (32-bin and Mattes), NMI, NCC; Nelder-Mead; pyramid | Any non-linear model (Demons, LDDMM); deformation fields |
| Segmentation | connected threshold, confidence-connected, labelling, hole filling | Tissue classification (EM/GMM), partial volume, MRF, level sets, atlas priors |
| Meshes | half-edge, marching cubes and tetrahedra (parallel), BVH, decimation, hole fill, genus, self-intersection detection, Laplacian/Taubin smoothing, curvature | Topology-preserving isosurface, handle removal, self-intersection resolution, pial deformation |
| Spherical | cotangent Laplacian, PCG, proximal sphere map, distortion metrics | Conformal (Gu-Wang-Yau) map, inflation, sphere-to-sphere registration |
| Numerics | in-house PCG, Nelder-Mead | B-spline fitting, PDE solvers (`tpt-math` is not used) |

## 3. Blockers and risks

1. **Topology guarantee for the white surface (hardest technical item).**
   Marching cubes can produce non-manifold or high-genus output. The spec
   calls for a topology-preserving variant (Custódio et al.), which needs a
   careful study of the paper and its ambiguous-case rules. Handle removal and
   self-intersection resolution are separate, harder problems. FreeSurfer's
   `mris_fix_topology` exists because this is hard. Expect the longest schedule
   risk here.
2. **Conformal spherical mapping.** The current map is a proximal
   Laplace-plus-projection method, not Gu-Wang-Yau, and it has no bijection
   guarantee. Inflation and sphere registration need a map with known
   distortion bounds. This is a research-grade item.
3. **Atlas and label data licences.** MNI152 and the Desikan-Killiany labels are
   covered by `todo.md` audits that are still open. Until those audits are done,
   no atlas or label data may be bundled. The design must accept user-supplied
   atlases.
4. **Validation data and FreeSurfer.** FreeSurfer is a separate licence and its
   outputs cannot be redistributed by this project. Validation therefore needs
   the user to run FreeSurfer locally on public T1 data whose terms they have
   checked. The repository will hold only the comparison code and tolerances.
5. **Non-linear registration quality.** Demons is well understood and
   implementable. LDDMM is harder to get right and to make fast. Quality is
   hard to judge without atlas data.
6. **Performance.** A 256^3 T1 is 16.8 M voxels, about 67 MB as `f32`. Iterative
   methods (N4, Demons, EM, level sets) over that size need `rayon` and careful
   memory use. This is achievable but needs profiling early.

## 4. Proposed work breakdown

Sizes are rough effort for one experienced developer working on this repository:
S is up to 1 week, M is 1 to 3 weeks, L is 3 to 6 weeks, XL is more than 6 weeks.
They are estimates for planning, not commitments.

### 5.0 Foundations (S to M)

- ADR for numerics: in-house B-spline fitting and PDE solvers (recommended), or
  adopt `tpt-math`. `todo.md` records that `tpt-math` 0.2.0 needs Rust 1.85,
  which is within this workspace's MSRV of 1.88, so MSRV is not the deciding
  factor. The open questions are its licence, its API fit and its maintenance.
  Verify these before deciding.
- Dense displacement-field type in core (3-D vector per voxel, with
  composition and inversion helpers) and its NIfTI I/O (vector intent).
- Synthetic tissue phantom generator (GM, WM, CSF with bias field and noise)
  with known ground-truth labels. This is the test bed for everything below.

### 5.1 Preprocessing (M)

- N4 bias field correction: B-spline field fitted on log intensity, with the
  iterative sharpening step. Tested against a known multiplicative field.
- Intensity normalisation: WM-peak or histogram matching, tested on the phantom.
- Non-local means denoising, tested against noise level on the phantom.

### 5.2 Non-linear registration (L)

- Diffeomorphic Demons (ADR-002) with Gaussian regularisation and
  exponentiation or scaling-and-squaring. Test: recover a known synthetic
  deformation to a stated error.
- Deformation field I/O and composition. Jacobian determinant checks.
- LDDMM is deferred to a later milestone. It is not needed for Target A.

### 5.3 Brain extraction and tissue classification (L)

- Intensity-based brain mask (threshold, morphology, largest component) as a
  baseline that needs no atlas.
- Atlas-based skull stripping using 5.2 and a user-supplied brain mask atlas.
- Tissue classification: Gaussian mixture EM with an MRF prior and partial
  volume estimation. Test: Dice against the phantom ground truth.

### 5.4 Surfaces (XL)

- Topology-preserving isosurface for the white matter boundary (the largest item;
  start with a literature study and a prototype on phantoms with known genus).
- Handle removal and self-intersection resolution, with typed errors when a
  genus-0 result cannot be guaranteed.
- Pial surface: deformation from the white surface along the intensity gradient
  with self-intersection and smoothness constraints. Test: thickness on
  concentric spheres equals the known radius difference.
- Thickness (white-to-pial distance), curvature and sulcal depth.

### 5.5 Spherical inflation and parcellation (XL, Target B)

- Gu-Wang-Yau conformal map, or a documented alternative with stated bounds.
- Inflation with area and angle regularisation.
- Sphere registration to a template sphere. Spherical demons is the starting
  point.
- Parcellation: needs label data supplied by the user (see section 3).

### 5.6 Integration and validation (M)

- `tptimg recon` end to end, with progress and exit codes as in the CLI.
- Python export of meshes and thickness maps.
- Validation harness: scripts that compare outputs with FreeSurfer outputs the
  user provides. Metrics: Dice for tissue labels, surface distance (mean and
  Hausdorff) for white and pial surfaces, thickness correlation and bias,
  parcel volume correlation (Target B).
- Memory and time profile on a full-resolution T1.

## 5. Decisions needed before work starts

1. **Target.** Is Target A (white and pial surfaces, thickness, curvature) the
   first release, with parcellation later? Recommended: yes.
2. **Atlas and label data.** Confirm the MNI152 and Desikan-Killiany licence
   audits, and choose: user-supplied only, or download on demand with checksums.
   Recommended: user-supplied, because no audit has been done.
3. **Numerics.** In-house B-spline and PDE solvers, or depend on `tpt-math`?
   Recommended: in-house for now, matching the current decision for Nelder-Mead
   and PCG, with an ADR recording it.
4. **Validation data.** Which public T1 datasets will be used, and who runs
   FreeSurfer to produce the reference outputs? Recommended: user runs FreeSurfer
   locally; the repo stores only scripts and tolerances.
5. **Clinical claims.** Research use only, with no clinical claim until a
   separate validation study. Recommended: yes, and state it in the README.
6. **Sequencing.** Start with 5.0 and 5.1 now. They do not depend on the open
   licence questions and can be tested entirely on synthetic phantoms.

## 6. Recommended first steps

1. Resolve decisions 1 and 3 (both are short ADRs).
2. Build the synthetic tissue phantom (5.0), since every later item is tested on
   it.
3. Implement N4 and Demons (5.1, 5.2) against it.
4. Start the topology-preserving isosurface study (5.4) in parallel, since it is
   the longest and riskiest item.

Items 1 to 3 are a few weeks of work for one developer and produce tested,
useful components even if the surface work takes much longer.
