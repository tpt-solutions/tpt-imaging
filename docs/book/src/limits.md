# Limits and status

tpt-imaging is early software (version 0.1.0 is in progress). This page lists what it
can and cannot do, so you can judge whether it fits your work. The repository's
`todo.md` has the full, dated status.

## Not validated

- **Clinical use.** Nothing here is validated for clinical decisions. Use it for
  research only.
- **FreeSurfer and ITK.** Outputs have not been compared with FreeSurfer or ITK reference
  results. The cortical pipeline's default settings are not calibrated against either.
- **Real data.** Tests and examples use synthetic data. No real-scan dataset is bundled,
  because the licence audit of candidate datasets is not complete.
- **Thickness across resolutions.** The synthetic head's true thickness scales with its
  grid size (2.88, 3.84 and 5.75 voxels at 48, 64 and 96 cubed), and `recon` matches the
  truth at each size. Compare thickness only within one grid.
- **Demons accuracy in 3-D.** The 3-D Demons registration does not meet the 0.2-voxel
  accuracy bound on the test fixtures. The 2-D results do meet it.

## Not implemented

- LDDMM registration.
- Self-intersection resolution. Detection works. `head_white.obj` from the synthetic
  pipeline has two self-crossing face pairs.
- Removal of thick topological handles. One-voxel tunnels are removed; thicker handles
  are reported, not removed.
- A guarantee of genus 0 for every output. `tptimg recon` reports the genus instead.
- Topology-preserving marching cubes beyond the current face-consistent extractor. The
  full version is deferred (see ADR-007).
- Triangle mesh attributes (stored normals and scalars). Normals are computed on demand.
- Parcellation, sphere inflation and surface statistics per parcel.
- DICOM writing, enhanced MR and CT objects, and JPEG progressive and JPEG 2000 transfer
  syntaxes.

## Verified so far

- `cargo fmt`, `clippy -D warnings`, `cargo test --workspace` and `cargo deny check` on
  Windows.
- Python: 134 tests pass against a fresh release wheel in a clean virtual environment.
- Streaming: a 4 GiB NIfTI volume is written and read back slab by slab, with matching
  checksums. The process peaked at about 199 MB of working set on Windows.
- Fuzzing: six targets (NIfTI, NRRD, DICOM, OBJ, PLY, STL), each run for 150 seconds
  with AddressSanitizer on Windows. No crashes. These are short runs, not a long
  campaign.

## Platforms

Windows is the only platform these checks have been run on. The CI workflow covers
Linux, macOS and Windows, but its jobs have not yet run on GitHub. Wheels for Linux and
macOS are not built yet.
