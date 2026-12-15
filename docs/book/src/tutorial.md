# Tutorial: from an image to surfaces

This tutorial runs the whole path on synthetic data, so you need no downloads. Each
command below was run on the current `tptimg` build, and the output shown is from that
run. Replace the synthetic inputs with your own images when you are ready.

The steps are:

1. Get an image (from DICOM or NIfTI).
2. Check it with `doctor`.
3. Register a second image to it.
4. Run `recon` to get the white and pial surfaces, thickness, and convexity proxies.
5. Check the surfaces with `mesh report`.

Everything below uses the `tptimg` binary. Build it first ([Install and build](install.md)).

## 1. Get an image

For your own data, convert a DICOM series (a folder holding one series) or a single
DICOM file to NIfTI. The output extension picks the format:

```sh
tptimg convert path/to/dicom_series/ brain.nii.gz
```

The tutorial uses a synthetic head with noise instead:

```sh
tptimg phantom head fixed.nii.gz --shape 64,64,64 --noise 10
```

Look at the header:

```sh
tptimg info fixed.nii.gz
```

## 2. Check the image

`doctor` prints the shape, spacing, orientation and value range, and lists problems
such as NaN voxels, a constant volume or a strongly anisotropic spacing:

```sh
tptimg doctor fixed.nii.gz
```

```text
orientation: RAS
values:      min <lowest> max <highest> mean <mean> std <std>
result:      no problems found
```

For a script, add `--strict` to exit with status 3 when anything is flagged.

## 3. Register a second image

Make a moved copy of the head, with a known rigid motion, so you can see the
registration recover it:

```sh
tptimg phantom pair fixed.nii.gz moving.nii.gz --kind rigid --translation 3,-2,1 --rotation 0.05,0,0
```

Align the moving image to the fixed one with mutual information:

```sh
tptimg register fixed.nii.gz moving.nii.gz aligned.nii.gz --transform rigid --metric mi
```

The command prints the recovered parameters and the final cost. The output image
is the moving image on the fixed grid.

## 4. Run recon

`recon` finds the brain, classifies CSF, grey matter and white matter with the EM
classifier, corrects the topology of the masks under a voxel budget, extracts the
white and pial surfaces, and measures thickness:

```sh
tptimg recon --no-bias fixed.nii.gz recon/
```

The folder then holds `white.obj`, `pial.obj` and `recon_report.txt`. In the tutorial
run the report says:

```text
em_converged: true
white_closed: true
white_genus: 0
pial_closed: true
pial_genus: 0
thickness_mean_mm: 3.837
thickness_min_mm: 2.871
thickness_max_mm: 5.045
pial_gyrification_index: 0.9987
```

Two cautions. First, `--no-bias` skips the bias-field correction; leave it out for real
images that have an intensity bias. Second, the thickness of the synthetic head depends
on its grid size, because the phantom's cortex is defined in voxels that scale with the
shape. Its ground truth is 2.88 voxels at 48 cubed, 3.84 at 64 cubed and 5.75 at 96 cubed.
`recon` matches the truth at each size (3.84 against 3.84 at 64 cubed, 5.75 against 5.75
at 96 cubed). So compare thickness only between runs on the same grid.

## 5. Check the surfaces

`mesh report` prints whether each surface is closed, manifold and orientable, and its
Euler characteristic, genus, area and volume:

```sh
tptimg mesh report recon/pial.obj
```

A closed, manifold surface with genus 0 is what the cortical pipeline aims for. A
surface from a real brain may have more handles or more components. The report says
so, and the pipeline does not yet remove those (see [Limits and status](limits.md)).

## Where to go next

- The `examples/` folder in the repository has runnable Python and shell versions of
  these steps, with checks against known answers.
- The [Migrating from ITK or SimpleITK](migration.md) page maps the same operations to
  the tools you may already use.
