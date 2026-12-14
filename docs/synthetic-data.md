# Synthetic data

tpt-imaging can generate test images with known ground truth, so you can run the
whole pipeline without any downloaded data. The generators are in the core crate
(`phantom`), the process crate (`deformed_pair`, `rigid_pair`), the Python package
and the `tptimg phantom` command.

This data is for installation checks, tutorials, regression tests and checks of
algorithms against a known answer. It does not show how the tools perform on real
anatomy. Read the [limits](#limits) before you rely on any result.

## What is generated

| Function | Python | CLI | What it makes |
| --- | --- | --- | --- |
| Head | `ti.head(shape, ...)` | `tptimg phantom head OUT` | A T1-like head with labels, bias field and noise |
| Deformed pair | `ti.deformed_pair(array, max, smooth, seed)` | `tptimg phantom pair IN OUT --kind deformed` | A smooth, invertible random warp of an image, with its true displacement |
| Rigid pair | `ti.rigid_pair(array, translation, rotation)` | `tptimg phantom pair IN OUT --kind rigid` | A rotation about the grid centre plus a translation, with its true displacement |
| Sphere, torus, Shepp-Logan | `ti.sphere`, `ti.torus`, `ti.shepp_logan` | | Simple shapes for unit tests |

### The head

The head is an ellipsoid made of nested shells, from the centre outwards: white
matter, a folded grey-matter band, a thin CSF layer, a skull, a scalp, then
background. The folds are a fixed sinusoidal function, so the shape is the same for
every seed.

| Label | Tissue | Default mean intensity |
| --- | --- | --- |
| 0 | background | 0 |
| 1 | CSF | 250 |
| 2 | grey matter | 600 |
| 3 | white matter | 1000 |
| 4 | skull | 80 |
| 5 | scalp | 400 |

Options (Python keyword arguments, CLI flags in brackets):

- `shape` (`--shape 96,96,96`): grid size. The head is 3-D only.
- `spacing` (`--spacing`): voxel size in mm, for the CLI. The Python function returns
  unit spacing and you set the geometry yourself when you write the file.
- `seed` (`--seed`): the noise and bias field depend only on this. The same seed,
  options and build give the same image.
- `noise_sigma` (`--noise`): standard deviation of additive noise. Zero turns it off.
- `rician` (`--rician`): magnitude noise instead of Gaussian. It is never negative.
- `bias_strength` (`--bias`): strength of a smooth multiplicative bias field.
- `partial_volume` (`--partial-volume`): supersampling factor for boundaries. Each
  output voxel is the mean of `k³` fine samples, and its label is the majority label.
- `labels` (`--labels PATH`, CLI only): writes the ground-truth labels as `u8`.

### Registration pairs

`deformed_pair` and `rigid_pair` return the moved image and the true displacement.
The convention is `moving(x) = fixed(x + truth(x))`, with the displacement in voxels.

The deformed pair takes the exponential of a random velocity field, so the warp is
smooth and invertible. `max_displacement` is the peak of each velocity component. The
peak displacement magnitude is close to it, but not exactly equal. `smoothness` is the
Gaussian sigma of the velocity noise, in voxels.

The rigid pair rotates about the grid centre, then translates. It works in 3-D only.

## Axis order

Arrays use the crate's convention: the first axis is x and varies fastest. In NumPy,
`array[x, y, z]` is the voxel at `(x, y, z)`. The arrays are Fortran-ordered.
Physical spacing, origin and direction are given per axis in the same order.

## Examples that use it

| Example | What it does | Checks |
| --- | --- | --- |
| [`examples/python/segment_and_surface.py`](../examples/python/segment_and_surface.py) | Thresholds the head into white matter and white plus grey matter, extracts both surfaces, and measures thickness | Dice of each mask at least 0.90; thickness within 0.5 voxels of the thickness from the true labels |
| [`examples/python/register.py`](../examples/python/register.py) | Undoes a known rigid motion with `register`, and reports a known smooth deformation without checking it | Recovered translation within 0.25 voxels and rotation within 0.01 rad |
| [`examples/python/quickstart.py`](../examples/python/quickstart.py) | Writes a head to NIfTI, reads it back, smooths, thresholds and writes an OBJ | Round trip of shape and spacing |
| [`examples/cli/pipeline.sh`](../examples/cli/pipeline.sh) | Makes a head with `tptimg phantom head`, then runs the CLI steps | None beyond the tools' own checks |

The checks are fixed in the scripts before they run. Each one prints its numbers, and
the scripts exit with status 1 when a check fails.

Results on the version this file was written against (Windows, release wheel):

- Segmentation: Dice 0.998 for white matter and 0.999 for white plus grey matter.
  Mean white-to-pial thickness 5.753 voxels, against 5.748 from the true labels.
- Rigid registration: recovered the inverse motion to within 0.12 voxels in translation
  and 0.0015 rad in rotation.
- Smooth deformation: a rigid fit leaves the error unchanged. The package has no
  non-rigid registration yet.

## Limits

These are the known limits of the synthetic data and the tools tested on it.

- **Idealised anatomy.** The folds are a fixed sinusoid. There is no real cortical
  folding, no variation between people, and no gyral pattern.
- **Simple outer structures.** The skull and scalp are single shells of constant
  intensity. There is no diploe, no fat or muscle layers, and no neck.
- **No pathology.** There are no lesions, tumours, haemorrhage, atrophy, or
  artefacts such as motion or coil shading.
- **Noise model.** Only additive Gaussian or Rician noise. Real scanner noise is
  spatially correlated and varies with the coil, and the Rician option is a
  simplification.
- **Bias field.** The bias is a single quadratic multiplicative field. Real bias
  fields are smoother and more complex.
- **Thin shells vanish at low resolution.** The skull and scalp are about 0.7 voxels
  thick on a 48-voxel grid. At that resolution they can disappear.
- **Partial volume shrinks thin outer shells.** Majority labelling under partial
  volume makes thin outer shells about 5% smaller. The thickness bias from partial
  volume in the mesh tests is about +0.44 voxels, which is close to the 0.5-voxel
  tolerance. This has been measured on one synthetic case only.
- **Registration is tested on rigid motion only.** The synthetic deformation is
  smooth and known, but the Python package's registration is rigid, affine or
  similarity. Non-rigid registration exists only in the Rust crates, and on
  identifiable texture its 3-D accuracy is about 0.42 voxels (maximum 1.45). The
  0.2-voxel bound is not met there, so those tests are ignored.
- **Interpolation floor.** A moved image is interpolated once when it is made, then
  interpolated again when it is aligned. Intensity errors therefore have a floor
  above zero, even when the recovered transform is exact. The rigid check tests the
  recovered parameters for this reason.
- **Surface checks are relative.** The thickness check compares the classified
  surfaces with the same measure on the true labels. It does not compare with
  FreeSurfer, and it does not test the thickness definition against any clinical
  standard. The thickness is the unsigned nearest-surface distance, not the
  streamline definition FreeSurfer uses.
- **Classifiers are examples.** The segmentation in the example is intensity
  thresholding written for this script. It is not a validated segmentation method.

## What passing these checks does not show

Passing the synthetic checks shows that the code runs, that it agrees with a known
answer on idealised data, and that it has not regressed on that data. It does not show
that the tools are accurate on real scans. Clinical accuracy needs validation on real
data, with an independent reference such as a FreeSurfer run on the same images. That
validation is the user's responsibility. See [test-data.md](test-data.md) for how to
bring your own image.

## Reproducibility

Output is deterministic for a given build, seed and options. The generators may
change between versions, and the image for a given seed may change with them. Store a
generated file, or record the version and the command, if you need to reproduce it
later.
