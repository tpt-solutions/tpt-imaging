"""Type stubs for tpt_imaging.

Array convention: the first axis is the crate's x axis and varies fastest in
memory. Arrays are Fortran-ordered, so ``array[x, y, z]`` is the voxel at
``(x, y, z)``. Spacing, origin and direction are per axis in the same order.

Mesh functions return and accept ``vertices`` as ``float64 (n, 3)`` physical
``(x, y, z)`` points and ``faces`` as ``uint32 (m, 3)`` zero-based indices.
"""

from collections.abc import Sequence
from os import PathLike
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

__version__: str

Pathish = str | PathLike[str]
DTypeName = Literal[
    "uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "float64"
]
Border = Literal["zero", "clamp", "mirror"] | float
Interpolator = Literal["nearest", "linear", "cubic"]
TransformName = Literal["translation", "rigid", "similarity", "affine"]
MetricName = Literal[
    "mean_squares",
    "mutual_information",
    "normalized_mutual_information",
    "normalized_cross_correlation",
    "mattes_mutual_information",
]
Vertices = NDArray[np.float64]
Faces = NDArray[np.uint32]

class ImageMeta(TypedDict):
    """Physical geometry of an image, as returned by ``read``."""

    spacing: tuple[float, ...]
    origin: tuple[float, ...]
    direction: tuple[tuple[float, ...], ...]

class GeometryArg(TypedDict, total=False):
    """Optional geometry. Missing keys take defaults: unit spacing, zero origin, identity direction.

    ``direction`` may be a nested ``rank x rank`` sequence (row-major) or a flat one.
    """

    spacing: Sequence[float]
    origin: Sequence[float]
    direction: Sequence[Sequence[float]] | Sequence[float]

class ImageInfo(TypedDict):
    """Header-level description, as returned by ``info``."""

    format: str
    shape: tuple[int, ...]
    dtype: DTypeName
    spacing: tuple[float, ...]
    origin: tuple[float, ...]
    direction: tuple[tuple[float, ...], ...]
    description: str
    gzip: bool

class TptImagingError(ValueError):
    """Invalid input, a malformed or unsupported file, or a failed algorithm."""

class TptImagingIoError(OSError):
    """An operating-system I/O failure while reading or writing a file."""

class Registration:
    """Result of ``register``, or a transform loaded by ``load_transform``. Not constructed directly.

    ``params`` holds the parameters of ``kind``, laid out as follows:

    - ``"translation"``: the translation in physical units (x, y, z order).
    - ``"rigid"``: the translation, then rotation angles in radians (one angle in
      2-D; x, y, z in 3-D, applied as ``Rz * Ry * Rx``).
    - ``"similarity"``: the translation, the rotation angles, then ``ln(scale)``.
    - ``"affine"``: the translation, then the ``rank x rank`` linear map, row-major.
    """

    @property
    def params(self) -> list[float]:
        """Transform parameters, laid out by ``kind``."""
        ...
    @property
    def kind(self) -> TransformName:
        """Transform family: ``"translation"``, ``"rigid"``, ``"similarity"`` or ``"affine"``."""
        ...
    @property
    def affine(self) -> NDArray[np.float64]:
        """Row-major homogeneous ``(rank+1) x (rank+1)`` matrix (4x4 for 3-D).

        Maps fixed physical points to moving physical points:
        ``moving = affine @ [fixed_x, fixed_y, fixed_z, 1]``.
        """
        ...
    @property
    def cost(self) -> float:
        """Metric value at the solution. Lower is better. NaN for a loaded transform."""
        ...
    @property
    def evaluations(self) -> int:
        """Number of metric evaluations over all pyramid levels. 0 for a loaded transform."""
        ...

class Bvh:
    """Bounding-volume hierarchy over the faces of a triangle mesh, for closest-point queries."""

    def __init__(self, vertices: Vertices, faces: Faces) -> None:
        """Build the hierarchy. Raises ``TptImagingError`` if there are no faces."""
        ...
    def __len__(self) -> int:
        """Number of faces."""
        ...
    def nearest_point(self, point: Sequence[float]) -> tuple[float, int, tuple[float, float, float]]:
        """Closest point on the surface to ``point``.

        Returns ``(distance, face, closest_point)``: the Euclidean distance, the index of
        the face that holds the closest point, and that point as three floats.
        """
        ...

def core_version() -> str:
    """Version of the native tpt-imaging core library."""
    ...

def read(path: Pathish, *, dtype: DTypeName | None = None) -> tuple[NDArray[Any], ImageMeta]:
    """Read a NIfTI-1/2 (``.nii``, ``.nii.gz``), NRRD (``.nrrd``, ``.nhdr``) or Analyze (``.hdr``) file.

    Returns ``(array, metadata)``. ``dtype`` defaults to the type stored in the file.
    Values are rounded and saturated into the requested type. For scaled NIfTI data,
    pass ``dtype="float32"`` to keep fractional values.
    """
    ...

def write(
    path: Pathish,
    array: NDArray[Any],
    *,
    spacing: Sequence[float] | None = None,
    origin: Sequence[float] | None = None,
    direction: Sequence[Sequence[float]] | Sequence[float] | None = None,
    dtype: DTypeName | None = None,
) -> None:
    """Write an array as an image file. The format follows the extension.

    Supported: ``.nii``, ``.nii.gz``, ``.nrrd``, ``.nhdr`` (detached ``.raw``), ``.hdr`` (with ``.img``).
    ``dtype`` sets the on-disk type, which defaults to the array's dtype.
    """
    ...

def info(path: Pathish) -> ImageInfo:
    """Read only the header of an image file. No voxel data is decoded."""
    ...

# Filters ---------------------------------------------------------------------

def gaussian_smooth(
    array: NDArray[Any], sigma: float | Sequence[float], *, border: Border = "zero"
) -> NDArray[Any]:
    """Gaussian smoothing. ``sigma`` is in voxels, a float or one value per axis (0 skips an axis).

    Returns the input dtype.
    """
    ...

def median(array: NDArray[Any], radius: int = 1, *, border: Border = "zero") -> NDArray[Any]:
    """Median filter over a box of half-width ``radius`` voxels. Returns the input dtype."""
    ...

def mean_filter(array: NDArray[Any], radius: int = 1, *, border: Border = "zero") -> NDArray[Any]:
    """Box (mean) filter of half-width ``radius`` voxels on every axis. Returns the input dtype."""
    ...

def bilateral_filter(
    array: NDArray[Any],
    radius: int = 1,
    sigma_space: float = 1.0,
    sigma_range: float = 1.0,
    *,
    border: Border = "zero",
) -> NDArray[Any]:
    """Edge-preserving bilateral filter.

    Weights neighbours by spatial distance (``sigma_space``, voxels) and intensity
    difference (``sigma_range``, intensity units). Returns the input dtype.
    """
    ...

def anisotropic_diffusion(
    array: NDArray[Any],
    iterations: int = 5,
    kappa: float = 10.0,
    step: float = 0.25,
    *,
    border: Border = "zero",
) -> NDArray[Any]:
    """Perona-Malik diffusion. Smooths noise and keeps edges above about ``kappa``.

    ``step`` is clamped to the stability limit ``1 / (2 * ndim)``. Returns the input dtype.
    """
    ...

def curvature_flow(
    array: NDArray[Any],
    iterations: int = 5,
    step: float = 0.25,
    *,
    border: Border = "zero",
) -> NDArray[Any]:
    """Mean-curvature (level-set) flow. Shrinks small structures and keeps straight edges.

    ``step`` is clamped to ``1 / (2 * ndim)``. Returns the input dtype.
    """
    ...

def gradient_magnitude(array: NDArray[Any], *, border: Border = "zero") -> NDArray[np.float64]:
    """Gradient magnitude from central differences, in intensity per voxel. Returns ``float64``."""
    ...

def laplacian(array: NDArray[Any], *, border: Border = "zero") -> NDArray[np.float64]:
    """Laplacian (sum of second derivatives over all axes). Returns ``float64``."""
    ...

def gaussian_derivative(
    array: NDArray[Any], axis: int, sigma: float, *, border: Border = "zero"
) -> NDArray[np.float64]:
    """First derivative along ``axis``, with Gaussian smoothing of ``sigma`` voxels on the other axes.

    Returns ``float64`` in intensity per voxel. ``sigma`` must be positive.
    """
    ...

def histogram_equalize(
    array: NDArray[Any], out_min: float = 0.0, out_max: float = 1.0
) -> NDArray[np.float64]:
    """Histogram equalisation (256 bins) onto ``[out_min, out_max]``. Returns ``float64``."""
    ...

def pad(
    array: NDArray[Any],
    before: Sequence[int],
    after: Sequence[int],
    *,
    border: Border = "zero",
) -> tuple[NDArray[Any], ImageMeta]:
    """Pad with ``before`` and ``after`` voxels per axis.

    ``border`` fills new voxels: ``"zero"``, ``"clamp"`` (edge replication),
    ``"mirror"`` (reflection) or a float constant. Returns ``(array, geometry)``. The
    origin moves so existing voxels keep their physical positions.
    """
    ...

def threshold(array: NDArray[Any], lower: float, upper: float) -> NDArray[np.uint8]:
    """Binary mask of voxels with ``lower <= value <= upper``, as ``uint8`` 0/1."""
    ...

def otsu_threshold(array: NDArray[Any]) -> float:
    """Otsu's threshold: the cut that maximises between-class variance."""
    ...

def connected_threshold(
    array: NDArray[Any], seed: Sequence[int], lower: float, upper: float
) -> NDArray[np.uint8]:
    """Region growing from ``seed`` (an index in array order) through voxels with ``lower <= value <= upper``.

    Returns a ``uint8`` mask.
    """
    ...

def confidence_connected(
    array: NDArray[Any],
    seed: Sequence[int],
    multiplier: float = 2.5,
    iterations: int = 3,
    radius: int = 1,
) -> NDArray[np.uint8]:
    """Confidence-connected region growing from ``seed``. Returns a ``uint8`` mask.

    The acceptance interval is ``mean +/- multiplier * std`` of the region, refined over
    ``iterations`` passes. Statistics use a neighbourhood of half-width ``radius``.
    """
    ...

def rescale(
    array: NDArray[Any], out_min: float = 0.0, out_max: float = 1.0
) -> NDArray[np.float64]:
    """Linearly map the input intensity range onto ``[out_min, out_max]``. Returns ``float64``."""
    ...

# Morphology and labelling ----------------------------------------------------

def erode(array: NDArray[Any], radius: int = 1, *, ball: bool = False) -> NDArray[Any]:
    """Grey-scale erosion (local minimum). For a binary mask, use ``uint8`` 0/1 values.

    The structuring element is a cube of half-width ``radius`` voxels, or a ball if
    ``ball=True``. Neighbours outside the image are ignored. Returns the input dtype.
    """
    ...

def dilate(array: NDArray[Any], radius: int = 1, *, ball: bool = False) -> NDArray[Any]:
    """Grey-scale dilation (local maximum). Same element and border rules as ``erode``."""
    ...

def open(array: NDArray[Any], radius: int = 1, *, ball: bool = False) -> NDArray[Any]:
    """Opening: erosion then dilation. Removes features smaller than the element."""
    ...

def close(array: NDArray[Any], radius: int = 1, *, ball: bool = False) -> NDArray[Any]:
    """Closing: dilation then erosion. Fills gaps smaller than the element."""
    ...

def label_components(
    array: NDArray[Any],
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> tuple[NDArray[np.uint32], int]:
    """Label face-connected foreground components.

    A voxel is foreground when ``lower <= value <= upper``, with either bound optional.
    With neither bound, nonzero voxels are foreground. Returns ``(labels, count)``:
    ``labels`` is ``uint32`` with 0 for background and 1..count for components.
    """
    ...

def fill_holes(
    array: NDArray[Any],
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> NDArray[np.uint8]:
    """Fill background holes, meaning background not connected to the border. Returns a ``uint8`` mask.

    Foreground is defined as in ``label_components``.
    """
    ...

def distance_transform(
    array: NDArray[Any],
    *,
    lower: float | None = None,
    upper: float | None = None,
    geometry: GeometryArg | ImageMeta | None = None,
) -> NDArray[np.float64]:
    """Euclidean distance from each voxel to the nearest background voxel.

    Foreground is defined as in ``label_components``. Distances are in physical units
    from ``geometry`` spacing. Returns ``float64``.
    """
    ...

# Registration ----------------------------------------------------------------

def register(
    fixed: NDArray[Any],
    moving: NDArray[Any],
    *,
    transform: TransformName = "rigid",
    metric: MetricName = "mean_squares",
    bins: int = 32,
    shrink: Sequence[int] | None = None,
    max_iterations: int = 300,
    tolerance: float = 1e-9,
    centre_init: bool = True,
    fixed_geometry: GeometryArg | ImageMeta | None = None,
    moving_geometry: GeometryArg | ImageMeta | None = None,
    sampling: str = "dense",
) -> Registration:
    """Register ``moving`` onto ``fixed`` and return the transform.

    Coarse-to-fine Nelder-Mead over a pyramid with downsampling factors ``shrink``
    (default ``[2, 1]``). ``bins`` is the Mattes histogram size (at least 8) and is
    used only by ``metric="mattes_mutual_information"``. Images of any dtype are accepted.

    ``sampling`` chooses the voxels the metric uses at each level: ``"dense"`` (all),
    ``"regular:STEP"`` (every STEP-th voxel along each axis) or
    ``"random:FRACTION[:SEED]"`` (about FRACTION of the voxels, repeatable for a seed).
    """
    ...

def apply_registration(
    moving: NDArray[Any],
    registration: Registration,
    reference: NDArray[Any],
    *,
    reference_geometry: GeometryArg | ImageMeta | None = None,
    moving_geometry: GeometryArg | ImageMeta | None = None,
    interpolator: Interpolator = "linear",
    border: Border = "zero",
) -> NDArray[Any]:
    """Resample ``moving`` onto the grid of ``reference`` (only its shape and geometry are used).

    Returns an array with the moving image's dtype and the reference's shape.
    """
    ...

def save_transform(path: Pathish, registration: Registration) -> None:
    """Write a registration to a ``tpt-transform 1`` text file, storing its ``kind``."""
    ...

def load_transform(path: Pathish) -> Registration:
    """Read a transform written by ``save_transform``.

    Returns a ``Registration`` that can be passed to ``apply_registration``. Its ``cost``
    is NaN and ``evaluations`` is 0. Raises ``TptImagingError`` for malformed content.
    """
    ...

# Meshes ----------------------------------------------------------------------

def marching_tetrahedra(
    array: NDArray[Any],
    iso: float,
    *,
    geometry: GeometryArg | ImageMeta | None = None,
) -> tuple[Vertices, Faces]:
    """Isosurface at ``value == iso`` from a 3-D array, by marching tetrahedra.

    Returns ``(vertices, faces)``. Needs no lookup table, so the triangulation is consistent.
    """
    ...

def marching_cubes(
    array: NDArray[Any],
    iso: float,
    *,
    geometry: GeometryArg | ImageMeta | None = None,
) -> tuple[Vertices, Faces]:
    """Isosurface at ``value == iso`` from a 3-D array, by marching cubes.

    Same inputs and outputs as ``marching_tetrahedra``. The case table can leave
    ambiguous cases, so the surface is not guaranteed to be manifold.
    """
    ...

def cortical_thickness(
    white_vertices: NDArray[Any],
    white_faces: NDArray[Any],
    pial_vertices: NDArray[Any],
    pial_faces: NDArray[Any],
    *,
    symmetric: bool = False,
) -> dict[str, Any]:
    """Unsigned distance from each white vertex to the pial surface.

    Not the Fischl-Dale streamline thickness. With ``symmetric=True`` the value
    is averaged with the mean distance of the paired pial vertices. Returns a dict
    with ``values`` (float64, NaN where invalid), ``mean``, ``min``, ``max`` and
    ``invalid``.
    """
    ...

def sulcal_depth(vertices: NDArray[Any], faces: NDArray[Any]) -> NDArray[Any]:
    """Distance from each vertex to the convex hull of the surface.

    A convex-hull proxy, not FreeSurfer's ``sulc``. Hull vertices give 0.
    """
    ...

def gyrification_index(vertices: NDArray[Any], faces: NDArray[Any]) -> float:
    """Surface area divided by convex-hull area. A convex surface gives 1.

    A convex-hull proxy, not FreeSurfer's gyrification index.
    """
    ...

def mask_euler_characteristics(array: NDArray[Any]) -> list[int]:
    """Euler characteristic of each 26-connected foreground component of a 3-D mask.

    Foreground is any voxel above 0.5. A value of 1 means genus 0, smaller values
    mean handles, and larger values mean cavities.
    """
    ...

def correct_mask_topology(array: NDArray[Any], max_changed: int) -> dict[str, Any]:
    """Fill background cavities and cut one-voxel handles so every component is genus 0.

    ``max_changed`` caps the total voxels changed. Raises ``TptImagingError`` if
    the budget is exceeded, or if a component keeps a handle that no single-voxel
    cut removes. Returns a dict with ``mask`` (uint8, same shape), ``voxels_filled``,
    ``voxels_removed`` and ``euler``. Geometry is not carried over.
    """
    ...

def read_obj(path: Pathish) -> tuple[Vertices, Faces]:
    """Read a Wavefront ``.obj`` file as ``(vertices, faces)``."""
    ...

def read_ply(path: Pathish) -> tuple[Vertices, Faces]:
    """Read a PLY file, ASCII or binary, as ``(vertices, faces)``."""
    ...

def read_stl(path: Pathish) -> tuple[Vertices, Faces]:
    """Read an STL file, ASCII or binary. Shared vertices are welded into one row each."""
    ...

def read_freesurfer(path: Pathish) -> tuple[Vertices, Faces]:
    """Read a FreeSurfer triangle surface (``lh.pial``, ``rh.white``, ...). Coordinates are as stored (RAS mm)."""
    ...

def write_mesh(path: Pathish, vertices: Vertices, faces: Faces) -> None:
    """Write a triangle mesh as ``.obj``, binary ``.ply`` or binary ``.stl``, chosen by extension."""
    ...

def write_freesurfer(
    path: Pathish, vertices: Vertices, faces: Faces, *, comment: str = ""
) -> None:
    """Write a triangle mesh as a FreeSurfer triangle surface. ``comment`` must be a single line."""
    ...


def head(
    shape: Sequence[int],
    *,
    csf_mean: float = 250.0,
    gm_mean: float = 600.0,
    wm_mean: float = 1000.0,
    skull_mean: float = 80.0,
    scalp_mean: float = 400.0,
    bias_strength: float = 0.3,
    noise_sigma: float = 0.0,
    seed: int = 1,
    partial_volume: int = 1,
    rician: bool = False,
) -> dict[str, Any]:
    """Synthetic 3-D T1-like head with ground-truth labels.

    Returns a dict with ``intensity`` (float32), ``labels`` (uint8) and ``bias``
    (float64). Labels: 0 background, 1 CSF, 2 grey matter, 3 white matter, 4 skull,
    5 scalp. ``partial_volume`` is the supersampling factor (1 disables it). ``rician``
    selects magnitude noise, which is never negative. Output is deterministic for a
    given ``seed``. This is an idealised phantom, not anatomy; see docs/synthetic-data.md.
    """
    ...

def deformed_pair(
    array: NDArray[Any],
    max_displacement: float,
    smoothness: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Warp an image by a smooth, invertible random deformation with a known truth.

    ``max_displacement`` is the peak of each velocity component in voxels, so the peak
    displacement magnitude is only approximately this value. ``smoothness`` is the
    Gaussian sigma of the velocity noise in voxels. Returns a dict with ``moving``
    (float64) and ``truth``, a list of per-axis displacement arrays in voxels. The
    convention is ``moving(x) = fixed(x + truth(x))``.
    """
    ...

def rigid_pair(
    array: NDArray[Any],
    translation: Sequence[float] | None = None,
    rotation: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Apply a rigid motion (rotation about the grid centre, then translation) to a 3-D image.

    ``rotation`` holds Euler angles ``[rx, ry, rz]`` in radians and ``translation`` is in
    voxels. Both default to zero. Returns the same dict as ``deformed_pair``.
    """
    ...

def sphere(
    shape: Sequence[int],
    center: Sequence[float],
    radius: float,
    value: float = 1.0,
) -> NDArray[np.float32]:
    """A filled ball of ``value`` centred at ``center`` (voxels), as float32."""
    ...

def torus(
    shape: Sequence[int],
    center: Sequence[float],
    major: float,
    minor: float,
    value: float = 1.0,
) -> NDArray[np.float32]:
    """A filled torus with its symmetry axis along z. ``major`` is the ring radius and
    ``minor`` the tube radius, both in voxels. Returns float32."""
    ...

def shepp_logan(n: int) -> NDArray[np.float32]:
    """The 2-D Shepp-Logan phantom, ``n`` by ``n``, as float32."""
    ...
