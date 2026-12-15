//! Command-line grammar for `tptimg`.

use std::path::PathBuf;

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use clap_complete::Shell;

use tpt_imaging_core::Interpolator;
use tpt_imaging_process as process;

use crate::commands::parse_sampling;
use tpt_imaging_io::DataType;

/// Exit-code table shown after `--help`. Kept in step with `error::code`.
const EXIT_CODES: &str = "\
Exit codes:
  0  success
  1  not used
  2  usage error: bad or missing arguments, or an invalid option value
  3  input error: missing or unreadable file, or a malformed or unsupported format
  4  output error: the result could not be written
  5  numerical error: the algorithm failed (for example, a singular transform
     or a mesh that is not closed)";

#[derive(Parser)]
#[command(
    name = "tptimg",
    version,
    about = "tpt-imaging command-line tool",
    after_help = EXIT_CODES
)]
pub struct Cli {
    /// Show progress and informational messages on stderr (repeat for more).
    #[arg(short, long, action = ArgAction::Count, global = true, conflicts_with = "quiet")]
    pub verbose: u8,

    /// Show only errors on stderr: suppresses warnings and progress.
    #[arg(short, long, global = true, conflicts_with = "verbose")]
    pub quiet: bool,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Print header information for an image file.
    Info {
        /// Image to inspect (.nii, .nii.gz, .nrrd, .nhdr, .hdr).
        input: PathBuf,
    },
    /// Check an image before a long run: shape, spacing, orientation and values.
    Doctor {
        /// Image to check.
        input: PathBuf,
        /// Exit with status 3 if any problem is found (default: report only).
        #[arg(long)]
        strict: bool,
    },
    /// Convert between formats. The output extension selects the format.
    /// The input may be an image, a DICOM file, or a directory holding one DICOM series.
    Convert {
        /// Input image, DICOM file, or DICOM series directory.
        input: PathBuf,
        /// Output image.
        output: PathBuf,
        /// Voxel type to store. Defaults to the input's type.
        #[arg(long, value_enum)]
        datatype: Option<Dt>,
    },
    /// Smooth or rank-filter an image. Choose exactly one filter.
    Filter {
        /// Input image.
        input: PathBuf,
        /// Output image.
        output: PathBuf,
        /// Gaussian sigma in voxels, applied on every axis.
        #[arg(long)]
        gaussian: Option<f64>,
        /// Box mean filter radius in voxels.
        #[arg(long)]
        mean: Option<usize>,
        /// Median filter radius in voxels.
        #[arg(long)]
        median: Option<usize>,
        /// Voxel type to store. Defaults to f32.
        #[arg(long, value_enum)]
        datatype: Option<Dt>,
    },
    /// Write a binary mask (1 inside the range, 0 outside).
    Threshold {
        /// Input image.
        input: PathBuf,
        /// Output mask (stored as u8).
        output: PathBuf,
        /// Use Otsu's method to choose the lower bound. Upper bound is +infinity.
        #[arg(long)]
        otsu: bool,
        /// Lower bound, inclusive.
        #[arg(long)]
        lo: Option<f64>,
        /// Upper bound, inclusive.
        #[arg(long)]
        hi: Option<f64>,
    },
    /// Change voxel spacing, keeping the physical extent, origin and direction.
    Resample {
        /// Input image.
        input: PathBuf,
        /// Output image.
        output: PathBuf,
        /// New spacing per axis, in mm, comma-separated (e.g. 1,1,2).
        #[arg(long, value_delimiter = ',', required = true)]
        spacing: Vec<f64>,
        /// Interpolation method.
        #[arg(long, value_enum, default_value_t = Interp::Linear)]
        interp: Interp,
        /// Voxel type to store. Defaults to the input's type.
        #[arg(long, value_enum)]
        datatype: Option<Dt>,
    },
    /// Grow a connected region from a seed and write it as a 0/1 mask.
    Segment {
        /// Input image.
        input: PathBuf,
        /// Output mask (stored as u8).
        output: PathBuf,
        /// Seed voxel index per axis, comma-separated (e.g. 10,20,30).
        #[arg(long, value_delimiter = ',', required = true)]
        seed: Vec<usize>,
        /// Lower intensity bound, inclusive.
        #[arg(long, allow_negative_numbers = true)]
        lo: f64,
        /// Upper intensity bound, inclusive.
        #[arg(long, allow_negative_numbers = true)]
        hi: f64,
    },
    /// Align a moving image to a fixed image and write it on the fixed grid.
    Register {
        /// Reference image.
        fixed: PathBuf,
        /// Image to align.
        moving: PathBuf,
        /// Output: the aligned moving image on the fixed grid.
        output: PathBuf,
        /// Transform family.
        #[arg(long, value_enum, default_value_t = Xform::Rigid)]
        transform: Xform,
        /// Similarity metric.
        #[arg(long, value_enum, default_value_t = MetricArg::Mse)]
        metric: MetricArg,
        /// Voxels the metric uses: `dense` (default), `regular:STEP` (every STEP-th
        /// voxel along each axis) or `random:FRACTION[:SEED]` (about FRACTION of the voxels).
        #[arg(long, default_value = "dense", value_parser = parse_sampling)]
        sampling: process::Sampling,
    },
    /// Surface meshes.
    Mesh {
        #[command(subcommand)]
        command: MeshCommand,
    },
    /// Synthetic test data with known ground truth.
    Phantom {
        #[command(subcommand)]
        command: PhantomCommand,
    },
    /// Cortical surface pipeline: brain mask, tissue classes, white and pial surfaces,
    /// thickness and convexity proxies, written to a folder.
    Recon {
        /// Input: a 3-D image, a DICOM file, or a DICOM series directory.
        input: PathBuf,
        /// Output folder for white.obj, pial.obj and recon_report.txt. Created if missing.
        outdir: PathBuf,
        /// Skip the N4 bias-field correction before tissue classification.
        #[arg(long)]
        no_bias: bool,
        /// Voxels the topology correction may change in each mask. Default: 5 per cent
        /// of the white-matter voxels, at least 1000.
        #[arg(long)]
        topology_budget: Option<usize>,
    },
    /// Print a shell completion script to stdout.
    Completions {
        /// Shell to generate the script for.
        #[arg(value_enum)]
        shell: Shell,
    },
    /// Write man pages, one per command, into a directory.
    Man {
        /// Directory to write into. Created if it does not exist.
        dir: PathBuf,
    },
}

#[derive(Subcommand)]
pub enum MeshCommand {
    /// Extract the iso-surface of an image. Output format follows the extension.
    Extract {
        /// Input image.
        input: PathBuf,
        /// Output mesh: .obj, .ply (ASCII) or .stl (ASCII).
        output: PathBuf,
        /// Iso-level in image intensity units.
        #[arg(long, allow_negative_numbers = true)]
        iso: f64,
    },
    /// One-screen topology and size report for a mesh file: closed, manifold and
    /// orientable checks, Euler characteristic, genus, area, volume and convexity proxies.
    Report {
        /// Input mesh: .obj, .ply or .stl.
        input: PathBuf,
    },
}

#[derive(Subcommand)]
pub enum PhantomCommand {
    /// Write a synthetic 3-D T1-like head, optionally with its ground-truth labels.
    Head(HeadArgs),
    /// Warp an image by a known deformation, and write the warped copy and the truth.
    Pair(PairArgs),
}

#[derive(Args)]
pub struct HeadArgs {
    /// Output image (.nii, .nii.gz, .nrrd or .nhdr), stored as f32.
    pub output: PathBuf,
    /// Grid size per axis, comma-separated.
    #[arg(long, value_delimiter = ',', default_values_t = [96_usize, 96, 96])]
    pub shape: Vec<usize>,
    /// Voxel size in mm per axis, comma-separated.
    #[arg(long, value_delimiter = ',', default_values_t = [1.0_f64, 1.0, 1.0])]
    pub spacing: Vec<f64>,
    /// Seed for the noise and bias field. The same seed gives the same image.
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Standard deviation of additive noise, in intensity units (0 for none).
    #[arg(long, default_value_t = 0.0)]
    pub noise: f64,
    /// Use magnitude (Rician) noise, which is never negative, instead of Gaussian noise.
    #[arg(long)]
    pub rician: bool,
    /// Strength of the smooth intensity bias field (0 for none).
    #[arg(long, default_value_t = 0.3, allow_negative_numbers = true)]
    pub bias: f64,
    /// Supersampling factor for partial-volume boundaries (1 turns it off).
    #[arg(long, default_value_t = 1)]
    pub partial_volume: usize,
    /// Also write the ground-truth labels here, stored as u8: 0 background, 1 CSF,
    /// 2 grey matter, 3 white matter, 4 skull, 5 scalp.
    #[arg(long)]
    pub labels: Option<PathBuf>,
}

/// Kinds of known motion that `phantom pair` can apply.
#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum PairKind {
    /// Smooth random diffeomorphism (exponential of a random velocity field).
    #[default]
    Deformed,
    /// Rotation about the grid centre followed by a translation. 3-D only.
    Rigid,
}

#[derive(Args)]
pub struct PairArgs {
    /// Fixed (reference) image. Its grid is kept for the output.
    pub input: PathBuf,
    /// Output: the moving image, which is the fixed image under the known motion (f32).
    pub output: PathBuf,
    /// Kind of motion.
    #[arg(long, value_enum, default_value_t = PairKind::Deformed)]
    pub kind: PairKind,
    /// Deformed only: peak of each velocity component, in voxels (default 2).
    #[arg(long)]
    pub max_displacement: Option<f64>,
    /// Deformed only: Gaussian sigma of the velocity noise, in voxels (default 4).
    #[arg(long)]
    pub smoothness: Option<f64>,
    /// Deformed only: seed. The same seed gives the same motion.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Rigid only: translation per axis in voxels, comma-separated (default 0,0,0).
    #[arg(long, value_delimiter = ',', allow_negative_numbers = true)]
    pub translation: Option<Vec<f64>>,
    /// Rigid only: Euler angles about x, y and z in radians, comma-separated (default 0,0,0).
    #[arg(long, value_delimiter = ',', allow_negative_numbers = true)]
    pub rotation: Option<Vec<f64>>,
    /// Directory to write the known displacement into, as one image per axis
    /// (x.nii, y.nii, z.nii) in voxels. Created if needed; the images are f32.
    #[arg(long)]
    pub displacement: Option<PathBuf>,
}

/// Transform families accepted on the command line.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Xform {
    Translation,
    Rigid,
    Similarity,
    Affine,
}

/// Metrics accepted on the command line.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum MetricArg {
    /// Mean squared difference.
    Mse,
    /// Mutual information.
    Mi,
    /// Normalised mutual information.
    Nmi,
    /// Normalised cross-correlation.
    Ncc,
    /// Mattes mutual information, 32 bins.
    Mattes,
}

/// Interpolation methods accepted on the command line.
#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum Interp {
    Nearest,
    #[default]
    Linear,
    Cubic,
}

impl From<Interp> for Interpolator {
    fn from(i: Interp) -> Self {
        match i {
            Interp::Nearest => Interpolator::Nearest,
            Interp::Linear => Interpolator::Linear,
            Interp::Cubic => Interpolator::Cubic,
        }
    }
}

/// Voxel types accepted on the command line.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Dt {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
}

impl From<Dt> for DataType {
    fn from(d: Dt) -> Self {
        match d {
            Dt::U8 => DataType::U8,
            Dt::I8 => DataType::I8,
            Dt::U16 => DataType::U16,
            Dt::I16 => DataType::I16,
            Dt::U32 => DataType::U32,
            Dt::I32 => DataType::I32,
            Dt::F32 => DataType::F32,
            Dt::F64 => DataType::F64,
        }
    }
}
