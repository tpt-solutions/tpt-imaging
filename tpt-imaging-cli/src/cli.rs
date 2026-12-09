//! Command-line grammar for `tptimg`.

use std::path::PathBuf;

use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use clap_complete::Shell;

use tpt_imaging_core::Interpolator;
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
    },
    /// Surface meshes.
    Mesh {
        #[command(subcommand)]
        command: MeshCommand,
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
