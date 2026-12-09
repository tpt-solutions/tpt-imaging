//! Exit codes, and the single place where library errors are given one.

use std::fmt;

use tpt_imaging_core::Error as CoreError;
use tpt_imaging_io::Error as IoError;
use tpt_imaging_mesh::Error as MeshError;

/// Process exit codes. Documented in `tptimg --help` and the crate README.
pub mod code {
    /// The command succeeded.
    pub const SUCCESS: u8 = 0;
    /// Not used. Reserved so that a generic failure never shares a code with a documented class.
    #[allow(dead_code)]
    pub const RESERVED: u8 = 1;
    /// Invalid arguments. clap's own parse errors use this code too.
    pub const USAGE: u8 = 2;
    /// The input could not be read, or is malformed or unsupported.
    pub const INPUT: u8 = 3;
    /// The output could not be written.
    pub const OUTPUT: u8 = 4;
    /// The algorithm failed on valid input.
    pub const NUMERIC: u8 = 5;
}

/// A failed command: its exit class and a message for stderr.
#[derive(Debug)]
pub enum Failure {
    Usage(String),
    Input(String),
    Output(String),
    Numeric(String),
}

impl Failure {
    /// The exit code for this failure class.
    pub fn exit_code(&self) -> u8 {
        match self {
            Failure::Usage(_) => code::USAGE,
            Failure::Input(_) => code::INPUT,
            Failure::Output(_) => code::OUTPUT,
            Failure::Numeric(_) => code::NUMERIC,
        }
    }

    /// The message printed on stderr.
    pub fn message(&self) -> &str {
        match self {
            Failure::Usage(m) | Failure::Input(m) | Failure::Output(m) | Failure::Numeric(m) => m,
        }
    }
}

/// Which part of a command produced a library error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Read,
    Write,
    Compute,
}

/// Any error a library crate can return to the CLI.
#[derive(Debug)]
pub enum LibError {
    Image(IoError),
    Core(CoreError),
    Mesh(MeshError),
}

impl From<IoError> for LibError {
    fn from(e: IoError) -> Self {
        LibError::Image(e)
    }
}

impl From<CoreError> for LibError {
    fn from(e: CoreError) -> Self {
        LibError::Core(e)
    }
}

impl From<MeshError> for LibError {
    fn from(e: MeshError) -> Self {
        LibError::Mesh(e)
    }
}

impl fmt::Display for LibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LibError::Image(e) => write!(f, "{e}"),
            LibError::Core(e) => write!(f, "{e}"),
            LibError::Mesh(e) => write!(f, "{e}"),
        }
    }
}

/// Maps a library error to an exit class, given the stage it came from.
///
/// Rules: anything raised while writing is an output error. While reading, every
/// error is an input error. While computing, a failed numerical result (a singular
/// transform, or a mesh that is not a valid closed surface) is a numerical error,
/// and anything else means the input does not suit the operation.
pub fn classify(err: &LibError, stage: Stage) -> Failure {
    let message = err.to_string();
    match stage {
        Stage::Write => Failure::Output(message),
        Stage::Compute if is_numerical(err) => Failure::Numeric(message),
        Stage::Read | Stage::Compute => Failure::Input(message),
    }
}

fn is_numerical(err: &LibError) -> bool {
    matches!(
        err,
        LibError::Core(CoreError::Singular)
            | LibError::Mesh(
                MeshError::IndexOutOfRange { .. }
                    | MeshError::DegenerateFace { .. }
                    | MeshError::NonManifoldEdge { .. }
                    | MeshError::NonManifoldVertex { .. }
                    | MeshError::NotClosed { .. }
                    | MeshError::NotConnected { .. }
                    | MeshError::NotGenusZero { .. }
            )
    )
}

/// Classifies an error from reading an input.
pub fn on_read<E: Into<LibError>>(e: E) -> Failure {
    let err: LibError = e.into();
    classify(&err, Stage::Read)
}

/// Classifies an error from writing an output.
pub fn on_write<E: Into<LibError>>(e: E) -> Failure {
    let err: LibError = e.into();
    classify(&err, Stage::Write)
}

/// Classifies an error from the computation itself.
pub fn on_compute<E: Into<LibError>>(e: E) -> Failure {
    let err: LibError = e.into();
    classify(&err, Stage::Compute)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    fn io_missing() -> IoError {
        IoError::Io(io::Error::new(io::ErrorKind::NotFound, "gone"))
    }

    #[test]
    fn exit_codes_match_the_documented_table() {
        assert_eq!(Failure::Usage(String::new()).exit_code(), 2);
        assert_eq!(Failure::Input(String::new()).exit_code(), 3);
        assert_eq!(Failure::Output(String::new()).exit_code(), 4);
        assert_eq!(Failure::Numeric(String::new()).exit_code(), 5);
    }

    #[test]
    fn read_errors_are_input_errors() {
        assert_eq!(on_read(io_missing()).exit_code(), code::INPUT);
        assert_eq!(
            on_read(IoError::Invalid("bad magic".into())).exit_code(),
            code::INPUT
        );
        assert_eq!(
            on_read(IoError::Unsupported("float16".into())).exit_code(),
            code::INPUT
        );
    }

    #[test]
    fn write_errors_are_output_errors() {
        assert_eq!(on_write(io_missing()).exit_code(), code::OUTPUT);
        assert_eq!(
            on_write(MeshError::Io(io::Error::other("full"))).exit_code(),
            code::OUTPUT
        );
    }

    #[test]
    fn singular_and_topology_failures_are_numerical() {
        assert_eq!(on_compute(CoreError::Singular).exit_code(), code::NUMERIC);
        assert_eq!(
            on_compute(MeshError::NotClosed { boundary_edges: 3 }).exit_code(),
            code::NUMERIC
        );
    }

    #[test]
    fn other_compute_errors_are_input_errors() {
        assert_eq!(
            on_compute(CoreError::RankMismatch {
                expected: 3,
                actual: 2
            })
            .exit_code(),
            code::INPUT
        );
        assert_eq!(
            on_compute(MeshError::Invalid("empty grid".into())).exit_code(),
            code::INPUT
        );
    }

    #[test]
    fn message_keeps_the_library_text() {
        let f = on_read(io_missing());
        assert!(f.message().contains("I/O error"), "{}", f.message());
    }
}
