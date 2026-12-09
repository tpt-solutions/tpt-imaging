//! Shell completion scripts and man pages, generated from the clap command tree.

use std::io::Write;
use std::path::Path;

use clap::CommandFactory;
use clap_complete::Shell;

use crate::cli::Cli;
use crate::error::Failure;

/// Writes the completion script for `shell` to stdout.
pub fn completions(shell: Shell) -> Result<(), Failure> {
    let mut script = Vec::new();
    clap_complete::generate(shell, &mut Cli::command(), "tptimg", &mut script);
    std::io::stdout()
        .write_all(&script)
        .map_err(|e| Failure::Output(e.to_string()))
}

/// Writes `tptimg.1` and one page per subcommand (for example `tptimg-mesh-extract.1`)
/// into `dir`, creating it if needed.
pub fn man_pages(dir: &Path) -> Result<(), Failure> {
    std::fs::create_dir_all(dir)
        .map_err(|e| Failure::Output(format!("cannot create {}: {e}", dir.display())))?;
    clap_mangen::generate_to(Cli::command(), dir)
        .map_err(|e| Failure::Output(format!("cannot write man pages: {e}")))
}
