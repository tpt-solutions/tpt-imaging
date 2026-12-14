//! `tptimg`: command-line front end for tpt-imaging.
//!
//! Exit codes are documented in `tptimg --help` and in the crate README.

#![forbid(unsafe_code)]

mod cli;
mod commands;
mod error;
mod generated;
mod output;
mod recon;

use std::process::ExitCode;

use clap::Parser;

use cli::Cli;
use output::Ui;

fn main() -> ExitCode {
    let cli = Cli::parse();
    let ui = Ui::new(cli.verbose, cli.quiet);
    match commands::run(cli.command, ui) {
        Ok(()) => ExitCode::from(error::code::SUCCESS),
        Err(failure) => {
            eprintln!("tptimg: error: {}", failure.message());
            ExitCode::from(failure.exit_code())
        }
    }
}
