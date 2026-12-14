//! Logging and progress on stderr. Stdout is reserved for command results.

use std::fmt::Display;
use std::io::{IsTerminal, Write};

/// Writes one line to stdout. A failed write, such as a closed pipe, becomes an
/// output error instead of a panic.
macro_rules! say {
    ($($arg:tt)*) => {
        ::std::io::Write::write_fmt(
            &mut ::std::io::stdout(),
            format_args!("{}\n", format_args!($($arg)*)),
        )
        .map_err(|e| $crate::error::Failure::Output(format!("cannot write to stdout: {e}")))?
    };
}
pub(crate) use say;

/// Width of the progress bar, in characters.
const BAR_WIDTH: usize = 20;

/// Stderr settings derived from `-v` and `-q`.
#[derive(Clone, Copy, Debug)]
pub struct Ui {
    verbose: u8,
    quiet: bool,
    terminal: bool,
}

impl Ui {
    /// Reads whether stderr is a terminal, which decides whether progress is drawn.
    pub fn new(verbose: u8, quiet: bool) -> Self {
        Ui {
            verbose,
            quiet,
            terminal: std::io::stderr().is_terminal(),
        }
    }

    /// Prints a warning unless `-q` was given.
    pub fn warn(self, msg: impl Display) {
        if !self.quiet {
            eprintln!("tptimg: warning: {msg}");
        }
    }

    /// Prints an informational message when `-v` was given.
    pub fn info(self, msg: impl Display) {
        if self.verbose > 0 {
            eprintln!("tptimg: {msg}");
        }
    }

    /// A progress reporter over `phases` phases. Draws only on a terminal, without `-q`
    /// and without `-v` (verbose messages would interleave with the bar).
    pub fn progress(self, phases: usize) -> Progress {
        Progress::new(
            phases,
            progress_visible(self.verbose, self.quiet, self.terminal),
        )
    }
}

/// Pure rule for when the progress bar is drawn.
pub fn progress_visible(verbose: u8, quiet: bool, terminal: bool) -> bool {
    terminal && !quiet && verbose == 0
}

/// A phase-level progress bar on stderr. Inert unless `active`.
#[derive(Debug)]
pub struct Progress {
    total: usize,
    current: usize,
    last_len: usize,
    active: bool,
}

impl Progress {
    fn new(total: usize, active: bool) -> Self {
        Progress {
            total: total.max(1),
            current: 0,
            last_len: 0,
            active,
        }
    }

    /// Starts the next phase and redraws the bar with its label.
    pub fn phase(&mut self, label: &str) {
        if !self.active {
            return;
        }
        self.current = (self.current + 1).min(self.total);
        let filled = self.current * BAR_WIDTH / self.total;
        let line = format!(
            "[{}{}] {}/{} {label}",
            "#".repeat(filled),
            "-".repeat(BAR_WIDTH - filled),
            self.current,
            self.total
        );
        let pad = self.last_len.saturating_sub(line.len());
        self.last_len = line.len();
        let mut err = std::io::stderr().lock();
        let _ = write!(err, "\r{line}{}", " ".repeat(pad));
        let _ = err.flush();
    }

    /// Erases the bar so that a message can be printed on a clean line.
    pub fn clear(&mut self) {
        if self.active && self.last_len > 0 {
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "\r{}\r", " ".repeat(self.last_len));
            let _ = err.flush();
            self.last_len = 0;
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::progress_visible;

    #[test]
    fn progress_needs_a_terminal_and_no_quiet_or_verbose() {
        assert!(progress_visible(0, false, true));
        assert!(!progress_visible(0, false, false), "piped stderr");
        assert!(!progress_visible(0, true, true), "-q");
        assert!(!progress_visible(1, false, true), "-v");
    }
}
