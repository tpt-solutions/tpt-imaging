# Install and build

## Command line

Build from source with a Rust toolchain (the minimum supported version is 1.88):

```sh
cargo build --release -p tpt-imaging-cli
target/release/tptimg --help
```

The binary is `tptimg`. Its exit codes are listed under `tptimg --help`.

Shell completions and man pages come from the same command definition:

```sh
tptimg completions bash > ~/.local/share/bash-completion/completions/tptimg
tptimg man ./man
```

## Python

Build the extension module with [maturin](https://www.maturin.rs/) from the binding
crate. The `abi3` wheel targets Python 3.9 and later.

```sh
cd bindings/tpt-imaging-py
maturin build --release
pip install target/wheels/*.whl
```

Only the Windows wheel has been built and tested so far. Linux and macOS are not yet
covered by CI. See [Limits and status](limits.md).

## Checking a build

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check
```
