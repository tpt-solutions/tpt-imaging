# Unsafe code audit: tpt-imaging-py

Audit date: 2026-12-09. Scope: the `tpt-imaging-py` crate (`src/`) and the
`unsafe` code it depends on through its direct dependencies.

## Summary

- The crate contains **no `unsafe` blocks, `unsafe fn`, or `unsafe impl`**.
  `grep -rn unsafe bindings/tpt-imaging-py` finds only the lint attribute below.
- `src/lib.rs` sets `#![forbid(unsafe_code)]`. The crate compiles under it, so
  no `unsafe` code is written in or generated into this crate's own items.
  `forbid` cannot be overridden by `#[allow]` inside the crate, so this is
  enforced for future changes too.
- `unsafe` does exist in the dependencies that the binding is built on. The
  crate cannot remove it, and it is reviewed below.

## Usages in this crate

None. There is nothing to justify inside `tpt-imaging-py`.

## Dependencies with `unsafe` code

| Dependency | Version | Why it has `unsafe` | Relevance here |
|---|---|---|---|
| `pyo3` | 0.29 (`abi3-py39`) | Calls into the CPython C API (object refcounts, GIL state, type objects, module init). It cannot be written in safe Rust. | Every Python entry point goes through it. Pinned to a version chosen for MSRV compatibility. |
| `numpy` (rust-numpy) | 0.29 | Reads and writes NumPy array buffers through the C API and creates arrays from Rust-owned `Vec`s without copying. | `array.rs` uses its safe borrowing API (`PyReadonlyArrayDyn::as_array`) and its owned-array constructors. The binding adds no `unsafe` of its own. |

Both are maintained upstream and pinned in `Cargo.toml`. The `pyo3` version is
the one `numpy` 0.29 requires, so the two must be upgraded together.

## Core crates

- `tpt-imaging-core`, `tpt-imaging-process`, `tpt-imaging-mesh`: all declare
  `#![forbid(unsafe_code)]`.
- `tpt-imaging-io`: has one `unsafe` module, `src/mmap.rs`. It is compiled only
  with the `mmap` feature, which is off by default. This binding does not enable
  it, and the binding never calls into that module. If another workspace member
  enables `mmap`, the module is compiled into the same build, but it stays
  unused by the binding.

## Re-running the audit

```sh
grep -rn unsafe bindings/tpt-imaging-py --include=*.rs --include=*.toml
```

Expected result: only the `forbid(unsafe_code)` line in `src/lib.rs`. Any new
`unsafe` must be documented here with its invariant before it is merged.
