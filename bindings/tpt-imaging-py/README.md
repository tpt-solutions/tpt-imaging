# tpt-imaging-py

Python bindings for tpt-imaging, built with [PyO3](https://pyo3.rs). The module
is named `tpt_imaging`.

**Status: scaffold only.** The crate is not published and does not yet expose
imaging functionality. It currently provides:

- `tpt_imaging.core_version()`: the version of the native `tpt-imaging-core`
  library.
- `tpt_imaging.__version__`: the version of this binding crate.

Reading, writing, filtering, registration, and mesh extraction are planned. See
the workspace `todo.md` for the Phase 4 tasks.

## Building

The crate targets the CPython stable ABI (`abi3-py38`), so one wheel can serve
Python 3.8 and later. It needs a Python interpreter available to the build.

```sh
cargo build -p tpt-imaging-py
```

This crate is not part of the default workspace build, because it needs a
Python interpreter. A `pyproject.toml` for packaging with
[maturin](https://www.maturin.rs/) has not been added yet, so `maturin develop`
does not work from this directory yet.

## Example

Once the module is installed:

```python
import tpt_imaging

print(tpt_imaging.core_version())
print(tpt_imaging.__version__)
```

## Limitations

- Only the two version attributes above are exposed.
- No NumPy interop yet. The planned design is zero-copy where possible.
- No type stubs (`.pyi`) or Python tests yet.
- Not published to PyPI. The crate sets `publish = false`.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at
your option.

Copyright (c) 2026 TPT Solutions.
