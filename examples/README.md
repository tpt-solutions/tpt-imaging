# Examples

Short, runnable examples. Each one works on synthetic data, so nothing needs to be
downloaded first.

| Example | Shows | Run |
| --- | --- | --- |
| [`python/quickstart.py`](python/quickstart.py) | Write, read, smooth, Otsu threshold, surface extraction and OBJ output in Python | `python examples/python/quickstart.py` |
| [`cli/pipeline.sh`](cli/pipeline.sh) | The same steps with the `tptimg` command-line tool, on the output of the Python example | `sh examples/cli/pipeline.sh` |

## Requirements

- **Python example:** Python 3.9 or later, NumPy, and the `tpt_imaging` package.
  To build the package, see [bindings/tpt-imaging-py](../bindings/tpt-imaging-py/README.md).
- **CLI example:** a Rust toolchain (the script runs `cargo run`), or a built
  `tptimg` binary passed through the `TPTIMG` environment variable.

## Outputs

Examples write into `test-data/examples/`, which is git-ignored, so running them
leaves the repository clean.

## Running the CLI example on your own image

```sh
sh examples/cli/pipeline.sh path/to/your_image.nii.gz path/to/output_dir
```

The mid-level iso value (60) in step 4 is specific to the synthetic phantom. For
real data, replace it with a value chosen from the intensity histogram, or use the
Otsu level printed by the Python example.

## Real data

Real datasets are not bundled. See [docs/test-data.md](../docs/test-data.md) for
the licence rules and the fetch script.
