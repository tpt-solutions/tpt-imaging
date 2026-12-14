# Examples

Short, runnable examples. Each one works on synthetic data, so nothing needs to be
downloaded first.

| Example | Shows | Run |
| --- | --- | --- |
| [`python/quickstart.py`](python/quickstart.py) | Write, read, smooth, Otsu threshold, surface extraction and OBJ output in Python, on a synthetic head | `python examples/python/quickstart.py` |
| [`python/segment_and_surface.py`](python/segment_and_surface.py) | Segment a synthetic head, extract white and pial surfaces, and check Dice and thickness against the true labels | `python examples/python/segment_and_surface.py` |
| [`python/register.py`](python/register.py) | Undo a known rigid motion with `register`, and recover its parameters | `python examples/python/register.py` (about two minutes) |
| [`python/mesh_topology.py`](python/mesh_topology.py) | Surface area, closedness, Euler characteristic, convexity proxies, OBJ round trip and shell thickness, on synthetic spheres with analytic answers | `python examples/python/mesh_topology.py` |
| [`cli/pipeline.sh`](cli/pipeline.sh) | The same steps with the `tptimg` command-line tool, starting from `tptimg phantom head` | `sh examples/cli/pipeline.sh` |

The synthetic data behind these examples, including what it cannot show, is described
in [docs/synthetic-data.md](../docs/synthetic-data.md). The checks in the scripts are
only sanity checks on idealised data.

## Requirements

- **Python example:** Python 3.9 or later, NumPy, and the `tpt_imaging` package.
  To build the package, see [bindings/tpt-imaging-py](../bindings/tpt-imaging-py/README.md).
- **CLI example:** a Rust toolchain (the script runs `cargo run`), or a built
  `tptimg` binary passed through the `TPTIMG` environment variable.

## Outputs

Examples write into `test-data/examples/`, which is git-ignored, so running them
leaves the repository clean.

## Using your own image

Synthetic data is the default. To use your own image, import it once so it is
recorded with a checksum, then point an example at it:

```sh
python scripts/fetch_test_data.py import path/to/your_image.nii.gz --as your_image.nii.gz
python examples/python/quickstart.py --input test-data/user/your_image.nii.gz
sh examples/cli/pipeline.sh test-data/user/your_image.nii.gz 60
```

The CLI script also takes the image path directly:

```sh
sh examples/cli/pipeline.sh path/to/your_image.nii.gz 60 path/to/output_dir
```

Imported files are git-ignored. See [docs/test-data.md](../docs/test-data.md#your-own-data)
for the privacy note about patient identifiers in image headers.

The pipeline needs a surface level (`60` above, a placeholder) for your own image.
Choose it from the intensity histogram, or use the Otsu level printed by the Python
example. The script refuses to run on your image without it. With no image, it makes
a synthetic head and uses level 200.

## Real data

Real datasets are not bundled. See [docs/test-data.md](../docs/test-data.md) for
the licence rules and the fetch script.
