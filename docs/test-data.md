# Test data

Real imaging data is not stored in this repository. Tests and examples use
synthetic data generated in code, and real data is fetched on demand with
`scripts/fetch_test_data.py`.

## What is available now

- **Synthetic data:** every test in the workspace, and the examples, which need
  nothing downloaded. The built-in head phantom, with ground truth and known
  deformations, is described in [synthetic-data.md](synthetic-data.md), including its
  limits.
- **Downloadable data:** none yet. `scripts/test_data_manifest.json` has no entries.
  An entry is added only after its licence has been checked at the source (see
  the audit tasks in `todo.md`).

## Licence rules

Only data that meets these rules may be listed:

- Licence is one of CC0-1.0, public domain, CC-BY-4.0, MIT, BSD-2-Clause,
  BSD-3-Clause or Apache-2.0. The script enforces this list.
- Copyleft and non-commercial terms are excluded, to match the project's
  permissive-only policy.
- The licence and the source URL are recorded in the manifest.
- The data is not committed. Downloads go to `test-data/`, which is git-ignored.

Atlases and label data (for example MNI152 and Desikan-Killiany) are supplied by
the user under ADR-006, so they are not in the manifest.

## Using the script

```sh
python scripts/fetch_test_data.py list                 # what is listed and whether it may be fetched
python scripts/fetch_test_data.py fetch NAME           # download into test-data/ and verify the checksum
python scripts/fetch_test_data.py verify NAME          # check a file that is already present
```

The script needs only the Python standard library. A download is kept only if its
SHA-256 matches the manifest. Otherwise it is deleted.

## Your own data

Examples and tests use synthetic data by default. To use your own image:

```sh
python scripts/fetch_test_data.py import path/to/scan.nii.gz --as scan.nii.gz
python examples/python/quickstart.py --input test-data/user/scan.nii.gz
sh examples/cli/pipeline.sh test-data/user/scan.nii.gz <level>
```

`import` copies the file into `test-data/user/` and records its name, size and
SHA-256 in `test-data/user/index.json`. The record lets you show later that the
same bytes were used. It stores no original path. Names containing a path
separator are rejected, and an existing name is never overwritten.

Imported files are never committed, because `test-data/` is git-ignored. They are
not part of the shipped manifest.

**Privacy.** Clinical images often carry identifiers in their headers, such as
patient name, date of birth or study details. `import` does not remove them. Do not
share a file from `test-data/user/` unless you have removed those fields. Do not
put identifiers in file names either.

## Adding an entry

1. Confirm the licence at the source. Record the licence identifier and the
   licence URL.
2. Download the file once. Compute its SHA-256 (`certutil -hashfile FILE SHA256`
   on Windows, `sha256sum FILE` elsewhere).
3. Add an entry to `scripts/test_data_manifest.json` with `"status": "pinned"`,
   the URL, the SHA-256, the size in bytes, the licence, and a description.
4. Run the script's tests (see "Tests for the script" below). The shipped
   manifest must pass the validity test.

An entry with any other status is refused by `fetch`. This keeps unreviewed
data out of the workflow.

## Tests for the script

```sh
cd scripts
python -m unittest test_fetch_test_data -v
```

These tests use local `file://` URLs, so they need no network.
