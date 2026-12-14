#!/usr/bin/env sh
# Command-line quick start for tptimg: inspect, smooth, threshold, extract a surface.
#
#   sh examples/cli/pipeline.sh [INPUT_IMAGE] [OUTPUT_DIR]
#
# INPUT_IMAGE defaults to the synthetic phantom written by examples/python/quickstart.py.
# Set TPTIMG to a built binary to skip cargo, for example:
#   TPTIMG=target/release/tptimg sh examples/cli/pipeline.sh
#
# Output goes to test-data/examples/cli/ by default, which is git-ignored.
set -eu

REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DEFAULT_INPUT="$REPO_ROOT/test-data/examples/phantom.nii.gz"
INPUT=${1:-$DEFAULT_INPUT}
OUT=${2:-$REPO_ROOT/test-data/examples/cli}

if [ ! -f "$INPUT" ]; then
    echo "input not found: $INPUT" >&2
    echo "Run 'python examples/python/quickstart.py' first, or pass an image path." >&2
    exit 3
fi

if [ -n "${TPTIMG:-}" ]; then
    tptimg() { "$TPTIMG" "$@"; }
else
    tptimg() { cargo run -q --release --manifest-path "$REPO_ROOT/Cargo.toml" -p tpt-imaging-cli -- "$@"; }
fi

mkdir -p "$OUT"

echo "1. Header"
tptimg info "$INPUT"

echo "2. Smooth (Gaussian, sigma 1 voxel)"
tptimg filter "$INPUT" "$OUT/smooth.nii.gz" --gaussian 1.0

echo "3. Threshold with Otsu's method"
tptimg threshold "$OUT/smooth.nii.gz" "$OUT/mask.nii.gz" --otsu

echo "4. Surface at the phantom's mid level (60 lies between background 20 and foreground 100)"
tptimg mesh extract --iso 60 "$OUT/smooth.nii.gz" "$OUT/surface.obj"

echo "Done. Outputs are in $OUT"
