#!/usr/bin/env sh
# Command-line quick start for tptimg: make or read an image, inspect, smooth,
# threshold, and extract a surface.
#
#   sh examples/cli/pipeline.sh                              # synthetic head
#   sh examples/cli/pipeline.sh INPUT_IMAGE ISO [OUTPUT_DIR] # your own image
#
# With no INPUT_IMAGE the script makes a synthetic head with `tptimg phantom head`.
# Your own image needs ISO, the surface level in its intensity units. Pick it from the
# histogram, or use the Otsu level printed by examples/python/quickstart.py. The
# synthetic head uses 200 (between background 0 and scalp 400); set ISO to override.
#
# Set TPTIMG to a built binary to skip cargo, for example:
#   TPTIMG=target/release/tptimg sh examples/cli/pipeline.sh
#
# Output goes to test-data/examples/cli/ by default, which is git-ignored.
set -eu

REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
INPUT=${1:-}
ISO=${2:-${ISO:-}}
OUT=${3:-$REPO_ROOT/test-data/examples/cli}

if [ -n "${TPTIMG:-}" ]; then
    tptimg() { "$TPTIMG" "$@"; }
else
    tptimg() { cargo run -q --release --manifest-path "$REPO_ROOT/Cargo.toml" -p tpt-imaging-cli -- "$@"; }
fi

mkdir -p "$OUT"

if [ -z "$INPUT" ]; then
    INPUT="$OUT/head.nii.gz"
    ISO=${ISO:-200}
    echo "0. Synthetic head (no input given)"
    tptimg phantom head "$INPUT" --shape 96,96,96 --noise 10
else
    if [ ! -f "$INPUT" ]; then
        echo "input not found: $INPUT" >&2
        exit 3
    fi
    if [ -z "${ISO:-}" ]; then
        echo "give the surface level as the second argument: sh $0 $INPUT <level>" >&2
        exit 2
    fi
fi

echo "1. Header"
tptimg info "$INPUT"

echo "2. Preflight check"
tptimg doctor "$INPUT"

echo "3. Smooth (Gaussian, sigma 1 voxel)"
tptimg filter "$INPUT" "$OUT/smooth.nii.gz" --gaussian 1.0

echo "4. Threshold with Otsu's method"
tptimg threshold "$OUT/smooth.nii.gz" "$OUT/mask.nii.gz" --otsu

echo "5. Surface at level $ISO"
tptimg mesh extract --iso "$ISO" "$OUT/smooth.nii.gz" "$OUT/surface.obj"

echo "6. Topology report for the surface"
tptimg mesh report "$OUT/surface.obj"

echo "Done. Outputs are in $OUT"
