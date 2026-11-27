#!/bin/bash
# Build one fit dataset directory per arm for the merge/patch-vote experiments (same layout as
# official_prep.sh: links to the official inputs + patches, the arm's own point-collection files).
#   experiments/merge_prep.sh <root> <z0> <z1> <patch_dir> <arm> <human: none|train|all> [<auto_dir>]
# The human split must already exist in <root>/split (train/ and test/).
set -euo pipefail
ROOT=$1; Z0=$2; Z1=$3; PATCHES=$4; ARM=$5; HUM=$6; AUTO=${7:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=${VC_DATA:-data}/spiral_PHercParis4
OFF=${VC_DATA:-data}/spiral_PHercParis4_official
PY=${PYTHON:-python}
D="$ROOT/dataset_$ARM"; rm -rf "$D"; mkdir -p "$D"
cp "$SRC/umbilicus.json" "$D/"; cp -r "$SRC/outer_shell" "$D/"
cp "$HERE/../winding-auto-fits/dataset_human/spiral-scroll.json" "$D/"
for x in tracks lasagna_inputs winding_inference fiber_directions.npz; do ln -s "$OFF/$x" "$D/$x"; done
ln -s "$PATCHES" "$D/verified_patches"
case $HUM in
  train) cp "$ROOT/split/train/same_windings.json" "$ROOT/split/train/relative_windings.json" "$D/";;
  all) $PY "$HERE/experiments/merge_pcls.py" "$D/same_windings.json" "$ROOT/split/train/same_windings.json" "$ROOT/split/test/same_windings.json"
       $PY "$HERE/experiments/merge_pcls.py" "$D/relative_windings.json" "$ROOT/split/train/relative_windings.json" "$ROOT/split/test/relative_windings.json";;
  none) ;;
esac
if [ -n "$AUTO" ]; then
  $PY "$HERE/experiments/merge_pcls.py" "$D/drawn_control_points.json" "$AUTO/relative_windings.json" "$AUTO/same_windings.json"
fi
echo "prepared $D (human=$HUM auto=${AUTO:-none})"
