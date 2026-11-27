#!/bin/bash
# Step 0: held-out band experiment under the official spiral-fitting inputs (tracks, Lasagna normals,
# winding_inference; optionally verified/graph patches).  Builds one dataset directory per arm that
# links the shared official inputs and holds the arm's own point-collection files.
#   experiments/official_prep.sh <auto_pcl_dir> <out_root> <z_begin> <z_end> <official_dir> [arms] [patch_dir]
# official_dir: local copy of dl.ash2txt.org/datasets/spiral_datasets/PHercParis4 parts (tracks/,
# lasagna_inputs/ with the respool sidecars, winding_inference/, fiber_directions.npz).
# patch_dir (optional): a verified_patches directory to link into every arm.
# The human split (50/50 by collection, seed 0) is the same as in run_fit_experiment.sh.
set -euo pipefail
AUTO=$1; ROOT=$2; Z0=$3; Z1=$4; OFF=$5; ARMS=${6:-"none human_half auto_sep human_half_autosep"}; PATCHES=${7:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=${VC_DATA:-data}/spiral_PHercParis4
PY=${PYTHON:-python}
mkdir -p "$ROOT"
[ -e "$ROOT/split/test/same_windings.json" ] || $PY "$HERE/experiments/split_human_pcls.py" --src "$SRC" --out "$ROOT/split" --z-range "$Z0" "$Z1"
# the fitter validates the Lasagna zarr paths as directories although it reads only the sidecars
for s in nx ny grad_mag; do mkdir -p "$OFF/lasagna_inputs/las_008_$s.ome.zarr"; done
for arm in $ARMS; do
  D="$ROOT/dataset_$arm"; rm -rf "$D"; mkdir -p "$D"
  cp "$SRC/umbilicus.json" "$D/"; cp -r "$SRC/outer_shell" "$D/"
  cp "$HERE/../winding-auto-fits/dataset_human/spiral-scroll.json" "$D/"
  for x in tracks lasagna_inputs winding_inference fiber_directions.npz; do ln -s "$OFF/$x" "$D/$x"; done
  [ -n "$PATCHES" ] && ln -s "$PATCHES" "$D/verified_patches"
  case $arm in
    human_half) cp "$ROOT/split/train/same_windings.json" "$ROOT/split/train/relative_windings.json" "$D/";;
    human_half_autosep)
      cp "$ROOT/split/train/same_windings.json" "$ROOT/split/train/relative_windings.json" "$D/"
      $PY "$HERE/experiments/merge_pcls.py" "$D/drawn_control_points.json" "$AUTO/relative_windings.json" "$AUTO/same_windings.json";;
    auto_sep)
      $PY "$HERE/experiments/merge_pcls.py" "$D/drawn_control_points.json" "$AUTO/relative_windings.json" "$AUTO/same_windings.json";;
    none) ;;
    *) echo "unknown arm $arm"; exit 1;;
  esac
done
