#!/bin/bash
# Build a fit dataset dir <root>/dataset_<arm> from a template dataset (human_half or none) plus an
# automatic file (drawn_control_points.json, e.g. written by loop_relabel.py).  Large inputs are
# symlinked from the template; the template's own point-collection files are copied.
#   experiments/loop_prep.sh <root> <arm> <template_dataset_dir> [<drawn_control_points.json>]
set -euo pipefail
ROOT=$1; ARM=$2; T=$3; AUTO=${4:-}
D="$ROOT/dataset_$ARM"; rm -rf "$D"; mkdir -p "$D"
for x in "$T"/*; do
  b=$(basename "$x")
  case $b in
    relative_windings.json|same_windings.json|umbilicus.json|spiral-scroll.json) cp "$x" "$D/";;
    drawn_control_points.json) ;;
    outer_shell) cp -r "$x" "$D/";;
    *) ln -s "$(readlink -f "$x")" "$D/$b";;
  esac
done
[ -n "$AUTO" ] && cp "$AUTO" "$D/drawn_control_points.json"
echo "prepared $D (template $T, auto ${AUTO:-none})"
