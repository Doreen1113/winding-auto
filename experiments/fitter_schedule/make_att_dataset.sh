#!/bin/bash
# make_att_dataset.sh <src_dataset_dir> <dst_dataset_dir> <human_pcl_dir> [<drawn_control_points.json>]
# New dataset = links to every input of <src> except the human PCL files, which come from <human_pcl_dir>.
set -euo pipefail
SRC=$1; DST=$2; HUM=$3; DCP=${4:-}
mkdir -p "$DST"
for x in "$SRC"/*; do n=$(basename "$x")
  case $n in same_windings.json|relative_windings.json|drawn_control_points.json) continue;; esac
  ln -sfn "$(readlink -f "$x")" "$DST/$n"; done
ln -sfn "$HUM/same_windings.json" "$DST/same_windings.json"; ln -sfn "$HUM/relative_windings.json" "$DST/relative_windings.json"
[ -n "$DCP" ] && ln -sfn "$(readlink -f "$DCP")" "$DST/drawn_control_points.json"
ls -la "$DST"
