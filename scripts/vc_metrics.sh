#!/bin/bash
# Official volume-cartographer surface metrics (vc_tifxyz_winding + vc_calc_surface_metrics).
#
# usage: scripts/vc_metrics.sh <surface_dir> <collection.json> <z_min> <z_max> <out.json>
#
# <surface_dir> is either
#   - a single tifxyz dir (meta.json + x.tif/y.tif/z.tif) holding a multi-wrap surface, or
#   - a fit_spiral meshes dir (e.g. <fit>/meshes/fitted) holding per-winding wNNN_spliced
#     tifxyz dirs; these are concatenated along the width axis in ascending winding order
#     (same as spiral-fitting/render_ink.py) into one multi-wrap tifxyz first.
# Intermediates (concat mesh, winding.tif, wind_vis.tif, ...) go to <out.json minus .json>_work/.
#
# Env overrides: VC_BIN (dir with the two binaries), SPIRAL_DIR (spiral-fitting checkout).
set -euo pipefail

if [ $# -ne 5 ]; then
    sed -n 4,13p "$0"; exit 2
fi
SURF=$(realpath "$1"); COLL=$(realpath "$2"); ZMIN=$3; ZMAX=$4
OUT=$(realpath -m "$5")
VC_BIN=${VC_BIN:?set VC_BIN to the vc_calc_surface_metrics build/bin directory}
SPIRAL_DIR=${SPIRAL_DIR:-${SPIRAL_FITTING_DIR:?set SPIRAL_FITTING_DIR}}
WORK="${OUT%.json}_work"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p "$WORK" "$(dirname "$OUT")"

if [ -f "$SURF/meta.json" ] && [ -f "$SURF/x.tif" ]; then
    MESH=$SURF
else
    shopt -s nullglob
    parts=("$SURF"/w[0-9][0-9][0-9]_spliced)
    [ ${#parts[@]} -gt 0 ] || parts=("$SURF"/w[0-9][0-9][0-9])
    [ ${#parts[@]} -gt 0 ] || { echo "no tifxyz or wNNN[_spliced] meshes in $SURF" >&2; exit 1; }
    echo "concatenating ${#parts[@]} winding meshes from $SURF"
    MESH=$(cd "$SPIRAL_DIR" && .venv/bin/python - "$WORK/concat" "${parts[@]}" <<'EOF'
import os, re, sys
from render_ink import concat_meshes, read_step_and_voxel
from tifxyz import save_tifxyz
out_dir, paths = sys.argv[1], sys.argv[2:]
idx = lambda p: int(re.match(r'w(\d+)', os.path.basename(p)).group(1))
paths = sorted(paths, key=idx)
zyxs, layout = concat_meshes(paths)
step, vox = read_step_and_voxel(os.path.join(paths[0], 'meta.json'))
name = f'w{idx(paths[0]):03d}-{idx(paths[-1]):03d}'
save_tifxyz(zyxs, out_dir, uuid=name, step_size=step, voxel_size_um=vox,
            source='vc_metrics concat', layout_metadata=layout)
print(os.path.join(out_dir, name))
EOF
)
fi
echo "surface: $MESH"

# vc_tifxyz_winding writes winding.tif (+ dbg/wind_vis/wind_err/wind_w.tif) into the CWD.
t0=$(date +%s)
(cd "$WORK" && "$VC_BIN/vc_tifxyz_winding" "$MESH" > tifxyz_winding.log 2>&1)
[ -f "$WORK/winding.tif" ] || { echo "vc_tifxyz_winding produced no winding.tif (see $WORK/tifxyz_winding.log)" >&2; exit 1; }
t1=$(date +%s)
"$VC_BIN/vc_calc_surface_metrics" --surface "$MESH" --winding "$WORK/winding.tif" \
    --collection "$COLL" --z_min "$ZMIN" --z_max "$ZMAX" --output "$OUT"
t2=$(date +%s)
echo "winding: $((t1-t0))s, metrics: $((t2-t1))s"
cat "$OUT"; echo
