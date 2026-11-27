#!/bin/bash
# Sprint 2: build the six fit datasets of one 1000-slice band (with verified/graph patches).
#   multiband_prep.sh <z0> [<root>]
# Needs: runs/band<z0>/export_v2 (winding-auto export) and verified_patches_band<z0> (downloaded).
# Arms: none, human_half, auto, human_half_auto, auto_noxp, human_half_auto_noxp
#   (auto = export_v2 as one separate drawn_control_points.json, as in merge_fits_patches/dev10000;
#    noxp = export_v2 minus every automatic collection the fitter attaches to >= 2 patch points).
set -euo pipefail
Z0=$1; Z1=$((Z0+1000))
WA=$(cd "$(dirname "$0")/.." && pwd)
SF=${SPIRAL_FITTING_DIR:?set SPIRAL_FITTING_DIR to your villa/spiral-fitting checkout}
PY=${PYTHON:-python}
SRC=${VC_DATA:-data}/spiral_PHercParis4
OFF=${VC_DATA:-data}/spiral_PHercParis4_official
ROOT=${2:-$WA/../winding-auto-fits/sprint2_bands/z$Z0}
AUTO=$WA/runs/band$Z0/export_v2
PATCHES=$OFF/verified_patches_band$Z0
mkdir -p "$ROOT"; cd "$WA"
# prep_arm <arm> <none|train> [auto_dir]: skipped when $ROOT/.prep_<arm>.ok exists (never rebuild a dataset under running fits)
prep_arm() { [ -e "$ROOT/.prep_$1.ok" ] && { echo "skip $1 (already prepared)"; return; }
  experiments/merge_prep.sh "$ROOT" "$Z0" "$Z1" "$PATCHES" "$@" && touch "$ROOT/.prep_$1.ok"; }
# 1. human 50/50 split by collection, seed 0 (same rule as official_prep.sh / RESULTS 4.3)
[ -e "$ROOT/split/test/same_windings.json" ] || $PY experiments/split_human_pcls.py --src "$SRC" --out "$ROOT/split" --z-range "$Z0" "$Z1" --seed 0 | tee "$ROOT/split.log"
# 2. base arms
prep_arm none none
prep_arm human_half train
[ "${BASE_ONLY:-0}" = 1 ] && { echo "BASE_ONLY done"; exit 0; }
[ -s "$AUTO/export_stats.json" ] || { echo "missing $AUTO"; exit 1; }
prep_arm auto none "$AUTO"
prep_arm human_half_auto train "$AUTO"
# 3. the fitter's own patch attachment of the automatic collections (loading only, no fit)
if [ ! -s "$ROOT/attach_auto.json" ]; then
  FIT_SPIRAL_CONFIG_OVERRIDES="{\"z_begin\": $Z0, \"z_end\": $Z1, \"input_use_tracks\": true, \"sample_count_unattached_pcls_per_step\": 512}" \
  FIT_SPIRAL_PATCH_LOAD_WORKERS=2 OMP_NUM_THREADS=4 FIT_SPIRAL_DEVICE=cpu CUDA_VISIBLE_DEVICES= WANDB_MODE=disabled PYTHONPATH=$SF \
    "$SF/.venv/bin/python" experiments/merge_dump_attach.py --dataset "$ROOT/dataset_auto" --out "$ROOT/attach_auto.json" > "$ROOT/dump.log" 2>&1
fi
grep DUMPED "$ROOT/dump.log"
# 4. noxp: drop every automatic cross-patch collection
[ -s "$ROOT/vote_noxp/vote_stats.json" ] || $PY experiments/merge_patch_vote.py --attach "$ROOT/attach_auto.json" --auto-dir "$AUTO" --out "$ROOT/vote_noxp" --mode noxp > "$ROOT/vote_noxp.log"
prep_arm auto_noxp none "$ROOT/vote_noxp"
prep_arm human_half_auto_noxp train "$ROOT/vote_noxp"
# 5. task files: 6 arms x seeds 1-4 = 24 fits, 8 per job (tasks_base: the two human-only arms, can start before the export)
X='{"sample_count_unattached_pcls_per_step": 512}'
rm -f "$ROOT"/tasks_auto*.txt "$ROOT"/tasks_base.txt
for s in 1 2 3 4; do for arm in none human_half; do echo "$arm $s s$s $X" >> "$ROOT/tasks_base.txt"; done; done
i=0; for s in 1 2 3 4; do for arm in auto auto_noxp human_half_auto human_half_auto_noxp; do
  echo "$arm $s s$s $X" >> "$ROOT/tasks_auto$((i / 8 + 1)).txt"; i=$((i+1)); done; done
echo "PREP_DONE $ROOT"
