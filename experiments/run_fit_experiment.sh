#!/bin/bash
# Held-out band experiment: spiral fits with (a) no winding constraints, (b) human constraints,
# (c) automatic constraints, all with identical settings, scored on the human annotations with
# eval_checkpoint_pcls.py.  Usage:
#   experiments/run_fit_experiment.sh <auto_pcl_dir> <out_root> <z_begin> <z_end> <steps> [arms]
# auto_pcl_dir must contain relative_windings.json and same_windings.json produced by `winding-auto export`.
set -euo pipefail
AUTO=$1; ROOT=$2; Z0=$3; Z1=$4; STEPS=$5; ARMS=${6:-"none human_half auto"}
# extra fitter overrides shared by all arms (JSON), e.g. FIT_EXTRA='{"loss_start_unattached_pcl_dt": 2000}'
FIT_EXTRA=${FIT_EXTRA:-"{}"}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=${VC_DATA:-data}/spiral_PHercParis4
SF=${SPIRAL_FITTING_DIR:?set SPIRAL_FITTING_DIR to your villa/spiral-fitting checkout}
PY=${PYTHON:-python}
mkdir -p "$ROOT"
# human collections of the band split 50/50 by collection (seed 0): the human_half arm trains on
# "train"; every arm is scored on "test" (and on all human collections for reference)
[ -e "$ROOT/split/test/same_windings.json" ] || $PY "$HERE/experiments/split_human_pcls.py" --src "$SRC" --out "$ROOT/split" --z-range "$Z0" "$Z1"
for arm in $ARMS; do
  D="$ROOT/dataset_$arm"; mkdir -p "$D"
  cp "$SRC/umbilicus.json" "$D/"; cp -r "$SRC/outer_shell" "$D/" 2>/dev/null || true
  cp "$HERE/../winding-auto-fits/dataset_human/spiral-scroll.json" "$D/"
  case $arm in
    human) cp "$SRC/same_windings.json" "$SRC/relative_windings.json" "$D/";;
    human_half) cp "$ROOT/split/train/same_windings.json" "$ROOT/split/train/relative_windings.json" "$D/";;
    human_half_autosep)
      # human constraints in their conventional files, automatic ones in a separate PCL file so that
      # the fitter's per-file stratified sampling gives each source its own share of every step
      cp "$ROOT/split/train/same_windings.json" "$ROOT/split/train/relative_windings.json" "$D/"
      $PY "$HERE/experiments/merge_pcls.py" "$D/drawn_control_points.json" "$AUTO/relative_windings.json" "$AUTO/same_windings.json";;
    auto_sep)
      $PY "$HERE/experiments/merge_pcls.py" "$D/drawn_control_points.json" "$AUTO/relative_windings.json" "$AUTO/same_windings.json";;
    human_half_auto)
      for f in same_windings.json relative_windings.json; do
        $PY "$HERE/experiments/merge_pcls.py" "$D/$f" "$ROOT/split/train/$f" "$AUTO/$f"; done;;
    auto)  cp "$AUTO/same_windings.json" "$AUTO/relative_windings.json" "$D/";;
    none)  ;;
  esac
  OUT="$ROOT/fit_$arm"
  if [ ! -e "$OUT/done" ]; then
    SKIP=1; [ "${SAVE_MESH:-0}" = "1" ] && SKIP=0
    FIT_SPIRAL_SKIP_SAVE_MESH=$SKIP "$HERE/scripts/run_fit_local.sh" "$D" "$OUT" "$Z0" "$Z1" "$STEPS" "$FIT_EXTRA" > "$OUT.log" 2>&1
    touch "$OUT/done"
  fi
  CK=$(ls -d "$OUT"/*/checkpoint_fitted.ckpt | head -1)
  for split in test all; do
    if [ $split = test ]; then P="$ROOT/split/test"; else P="$SRC"; fi
    PYTHONPATH=$SF FIT_SPIRAL_DEVICE=cpu CUDA_VISIBLE_DEVICES= "$SF/.venv/bin/python" "$HERE/experiments/eval_checkpoint_pcls.py" \
        --checkpoint "$CK" --dataset "$D" --pcl "$P/same_windings.json" --pcl "$P/relative_windings.json" \
        --z-range "$Z0" "$Z1" --out "$ROOT/eval_${arm}_on_human_${split}.json" > "$ROOT/eval_${arm}_on_human_${split}.txt" 2>&1
    echo "== $arm (scored on human $split)"; grep -E "satisfied points|relative:|same:" "$ROOT/eval_${arm}_on_human_${split}.txt"
  done
done
