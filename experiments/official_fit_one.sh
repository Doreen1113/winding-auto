#!/bin/bash
# One fit of the step-0 experiment with the official default config (only the z range, step count,
# seed and FIT_EXTRA overridden; tracks switched on), then scoring on the held-out human test half.
#   experiments/official_fit_one.sh <root> <arm> <seed> <z_begin> <z_end> <steps> [tag]
# FIT_EXTRA (JSON) adds overrides shared by every arm, e.g. '{"input_disable_patches": true}'.
set -uo pipefail
ROOT=$1; ARM=$2; SEED=$3; Z0=$4; Z1=$5; STEPS=$6; TAG=${7:-s$SEED}
FIT_EXTRA=${FIT_EXTRA:-"{}"}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SF=${SPIRAL_FITTING_DIR:?set SPIRAL_FITTING_DIR to your villa/spiral-fitting checkout}
D="$ROOT/dataset_$ARM"; OUT="$ROOT/fit_${ARM}_$TAG"
mkdir -p "$OUT"
if [ ! -e "$OUT/done" ]; then
  export FIT_SPIRAL_OUT_DIR="$OUT" WANDB_MODE=disabled PYTHONUNBUFFERED=1 FIT_SPIRAL_DEVICE=cuda FIT_SPIRAL_SKIP_SAVE_MESH=1
  export FIT_SPIRAL_CONFIG_OVERRIDES=$("$SF/.venv/bin/python" -c "
import json,sys
base={'z_begin':int(sys.argv[1]),'z_end':int(sys.argv[2]),'optimizer_num_training_steps':int(sys.argv[3]),
 'optimizer_random_seed':int(sys.argv[4]),'input_use_tracks':True}
base.update(json.loads(sys.argv[5])); print(json.dumps(base))" "$Z0" "$Z1" "$STEPS" "$SEED" "$FIT_EXTRA")
  echo "overrides: $FIT_SPIRAL_CONFIG_OVERRIDES" > "$OUT.log"
  (cd "$SF" && .venv/bin/python fit_spiral.py --dataset "$D") >> "$OUT.log" 2>&1 || { echo "FIT FAILED $ARM $TAG"; exit 1; }
  touch "$OUT/done"
fi
CK=$(ls -d "$OUT"/*/checkpoint_fitted.ckpt | head -1)
P="$ROOT/split/test"
PYTHONPATH=$SF FIT_SPIRAL_DEVICE=cpu CUDA_VISIBLE_DEVICES= "$SF/.venv/bin/python" "$HERE/experiments/eval_checkpoint_pcls.py" \
    --checkpoint "$CK" --dataset "$D" --pcl "$P/same_windings.json" --pcl "$P/relative_windings.json" \
    --z-range "$Z0" "$Z1" --out "$ROOT/eval_${ARM}_${TAG}_on_human_test.json" > "$ROOT/eval_${ARM}_${TAG}_on_human_test.txt" 2>&1 \
  || { echo "EVAL FAILED $ARM $TAG"; exit 1; }
echo "== $ARM $TAG"; grep -E "satisfied points|relative:|same:" "$ROOT/eval_${ARM}_${TAG}_on_human_test.txt"
