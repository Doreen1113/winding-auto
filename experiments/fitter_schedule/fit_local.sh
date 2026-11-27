#!/bin/bash
# Same as winding-auto/experiments/official_fit_one.sh (identical fitter call, overrides and scoring), except that the
# ~1 GB checkpoint is written to node-local disk (/work quota is full): after scoring, the small outputs
# (satisfaction jsons, dr_per_winding / gap summary) are copied to <root>/fit_<arm>_<tag>/ and the local copy is removed.
#   fit_local.sh <root> <arm> <seed> <z_begin> <z_end> <steps> [tag]     (FIT_EXTRA = JSON overrides)
set -uo pipefail
ROOT=$1; ARM=$2; SEED=$3; Z0=$4; Z1=$5; STEPS=$6; TAG=${7:-s$SEED}
FIT_EXTRA=${FIT_EXTRA:-"{}"}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
SF=${SPIRAL_FITTING_DIR:?set SPIRAL_FITTING_DIR to your villa/spiral-fitting checkout}
D="$ROOT/dataset_$ARM"; KEEP="$ROOT/fit_${ARM}_$TAG"
LOCAL=${S3_LOCAL:-/tmp/${USER}_s3}/fit_${ARM}_${TAG}_$$
mkdir -p "$KEEP" "$LOCAL"
if [ ! -e "$KEEP/done" ]; then
  export FIT_SPIRAL_OUT_DIR="$LOCAL" WANDB_MODE=disabled PYTHONUNBUFFERED=1 FIT_SPIRAL_DEVICE=cuda FIT_SPIRAL_SKIP_SAVE_MESH=1
  export FIT_SPIRAL_CONFIG_OVERRIDES=$("$SF/.venv/bin/python" -c "
import json,sys
base={'z_begin':int(sys.argv[1]),'z_end':int(sys.argv[2]),'optimizer_num_training_steps':int(sys.argv[3]),
 'optimizer_random_seed':int(sys.argv[4]),'input_use_tracks':True}
base.update(json.loads(sys.argv[5])); print(json.dumps(base))" "$Z0" "$Z1" "$STEPS" "$SEED" "$FIT_EXTRA")
  echo "overrides: $FIT_SPIRAL_CONFIG_OVERRIDES" > "$KEEP.log"
  echo "local out: $(hostname):$LOCAL  code: $SF" >> "$KEEP.log"
  (cd "$SF" && .venv/bin/python fit_spiral.py --dataset "$D") >> "$KEEP.log" 2>&1 || { echo "FIT FAILED $ARM $TAG"; rm -rf "$LOCAL"; exit 1; }
  CK=$(ls -d "$LOCAL"/*/checkpoint_fitted.ckpt | head -1)
  P="$ROOT/split/test"
  PYTHONPATH=$SF FIT_SPIRAL_DEVICE=cpu CUDA_VISIBLE_DEVICES= "$SF/.venv/bin/python" "$HERE/experiments/eval_checkpoint_pcls.py" \
      --checkpoint "$CK" --dataset "$D" --pcl "$P/same_windings.json" --pcl "$P/relative_windings.json" \
      --z-range "$Z0" "$Z1" --out "$ROOT/eval_${ARM}_${TAG}_on_human_test.json" > "$ROOT/eval_${ARM}_${TAG}_on_human_test.txt" 2>&1 \
    || { echo "EVAL FAILED $ARM $TAG"; rm -rf "$LOCAL"; exit 1; }
  (cd "$SF" && PYTHONPATH=$SF .venv/bin/python -c "
import json,sys,torch
from checkpoint_io import load_checkpoint_cpu
from gap_parameterization import lower_bounded_dr
c=load_checkpoint_cpu(sys.argv[1]); st=c['spiral_and_transform']; g=st['gap_expander_params.logits'].float()
json.dump({'dr_per_winding': float(lower_bounded_dr(st['dr_per_winding_logit'], float(c['cfg'].get('model_gap_expander_min_gap',1.0)))),
 'gap_logits_mean': float(g.mean()), 'gap_logits_absmean': float(g.abs().mean()),
 'linear_logits': st['linear_logits'].float().tolist(), 'completed_iterations': int(c['completed_iterations'])}, open(sys.argv[2],'w'))
" "$CK" "$KEEP/ckinfo.json") || echo "ckinfo failed (non-fatal)"
  if [ "${S3_SMALL:-0}" = 1 ]; then cp "$(dirname "$CK")"/satisfaction_metrics*.json "$(dirname "$CK")"/non_liftable*.txt "$KEEP/" 2>/dev/null
  else cp "$(dirname "$CK")"/*.json "$(dirname "$CK")"/*.txt "$KEEP/" 2>/dev/null; fi
  rm -rf "$LOCAL"
  touch "$KEEP/done"
fi
echo "== $ARM $TAG"; grep -E "satisfied points|relative:|same:" "$ROOT/eval_${ARM}_${TAG}_on_human_test.txt"
