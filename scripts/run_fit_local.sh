#!/bin/bash
# Run a patch-free spiral fit (umbilicus + outer shell + point collections) on the local GPU.
# usage: scripts/run_fit_local.sh <dataset_dir> <out_dir> <z_begin> <z_end> <steps> [extra JSON overrides] [device]
DATASET=$1; OUT=$2; Z0=$3; Z1=$4; STEPS=$5; EXTRA=${6:-"{}"}; DEV=${7:-cuda}
cd "${SPIRAL_FITTING_DIR:?set SPIRAL_FITTING_DIR to your villa/spiral-fitting checkout}"
mkdir -p "$OUT"
export FIT_SPIRAL_OUT_DIR="$OUT" WANDB_MODE=disabled PYTHONUNBUFFERED=1 FIT_SPIRAL_DEVICE=$DEV
export FIT_SPIRAL_CONFIG_OVERRIDES=$(.venv/bin/python -c "
import json,sys
base={'z_begin':int(sys.argv[1]),'z_end':int(sys.argv[2]),'optimizer_num_training_steps':int(sys.argv[3]),
 'input_disable_patches':True,'input_use_tracks':False,'input_use_fibers':False,'input_use_fiber_directions':False,
 'input_use_normals':False,'loss_weight_dense_normals':0.0,'input_use_gradient_magnitude':False,
 'dense_spacing_mode':'grad_mag','loss_weight_dense_spacing':0.0,'loss_weight_dense_spacing_density':0.0,
 'input_use_winding_inference':False}
base.update(json.loads(sys.argv[4])); print(json.dumps(base))" "$Z0" "$Z1" "$STEPS" "$EXTRA")
echo "overrides: $FIT_SPIRAL_CONFIG_OVERRIDES"
exec .venv/bin/python fit_spiral.py --dataset "$DATASET"
