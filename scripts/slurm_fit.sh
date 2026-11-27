#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 04:00:00
#SBATCH -J spiral-fit
#SBATCH -o logs/slurm_%x_%j.log
# usage: sbatch scripts/slurm_fit.sh <dataset_dir> <out_dir> <z_begin> <z_end> <steps> [extra JSON overrides]
DATASET=$1; OUT=$2; Z0=$3; Z1=$4; STEPS=$5; EXTRA=${6:-"{}"}
source /etc/profile.d/modules.sh 2>/dev/null; module load cuda/12.6 2>/dev/null
cd "${SPIRAL_FITTING_DIR:?set SPIRAL_FITTING_DIR to your villa/spiral-fitting checkout}"
mkdir -p "$OUT"
export FIT_SPIRAL_OUT_DIR="$OUT" WANDB_MODE=disabled PYTHONUNBUFFERED=1
# patch-free, PCL + umbilicus + outer-shell fit; same settings for every arm of the experiment
export FIT_SPIRAL_CONFIG_OVERRIDES=$(python3 -c "
import json,sys
base={'z_begin':int(sys.argv[1]),'z_end':int(sys.argv[2]),'optimizer_num_training_steps':int(sys.argv[3]),
 'input_disable_patches':True,'input_use_tracks':False,'input_use_fibers':False,'input_use_fiber_directions':False,
 'input_use_normals':False,'loss_weight_dense_normals':0.0,'input_use_gradient_magnitude':False,
 'dense_spacing_mode':'grad_mag','loss_weight_dense_spacing':0.0,'loss_weight_dense_spacing_density':0.0,
 'input_use_winding_inference':False}
base.update(json.loads(sys.argv[4])); print(json.dumps(base))" "$Z0" "$Z1" "$STEPS" "$EXTRA")
echo "overrides: $FIT_SPIRAL_CONFIG_OVERRIDES"
.venv/bin/python fit_spiral.py --dataset "$DATASET"
