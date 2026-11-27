#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 04:00:00
#SBATCH -J winding-pipeline
#SBATCH -o logs/slurm_%x_%j.log
# Whole pipeline for one band: cache -> solve -> evaluate -> export -> figures.
# usage: sbatch scripts/slurm_pipeline.sh <z_begin> <z_end> <run_dir> [z_stride]
Z0=$1; Z1=$2; RUN=$3; STRIDE=${4:-4}
source /etc/profile.d/modules.sh 2>/dev/null; module load cuda/12.6 2>/dev/null
cd ${WA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
export PYTHONUNBUFFERED=1
PY=${PYTHON:-python}
SET="--set band.z_begin=$Z0 --set band.z_end=$Z1"
$PY -m winding_auto.cli cache    --config configs/paris4.yaml $SET --workers 48
$PY -m winding_auto.cli solve    --config configs/paris4.yaml $SET --out "$RUN" --z-stride "$STRIDE"
$PY -m winding_auto.cli evaluate --config configs/paris4.yaml $SET --run "$RUN"
$PY -m winding_auto.cli export   --config configs/paris4.yaml $SET --run "$RUN"
$PY -m winding_auto.cli figures  --config configs/paris4.yaml $SET --run "$RUN" --no-ct
