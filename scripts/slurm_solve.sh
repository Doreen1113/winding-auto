#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 04:00:00
#SBATCH -J winding-auto
#SBATCH -o logs/slurm_%x_%j.log
# usage: sbatch scripts/slurm_solve.sh <subcommand and args for winding-auto>
source /etc/profile.d/modules.sh 2>/dev/null
module load cuda/12.6 2>/dev/null
cd ${WA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
export PYTHONUNBUFFERED=1
${PYTHON:-python} -m winding_auto.cli "$@"
