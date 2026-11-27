#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p 8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH -t 06:00:00
#SBATCH -J wa-dirA
#SBATCH -o logs/slurm_%x_%j.log
# Direction A: run every non-empty line of a command file as a parallel shell command (shared GPU).
#   sbatch experiments/dirA_slurm_parallel.sh <cmd_file>
source /etc/profile.d/lmod.sh 2>/dev/null; module load cuda/12.6 2>/dev/null
cd ${WA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "host $(hostname) $(nvidia-smi -L)"
while IFS= read -r line; do
  [ -z "${line// }" ] && continue
  ( eval "$line" ) &
done < "$1"
wait
echo ALL_DONE
