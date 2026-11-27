#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p 8gpus
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH -t 03:00:00
#SBATCH -J wa-loop
#SBATCH -o logs/slurm_%x_%j.log
# Run each line of a task file as a shell command on its own GPU (at most 8 lines).
#   sbatch experiments/loop_slurm_tasks.sh <task_file>
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 FIT_SPIRAL_DEVICE=cuda
mapfile -t LINES < <(grep -v '^\s*$' "$1")
for i in "${!LINES[@]}"; do
  ( echo "[gpu $i] start $(date +%T): ${LINES[$i]:0:160}"
    CUDA_VISIBLE_DEVICES=$i bash -c "${LINES[$i]}"
    echo "[gpu $i] end rc=$? $(date +%T)" ) &
done
wait; echo ALL_DONE
