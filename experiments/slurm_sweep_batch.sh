#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p 8gpus
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH -t 04:00:00
#SBATCH -J wa-sweep
#SBATCH -o logs/slurm_%x_%j.log
# Like slurm_official_batch.sh, but each task line carries its own overrides:
#   "arm seed tag {json overrides}"   (one task per GPU, at most 8 lines)
#   sbatch experiments/slurm_sweep_batch.sh <root> <task_file> <z_begin> <z_end> <steps>
ROOT=$1; TASKS=$2; Z0=$3; Z1=$4; STEPS=$5
HERE=${WA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
export FIT_SPIRAL_PATCH_LOAD_WORKERS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mapfile -t LINES < <(grep -v '^\s*$' "$TASKS")
for i in "${!LINES[@]}"; do
  read -r arm seed tag extra <<< "${LINES[$i]}"
  ( echo "[gpu $i] start $arm $seed $tag $extra $(date +%T)"
    CUDA_VISIBLE_DEVICES=$i FIT_EXTRA="$extra" "$HERE/experiments/official_fit_one.sh" "$ROOT" "$arm" "$seed" "$Z0" "$Z1" "$STEPS" "$tag"
    echo "[gpu $i] end $arm $tag rc=$? $(date +%T)" ) &
done
wait; echo ALL_DONE
