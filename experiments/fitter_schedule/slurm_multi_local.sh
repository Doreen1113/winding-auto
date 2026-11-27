#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p 8gpus
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH -t 04:00:00
#SBATCH -J s3-full
# Task line: "<root> <z0> <z1> <steps> <arm> <seed> <tag> {json}"  (one GPU each, <= 8 lines; bands may differ per line)
TASKS=$1
S=${WA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}/experiments/fitter_schedule
export FIT_SPIRAL_PATCH_LOAD_WORKERS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 S3_SMALL=1
export S3_LOCAL=/tmp/${USER}_s3_${SLURM_JOB_ID}
mkdir -p "$S3_LOCAL"; df -h /tmp | tail -1
mapfile -t LINES < <(grep -v '^\s*$' "$TASKS")
for i in "${!LINES[@]}"; do
  read -r root z0 z1 steps arm seed tag extra <<< "${LINES[$i]}"
  ( echo "[gpu $i] start $root $arm $seed $tag $extra $(date +%T)"
    CUDA_VISIBLE_DEVICES=$i FIT_EXTRA="$extra" "$S/fit_local.sh" "$root" "$arm" "$seed" "$z0" "$z1" "$steps" "$tag"
    echo "[gpu $i] end $arm $tag rc=$? $(date +%T)" ) &
done
wait; rm -rf "$S3_LOCAL"; echo ALL_DONE
