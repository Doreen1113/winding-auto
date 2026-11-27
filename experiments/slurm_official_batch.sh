#!/bin/bash
# #SBATCH -A <your_account>   (add if your cluster needs an account)
#SBATCH -p 8gpus
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH -t 08:00:00
#SBATCH -J wa-step0
#SBATCH -o logs/slurm_%x_%j.log
# Runs a list of step-0 fits on the 8 GPUs of one node (task i on GPU i mod 8, sequential per GPU).
#   sbatch experiments/slurm_official_batch.sh <root> <task_file> <z_begin> <z_end> <steps>
# task_file: one "arm seed [tag]" per line.  FIT_EXTRA is passed through to official_fit_one.sh.
ROOT=$1; TASKS=$2; Z0=$3; Z1=$4; STEPS=$5
HERE=${WA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
source /etc/profile.d/lmod.sh 2>/dev/null; module load cuda/12.6 2>/dev/null
NG=$(nvidia-smi -L | wc -l); echo "host $(hostname) gpus $NG extra ${FIT_EXTRA:-{\}}"
mapfile -t LINES < <(grep -v '^\s*$' "$TASKS")
for g in $(seq 0 $((NG - 1))); do
  (
    for i in "${!LINES[@]}"; do
      [ $((i % NG)) -eq "$g" ] || continue
      read -r arm seed tag <<< "${LINES[$i]}"
      echo "[gpu $g] start $arm $seed ${tag:-s$seed} $(date +%T)"
      CUDA_VISIBLE_DEVICES=$g "$HERE/experiments/official_fit_one.sh" "$ROOT" "$arm" "$seed" "$Z0" "$Z1" "$STEPS" ${tag:+"$tag"}
      echo "[gpu $g] end $arm $seed rc=$? $(date +%T)"
    done
  ) &
done
wait
echo ALL_DONE
