#!/bin/bash
#SBATCH --job-name=ts_test_rsa
#SBATCH --output=logs/ts_test_rsa_%j.out
#SBATCH --error=logs/ts_test_rsa_%j.err
#SBATCH --partition=l40s
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --account=lisik3_gpu

mkdir -p logs
cd "$SLURM_SUBMIT_DIR"

export PYTHONPATH="$(realpath "$SLURM_SUBMIT_DIR/../../DeepJuice"):${PYTHONPATH:-}"

source ~/.bashrc
conda activate sifmri

unset TRANSFORMERS_OFFLINE HF_HUB_OFFLINE

# ---- Configure your data directory ----
DATA_DIR=/home/kgarci18/code/similarity-judgments-finetuning/data

# ---- Model configuration ----
# Choose variant: base, hybrid, rsa-only, triplet-only, budget-matched
VARIANT=base
CHECKPOINT_PATH="/home/kgarci18/data/sim-judg/finetuning/chkpts/best_model_hybrid.pt"

# For base model, comment out checkpoint_path:
# VARIANT=base
# CHECKPOINT_PATH=""

python ./evaluation/test_rsa_timesformer.py \
  --data_dir "${DATA_DIR}" \
  --variant "${VARIANT}" \
  --checkpoint_path "${CHECKPOINT_PATH}" \
  --hf_backbone "facebook/timesformer-base-finetuned-k400" \
  --batch_size 4 \
  --memory_limit "8GB"
