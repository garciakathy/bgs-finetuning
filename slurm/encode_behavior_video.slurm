#!/bin/bash
#SBATCH --job-name=ts_beh_vid
#SBATCH --output=logs/ts_beh_vid_%j.out
#SBATCH --error=logs/ts_beh_vid_%j.err
#SBATCH --partition=ica100
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --account=YOUR_ACCOUNT

mkdir -p logs
cd "$SLURM_SUBMIT_DIR"

export PYTHONPATH="$(realpath "$SLURM_SUBMIT_DIR/../../DeepJuice"):${PYTHONPATH:-}"

source ~/.bashrc
conda activate finetune_env

# ---- Configure your data directory ----
DATA_DIR=/path/to/your/finetuning_simjudge-main/data

# ---- Model configuration ----
# Choose variant: base, hybrid, rsa-only, triplet-only, budget-matched,
#                 jepa-base, jepa-hybrid, jepa-mpnet
VARIANT=base
CHECKPOINT_PATH="${DATA_DIR}/checkpoints/${VARIANT}/best_model.pt"

# For base model evaluation, use:
# VARIANT=base
# (checkpoint_path not needed for base variant)

# For finetuned TimeSformer evaluation, use one of:
# VARIANT=hybrid
# VARIANT=rsa-only
# VARIANT=triplet-only
# VARIANT=budget-matched

# ----- V-JEPA 2.1 ViT-B variants -----
#
# Baseline V-JEPA (no finetune, frozen backbone — no checkpoint needed):
# python ../encoding/encode_behavior_video.py \
#   --data_dir "${DATA_DIR}" \
#   --variant jepa-base \
#   --jepa_model_name vjepa2.1-vitb-dist \
#   --jepa_readout linear_dense \
#   --jepa_n_frames 8 --jepa_image_size 224 \
#   --batch_size 4
#
# Hybrid finetune (human triplets + RSA, LoRA):
# CHECKPOINT_PATH="${DATA_DIR}/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint_hybrid/best_model.pt"
# python ../encoding/encode_behavior_video.py \
#   --data_dir "${DATA_DIR}" \
#   --variant jepa-hybrid \
#   --checkpoint_path "${CHECKPOINT_PATH}" \
#   --jepa_model_name vjepa2.1-vitb-dist \
#   --jepa_readout linear_dense \
#   --jepa_n_frames 8 --jepa_image_size 224 \
#   --batch_size 4
#
# MPNet-distilled finetune:
# CHECKPOINT_PATH="${DATA_DIR}/interim/VideoSimilarityFinetuning/model-lora_vjepa2.1-vitb-dist_mpnet/best_model_mpnet.pt"
# python ../encoding/encode_behavior_video.py \
#   --data_dir "${DATA_DIR}" \
#   --variant jepa-mpnet \
#   --checkpoint_path "${CHECKPOINT_PATH}" \
#   --jepa_model_name vjepa2.1-vitb-dist \
#   --jepa_readout linear_dense \
#   --jepa_n_frames 8 --jepa_image_size 224 \
#   --batch_size 4

python ../encoding/encode_behavior_video.py \
  --data_dir "${DATA_DIR}" \
  --variant "${VARIANT}" \
  --checkpoint_path "${CHECKPOINT_PATH}" \
  --hf_backbone "facebook/timesformer-base-finetuned-k400" \
  --batch_size 4