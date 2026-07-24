#!/bin/bash
#SBATCH --job-name=ts_k400
#SBATCH --output=logs/ts_k400_%j.out
#SBATCH --error=logs/ts_k400_%j.err
#SBATCH --partition=ica100
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --account=lisik3_gpu

mkdir -p logs
cd "$SLURM_SUBMIT_DIR"

source ~/.bashrc
conda activate sifmri

# ---- Configure your paths ----
DATA_DIR=/home/kgarci18/code/bgs-finetuning/data
K400_DIR=/home/kgarci18/data/data/sim-judg/finetuning/k400/data

OUT_CSV="${DATA_DIR}/results/k400/k400_retention.csv"

# Checkpoint layout has drifted between the README and what's on disk, so try
# the known conventions and fail loudly rather than silently skipping a variant.
find_checkpoint() {
  local variant="$1"
  local underscored="${variant//-/_}"
  for candidate in \
    "${DATA_DIR}/interim/VideoSimilarityFinetuning/${variant}/best_model.pt" \
    "${DATA_DIR}/checkpoints/best_model_${underscored}.pt" \
    "${DATA_DIR}/interim/checkpoints/${variant}/best_model.pt" \
    "${DATA_DIR}/interim/checkpoints/best_model_${underscored}.pt"; do
    if [ -f "$candidate" ]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

# Sweeps every variant into one CSV so the paper table builds itself.
# Standard K400 protocol is center_crop; run with --preprocess squash to match
# the preprocessing the models were actually fine-tuned under.
for VARIANT in base hybrid rsa-only triplet-only budget-matched; do
  echo "=============================================="
  echo "Evaluating variant: ${VARIANT}"
  echo "=============================================="

  if [ "$VARIANT" = "base" ]; then
    CKPT_ARG=""
  else
    if ! CKPT=$(find_checkpoint "$VARIANT"); then
      echo "[SKIP] No checkpoint found for '${VARIANT}' — searched:"
      echo "       ${DATA_DIR}/checkpoints/${VARIANT}/best_model.pt"
      echo "       ${DATA_DIR}/checkpoints/best_model_${VARIANT//-/_}.pt"
      echo "       (and the same two under interim/)"
      continue
    fi
    echo "[INFO] Checkpoint: ${CKPT}"
    CKPT_ARG="--checkpoint_path ${CKPT}"
  fi

  python ../scripts/eval_k400.py \
    --k400_dir "${K400_DIR}" \
    --variant "${VARIANT}" \
    ${CKPT_ARG} \
    --hf_backbone "facebook/timesformer-base-finetuned-k400" \
    --preprocess center_crop \
    --batch_size 16 \
    --num_workers 8 \
    --out_csv "${OUT_CSV}" \
    --per_clip_out "${DATA_DIR}/results/per_clip/${VARIANT}.csv"
done

echo "Results table: ${OUT_CSV}"
# Confidence intervals + paired McNemar tests across all variants.
echo "=============================================="
echo "Computing retention statistics"
echo "=============================================="
python ../scripts/k400_stats.py \
	--per_clip "${DATA_DIR}"/results/per_clip/*.csv \
	--preprocess center_crop \
	--out_csv "${DATA_DIR}/results/k400_stats.csv" 

