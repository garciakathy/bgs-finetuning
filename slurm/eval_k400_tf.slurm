#!/bin/bash
#SBATCH --job-name=ts_k400
#SBATCH --output=logs/ts_k400_%j.log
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

# Only the hybrid TimeSformer checkpoint exists; rsa-only/triplet-only/
# budget-matched TimeSformer variants were never trained on the cluster, so the
# retention comparison here is the two models the reviewer asked about: base
# (unmodified K400 backbone) vs the behavior-guided hybrid.
HYBRID_CKPT="/home/kgarci18/code/bgs-finetuning/data/interim/VideoSimilarityFinetuning/model-timesformer-hybrid-ft/best_model.pt"

OUT_CSV="${DATA_DIR}/results/k400/k400_retention_tf.csv"

# Fail loudly if the checkpoint moves, rather than silently reporting base-like
# numbers for a mis-loaded hybrid.
if [ ! -f "$HYBRID_CKPT" ]; then
  echo "[FATAL] Hybrid checkpoint not found: $HYBRID_CKPT" >&2
  exit 1
fi

# Standard K400 protocol is center_crop; run with --preprocess squash to match
# the preprocessing the models were actually fine-tuned under.
for VARIANT in base hybrid; do
  echo "=============================================="
  echo "Evaluating variant: ${VARIANT}"
  echo "=============================================="

  if [ "$VARIANT" = "base" ]; then
    CKPT_ARG=""
  else
    echo "[INFO] Checkpoint: ${HYBRID_CKPT}"
    CKPT_ARG="--checkpoint_path ${HYBRID_CKPT}"
  fi

  python evaluation/eval_k400.py \
    --k400_dir "${K400_DIR}" \
    --variant "${VARIANT}" \
    ${CKPT_ARG} \
    --hf_backbone "facebook/timesformer-base-finetuned-k400" \
    --preprocess center_crop \
    --batch_size 16 \
    --num_workers 8 \
    --out_csv "${OUT_CSV}" \
    --per_clip_out "${DATA_DIR}/results/k400/per_clip/${VARIANT}.csv"
done

echo "Results table: ${OUT_CSV}"

# Confidence intervals + paired McNemar tests across all variants.
echo "=============================================="
echo "Computing retention statistics"
echo "=============================================="
python evaluation/k400_stats.py \
  --per_clip "${DATA_DIR}"/results/k400/per_clip/*.csv \
  --preprocess center_crop \
  --out_csv "${DATA_DIR}/results/k400/k400_stats_tf.csv"

