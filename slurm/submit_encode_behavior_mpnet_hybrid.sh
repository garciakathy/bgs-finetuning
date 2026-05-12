#!/bin/bash
# Run behavior encoding (rating regressions over the 250-video benchmark) for
# the MPNet language-distillation HYBRID checkpoint on l40s/ica100.
#
# Mirrors how encoding/encode_behavior_video.py is invoked for the existing
# `jepa-mpnet` (RSA-only) result, but uses the new --variant jepa-mpnet-hybrid
# so the output parquet doesn't collide with prior runs.
#
# Reads:
#   $DATA_DIR/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_\
#     linear_dense_scratch_joint_tcap12976_rstep106_mpnettriplet+rsa/best_model.pt
#
# Writes:
#   $DATA_DIR/results/video_behavior/model-lora_vjepa2.1-vitb-dist_mpnet_hybrid_rsa_beh_test.parquet
#
# Usage:
#   bash slurm/submit_encode_behavior_mpnet_hybrid.sh
#   PARTITION=ica100 bash slurm/submit_encode_behavior_mpnet_hybrid.sh
#   DRY_RUN=1 bash slurm/submit_encode_behavior_mpnet_hybrid.sh
#   CHECKPOINT=/path/to/other.pt bash slurm/submit_encode_behavior_mpnet_hybrid.sh

set -e

# ---- SLURM resources --------------------------------------------------------
PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEM="${MEM:-64G}"
TIME="${TIME:-04:00:00}"
JOB_NAME="${JOB_NAME:-beh-mpnet-hybrid}"

# ---- Project / paths --------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
RUNNER="${PROJECT_DIR}/encoding/encode_behavior_video.py"

# ---- Variant + checkpoint ---------------------------------------------------
VARIANT="${VARIANT:-jepa-mpnet-hybrid}"
JEPA_MODEL_NAME="${JEPA_MODEL_NAME:-vjepa2.1-vitb-dist}"
JEPA_READOUT="${JEPA_READOUT:-linear_dense}"
JEPA_PROBE_INIT="${JEPA_PROBE_INIT:-scratch}"

CHECKPOINT="${CHECKPOINT:-${DATA_DIR}/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint_tcap12976_rstep106_mpnettriplet+rsa/best_model.pt}"

# ---- Video preprocessing (V-JEPA 2.1 ViT-B pretrain spec) ------------------
# 16f @ 256² @ 4 fps — matches finetuning preprocessing exactly. If you need
# to compare against an older eval that used 224, set JEPA_IMAGE_SIZE=224.
JEPA_N_FRAMES="${JEPA_N_FRAMES:-16}"
JEPA_IMAGE_SIZE="${JEPA_IMAGE_SIZE:-256}"
BATCH_SIZE="${BATCH_SIZE:-4}"

JEPA_LORA_R="${JEPA_LORA_R:-8}"
JEPA_LORA_ALPHA="${JEPA_LORA_ALPHA:-16}"
JEPA_LORA_DROPOUT="${JEPA_LORA_DROPOUT:-0.1}"

# ---- Sanity ----------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if [ ! -f "$CHECKPOINT" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    echo "ERROR: checkpoint missing on submit host: $CHECKPOINT"
    echo "       (if training is still running, wait until best_model.pt is saved)"
    exit 1
fi

mkdir -p "${PROJECT_DIR}/logs" "${DATA_DIR}/results/video_behavior"

# Output path the runner writes to (mirrors encode_behavior_video.py:222-223).
MODEL_UID="lora_${JEPA_MODEL_NAME}_mpnet_hybrid"
OUT_PARQUET="${DATA_DIR}/results/video_behavior/model-${MODEL_UID}_rsa_beh_test.parquet"

# ---- Build command ----------------------------------------------------------
CMD="\$CONDA_PREFIX/bin/python ${RUNNER} \
    --data_dir         ${DATA_DIR} \
    --variant          ${VARIANT} \
    --checkpoint_path  ${CHECKPOINT} \
    --jepa_model_name  ${JEPA_MODEL_NAME} \
    --jepa_readout     ${JEPA_READOUT} \
    --jepa_probe_init  ${JEPA_PROBE_INIT} \
    --jepa_n_frames    ${JEPA_N_FRAMES} \
    --jepa_image_size  ${JEPA_IMAGE_SIZE} \
    --jepa_lora_r      ${JEPA_LORA_R} \
    --jepa_lora_alpha  ${JEPA_LORA_ALPHA} \
    --jepa_lora_dropout ${JEPA_LORA_DROPOUT} \
    --batch_size       ${BATCH_SIZE}"

WRAP="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
      && conda activate ${CONDA_ENV} \
      && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
      && nvidia-smi -L \
      && cd ${PROJECT_DIR} \
      && ${CMD}"

# ---- Banner -----------------------------------------------------------------
echo
echo "=========== ENCODE BEHAVIOR: MPNet hybrid =============="
echo "Project dir   : $PROJECT_DIR"
echo "Runner        : $RUNNER"
echo "Variant       : $VARIANT  (model_uid=$MODEL_UID)"
echo "Checkpoint    : $CHECKPOINT"
echo "JEPA          : $JEPA_MODEL_NAME / $JEPA_READOUT / $JEPA_PROBE_INIT"
echo "Preprocess    : ${JEPA_N_FRAMES}f @ ${JEPA_IMAGE_SIZE}²   batch=${BATCH_SIZE}"
echo "LoRA          : r=$JEPA_LORA_R α=$JEPA_LORA_ALPHA dropout=$JEPA_LORA_DROPOUT"
echo "Output        : $OUT_PARQUET"
echo "Slurm         : partition=$PARTITION  account=$ACCOUNT  gpus=$GPUS"
echo "                cpus=$CPUS_PER_TASK  mem=$MEM  time=$TIME"
echo "Job name      : $JOB_NAME"
echo "Dry run       : ${DRY_RUN:-0}"
echo "========================================================"

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo
    echo "Would submit with --wrap:"
    echo "  $WRAP"
    exit 0
fi

# ---- Submit -----------------------------------------------------------------
sbatch \
    --job-name="${JOB_NAME}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres="gpu:${GPUS}" \
    --ntasks=1 \
    --cpus-per-task="${CPUS_PER_TASK}" \
    --mem="${MEM}" \
    --time="${TIME}" \
    --output="${PROJECT_DIR}/logs/${JOB_NAME}_%j.out" \
    --error="${PROJECT_DIR}/logs/${JOB_NAME}_%j.err" \
    --chdir="${PROJECT_DIR}" \
    --export=ALL \
    --wrap="${WRAP}"

echo
echo "Monitor: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %.10l %P %R'"
echo "Logs:    ${PROJECT_DIR}/logs/${JOB_NAME}_*.{out,err}"
echo "Output:  ${OUT_PARQUET}"
