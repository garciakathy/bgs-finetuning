#!/bin/bash
# Submit frozen-encoder + trainable-projector baselines on Rockfish.
#
# Cross-architecture analogue of `submit_finetune_jepa.sh FREEZE_BACKBONE=1`.
# The encoder is held frozen; only a 128-d projection head trains. Used to
# disambiguate "backbone reorganization" from "linear-readable structure
# already in pretrained features" for non-V-JEPA baselines.
#
# Default sweep: TimeSformer-B (K400), VideoMAE-B (K400 MAE), CLIP ViT-L/14.
#
# Usage:
#   # Submit all three architectures
#   bash slurm/submit_frozen_projector_baselines.sh
#
#   # Subset:
#   ARCHES=timesformer bash slurm/submit_frozen_projector_baselines.sh
#   ARCHES="clip videomae" bash slurm/submit_frozen_projector_baselines.sh
#
#   # Match the V-JEPA paper budget (12,240 triplet constraints/epoch + 106 RSA steps):
#   LOSS_MODE=hybrid TRIPLET_CAP=12240 RSA_STEPS=106 \
#     bash slurm/submit_frozen_projector_baselines.sh
#
#   # Loss-mode ablations:
#   LOSS_MODE=triplet_only bash slurm/submit_frozen_projector_baselines.sh
#   LOSS_MODE=rsa_only     bash slurm/submit_frozen_projector_baselines.sh
#
#   # Preview without submitting:
#   DRY_RUN=1 bash slurm/submit_frozen_projector_baselines.sh
#
#   # Custom partition / account / env / data dir:
#   PARTITION=a100 ACCOUNT=lisik3_gpu CONDA_ENV=sifmri \
#     DATA_DIR=$HOME/code/similarity-judgments-finetuning/data \
#     bash slurm/submit_frozen_projector_baselines.sh

set -e

# ---- Sweep matrix ------------------------------------------------------------
# Format per line: "ARCH  TIME  MEM"
# Frozen-encoder runs are much lighter than LoRA runs (no backbone gradients,
# no optimizer state for ~300M params), so walltime/mem can be conservative.
SWEEP_DEFAULT=(
  "timesformer  06:00:00  96G"
  "videomae     06:00:00  96G"
  "clip         06:00:00  96G"
)

# ---- Env / paths -------------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/finetuning/frozen_projector_baselines.py"

PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
if ! [[ "$GPUS" =~ ^[1-8]$ ]]; then
    echo "ERROR: GPUS must be in [1, 8] (got: $GPUS)"; exit 1
fi

BATCH_SIZE_FLAG=""
if [ -n "${BATCH_SIZE:-}" ]; then
    if ! [[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: BATCH_SIZE must be a positive integer (got: $BATCH_SIZE)"; exit 1
    fi
    BATCH_SIZE_FLAG="--batch_size ${BATCH_SIZE}"
fi

DATA_DIR_FLAG=""
if [ -n "${DATA_DIR:-}" ]; then
    DATA_DIR_FLAG="--data_dir ${DATA_DIR}"
fi

# ---- Loss-mode flags (mirror submit_finetune_jepa.sh) -----------------------
LOSS_MODE_FLAG=""
if [ -n "${LOSS_MODE:-}" ]; then
    case "$LOSS_MODE" in
        hybrid|triplet_only|rsa_only) ;;
        *) echo "ERROR: LOSS_MODE must be hybrid|triplet_only|rsa_only (got: $LOSS_MODE)"; exit 1 ;;
    esac
    LOSS_MODE_FLAG="--loss_mode ${LOSS_MODE}"
fi

TRIPLET_CAP_FLAG=""
if [ -n "${TRIPLET_CAP:-}" ]; then
    if ! [[ "$TRIPLET_CAP" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: TRIPLET_CAP must be a positive integer (got: $TRIPLET_CAP)"; exit 1
    fi
    TRIPLET_CAP_FLAG="--triplet_constraints_per_epoch ${TRIPLET_CAP}"
fi

RSA_STEPS_FLAG=""
if [ -n "${RSA_STEPS:-}" ]; then
    if ! [[ "$RSA_STEPS" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: RSA_STEPS must be a positive integer (got: $RSA_STEPS)"; exit 1
    fi
    RSA_STEPS_FLAG="--rsa_steps_per_epoch ${RSA_STEPS}"
fi

# ---- Sanity ------------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi

# ---- Filter by ARCHES env var -----------------------------------------------
ARCHES_FILTER="${ARCHES:-}"

is_in_list() {
    local needle="$1"; shift
    for item in "$@"; do
        [ "$item" = "$needle" ] && return 0
    done
    return 1
}

SELECTED=()
for entry in "${SWEEP_DEFAULT[@]}"; do
    arch=$(echo "$entry" | awk '{print $1}')
    if [ -n "$ARCHES_FILTER" ] && ! is_in_list "$arch" $ARCHES_FILTER; then continue; fi
    SELECTED+=("$entry")
done

if [ ${#SELECTED[@]} -eq 0 ]; then
    echo "No jobs match. Available archs:"
    for entry in "${SWEEP_DEFAULT[@]}"; do
        echo "  $(echo "$entry" | awk '{print $1}')"
    done
    exit 0
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Submit ------------------------------------------------------------------
echo
echo "============ FROZEN-PROJECTOR SWEEP ============"
echo "Project dir : $PROJECT_DIR"
echo "Runner      : $RUNNER"
echo "Partition   : $PARTITION"
echo "Account     : $ACCOUNT"
echo "Conda env   : $CONDA_ENV"
echo "GPUs/job    : $GPUS"
echo "Batch size  : ${BATCH_SIZE:-per-arch default}"
echo "Loss mode   : ${LOSS_MODE:-hybrid}    (TRIPLET_CAP=${TRIPLET_CAP:-none}  RSA_STEPS=${RSA_STEPS:-none})"
echo "Jobs        : ${#SELECTED[@]}"
echo "Dry run     : ${DRY_RUN:-0}"
echo "================================================"

for entry in "${SELECTED[@]}"; do
    ARCH=$(echo "$entry"  | awk '{print $1}')
    TIME=$(echo "$entry"  | awk '{print $2}')
    MEM=$(echo "$entry"   | awk '{print $3}')

    JOB="frozen-${ARCH}"
    if [ -n "${LOSS_MODE:-}" ] && [ "$LOSS_MODE" != "hybrid" ]; then
        JOB="${JOB}-${LOSS_MODE}"
    fi

    CMD="python ${RUNNER} \
        --arch ${ARCH} \
        ${DATA_DIR_FLAG} \
        ${BATCH_SIZE_FLAG} \
        ${LOSS_MODE_FLAG} \
        ${TRIPLET_CAP_FLAG} \
        ${RSA_STEPS_FLAG}"

    echo
    echo "-- $JOB  (time=$TIME mem=$MEM)"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "   would run: $CMD"
        continue
    fi

    CPUS_PER_TASK=$(( 8 * GPUS ))
    if [ "$GPUS" -gt 1 ]; then
        LAUNCH_PYTHON='$CONDA_PREFIX/bin/python'
        LAUNCH="${LAUNCH_PYTHON} -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=${GPUS} ${RUNNER}"
        DDP_CMD="$(echo "$CMD" | sed "s|python ${RUNNER}|${LAUNCH}|")"
    else
        DDP_CMD="$(echo "$CMD" | sed 's|python |$CONDA_PREFIX/bin/python |')"
    fi

    sbatch \
        --job-name="${JOB}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres="gpu:${GPUS}" \
        --ntasks=1 \
        --cpus-per-task="${CPUS_PER_TASK}" \
        --mem="${MEM}" \
        --time="${TIME}" \
        --output="${PROJECT_DIR}/logs/${JOB}_%j.out" \
        --error="${PROJECT_DIR}/logs/${JOB}_%j.err" \
        --chdir="${PROJECT_DIR}" \
        --export=ALL \
        --wrap="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
                && conda activate ${CONDA_ENV} \
                && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
                && cd ${PROJECT_DIR} \
                && ${DDP_CMD}"
done

echo
echo "Monitor with: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %R'"
echo "Logs in:      ${PROJECT_DIR}/logs/frozen-*.{out,err}"
echo "Outputs in:   \$DATA_DIR/interim/VideoSimilarityFinetuning/model-frozen_<arch>/best_model.pt"
