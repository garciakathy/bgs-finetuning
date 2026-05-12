#!/bin/bash
# Submit save_best_layer_features.py runs to SLURM on the Rockfish L40S
# partition. By default we run all four combinations in a single sbatch job
# (sequential, sharing the same GPU allocation):
#
#   1) pretrained  + predefined LayerNorm-5-35
#   2) pretrained  + auto-best (argmax Spearman ρ vs. human test RSM)
#   3) finetuned   + predefined LayerNorm-2-3
#   4) finetuned   + auto-best
#
# Usage:
#   bash slurm/save_best_layer_features.sh                    # submit job
#   DRY_RUN=1 bash slurm/save_best_layer_features.sh          # preview only
#
# Override paths / behavior:
#   PARTITION=l40s ACCOUNT=lisik3_gpu CONDA_ENV=sifmri \
#   DATA_DIR=$HOME/code/similarity-judgments-finetuning/data \
#     bash slurm/save_best_layer_features.sh
#
#   PRETRAINED_LAYER=LayerNorm-5-35  FINETUNED_LAYER=LayerNorm-2-3
#   CHECKPOINT=$DATA_DIR/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt
#
#   ONLY=pretrained_target,finetuned_auto bash slurm/save_best_layer_features.sh

set -e

# ---- SLURM resources ---------------------------------------------------------
PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEM="${MEM:-96G}"
WALL_TIME="${WALL_TIME:-04:00:00}"
JOB_NAME="${JOB_NAME:-save-best-layer}"

# ---- Project / paths ---------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
RAW_DIR="${RAW_DIR:-${DATA_DIR}/similarity-judgements/raw}"
INTERIM_DIR="${INTERIM_DIR:-${DATA_DIR}/similarity-judgements/interim}"
RUNNER="${PROJECT_DIR}/encoding/save_best_layer_features.py"

# ---- Defaults for the four runs ---------------------------------------------
PRETRAINED_MODEL="${PRETRAINED_MODEL:-vjepa2.1-vitb-dist-384}"
PRETRAINED_EXTRA="${PRETRAINED_EXTRA:-linear_dense}"
PRETRAINED_LAYER="${PRETRAINED_LAYER:-LayerNorm-5-35}"

FINETUNED_MODEL="${FINETUNED_MODEL:-vjepa2.1-vitb-dist}"
FINETUNED_READOUT="${FINETUNED_READOUT:-linear_dense}"
FINETUNED_PROBE_INIT="${FINETUNED_PROBE_INIT:-scratch}"
FINETUNED_LAYER="${FINETUNED_LAYER:-LayerNorm-2-3}"
CHECKPOINT="${CHECKPOINT:-${DATA_DIR}/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt}"

ONLY="${ONLY:-pretrained_target,pretrained_auto,finetuned_target,finetuned_auto}"

# ---- Sanity ------------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if ! [[ "$GPUS" =~ ^[1-8]$ ]]; then
    echo "ERROR: GPUS must be in [1, 8] (got: $GPUS)"; exit 1
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Build the multi-step command (runs sequentially in one sbatch job) -----
COMMON_ARGS="--data_dir ${DATA_DIR} --raw_dir ${RAW_DIR} --interim_dir ${INTERIM_DIR}"

CMDS=()
add_cmd() {
    local label="$1"; shift
    if ! echo ",${ONLY}," | grep -q ",${label},"; then return 0; fi
    CMDS+=("echo '======== RUN: ${label} ========'")
    CMDS+=("\$CONDA_PREFIX/bin/python ${RUNNER} $*")
}

add_cmd "pretrained_target" \
    "$COMMON_ARGS --mode pretrained --model_name $PRETRAINED_MODEL \
     --extra $PRETRAINED_EXTRA --target_layer $PRETRAINED_LAYER"

# add_cmd "pretrained_auto" \
#     "$COMMON_ARGS --mode pretrained --model_name $PRETRAINED_MODEL \
#      --extra $PRETRAINED_EXTRA --auto_best"

add_cmd "finetuned_target" \
    "$COMMON_ARGS --mode finetuned --model_name $FINETUNED_MODEL \
     --checkpoint $CHECKPOINT --readout $FINETUNED_READOUT \
     --probe_init $FINETUNED_PROBE_INIT --target_layer $FINETUNED_LAYER"

# add_cmd "finetuned_auto" \
#     "$COMMON_ARGS --mode finetuned --model_name $FINETUNED_MODEL \
#      --checkpoint $CHECKPOINT --readout $FINETUNED_READOUT \
#      --probe_init $FINETUNED_PROBE_INIT --auto_best"

if [ ${#CMDS[@]} -eq 0 ]; then
    echo "Nothing to run (ONLY=${ONLY} matched no labels)."
    exit 0
fi

# Join with ' && ' so a failure aborts the rest.
JOINED=""
for c in "${CMDS[@]}"; do
    if [ -z "$JOINED" ]; then JOINED="$c"; else JOINED="$JOINED && $c"; fi
done

WRAP="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
      && conda activate ${CONDA_ENV} \
      && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
      && nvidia-smi -L \
      && cd ${PROJECT_DIR} \
      && ${JOINED}"

# ---- Banner ------------------------------------------------------------------
echo
echo "============ SAVE-BEST-LAYER FEATURES (sbatch) ============"
echo "Project dir : $PROJECT_DIR"
echo "Runner      : $RUNNER"
echo "Partition   : $PARTITION"
echo "Account     : $ACCOUNT"
echo "Conda env   : $CONDA_ENV"
echo "GPUs        : $GPUS"
echo "CPUs/task   : $CPUS_PER_TASK"
echo "Mem         : $MEM"
echo "Wall time   : $WALL_TIME"
echo "Runs        : ${ONLY}  (${#CMDS[@]} commands incl. echo banners)"
echo "Dry run     : ${DRY_RUN:-0}"
echo "==========================================================="

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo
    echo "Would submit with --wrap:"
    echo "  $WRAP"
    exit 0
fi

# ---- Submit ------------------------------------------------------------------
sbatch \
    --job-name="${JOB_NAME}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres="gpu:${GPUS}" \
    --ntasks=1 \
    --cpus-per-task="${CPUS_PER_TASK}" \
    --mem="${MEM}" \
    --time="${WALL_TIME}" \
    --output="${PROJECT_DIR}/logs/${JOB_NAME}_%j.out" \
    --error="${PROJECT_DIR}/logs/${JOB_NAME}_%j.err" \
    --chdir="${PROJECT_DIR}" \
    --export=ALL \
    --wrap="${WRAP}"

echo
echo "Monitor with: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %.10l %P %R'"
echo "Logs in:      ${PROJECT_DIR}/logs/${JOB_NAME}_*.{out,err}"
echo "Outputs in:   ${DATA_DIR}/results/features/best_layer/"
