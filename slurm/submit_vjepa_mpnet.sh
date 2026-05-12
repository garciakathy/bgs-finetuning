#!/bin/bash
# Submit V-JEPA 2.1 ViT-B Dist + LoRA finetuning vs. MPNet caption RSM to
# the Rockfish L40S partition (single sbatch job, single GPU).
#
# Usage:
#   bash slurm/submit_vjepa_mpnet.sh
#   DRY_RUN=1 bash slurm/submit_vjepa_mpnet.sh                # preview only
#
#   # Smoke test (3 epochs, smaller K):
#   NUM_EPOCHS=3 K=16 RSA_BATCH=2 bash slurm/submit_vjepa_mpnet.sh
#
#   # A100 instead of L40S:
#   PARTITION=ica100 bash slurm/submit_vjepa_mpnet.sh
#
#   # Custom paths / env:
#   PROJECT_DIR=$HOME/code/similarity-judgments-finetuning \
#   DATA_DIR=$PROJECT_DIR/data \
#   CONDA_ENV=sifmri \
#     bash slurm/submit_vjepa_mpnet.sh

set -e

# ---- SLURM resources ---------------------------------------------------------
PARTITION="${PARTITION:-a100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEM="${MEM:-96G}"
WALL_TIME="${WALL_TIME:-12:00:00}"
JOB_NAME="${JOB_NAME:-vjepa-mpnet}"

# ---- Project / paths ---------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
INTERIM_DIR="${INTERIM_DIR:-${DATA_DIR}/interim}"
RUNNER="${PROJECT_DIR}/finetuning/finetune_vjepa_mpnet.py"

# ---- Optional script overrides (defaults match finetune_vjepa_mpnet.py) -----
CAPTIONS_CSV="${CAPTIONS_CSV:-}"
MAPPING_PATH="${MAPPING_PATH:-}"
VIDEO_DIR="${VIDEO_DIR:-}"
MODEL_NAME="${MODEL_NAME:-vjepa2.1-vitb-dist}"
READOUT="${READOUT:-linear_dense}"
PROBE_INIT="${PROBE_INIT:-scratch}"
N_FRAMES="${N_FRAMES:-16}"

LANG_MODEL="${LANG_MODEL:-}"
LORA_R="${LORA_R:-}"
LORA_ALPHA="${LORA_ALPHA:-}"
LORA_DROPOUT="${LORA_DROPOUT:-}"

NUM_EPOCHS="${NUM_EPOCHS:-30}"
LR="${LR:-1e-4}"
K="${K:-24}"
RSA_BATCH="${RSA_BATCH:-4}"
EVAL_BATCH="${EVAL_BATCH:-8}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-5}"
SCHEDULER_PATIENCE="${SCHEDULER_PATIENCE:-3}"
SEED="${SEED:-42}"
RUN_TAG="${RUN_TAG:-lora_vjepa2.1-vitb-dist_mpnet}"

# ---- Sanity ------------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if ! [[ "$GPUS" =~ ^[1-8]$ ]]; then
    echo "ERROR: GPUS must be in [1, 8] (got: $GPUS)"; exit 1
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Build the python command -----------------------------------------------
ARGS=(
    --data_dir       "$DATA_DIR"
    --interim_dir    "$INTERIM_DIR"
    --model_name     "$MODEL_NAME"
    --readout        "$READOUT"
    --probe_init     "$PROBE_INIT"
    --n_frames       "$N_FRAMES"
    --num_epochs     "$NUM_EPOCHS"
    --lr             "$LR"
    --K              "$K"
    --rsa_batch      "$RSA_BATCH"
    --eval_batch     "$EVAL_BATCH"
    --early_stop_patience "$EARLY_STOP_PATIENCE"
    --scheduler_patience  "$SCHEDULER_PATIENCE"
    --seed           "$SEED"
    --run_tag        "$RUN_TAG"
)
[ -n "$CAPTIONS_CSV" ] && ARGS+=(--captions_csv "$CAPTIONS_CSV")
[ -n "$MAPPING_PATH" ] && ARGS+=(--mapping_path "$MAPPING_PATH")
[ -n "$VIDEO_DIR" ]    && ARGS+=(--video_dir    "$VIDEO_DIR")
[ -n "$LANG_MODEL" ]   && ARGS+=(--lang_model   "$LANG_MODEL")
[ -n "$LORA_R" ]       && ARGS+=(--lora_r       "$LORA_R")
[ -n "$LORA_ALPHA" ]   && ARGS+=(--lora_alpha   "$LORA_ALPHA")
[ -n "$LORA_DROPOUT" ] && ARGS+=(--lora_dropout "$LORA_DROPOUT")

CMD="\$CONDA_PREFIX/bin/python ${RUNNER} ${ARGS[*]}"

WRAP="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
      && conda activate ${CONDA_ENV} \
      && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
      && nvidia-smi -L \
      && cd ${PROJECT_DIR} \
      && ${CMD}"

# ---- Banner ------------------------------------------------------------------
echo
echo "============ V-JEPA 2.1 + MPNet (sbatch) ============"
echo "Project dir : $PROJECT_DIR"
echo "Runner      : $RUNNER"
echo "Partition   : $PARTITION"
echo "Account     : $ACCOUNT"
echo "Conda env   : $CONDA_ENV"
echo "GPUs        : $GPUS"
echo "CPUs/task   : $CPUS_PER_TASK"
echo "Mem         : $MEM"
echo "Wall time   : $WALL_TIME"
echo "Run tag     : $RUN_TAG"
echo "Epochs      : $NUM_EPOCHS    K=$K  rsa_batch=$RSA_BATCH  eval_batch=$EVAL_BATCH  lr=$LR"
echo "Backbone    : $MODEL_NAME  readout=$READOUT  probe_init=$PROBE_INIT  n_frames=$N_FRAMES"
echo "Dry run     : ${DRY_RUN:-0}"
echo "====================================================="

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
echo "Checkpoint:   ${DATA_DIR}/interim/VideoSimilarityFinetuning/model-${RUN_TAG}/best_model_mpnet.pt"
echo "Summary CSV:  ${DATA_DIR}/results/ablation_mpnet_test_rsa.csv"
