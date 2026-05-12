#!/bin/bash
# Submit the MPNet language-distillation HYBRID finetune (triplet + RSA, both
# supervised by MPNet caption embeddings) on Rockfish a100.
#
# This is the matched control to the behavioral hybrid run:
#   * Same V-JEPA backbone + readout (vjepa2.1-vitb-dist, linear_dense, scratch)
#   * Same loss form  (α·triplet + β·rsa with the existing β-ramp)
#   * Same hyperparameters (α=0.7, β0=0.3, β_max=0.7, K=24, M=6, lr=1e-4,
#     LoRA r=8/α=16/dropout=0.1, batch=4, 50 epochs, AdamW, ReduceLROnPlateau)
#   * Same constraint budgets (tcap=12976, rstep=106)
# Only difference: supervisory signal is derived from MPNet caption embeddings
# rather than human odd-one-out judgments.
#
# Triplet supervision is synthesized: for random triples (s1,s2,s3), the
# odd-one-out is the video with lowest summed MPNet cosine similarity to the
# other two. RSA supervision is the cosine-distance RSM over MPNet embeddings.
# Both branches use the same SBERT pipeline as the language-OOO eval ceiling
# (lang_supervision.encode_captions_mpnet, max_seq_length=128, agg=concat).
#
# Outputs:
#   $DATA_DIR/interim/VideoSimilarityFinetuning/model-<run-tag>_mpnettriplet+rsa/best_model.pt
#
# Usage:
#   # Default: MPNet hybrid matched to behavioral hybrid t12976/r106
#   bash slurm/submit_finetune_jepa_mpnet_hybrid.sh
#
#   # MPNet RSA-only ablation (matches behavioral RSA-only)
#   LOSS_MODE=rsa_only bash slurm/submit_finetune_jepa_mpnet_hybrid.sh
#
#   # MPNet triplet-only ablation
#   LOSS_MODE=triplet_only bash slurm/submit_finetune_jepa_mpnet_hybrid.sh
#
#   # Override SBERT model / aggregation
#   MPNET_MODEL=sentence-transformers/all-mpnet-base-v2 \
#     MPNET_CAPTION_AGG=first \
#     bash slurm/submit_finetune_jepa_mpnet_hybrid.sh
#
#   # Different backbone / readout
#   MODEL=vjepa2.1-vitl-dist READOUT=hier_concat MEM=160G TIME=12:00:00 \
#     bash slurm/submit_finetune_jepa_mpnet_hybrid.sh
#
#   # Preview without submitting
#   DRY_RUN=1 bash slurm/submit_finetune_jepa_mpnet_hybrid.sh

set -e

# ---- SLURM resources --------------------------------------------------------
PARTITION="${PARTITION:-l40s}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-4}"
MEM="${MEM:-80G}"
TIME="${TIME:-08:00:00}"
JOB_NAME="${JOB_NAME:-jft-mpnet-hybrid}"

# ---- Project / paths --------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/finetuning/finetune_vjepa_similarity.py"

DATA_DIR_FLAG=""
if [ -n "${DATA_DIR:-}" ]; then
    DATA_DIR_FLAG="--data_dir ${DATA_DIR}"
fi

# ---- Backbone / readout (matches behavioral hybrid by default) -------------
MODEL="${MODEL:-vjepa2.1-vitb-dist}"
READOUT="${READOUT:-linear_dense}"
PROBE_INIT="${PROBE_INIT:-scratch}"

# ---- Hybrid loss config (matches behavioral hybrid by default) -------------
LOSS_MODE="${LOSS_MODE:-hybrid}"
ALPHA="${ALPHA:-0.7}"
BETA0="${BETA0:-0.3}"
BETA_MAX="${BETA_MAX:-0.7}"
K_RSA="${K_RSA:-24}"
M_RSA="${M_RSA:-6}"
TRIPLET_CAP="${TRIPLET_CAP:-12976}"
RSA_STEPS="${RSA_STEPS:-106}"

# ---- Optimizer / training config -------------------------------------------
NUM_EPOCHS="${NUM_EPOCHS:-50}"
LR="${LR:-1e-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.1}"
SEED="${SEED:-42}"

# ---- Video preprocessing (V-JEPA 2.1 ViT-B pretrain spec) ------------------
# Pretrain: 16f @ 256² @ 4 fps. Cooldown: 64f @ 256² @ 4 fps.
N_FRAMES="${N_FRAMES:-16}"
CROP_SIZE="${CROP_SIZE:-256}"
TARGET_FPS="${TARGET_FPS:-4.0}"

# ---- MPNet supervision config ----------------------------------------------
MPNET_MODEL="${MPNET_MODEL:-sentence-transformers/paraphrase-multilingual-mpnet-base-v2}"
MPNET_CAPTION_AGG="${MPNET_CAPTION_AGG:-concat}"
MPNET_MAX_SEQ_LENGTH="${MPNET_MAX_SEQ_LENGTH:-128}"
MPNET_N_TRIPLETS="${MPNET_N_TRIPLETS:-${TRIPLET_CAP}}"
MPNET_SEED="${MPNET_SEED:-42}"

# Loss-mode validation + branch selection
case "$LOSS_MODE" in
    hybrid|triplet_only|rsa_only) ;;
    *) echo "ERROR: LOSS_MODE must be hybrid|triplet_only|rsa_only (got: $LOSS_MODE)"; exit 1 ;;
esac

# rsa-only: don't synthesize triplets (no triplet branch). triplet-only: don't
# build MPNet RSM (no RSA branch). hybrid: both.
RSA_TARGET_FLAG=""
TRIPLET_SOURCE_FLAG=""
if [ "$LOSS_MODE" = "rsa_only" ] || [ "$LOSS_MODE" = "hybrid" ]; then
    RSA_TARGET_FLAG="--rsa_target mpnet"
fi
if [ "$LOSS_MODE" = "triplet_only" ] || [ "$LOSS_MODE" = "hybrid" ]; then
    TRIPLET_SOURCE_FLAG="--triplet_source mpnet"
fi

# Constraint caps: only forward when meaningful for the loss mode
TRIPLET_CAP_FLAG=""
if [ "$LOSS_MODE" != "rsa_only" ]; then
    TRIPLET_CAP_FLAG="--triplet_constraints_per_epoch ${TRIPLET_CAP}"
fi
RSA_STEPS_FLAG=""
if [ "$LOSS_MODE" != "triplet_only" ]; then
    RSA_STEPS_FLAG="--rsa_steps_per_epoch ${RSA_STEPS}"
fi

# ---- Sanity ----------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if [ ! -f "${PROJECT_DIR}/finetuning/lang_supervision.py" ]; then
    echo "ERROR: lang_supervision.py missing — required for MPNet supervision"; exit 1
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Build command ----------------------------------------------------------
CMD="\$CONDA_PREFIX/bin/python ${RUNNER} \
    --model ${MODEL} \
    --readout ${READOUT} \
    --probe_init ${PROBE_INIT} \
    --num_epochs ${NUM_EPOCHS} \
    --lr ${LR} \
    --batch_size ${BATCH_SIZE} \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    --alpha ${ALPHA} \
    --beta0 ${BETA0} \
    --beta_max ${BETA_MAX} \
    --k_rsa ${K_RSA} \
    --m_rsa ${M_RSA} \
    --loss_mode ${LOSS_MODE} \
    --seed ${SEED} \
    ${TRIPLET_CAP_FLAG} \
    ${RSA_STEPS_FLAG} \
    ${RSA_TARGET_FLAG} \
    ${TRIPLET_SOURCE_FLAG} \
    --mpnet_model_name ${MPNET_MODEL} \
    --mpnet_caption_agg ${MPNET_CAPTION_AGG} \
    --mpnet_max_seq_length ${MPNET_MAX_SEQ_LENGTH} \
    --mpnet_n_triplets ${MPNET_N_TRIPLETS} \
    --mpnet_seed ${MPNET_SEED} \
    --n_frames ${N_FRAMES} \
    --crop_size ${CROP_SIZE} \
    --target_fps ${TARGET_FPS} \
    ${DATA_DIR_FLAG}"

WRAP="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
      && conda activate ${CONDA_ENV} \
      && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
      && nvidia-smi -L \
      && cd ${PROJECT_DIR} \
      && ${CMD}"

# ---- Banner -----------------------------------------------------------------
echo
echo "============ MPNet hybrid finetune ============="
echo "Project dir   : $PROJECT_DIR"
echo "Runner        : $RUNNER"
echo "Backbone      : $MODEL  (readout=$READOUT, probe_init=$PROBE_INIT)"
echo "Loss mode     : $LOSS_MODE   α=$ALPHA β=[$BETA0,$BETA_MAX]   K=$K_RSA M=$M_RSA"
echo "Caps          : tcap=${TRIPLET_CAP:-none}   rstep=${RSA_STEPS:-none}"
echo "Train sched   : epochs=$NUM_EPOCHS  lr=$LR  bs=$BATCH_SIZE  seed=$SEED"
echo "LoRA          : r=$LORA_R  α=$LORA_ALPHA  dropout=$LORA_DROPOUT"
echo "Preprocess    : ${N_FRAMES}f @ ${CROP_SIZE}² @ ${TARGET_FPS}fps"
echo "MPNet model   : $MPNET_MODEL"
echo "MPNet config  : agg=$MPNET_CAPTION_AGG  max_len=$MPNET_MAX_SEQ_LENGTH  "
echo "                n_triplets=$MPNET_N_TRIPLETS  seed=$MPNET_SEED"
echo "Slurm         : partition=$PARTITION  account=$ACCOUNT  gpus=$GPUS"
echo "                cpus=$CPUS_PER_TASK  mem=$MEM  time=$TIME"
echo "Job name      : $JOB_NAME"
echo "Dry run       : ${DRY_RUN:-0}"
echo "================================================"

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
echo "Monitor: squeue -u \$USER -o '%.10i %.40j %.2t %.10M %.10l %P %R'"
echo "Logs:    ${PROJECT_DIR}/logs/${JOB_NAME}_*.{out,err}"
echo "Output:  \$DATA_DIR/interim/VideoSimilarityFinetuning/model-<tag>_mpnet*/best_model.pt"
