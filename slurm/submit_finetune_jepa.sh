#!/bin/bash
# Submit V-JEPA similarity finetuning jobs on Rockfish.
#
# Target layout on Rockfish:
#   $HOME/code/similarity-judgments-finetuning/
#     ├── finetuning/finetune_vjepa_similarity.py   (runner)
#     ├── slurm/submit_finetune_jepa.sh         (THIS FILE)
#     └── data/                                 (raw videos, triplets, RSMs)
#
# Each sbatch job runs one (model, readout, probe_init) configuration.
# Outputs land in $DATA_DIR/interim/VideoSimilarityFinetuning/model-<tag>/best_model.pt
#
# Usage:
#   # Full default sweep (~14 experiments)
#   bash slurm/submit_finetune_jepa.sh
#
#   # Only V-JEPA 2 ViT-L probes (frozen-probe regime):
#   MODELS="vjepa2-vitl-k710" bash slurm/submit_finetune_jepa.sh
#
#   # Only linear_dense readout across all models:
#   READOUTS="linear_dense" bash slurm/submit_finetune_jepa.sh
#
#   # Include V-JEPA 2.1 ViT-L with cross-model probe transfer:
#   WITH_CROSS_MODEL=1 bash slurm/submit_finetune_jepa.sh
#
#   # Partition / account overrides
#   PARTITION=a100 ACCOUNT=lisik3_gpu bash slurm/submit_finetune_jepa.sh
#
#   # Override conda env (default: deepjuice)
#   CONDA_ENV=deepjuice_video bash slurm/submit_finetune_jepa.sh
#
#   # Preview the submission plan without submitting:
#   DRY_RUN=1 bash slurm/submit_finetune_jepa.sh
#
#   # ----- Loss-mode ablations (forwarded to the runner) -----
#   # Train with triplet loss only (alpha=1, beta=0, RSA branch skipped):
#   LOSS_MODE=triplet_only bash slurm/submit_finetune_jepa.sh
#
#   # Train with RSA loss only (alpha=0, beta=1, triplet forward skipped):
#   LOSS_MODE=rsa_only bash slurm/submit_finetune_jepa.sh
#
#   # Cap constraints per epoch for fair-budget comparisons:
#   #   triplet cap  -> max (a,p,n) examples seen / epoch (hybrid + triplet_only)
#   #   rsa step cap -> number of RSA gradient steps    / epoch (hybrid + rsa_only)
#   LOSS_MODE=triplet_only TRIPLET_CAP=5000 bash slurm/submit_finetune_jepa.sh
#   LOSS_MODE=rsa_only     RSA_STEPS=20    bash slurm/submit_finetune_jepa.sh
#   LOSS_MODE=hybrid TRIPLET_CAP=5000 RSA_STEPS=20 bash slurm/submit_finetune_jepa.sh
#
#   # ----- Frozen-backbone ablation (linear-readout-of-pretrained-features) -----
#   # Disables LoRA entirely and freezes the encoder. Only the readout
#   # (probe / linear_dense / hier_concat) and the 128-d projection head train.
#   # Used to test whether V-JEPA pretraining already linearly contains social
#   # structure (high R²) vs. whether late-layer LoRA reorganization is what
#   # surfaces it (low R²).
#   FREEZE_BACKBONE=1 bash slurm/submit_finetune_jepa.sh
#   FREEZE_BACKBONE=1 LOSS_MODE=hybrid TRIPLET_CAP=12240 RSA_STEPS=106 \
#     bash slurm/submit_finetune_jepa.sh

set -e

# ---- Sweep matrix ------------------------------------------------------------
# Format per line: "MODEL  READOUT  PROBE_INIT  TIME  MEM"
# TIME/MEM are per-job sbatch requests.
#
# The default sweep covers:
#   * V-JEPA 1 ViT-L + K400 probe (native, frozen)
#   * V-JEPA 2 ViT-L × {ssv2, diving48, ek100} probes (native, frozen)
#   * V-JEPA 2 ViT-L + linear_dense  (no probe)
#   * V-JEPA 2.1 ViT-B × {scratch attn_probe, linear_dense, hier_concat}
#   * V-JEPA 2.1 ViT-L × {linear_dense, hier_concat}
# Cross-model probe transfer (V-JEPA 2 probes on V-JEPA 2.1 ViT-L) is guarded
# behind WITH_CROSS_MODEL=1.
SWEEP_DEFAULT=(
  # V-JEPA 1 ViT-L + native K400 probe
#   "vjepa1-vitl-k400        attn_probe    k400        12:00:00  160G"

  # V-JEPA 2 ViT-L + native probes (all three Meta released)
#   "vjepa2-vitl-k710        attn_probe    ssv2        12:00:00  160G"
#   "vjepa2-vitl-k710        attn_probe    diving48    12:00:00  160G"
#   "vjepa2-vitl-k710        attn_probe    ek100       12:00:00  160G"

  # V-JEPA 2 ViT-L without a probe (linear-dense readout)
   "vjepa2-vitl-k710        linear_dense  scratch     10:00:00  160G"

  # V-JEPA 2.1 ViT-B (no probes released -> scratch, linear_dense, hier_concat)
#   "vjepa2.1-vitb-dist      attn_probe    scratch     06:00:00  128G"
#   "vjepa2.1-vitb-dist      linear_dense  scratch     6:00:00  70G"
#   "vjepa2.1-vitb-dist      hier_concat   scratch     06:00:00  128G"

  # V-JEPA 2.1 ViT-L (no probes released -> linear_dense + hier_concat)
#   "vjepa2.1-vitl-dist      linear_dense  scratch     12:00:00  160G"
#   "vjepa2.1-vitl-dist      hier_concat   scratch     12:00:00  160G"
)

# Cross-model transfer: V-JEPA 2's ViT-L probes applied to V-JEPA 2.1 ViT-L.
# Same embed_dim (1024) but different feature distribution. Opt-in.
SWEEP_CROSS_MODEL=(
#   "vjepa2.1-vitl-dist      attn_probe    ssv2        12:00:00  160G"
#   "vjepa2.1-vitl-dist      attn_probe    diving48    12:00:00  160G"
#   "vjepa2.1-vitl-dist      attn_probe    ek100       12:00:00  160G"
)

if [ "${WITH_CROSS_MODEL:-0}" = "1" ]; then
    SWEEP_DEFAULT+=("${SWEEP_CROSS_MODEL[@]}")
fi

# ---- Env / paths -------------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/finetuning/finetune_vjepa_similarity.py"

PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

# Number of GPUs per job (1 = plain python, >=2 = torchrun DDP on one node).
# For ViT-L/g runs, GPUS=2 roughly halves wall-clock. Usage:
#   GPUS=2 bash slurm/submit_finetune_jepa.sh
GPUS="${GPUS:-1}"
if ! [[ "$GPUS" =~ ^[1-8]$ ]]; then
    echo "ERROR: GPUS must be in [1, 8] (got: $GPUS)"
    exit 1
fi

# Optional batch size override (per-rank for DDP). If unset, the runner uses
# each model's default from MODEL_REGISTRY (ViT-B=16, ViT-L=8, ViT-g=2).
# L40s has less memory than H100 -- use BATCH_SIZE=4 for ViT-L on L40s 2xGPU.
BATCH_SIZE_FLAG=""
if [ -n "${BATCH_SIZE:-}" ]; then
    if ! [[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: BATCH_SIZE must be a positive integer (got: $BATCH_SIZE)"
        exit 1
    fi
    BATCH_SIZE_FLAG="--batch_size ${BATCH_SIZE}"
fi

DATA_DIR_FLAG=""
if [ -n "${DATA_DIR:-}" ]; then
    DATA_DIR_FLAG="--data_dir ${DATA_DIR}"
fi

# ---- Loss-mode ablation flags ------------------------------------------------
# LOSS_MODE     in {hybrid, triplet_only, rsa_only}; default hybrid (= no flag)
# TRIPLET_CAP   int; if set, forwards as --triplet_constraints_per_epoch
# RSA_STEPS     int; if set, forwards as --rsa_steps_per_epoch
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

# FREEZE_BACKBONE: 1|true -> --freeze_backbone (disables LoRA, freezes encoder)
FREEZE_BACKBONE_FLAG=""
if [ -n "${FREEZE_BACKBONE:-}" ]; then
    case "$FREEZE_BACKBONE" in
        1|true|TRUE|yes|YES) FREEZE_BACKBONE_FLAG="--freeze_backbone" ;;
        0|false|FALSE|no|NO) ;;
        *) echo "ERROR: FREEZE_BACKBONE must be 1|0|true|false (got: $FREEZE_BACKBONE)"; exit 1 ;;
    esac
fi

# ---- Sanity checks ----------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"
    echo "       expected ${PROJECT_DIR}/finetuning/finetune_vjepa_similarity.py"
    exit 1
fi

# ---- CLI filters -------------------------------------------------------------
# Accept env filters:
#   MODELS="vjepa2-vitl-k710 vjepa1-vitl-k400"  (space-separated)
#   READOUTS="attn_probe"
#   PROBES="ssv2 k400"
MODELS_FILTER="${MODELS:-}"
READOUTS_FILTER="${READOUTS:-}"
PROBES_FILTER="${PROBES:-}"

is_in_list() {
    local needle="$1"; shift
    for item in "$@"; do
        [ "$item" = "$needle" ] && return 0
    done
    return 1
}

SELECTED=()
for entry in "${SWEEP_DEFAULT[@]}"; do
    name=$(echo "$entry" | awk '{print $1}')
    readout=$(echo "$entry" | awk '{print $2}')
    probe=$(echo "$entry" | awk '{print $3}')

    if [ -n "$MODELS_FILTER" ] && ! is_in_list "$name" $MODELS_FILTER; then continue; fi
    if [ -n "$READOUTS_FILTER" ] && ! is_in_list "$readout" $READOUTS_FILTER; then continue; fi
    if [ -n "$PROBES_FILTER" ] && ! is_in_list "$probe" $PROBES_FILTER; then continue; fi

    SELECTED+=("$entry")
done

if [ ${#SELECTED[@]} -eq 0 ]; then
    echo "No jobs match the filter. Current matrix:"
    for entry in "${SWEEP_DEFAULT[@]}"; do
        echo "  $(echo "$entry" | awk '{print $1, $2, $3}')"
    done
    exit 0
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Submit -----------------------------------------------------------------
echo
echo "================ FINETUNE SWEEP =============="
echo "Project dir : $PROJECT_DIR"
echo "Runner      : $RUNNER"
echo "Partition   : $PARTITION"
echo "Account     : $ACCOUNT"
echo "Conda env   : $CONDA_ENV"
echo "GPUs/job    : $GPUS"
echo "Batch size  : ${BATCH_SIZE:-per-model default}"
echo "Loss mode   : ${LOSS_MODE:-hybrid}    (TRIPLET_CAP=${TRIPLET_CAP:-none}  RSA_STEPS=${RSA_STEPS:-none})"
echo "Freeze backbone : ${FREEZE_BACKBONE:-0}"
echo "Jobs        : ${#SELECTED[@]}"
echo "Dry run     : ${DRY_RUN:-0}"
echo "=============================================="

for entry in "${SELECTED[@]}"; do
    NAME=$(echo "$entry"    | awk '{print $1}')
    READOUT=$(echo "$entry" | awk '{print $2}')
    PROBE=$(echo "$entry"   | awk '{print $3}')
    TIME=$(echo "$entry"    | awk '{print $4}')
    MEM=$(echo "$entry"     | awk '{print $5}')

    # Regime tag: frozen if probe is pretrained, joint otherwise
    if [ "$READOUT" = "attn_probe" ] && [ "$PROBE" != "scratch" ]; then
        REGIME="frozen"
    else
        REGIME="joint"
    fi

    TAG="${NAME}_${READOUT}_${PROBE}_${REGIME}-${ABLATION_TAG}"
    JOB="jft-${TAG}-${ABLATION_TAG}"

    CMD="python ${RUNNER} \
        --model ${NAME} \
        --readout ${READOUT} \
        --probe_init ${PROBE} \
        ${DATA_DIR_FLAG} \
        ${BATCH_SIZE_FLAG} \
        ${LOSS_MODE_FLAG} \
        ${TRIPLET_CAP_FLAG} \
        ${RSA_STEPS_FLAG} \
        ${FREEZE_BACKBONE_FLAG}"

    echo
    echo "-- $JOB  (time=$TIME mem=$MEM)"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "   would run: $CMD"
        continue
    fi

    CPUS_PER_TASK=$(( 4 * GPUS ))
    # Use \$CONDA_PREFIX/bin/python (set after `conda activate`) to pin both
    # the launcher and the worker Python to the activated env. Avoids
    # ~/.local/bin/torchrun shadowing with a different (system) Python.
    if [ "$GPUS" -gt 1 ]; then
        LAUNCH_PYTHON='$CONDA_PREFIX/bin/python'
        LAUNCH="${LAUNCH_PYTHON} -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=${GPUS} ${RUNNER}"
        DDP_CMD="$(echo "$CMD" | sed "s|python ${RUNNER}|${LAUNCH}|")"
    else
        # Even for single-GPU, explicitly use the conda-env Python
        DDP_CMD="$(echo "$CMD" | sed 's|python |$CONDA_PREFIX/bin/python |')"
    fi

    sbatch \
        --job-name="${JOB}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres="gpu:${GPUS}" \
        --ntasks=1 \
        --cpus-per-task=12 \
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
echo "Monitor with: squeue -u \$USER -o '%.10i %.40j %.2t %.10M %R'"
echo "Logs in:      ${PROJECT_DIR}/logs/jft-*.{out,err}"
echo "Outputs in:   \$DATA_DIR/interim/VideoSimilarityFinetuning/model-<tag>/best_model.pt"
