#!/bin/bash
# Submit V-JEPA neural-encoding (fMRI ridge) jobs on Rockfish.
#
# Each sbatch job runs encoding/neural_encoding_vjepa.py for one --model_name.
# Output lands in $DATA_DIR/interim/VideoNeuralEncoding/model-<tag>.parquet
# (and -hier_concat.parquet for V-JEPA 2.1, -k400_probe.parquet for V-JEPA 1).
#
# Video preprocessing: 16 frames @ 256² @ 4 fps  (V-JEPA 2.1 pretrain spec,
# matching test_rsa_vjepa.py and finetune_vjepa_similarity.py).
#
# Target layout on Rockfish:
#   $HOME/code/similarity-judgments-finetuning/
#     ├── encoding/neural_encoding_vjepa.py    (runner)
#     ├── slurm/submit_jepa_neural_encoding.sh     (THIS FILE)
#     └── data/                                    (videos + benchmark CSVs)
#
# Usage:
#   # Single model, defaults to vjepa2.1-vitb-dist-384
#   bash slurm/submit_jepa_neural_encoding.sh
#
#   # Specific model
#   MODEL=vjepa2.1-vitl-dist-384 bash slurm/submit_jepa_neural_encoding.sh
#
#   # Sweep all V-JEPA variants (one job per model)
#   SWEEP=1 bash slurm/submit_jepa_neural_encoding.sh
#
#   # Force re-extract (overwrite cached features)
#   OVERWRITE=1 MODEL=vjepa2.1-vitb-dist-384 bash slurm/submit_jepa_neural_encoding.sh
#
#   # Override partition / data dir
#   PARTITION=ica100 DATA_DIR=/path/to/data bash slurm/submit_jepa_neural_encoding.sh
#
#   # Dry-run (preview the sbatch command without submitting)
#   DRY_RUN=1 bash slurm/submit_jepa_neural_encoding.sh

set -e

# ---- Resources per model (TIME / MEM tuned for FeatureExtractor + ridge CV) -
# Format: "MODEL_NAME  TIME  MEM"
# batch_size is set inside the runner per MODEL_REGISTRY (ViT-B=16, ViT-L=8,
# ViT-g=4, V-JEPA1 ViT-L=16). Per-GPU share on ica100 (64-core, 256GB RAM,
# 4× A100): 16 CPUs, 64GB.
MODELS_DEFAULT=(
    "vjepa2.1-vitb-dist-384   06:00:00   64G"
    # "vjepa2.1-vitl-dist-384   10:00:00   96G"
    # "vjepa2-vitl-k710         08:00:00   96G"
    # "vjepa2-ac-vitg           16:00:00   128G"   # 1B params
    # "vjepa1-vitl-k400         06:00:00   64G"
    # "vjepa1-vitl-k400probe    06:00:00   64G"
)

# ---- Project / paths ---------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/encoding/neural_encoding_vjepa.py"

PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"

# Default to ViT-B if MODEL unset and SWEEP not requested
MODEL="${MODEL:-vjepa2.1-vitb-dist-384}"
SWEEP="${SWEEP:-0}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"

# ---- Determine which model(s) to submit -------------------------------------
SELECTED=()
if [ "$SWEEP" = "1" ]; then
    SELECTED=("${MODELS_DEFAULT[@]}")
else
    FOUND=""
    for entry in "${MODELS_DEFAULT[@]}"; do
        name=$(echo "$entry" | awk '{print $1}')
        if [ "$name" = "$MODEL" ]; then
            SELECTED+=("$entry")
            FOUND=1
            break
        fi
    done
    if [ -z "$FOUND" ]; then
        echo "Unknown model: $MODEL"
        echo "Available:"
        for entry in "${MODELS_DEFAULT[@]}"; do
            echo "  $(echo "$entry" | awk '{print $1}')"
        done
        exit 1
    fi
fi

# ---- Sanity ------------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if [ ! -d "$DATA_DIR" ] && [ "$DRY_RUN" != "1" ]; then
    echo "WARNING: $DATA_DIR not found on submit host (OK if mounted only on compute nodes)"
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Banner ------------------------------------------------------------------
echo
echo "============ V-JEPA neural encoding (16f @ 256² @ 4fps) ============"
echo "Project dir : $PROJECT_DIR"
echo "Runner      : $RUNNER"
echo "Partition   : $PARTITION"
echo "Account     : $ACCOUNT"
echo "Conda env   : $CONDA_ENV"
echo "Data dir    : $DATA_DIR"
echo "Models      : ${#SELECTED[@]}"
echo "Overwrite   : $OVERWRITE"
echo "Dry run     : $DRY_RUN"
echo "==================================================================="

# ---- Submit ------------------------------------------------------------------
for entry in "${SELECTED[@]}"; do
    NAME=$(echo "$entry"  | awk '{print $1}')
    TIME=$(echo "$entry"  | awk '{print $2}')
    MEM=$(echo "$entry"   | awk '{print $3}')

    JOB="jne-${NAME}"
    OVERWRITE_FLAG=""
    [ "$OVERWRITE" = "1" ] && OVERWRITE_FLAG="--overwrite"

    # CPUs/task: per-GPU share on ica100 = 16 (64-core / 4-GPU). On a100 (48-core)
    # the per-GPU share is 12. We use 12 for safety (works on both partitions).
    CPUS_PER_TASK=12

    echo
    echo "-- $JOB  (time=$TIME mem=$MEM)"

    if [ "$DRY_RUN" = "1" ]; then
        echo "   would run: python $RUNNER --model_name $NAME $OVERWRITE_FLAG"
        continue
    fi

    sbatch \
        --job-name="${JOB}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres=gpu:1 \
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
                && nvidia-smi -L \
                && cd ${PROJECT_DIR} \
                && \$CONDA_PREFIX/bin/python ${RUNNER} \
                    --model_name ${NAME} \
                    --data_dir ${DATA_DIR} \
                    ${OVERWRITE_FLAG}"
done

echo
echo "Monitor: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %R'"
echo "Logs:    ${PROJECT_DIR}/logs/jne-*.{out,err}"
echo "Outputs: ${DATA_DIR}/interim/VideoNeuralEncoding/model-<tag>.parquet"
echo "         ${DATA_DIR}/interim/VideoNeuralEncoding/model-<tag>-hier_concat.parquet  (2.1)"
