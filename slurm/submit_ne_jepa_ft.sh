#!/bin/bash
# Submit fMRI neural-encoding evaluation of a finetuned V-JEPA checkpoint.
#
# Wraps `evaluation/test_rsa_vjepa.py --neural_encoding`, which loads a
# `best_model.pt` produced by `finetune_vjepa_similarity.py`, runs DeepJuice's
# FeatureExtractor across all intermediate layers + the trained 128-d head,
# and writes per-voxel ridge encoding scores via
# `src.neural_alignment.get_video_benchmarking_results`.
#
# Output:
#   $DATA_DIR/results/neural_encoding/model-<MODEL>_<READOUT>_<PROBE_INIT>[_<ABLATION>].parquet
#
# Required env vars:
#   MODEL       e.g. vjepa2-vitl-k710 (must match the finetuning --model tag)
#   CHECKPOINT  /abs/path/to/best_model.pt
#   READOUT     attn_probe | linear_dense | hier_concat
#
# Optional env vars:
#   PROBE_INIT       scratch | ssv2 | diving48 | ek100 | k400  (default: scratch)
#   FMRI_DATA_DIR    Path to SIfMRI_modeling/data
#                    (default: /home/$USER/scratch4-lisik3/$USER/SIfMRI_modeling/data)
#   SIFMRI_REPO      Path to SIfMRI_modeling repo root, prepended to PYTHONPATH
#                    so `from src.mri import Benchmark` and
#                    `from src import neural_alignment` resolve.
#                    (default: $HOME/code/SIfMRI_modeling)
#   NE_BATCH_SIZE    Encoder forward batch size (default: 8)
#   NE_SKIP_RSA      1 to skip the FT-RSA passes and run only neural encoding
#                    (default: 1 -- this script is dedicated to NE)
#   ABLATION_TAG     e.g. triplet_only | rsa_only | hybrid_t12240_r106
#                    Forwarded to --ablation_tag; appended to the parquet
#                    filename and stored as a column.
#   MEMORY_LIMIT     FeatureExtractor --memory_limit (default: 25GB)
#   NE_TIME / NE_MEM sbatch --time / --mem (defaults: 04:00:00 / 160G)
#   PARTITION        sbatch --partition (default: ica100)
#   ACCOUNT          sbatch --account   (default: lisik3_gpu)
#   CONDA_ENV        conda env to activate (default: sifmri)
#   PROJECT_DIR      similarity-judgments-finetuning checkout
#                    (default: $HOME/code/similarity-judgments-finetuning)
#   DATA_DIR         data root (default: $PROJECT_DIR/data)
#
# Example:
#   MODEL=vjepa2-vitl-k710 \
#   CHECKPOINT=$DATA_DIR/interim/VideoSimilarityFinetuning/model-vjepa2-vitl-k710_linear_dense_scratch_joint/best_model.pt \
#   READOUT=linear_dense \
#   bash slurm/submit_ne_jepa_ft.sh

set -e

# ---- Required ---------------------------------------------------------------
: "${MODEL:?MODEL is required (e.g. vjepa2-vitl-k710)}"
: "${CHECKPOINT:?CHECKPOINT is required (path to best_model.pt)}"
: "${READOUT:?READOUT is required (attn_probe|linear_dense|hier_concat)}"

case "$READOUT" in
    attn_probe|linear_dense|hier_concat) ;;
    *) echo "ERROR: READOUT must be attn_probe|linear_dense|hier_concat (got: $READOUT)"; exit 1 ;;
esac

# ---- Defaults ---------------------------------------------------------------
PROBE_INIT="${PROBE_INIT:-scratch}"
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
SIFMRI_REPO="${SIFMRI_REPO:-${HOME}/code/SIfMRI_modeling}"
RUNNER="${PROJECT_DIR}/evaluation/test_rsa_vjepa.py"

PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

DATA_DIR_DEFAULT="${PROJECT_DIR}/data"
DATA_DIR="${DATA_DIR:-${DATA_DIR_DEFAULT}}"
RAW_DIR="${RAW_DIR:-${DATA_DIR}/similarity-judgements/raw}"
INTERIM_DIR="${INTERIM_DIR:-${DATA_DIR}/similarity-judgements/interim}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-${DATA_DIR}/similarity-judgements/checkpoints}"

FMRI_DATA_DIR="${FMRI_DATA_DIR:-/home/${USER}/scratch4-lisik3/${USER}/SIfMRI_modeling/data}"

NE_BATCH_SIZE="${NE_BATCH_SIZE:-8}"
NE_SKIP_RSA="${NE_SKIP_RSA:-1}"
MEMORY_LIMIT="${MEMORY_LIMIT:-25GB}"
NE_TIME="${NE_TIME:-04:00:00}"
NE_MEM="${NE_MEM:-160G}"

ABLATION_FLAG=""
if [ -n "${ABLATION_TAG:-}" ]; then
    ABLATION_FLAG="--ablation_tag ${ABLATION_TAG}"
fi

NE_SKIP_FLAG=""
if [ "$NE_SKIP_RSA" = "1" ]; then
    NE_SKIP_FLAG="--ne_skip_rsa"
fi

# ---- Sanity ----------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"
    exit 1
fi
if [ ! -d "$SIFMRI_REPO/src" ]; then
    echo "WARNING: $SIFMRI_REPO/src not found on submit host. Set SIFMRI_REPO"
    echo "         to the SIfMRI_modeling repo root if neural_alignment imports fail."
fi
if [ ! -f "$CHECKPOINT" ] && [ ! -L "$CHECKPOINT" ]; then
    echo "WARNING: CHECKPOINT not readable on submit host: $CHECKPOINT"
    echo "         (OK if the path only resolves on compute nodes.)"
fi

# ---- Job name ---------------------------------------------------------------
NE_TAG="${MODEL}_${READOUT}_${PROBE_INIT}"
if [ -n "${ABLATION_TAG:-}" ]; then
    NE_TAG="${NE_TAG}_${ABLATION_TAG}"
fi
JOB="jepa-ne-ft-${NE_TAG}"

mkdir -p "${PROJECT_DIR}/logs"

echo "Submitting $JOB"
echo "  partition=$PARTITION  time=$NE_TIME  mem=$NE_MEM  env=$CONDA_ENV"
echo "  checkpoint:    $CHECKPOINT"
echo "  fmri_data_dir: $FMRI_DATA_DIR"
echo "  sifmri_repo:   $SIFMRI_REPO  (prepended to PYTHONPATH)"
echo "  output:        ${DATA_DIR}/results/neural_encoding/model-${NE_TAG}.parquet"

sbatch \
    --job-name="${JOB}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres=gpu:1 \
    --cpus-per-task=6 \
    --mem="${NE_MEM}" \
    --time="${NE_TIME}" \
    --output="${PROJECT_DIR}/logs/${JOB}_%j.out" \
    --error="${PROJECT_DIR}/logs/${JOB}_%j.err" \
    --chdir="${PROJECT_DIR}" \
    --export=ALL \
    --wrap="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
            && conda activate ${CONDA_ENV} \
            && cd ${PROJECT_DIR} \
            && export PYTHONPATH=${SIFMRI_REPO}:\${PYTHONPATH} \
            && python ${RUNNER} \
                --data_dir ${DATA_DIR} \
                --raw_dir ${RAW_DIR} \
                --interim_dir ${INTERIM_DIR} \
                --checkpoints_dir ${CHECKPOINTS_DIR} \
                --model_name ${MODEL} \
                --checkpoint ${CHECKPOINT} \
                --readout ${READOUT} \
                --probe_init ${PROBE_INIT} \
                --neural_encoding \
                --fmri_data_dir ${FMRI_DATA_DIR} \
                --ne_batch_size ${NE_BATCH_SIZE} \
                --memory_limit ${MEMORY_LIMIT} \
                ${NE_SKIP_FLAG} \
                ${ABLATION_FLAG}"

echo
echo "Submitted: $JOB"
echo "Monitor:   squeue -u \$USER -o '%.10i %.30j %.2t %.10M %R'"
echo "Logs:      ${PROJECT_DIR}/logs/${JOB}_<jobid>.{out,err}"
