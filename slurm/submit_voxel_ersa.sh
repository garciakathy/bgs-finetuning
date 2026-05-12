#!/bin/bash
# Submit voxel-encoding RSA (eRSA) for V-JEPA — baseline or finetuned.
#
# Wraps `encoding/voxel_ersa.py`: ridge encoder per (subject, ROI) on
# 200-train SIfMRI stimuli, RSMs of predicted vs. true voxel patterns on
# the held-out 50, Spearman + 5000-permutation p-value.
#
# Required env vars:
#   MODE          pretrained | finetuned
#   MODEL         pretrained: e.g. vjepa2.1-vitb-dist-384
#                 finetuned : e.g. vjepa2.1-vitb-dist
#   TARGET_LAYER  FeatureExtractor layer UID (e.g. LayerNorm-5-35)
#
# Required when MODE=finetuned:
#   CHECKPOINT    abs path to best_model.pt
#   READOUT       attn_probe | linear_dense | hier_concat
#
# Optional env vars:
#   EXTRA            (pretrained-only) hier_concat|k400_probe|attn_*|linear_dense
#   PROBE_INIT       (finetuned)  default: scratch
#   ABLATION_TAG     (finetuned)  appended to tag/filename
#   STRIP_HEAD       (finetuned)  1 to bypass readout + 128-d head
#   NUM_PERMUTATIONS default: 5000  (set 0 for fast smoke run)
#   SUBJECTS         space-separated (default: "1 2 3 4")
#   ROIS             space-separated (default: "EVC EBA LOC MT pSTS face-pSTS aSTS FFA PPA")
#   SEED             default: 0
#   BATCH_SIZE       (override registry default)
#   MEMORY_LIMIT     FeatureExtractor cap (default: 25GB)
#   OUT_CSV          default: $DATA_DIR/results/neural_encoding/ersa_<TAG>.csv
#   FMRI_DATA_DIR    default: /home/$USER/scr4_lisik3/$USER/SIfMRI_modeling/data
#   SIFMRI_REPO      prepended to PYTHONPATH (default: $HOME/code/SIfMRI_modeling)
#   PROJECT_DIR      default: $HOME/code/similarity-judgments-finetuning
#   DATA_DIR         default: $PROJECT_DIR/data
#   PARTITION        default: ica100
#   ACCOUNT          default: lisik3_gpu
#   CONDA_ENV        default: sifmri
#   ERSA_TIME        sbatch --time (default: 04:00:00)
#   ERSA_MEM         sbatch --mem  (default: 160G)
#
# Examples:
#   # Baseline V-JEPA 2.1 ViT-B + linear_dense readout
#   MODE=pretrained MODEL=vjepa2.1-vitb-dist-384 \
#   EXTRA=linear_dense TARGET_LAYER=LayerNorm-5-35 \
#   bash slurm/submit_voxel_ersa.sh
#
#   # Finetuned (joint) checkpoint
#   MODE=finetuned MODEL=vjepa2.1-vitb-dist \
#   CHECKPOINT=$DATA_DIR/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt \
#   READOUT=linear_dense TARGET_LAYER=LayerNorm-2-3 \
#   bash slurm/submit_voxel_ersa.sh

set -e

# ---- Required ---------------------------------------------------------------
: "${MODE:?MODE is required (pretrained|finetuned)}"
: "${MODEL:?MODEL is required}"
: "${TARGET_LAYER:?TARGET_LAYER is required (FeatureExtractor layer UID)}"

case "$MODE" in
    pretrained|finetuned) ;;
    *) echo "ERROR: MODE must be pretrained|finetuned (got: $MODE)"; exit 1 ;;
esac

if [ "$MODE" = "finetuned" ]; then
    : "${CHECKPOINT:?CHECKPOINT is required for MODE=finetuned}"
    : "${READOUT:?READOUT is required for MODE=finetuned}"
    case "$READOUT" in
        attn_probe|linear_dense|hier_concat) ;;
        *) echo "ERROR: READOUT must be attn_probe|linear_dense|hier_concat (got: $READOUT)"; exit 1 ;;
    esac
fi

# ---- Defaults ---------------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
SIFMRI_REPO="${SIFMRI_REPO:-${HOME}/code/SIfMRI_modeling}"
RUNNER="${PROJECT_DIR}/encoding/voxel_ersa.py"

PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
FMRI_DATA_DIR="${FMRI_DATA_DIR:-/home/${USER}/scr4_lisik3/${USER}/SIfMRI_modeling/data}"

PROBE_INIT="${PROBE_INIT:-scratch}"
NUM_PERMUTATIONS="${NUM_PERMUTATIONS:-5000}"
SEED="${SEED:-0}"
MEMORY_LIMIT="${MEMORY_LIMIT:-25GB}"
ERSA_TIME="${ERSA_TIME:-04:00:00}"
ERSA_MEM="${ERSA_MEM:-160G}"

# ---- Tag / output -----------------------------------------------------------
if [ "$MODE" = "pretrained" ]; then
    TAG="${MODEL}"
    if [ -n "${EXTRA:-}" ]; then TAG="${TAG}-${EXTRA}"; fi
else
    TAG="ft_${MODEL}_${READOUT}_${PROBE_INIT}"
    if [ -n "${ABLATION_TAG:-}" ]; then TAG="${TAG}_${ABLATION_TAG}"; fi
    if [ "${STRIP_HEAD:-0}" = "1" ]; then TAG="${TAG}_encoderonly"; fi
fi
OUT_CSV="${OUT_CSV:-${DATA_DIR}/results/neural_encoding/ersa_${TAG}.csv}"

# ---- Build CLI flags --------------------------------------------------------
EXTRA_FLAG=""
if [ "$MODE" = "pretrained" ] && [ -n "${EXTRA:-}" ]; then
    EXTRA_FLAG="--extra ${EXTRA}"
fi

FT_FLAGS=""
if [ "$MODE" = "finetuned" ]; then
    FT_FLAGS="--checkpoint ${CHECKPOINT} --readout ${READOUT} --probe_init ${PROBE_INIT}"
    if [ -n "${ABLATION_TAG:-}" ]; then
        FT_FLAGS="${FT_FLAGS} --ablation_tag ${ABLATION_TAG}"
    fi
    if [ "${STRIP_HEAD:-0}" = "1" ]; then
        FT_FLAGS="${FT_FLAGS} --strip_head"
    fi
fi

BATCH_FLAG=""
if [ -n "${BATCH_SIZE:-}" ]; then BATCH_FLAG="--batch_size ${BATCH_SIZE}"; fi

SUBJECTS="${SUBJECTS:-1 2 3 4}"
ROIS="${ROIS:-EVC EBA LOC MT pSTS face-pSTS aSTS FFA PPA}"

# ---- Sanity ----------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"
    exit 1
fi
if [ ! -d "$SIFMRI_REPO/src" ]; then
    echo "WARNING: $SIFMRI_REPO/src not found on submit host. Set SIFMRI_REPO"
    echo "         to the SIfMRI_modeling repo root if neural_alignment imports fail."
fi
if [ "$MODE" = "finetuned" ] && [ ! -f "$CHECKPOINT" ] && [ ! -L "$CHECKPOINT" ]; then
    echo "WARNING: CHECKPOINT not readable on submit host: $CHECKPOINT"
fi

JOB="ersa-${MODE}-${TAG}"
mkdir -p "${PROJECT_DIR}/logs"

echo "Submitting $JOB"
echo "  partition=$PARTITION  time=$ERSA_TIME  mem=$ERSA_MEM  env=$CONDA_ENV"
echo "  mode=$MODE  model=$MODEL  target_layer=$TARGET_LAYER"
[ -n "${EXTRA:-}" ]        && echo "  extra=$EXTRA"
[ "$MODE" = "finetuned" ]  && echo "  checkpoint=$CHECKPOINT readout=$READOUT probe_init=$PROBE_INIT"
[ -n "${ABLATION_TAG:-}" ] && echo "  ablation_tag=$ABLATION_TAG"
echo "  num_permutations=$NUM_PERMUTATIONS  fmri_data_dir=$FMRI_DATA_DIR"
echo "  output:        $OUT_CSV"

sbatch \
    --job-name="${JOB}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres=gpu:1 \
    --cpus-per-task=6 \
    --mem="${ERSA_MEM}" \
    --time="${ERSA_TIME}" \
    --output="${PROJECT_DIR}/logs/${JOB}_%j.out" \
    --error="${PROJECT_DIR}/logs/${JOB}_%j.err" \
    --chdir="${PROJECT_DIR}" \
    --export=ALL \
    --wrap="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
            && conda activate ${CONDA_ENV} \
            && cd ${PROJECT_DIR} \
            && export PYTHONPATH=${SIFMRI_REPO}:\${PYTHONPATH} \
            && python ${RUNNER} \
                --mode ${MODE} \
                --model_name ${MODEL} \
                --target_layer ${TARGET_LAYER} \
                ${EXTRA_FLAG} \
                ${FT_FLAGS} \
                --num_permutations ${NUM_PERMUTATIONS} \
                --subjects ${SUBJECTS} \
                --rois ${ROIS} \
                --seed ${SEED} \
                --sifmri_dir ${FMRI_DATA_DIR} \
                --data_dir ${DATA_DIR} \
                --memory_limit ${MEMORY_LIMIT} \
                ${BATCH_FLAG} \
                --out_csv ${OUT_CSV}"

echo
echo "Submitted: $JOB"
echo "Monitor:   squeue -u \$USER -o '%.10i %.30j %.2t %.10M %R'"
echo "Logs:      ${PROJECT_DIR}/logs/${JOB}_<jobid>.{out,err}"
