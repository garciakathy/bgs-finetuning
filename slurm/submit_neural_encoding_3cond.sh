#!/bin/bash
# Submit V-JEPA 2.1 ViT-B neural-encoding 3-condition sweep on Rockfish.
#
# Submits THREE jobs in one shot, each writing a parquet under
#   $DATA_DIR/interim/VideoNeuralEncoding/   (or  $DATA_DIR/results/neural_encoding/
#   for the FT runs, depending on which runner writes it):
#
#   1. Pretrained baseline       → vjepa2.1-vitb-dist-384.parquet
#                                  (per-layer ridge on the *raw* V-JEPA encoder;
#                                  no head exists for the baseline, so this IS
#                                  the encoder-mean-pool sweep)
#   2. Finetuned WITH head       → ..._linear_dense_scratch_<tag>.parquet
#                                  (full JEPATripletModel: backbone + LoRA +
#                                  linear_dense readout + 128-d projection;
#                                  FeatureExtractor sweeps all those layers)
#   3. Finetuned WITHOUT head    → ..._linear_dense_scratch_<tag>_encoderonly.parquet
#                                  (LoRA-adapted backbone only — head stripped;
#                                  apples-to-apples with #1 except the encoder
#                                  weights are LoRA-adapted)
#
# Comparing #1 vs. #3 isolates the LoRA adaptation effect. Comparing #2 vs. #3
# isolates the trained projection head's contribution.
#
# Preprocessing for ALL three: 16f @ 256² @ 4 fps (V-JEPA 2.1 pretrain spec).
# Batch size: 16 across the board.
#
# Required env:
#   CHECKPOINT  /abs/path/to/best_model.pt   (used for runs #2 and #3)
#
# Optional env:
#   ABLATION_TAG  e.g. hybrid_t12976_r106 (appended to FT output filenames)
#   READOUT       linear_dense (default)
#   PROBE_INIT    scratch (default)
#   PARTITION     ica100 (default)
#   DATA_DIR      $PROJECT_DIR/data (default)
#   FMRI_DATA_DIR $SIfMRI_modeling/data (default for the FT neural-encoding paths)
#   MODEL         vjepa2.1-vitb-dist (default; FT runner registry tag)
#   MODEL_REGISTRY_TAG vjepa2.1-vitb-dist-384 (default; pretrained runner tag)
#   N_FRAMES      auto-defaulted from MODEL (16 for V-JEPA 1/2/2.1)
#   TARGET_FPS    auto-defaulted from MODEL (2.0 for V-JEPA 1/2; 4.0 for V-JEPA 2.1)
#   CROP_SIZE     auto-defaulted from MODEL (224 for V-JEPA 1; 256 for V-JEPA 2/2.1)
#   OVERWRITE     1 to force re-extract on the pretrained baseline (#1)
#   DRY_RUN       1 to preview the sbatch commands without submitting
#
# Examples:
#   # V-JEPA 2.1 ViT-B distilled FT (defaults — 16f@256²@4fps):
#   CHECKPOINT=...  bash slurm/submit_neural_encoding_3cond.sh
#
#   # V-JEPA 2 ViT-L K710 FT (auto: 16f@256²@2fps):
#   MODEL=vjepa2-vitl-k710 MODEL_REGISTRY_TAG=vjepa2-vitl-k710 \
#       CHECKPOINT=... bash slurm/submit_neural_encoding_3cond.sh
#
#   # Force a specific spec regardless of MODEL:
#   N_FRAMES=64 TARGET_FPS=4.0 CHECKPOINT=... \
#       bash slurm/submit_neural_encoding_3cond.sh   # V-JEPA 2.1 cooldown spec
#
# Usage:
#   CHECKPOINT=$DATA_DIR/interim/VideoSimilarityFinetuning/\
#     model-vjepa2.1-vitb-dist_linear_dense_scratch_joint_tcap12976_rstep106/best_model.pt \
#     ABLATION_TAG=hybrid_t12976_r106 \
#     PARTITION=ica100 \
#     bash slurm/submit_neural_encoding_3cond.sh

set -e

# ---- Common config ---------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
# NOTE: As of 2026-05-03 fix, the FT runner hardcodes the SIfMRI paths to
# /home/kgarci18/scr4_lisik3/kgarci18/SIfMRI_modeling/data — this var is
# kept for log clarity but no longer determines where files are read from.
FMRI_DATA_DIR="${FMRI_DATA_DIR:-/home/kgarci18/scr4_lisik3/kgarci18/SIfMRI_modeling/data}"

PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

MODEL="${MODEL:-vjepa2.1-vitb-dist}"      # tag from finetune_vjepa_similarity.py registry
MODEL_REGISTRY_TAG="${MODEL_REGISTRY_TAG:-vjepa2.1-vitb-dist-384}"  # tag from neural_encoding_vjepa.py registry
READOUT="${READOUT:-linear_dense}"
PROBE_INIT="${PROBE_INIT:-scratch}"
ABLATION_TAG="${ABLATION_TAG:-}"
NE_BATCH_SIZE="${NE_BATCH_SIZE:-16}"

# ---- Preprocessing (auto-defaulted per MODEL, overridable via env) --------
# Each JEPA family has its own pretrain spec; matching it at inference time
# avoids feeding the model off-distribution clips. User-set env vars take
# precedence over the per-model defaults below.
case "$MODEL" in
    vjepa1-vitl-k400)        DEF_NF=16; DEF_FPS=2.0; DEF_CROP=224 ;;  # K400
    vjepa2-vitl-k710)        DEF_NF=16; DEF_FPS=2.0; DEF_CROP=256 ;;  # K710
    vjepa2-ac-vitg)          DEF_NF=16; DEF_FPS=2.0; DEF_CROP=256 ;;
    vjepa2.1-vitb-dist|vjepa2.1-vitl-dist)
                             DEF_NF=16; DEF_FPS=4.0; DEF_CROP=256 ;;  # 2.1 pretrain
    *)                       DEF_NF=16; DEF_FPS=4.0; DEF_CROP=256 ;;  # safe fallback
esac
N_FRAMES="${N_FRAMES:-${DEF_NF}}"
TARGET_FPS="${TARGET_FPS:-${DEF_FPS}}"
CROP_SIZE="${CROP_SIZE:-${DEF_CROP}}"

# Per-job sbatch resources (all 3 jobs run on 1× A100 with same shape)
TIME="${TIME:-08:00:00}"
# Bumped from 96G/12 → 128G/32 to fit the per-layer ridge CV step (held all
# block features in RAM simultaneously caused OOM at 64G on the pretrained run).
# CPUs scale at MaxMemPerCPU=4000.
MEM="${MEM:-128G}"
CPUS_PER_TASK="${CPUS_PER_TASK:-32}"

DRY_RUN="${DRY_RUN:-0}"
OVERWRITE="${OVERWRITE:-0}"

PRETRAINED_RUNNER="${PROJECT_DIR}/encoding/neural_encoding_vjepa.py"
FINETUNED_RUNNER="${PROJECT_DIR}/encoding/neural_encoding_vjepa_finetuned.py"

# ---- Sanity ----------------------------------------------------------------
if [ ! -f "$PRETRAINED_RUNNER" ]; then
    echo "ERROR: pretrained runner not found at $PRETRAINED_RUNNER"; exit 1
fi
if [ ! -f "$FINETUNED_RUNNER" ]; then
    echo "ERROR: finetuned runner not found at $FINETUNED_RUNNER"; exit 1
fi
if [ -z "${CHECKPOINT:-}" ]; then
    echo "ERROR: CHECKPOINT env var required (path to best_model.pt for runs #2 and #3)"
    exit 1
fi
if [ "$DRY_RUN" != "1" ] && [ ! -f "$CHECKPOINT" ]; then
    echo "WARNING: CHECKPOINT does not exist on submit host: $CHECKPOINT"
    echo "         (OK if path resolves only on compute nodes)"
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Banner ----------------------------------------------------------------
echo
echo "============ V-JEPA 2.1 ViT-B Neural Encoding — 3-condition sweep ============"
echo "Project dir        : $PROJECT_DIR"
echo "Data dir           : $DATA_DIR"
echo "fMRI data dir      : $FMRI_DATA_DIR"
echo "Partition          : $PARTITION"
echo "Conda env          : $CONDA_ENV"
echo "Time / Mem / CPUs  : $TIME / $MEM / $CPUS_PER_TASK"
echo "Batch size         : $NE_BATCH_SIZE"
echo "Preprocessing      : ${N_FRAMES}f @ ${CROP_SIZE}² @ ${TARGET_FPS} fps  (model='$MODEL')"
echo "Checkpoint         : $CHECKPOINT"
echo "Readout / probe    : $READOUT / $PROBE_INIT"
echo "Ablation tag       : ${ABLATION_TAG:-<none>}"
echo "Overwrite (cond 1) : $OVERWRITE"
echo "Dry run            : $DRY_RUN"
echo "==============================================================================="

# ---- Helper to submit one job ----------------------------------------------
_submit() {
    local label="$1"
    local job_name="$2"
    local cmd="$3"

    echo
    echo "-- $label  ($job_name)"
    if [ "$DRY_RUN" = "1" ]; then
        echo "   would run:"
        echo "   $cmd"
        return
    fi

    local wrap="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
                && conda activate ${CONDA_ENV} \
                && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
                && nvidia-smi -L \
                && cd ${PROJECT_DIR} \
                && ${cmd}"

    sbatch \
        --job-name="${job_name}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres=gpu:1 \
        --ntasks=1 \
        --cpus-per-task="${CPUS_PER_TASK}" \
        --mem="${MEM}" \
        --time="${TIME}" \
        --output="${PROJECT_DIR}/logs/${job_name}_%j.out" \
        --error="${PROJECT_DIR}/logs/${job_name}_%j.err" \
        --chdir="${PROJECT_DIR}" \
        --export=ALL \
        --wrap="${wrap}"
}

# ---- Job 1: Pretrained baseline (raw V-JEPA encoder, mean-pool, no head) ---
# Uses neural_encoding_vjepa.py with the registry-driven model tag
# (note: the pretrained runner uses a slightly different tag suffix — '-384').
OVERWRITE_FLAG=""
[ "$OVERWRITE" = "1" ] && OVERWRITE_FLAG="--overwrite"

PRETRAINED_CMD="JEPA_N_FRAMES=${N_FRAMES} JEPA_TARGET_FPS=${TARGET_FPS} JEPA_CROP_SIZE=${CROP_SIZE} \
    \$CONDA_PREFIX/bin/python ${PRETRAINED_RUNNER} \
    --model_name ${MODEL_REGISTRY_TAG} \
    --data_dir ${DATA_DIR} \
    ${OVERWRITE_FLAG}"

_submit "Job 1: PRETRAINED baseline" \
        "jne-${MODEL_REGISTRY_TAG}-baseline" \
        "$PRETRAINED_CMD"

# ---- Job 2: Finetuned WITH head (full JEPATripletModel) --------------------
# Calls the dedicated neural_encoding_vjepa_finetuned.py runner — minimal CLI,
# fMRI paths hardcoded inside the script so no path-doubling possible.
ABLATION_FLAG=""
[ -n "$ABLATION_TAG" ] && ABLATION_FLAG="--ablation_tag ${ABLATION_TAG}"

FT_OUT_DIR="${DATA_DIR}/results/neural_encoding"

FT_HEAD_CMD="\$CONDA_PREFIX/bin/python ${FINETUNED_RUNNER} \
    --model_name ${MODEL} \
    --checkpoint ${CHECKPOINT} \
    --readout ${READOUT} \
    --probe_init ${PROBE_INIT} \
    --batch_size ${NE_BATCH_SIZE} \
    --out_dir ${FT_OUT_DIR} \
    --n_frames ${N_FRAMES} \
    --target_fps ${TARGET_FPS} \
    --crop_size ${CROP_SIZE} \
    ${ABLATION_FLAG}"

FT_HEAD_TAG="${ABLATION_TAG:-fthead}"
_submit "Job 2: FINETUNED + head (full model)" \
        "jne-${MODEL}-fthead-${FT_HEAD_TAG}" \
        "$FT_HEAD_CMD"

# ---- Job 3: Finetuned WITHOUT head (encoder-only via --strip_head) ---------
FT_ENC_CMD="\$CONDA_PREFIX/bin/python ${FINETUNED_RUNNER} \
    --model_name ${MODEL} \
    --checkpoint ${CHECKPOINT} \
    --readout ${READOUT} \
    --probe_init ${PROBE_INIT} \
    --batch_size ${NE_BATCH_SIZE} \
    --out_dir ${FT_OUT_DIR} \
    --n_frames ${N_FRAMES} \
    --target_fps ${TARGET_FPS} \
    --crop_size ${CROP_SIZE} \
    --strip_head \
    ${ABLATION_FLAG}"

FT_ENC_TAG="${ABLATION_TAG:-ftenc}"
_submit "Job 3: FINETUNED − head (encoder only)" \
        "jne-${MODEL}-ftencoder-${FT_ENC_TAG}" \
        "$FT_ENC_CMD"

echo
echo "Monitor: squeue -u \$USER -o '%.10i %.40j %.2t %.10M %R'"
echo "Logs:    ${PROJECT_DIR}/logs/jne-*.{out,err}"
echo "Outputs:"
echo "  cond 1 (baseline):       ${DATA_DIR}/interim/VideoNeuralEncoding/model-${MODEL_REGISTRY_TAG}.parquet"
echo "  cond 2 (FT + head):      ${DATA_DIR}/results/neural_encoding/model-${MODEL}_${READOUT}_${PROBE_INIT}${ABLATION_TAG:+_${ABLATION_TAG}}.parquet"
echo "  cond 3 (FT − head):      ${DATA_DIR}/results/neural_encoding/model-${MODEL}_${READOUT}_${PROBE_INIT}${ABLATION_TAG:+_${ABLATION_TAG}}_encoderonly.parquet"
