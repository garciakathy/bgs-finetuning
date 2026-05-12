#!/bin/bash
# Submit V-JEPA → PHASE OOD linear-probe genset classification on Rockfish.
#
# Two-step pipeline:
#   1. (one-time) Build a manifest CSV linking each PHASE MP4 to its label.
#   2. (per checkpoint) Run feature extraction + 5-fold CV + genset probe.
#
# This wrapper handles step 2. For step 1 see the PRE-FLIGHT block below.
#
# Usage:
#   bash slurm/submit_phase_ood_probe.sh                                  # default ckpt
#   CHECKPOINT=/path/to/best_model.pt RUN_TAG=my-tag bash slurm/submit_phase_ood_probe.sh
#   DRY_RUN=1 bash slurm/submit_phase_ood_probe.sh                        # preview
#
#   # Smoke test on login node (small, fits in RAM):
#   DRY_RUN=1 bash slurm/submit_phase_ood_probe.sh
#
#   # C-regularization sweep (legitimate hyperparameter selection on the
#   # 5-fold train CV, NOT on genset). Locks the C with highest CV mean,
#   # then scores genset once at the locked C. Reuses cached features so
#   # the sweep is essentially free (no re-extraction):
#   PROBE_C_SWEEP="0.001 0.01 0.1 1.0 10.0" \
#     RUN_TAG=phase_csweep CHECKPOINT=/path/to/best_model.pt \
#     bash slurm/submit_phase_ood_probe.sh
#
# ============================================================
# PRE-FLIGHT (one-time, run once on the login node):
# ============================================================
#   conda activate sifmri
#   python ood/prepare_phase_manifest.py \
#       --socialgnn_repo  /home/kgarci18/code/similarity-judgments-finetuning/OOD/SocialGNN \
#       --phase_video_dir /home/kgarci18/code/similarity-judgments-finetuning/data/interim/PHASE \
#       --out_csv         /home/kgarci18/code/similarity-judgments-finetuning/data/interim/PHASE/phase_manifest.csv
# ============================================================

set -e

# ---- SLURM resources ---------------------------------------------------------
PARTITION="${PARTITION:-l40s}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEM="${MEM:-64G}"
WALL_TIME="${WALL_TIME:-02:00:00}"
JOB_NAME="${JOB_NAME:-phase-ood}"

# ---- Project / paths ---------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
RUNNER="${PROJECT_DIR}/ood/phase_ood_probe.py"

SOCIALGNN_REPO="${SOCIALGNN_REPO:-${PROJECT_DIR}/OOD/SocialGNN}"
PHASE_VIDEO_DIR="${PHASE_VIDEO_DIR:-${DATA_DIR}/interim/PHASE}"
MANIFEST_CSV="${MANIFEST_CSV:-${DATA_DIR}/interim/PHASE/phase_manifest.csv}"
OUT_DIR="${OUT_DIR:-${DATA_DIR}/results/ood_phase}"

# ---- Checkpoint / probe config ----------------------------------------------
# Default points at the linear_dense_scratch hybrid checkpoint (the headline run).
DEFAULT_CKPT="${DATA_DIR}/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt"
CHECKPOINT="${CHECKPOINT:-${DEFAULT_CKPT}}"
MODEL_NAME="${MODEL_NAME:-vjepa2.1-vitb-dist}"
READOUT="${READOUT:-linear_dense}"
PROBE_INIT="${PROBE_INIT:-scratch}"
RUN_TAG="${RUN_TAG:-vjepa2.1-vitb-dist_hybrid}"

# V-JEPA 2.1 ViT-B pretraining defaults: 16 frames @ 256² @ 4 fps.
# Override CROP_SIZE/TARGET_FPS only when running a non-V-JEPA-2.1 model
# (e.g. CROP_SIZE=224 for V-JEPA 1).
N_FRAMES="${N_FRAMES:-16}"
CROP_SIZE="${CROP_SIZE:-256}"
TARGET_FPS="${TARGET_FPS:-4.0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
CV_FOLDS="${CV_FOLDS:-5}"
PROBE_C="${PROBE_C:-1.0}"

# PROBE_C_SWEEP: space-separated list of C values, e.g.:
#   PROBE_C_SWEEP="0.001 0.01 0.1 1.0 10.0"
# When set, the probe runs 5-fold CV on main for each C, locks the C with
# highest cv_main_acc_mean (NOT genset), and reports that C's genset score
# as the headline number. Sweep diagnostics saved to summary_<run_tag>_csweep.csv.
# This is fully legitimate: selection is on held-out CV; genset is touched
# only once for the locked C, never for selection.
PROBE_C_SWEEP_FLAG=""
if [ -n "${PROBE_C_SWEEP:-}" ]; then
    PROBE_C_SWEEP_FLAG="--probe_C_sweep \"${PROBE_C_SWEEP}\""
fi

REBUILD_FLAG=""
if [ "${REBUILD_FEATURES:-0}" = "1" ]; then
    REBUILD_FLAG="--rebuild_features"
fi

PRETRAINED_FLAG=""
if [ "${PRETRAINED:-0}" = "1" ]; then
    PRETRAINED_FLAG="--pretrained"
    # Skip checkpoint sanity check below since it's not used.
    CHECKPOINT="PRETRAINED"
fi

PROBE_FEATURES_FLAG=""
if [ -n "${PROBE_FEATURES:-}" ]; then
    case "$PROBE_FEATURES" in
        final_128|encoder_meanpool) ;;
        *) echo "ERROR: PROBE_FEATURES must be final_128|encoder_meanpool (got: $PROBE_FEATURES)"; exit 1 ;;
    esac
    PROBE_FEATURES_FLAG="--probe_features ${PROBE_FEATURES}"
fi

L2NORM_FLAG=""
if [ "${L2_NORMALIZE:-0}" = "1" ]; then
    L2NORM_FLAG="--l2_normalize"
fi

# ---- Sanity ------------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if [ ! -f "$MANIFEST_CSV" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    echo "[manifest] $MANIFEST_CSV missing — building it from:"
    echo "             socialgnn_repo  = $SOCIALGNN_REPO"
    echo "             phase_video_dir = $PHASE_VIDEO_DIR"
    if [ ! -d "$SOCIALGNN_REPO" ]; then
        echo "ERROR: SOCIALGNN_REPO does not exist: $SOCIALGNN_REPO"; exit 1
    fi
    if [ ! -d "$PHASE_VIDEO_DIR" ]; then
        echo "ERROR: PHASE_VIDEO_DIR does not exist: $PHASE_VIDEO_DIR"; exit 1
    fi
    mkdir -p "$(dirname "$MANIFEST_CSV")"
    eval "$(conda shell.bash hook 2>/dev/null)"
    conda activate "$CONDA_ENV"
    python "${PROJECT_DIR}/ood/prepare_phase_manifest.py" \
        --socialgnn_repo  "$SOCIALGNN_REPO" \
        --phase_video_dir "$PHASE_VIDEO_DIR" \
        --out_csv         "$MANIFEST_CSV"
fi
if [ "${PRETRAINED:-0}" != "1" ] && [ ! -f "$CHECKPOINT" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    echo "ERROR: checkpoint not found at $CHECKPOINT"; exit 1
fi

mkdir -p "${PROJECT_DIR}/logs" "${OUT_DIR}"

# ---- Build python command ---------------------------------------------------
ARGS=(
    --manifest_csv  "$MANIFEST_CSV"
    --model_name    "$MODEL_NAME"
    --readout       "$READOUT"
    --probe_init    "$PROBE_INIT"
    --run_tag       "$RUN_TAG"
    --out_dir       "$OUT_DIR"
    --n_frames      "$N_FRAMES"
    --crop_size     "$CROP_SIZE"
    --target_fps    "$TARGET_FPS"
    --batch_size    "$BATCH_SIZE"
    --cv_folds      "$CV_FOLDS"
    --probe_C       "$PROBE_C"
)
if [ "${PRETRAINED:-0}" = "1" ]; then
    ARGS+=("$PRETRAINED_FLAG")
else
    ARGS+=(--checkpoint "$CHECKPOINT")
fi
[ -n "$REBUILD_FLAG" ]         && ARGS+=("$REBUILD_FLAG")
[ -n "$PROBE_FEATURES_FLAG" ]  && ARGS+=($PROBE_FEATURES_FLAG)
[ -n "$L2NORM_FLAG" ]          && ARGS+=("$L2NORM_FLAG")

# PROBE_C_SWEEP value contains spaces (it's a list); attach via a separate
# string so the inner quoting survives the ${ARGS[*]} join below.
CMD="\$CONDA_PREFIX/bin/python ${RUNNER} ${ARGS[*]} ${PROBE_C_SWEEP_FLAG}"
WRAP="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
      && conda activate ${CONDA_ENV} \
      && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
      && nvidia-smi -L \
      && cd ${PROJECT_DIR} \
      && ${CMD}"

# ---- Banner ------------------------------------------------------------------
echo
echo "============ V-JEPA → PHASE OOD probe ============"
echo "Project dir : $PROJECT_DIR"
echo "Runner      : $RUNNER"
echo "Manifest    : $MANIFEST_CSV"
echo "Checkpoint  : $CHECKPOINT"
echo "Run tag     : $RUN_TAG"
echo "Backbone    : $MODEL_NAME / $READOUT / probe_init=$PROBE_INIT"
echo "Preprocess  : ${N_FRAMES}f @ ${CROP_SIZE}² @ ${TARGET_FPS}fps   batch=$BATCH_SIZE   cv_folds=$CV_FOLDS"
if [ -n "${PROBE_C_SWEEP:-}" ]; then
    echo "Probe       : C-sweep over [${PROBE_C_SWEEP}]  (locked by CV-mean on main; genset scored once)"
else
    echo "Probe       : single C=$PROBE_C"
fi
echo "Out dir     : $OUT_DIR"
echo "Partition   : $PARTITION   wall=$WALL_TIME   mem=$MEM"
echo "Dry run     : ${DRY_RUN:-0}"
echo "==================================================="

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
echo "Monitor: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %.10l %P %R'"
echo "Logs:    ${PROJECT_DIR}/logs/${JOB_NAME}_*.{out,err}"
echo "Summary: ${OUT_DIR}/summary_${RUN_TAG}.csv"
echo "Preds:   ${OUT_DIR}/preds_${RUN_TAG}.csv"
