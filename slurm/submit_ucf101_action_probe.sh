#!/bin/bash
# Submit UCF101 action-recognition linear-probe sanity check on Rockfish.
#
# Sanity test: did finetuning V-JEPA 2.1 ViT-B on social-similarity triplets
# destroy its action-recognition ability? Tests up to 3 conditions:
#   1. PRETRAINED baseline (raw V-JEPA encoder, mean-pool, no head)
#   2. FINETUNED + head (full JEPATripletModel, trained 128-d projection)
#   3. FINETUNED − head (LoRA-adapted backbone only, head stripped)
#
# Each condition extracts train/test features once, then trains an AdamW
# linear probe and reports top-1 on the UCF101 test split.
#
# Preprocessing: 16f @ 256² @ 4fps (V-JEPA 2.1 pretrain spec).
#
# ============================================================
# PRE-FLIGHT (ONCE, on the LOGIN node — fiftyone needs internet):
# ============================================================
#   conda activate sifmri
#   python evaluation/ucf101_action_probe.py --build_manifest \
#       --ucf_root $DATA_DIR/raw/UCF101 \
#       --out_dir  $DATA_DIR/interim/UCF101
# This downloads UCF101 and writes ucf101_train_manifest.csv +
# ucf101_test_manifest.csv that compute jobs consume.
# ============================================================
#
# Usage:
#   # Baselines only (no checkpoint)
#   bash slurm/submit_ucf101_action_probe.sh
#
#   # With finetuned ViT-B, both head + encoder-only rows
#   VITB_CHECKPOINT=$DATA_DIR/interim/VideoSimilarityFinetuning/\
#     model-vjepa2.1-vitb-dist_linear_dense_scratch_joint_tcap12976_rstep106/best_model.pt \
#     ABLATION_TAG=hybrid_t12976_r106 \
#     STRIP_HEAD=1 \
#     bash slurm/submit_ucf101_action_probe.sh
#
#   # Encoder-only mode for FT (no head row)
#   VITB_CHECKPOINT=...best_model.pt \
#     VITB_EVAL_MODE=encoder \
#     bash slurm/submit_ucf101_action_probe.sh
#
#   # Different model (e.g. ViT-L)
#   MODEL_NAME=vjepa2.1-vitl-dist BATCH_SIZE=4 MEM=96G \
#     bash slurm/submit_ucf101_action_probe.sh
#
#   # Multi-seed CI run: submit one job per seed (each writes its own CSV)
#   SEEDS="0 1 2" \
#     VITB_CHECKPOINT=...best_model.pt \
#     ABLATION_TAG=hybrid_t12976_r106 \
#     VITB_EVAL_MODE=encoder \
#     bash slurm/submit_ucf101_action_probe.sh

set -e

# ---- SLURM resources ---------------------------------------------------------
PARTITION="${PARTITION:-l40s}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
CPUS_PER_TASK="${iCPUS_PER_TASK:-4}"
MEM="${MEM:-32G}"
WALL_TIME="${WALL_TIME:-02:00:00}"
JOB_NAME="${JOB_NAME:-ucf101-probe}"

# ---- Project / paths ---------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
RUNNER="${PROJECT_DIR}/evaluation/ucf101_action_probe.py"

UCF_INTERIM="${UCF_INTERIM:-${DATA_DIR}/interim/UCF101}"
TRAIN_MANIFEST="${TRAIN_MANIFEST:-${UCF_INTERIM}/ucf101_train_manifest.csv}"
TEST_MANIFEST="${TEST_MANIFEST:-${UCF_INTERIM}/ucf101_test_manifest.csv}"
OUT_DIR="${OUT_DIR:-${DATA_DIR}/results/ucf101}"

# ---- Model / FT config ------------------------------------------------------
MODEL_NAME="${MODEL_NAME:-vjepa2.1-vitb-dist}"
BATCH_SIZE="${BATCH_SIZE:-8}"
N_FRAMES="${N_FRAMES:-16}"
CROP_SIZE="${CROP_SIZE:-256}"
TARGET_FPS="${TARGET_FPS:-4.0}"

PROBE_EPOCHS="${PROBE_EPOCHS:-30}"
PROBE_LR="${PROBE_LR:-1e-3}"
PROBE_WD="${PROBE_WD:-1e-2}"
PROBE_BS="${PROBE_BS:-1024}"
PROBE_SEED="${PROBE_SEED:-0}"

VITB_FLAGS=""
if [ -n "${VITB_CHECKPOINT:-}" ]; then
    VITB_FLAGS="--vitb_checkpoint ${VITB_CHECKPOINT}"
    [ -n "${VITB_READOUT:-}" ]    && VITB_FLAGS="${VITB_FLAGS} --vitb_readout ${VITB_READOUT}"
    [ -n "${VITB_PROBE_INIT:-}" ] && VITB_FLAGS="${VITB_FLAGS} --vitb_probe_init ${VITB_PROBE_INIT}"
    [ -n "${ABLATION_TAG:-}" ]    && VITB_FLAGS="${VITB_FLAGS} --ablation_tag ${ABLATION_TAG}"

    # Eval mode: STRIP_HEAD=1 → both, or VITB_EVAL_MODE explicit override
    if [ -n "${VITB_EVAL_MODE:-}" ]; then
        case "$VITB_EVAL_MODE" in
            head|encoder|both) VITB_FLAGS="${VITB_FLAGS} --vitb_eval_mode ${VITB_EVAL_MODE}" ;;
            *) echo "ERROR: VITB_EVAL_MODE must be head|encoder|both (got: $VITB_EVAL_MODE)"; exit 1 ;;
        esac
    elif [ -n "${STRIP_HEAD:-}" ]; then
        case "$STRIP_HEAD" in
            1|true|TRUE|yes|YES) VITB_FLAGS="${VITB_FLAGS} --vitb_eval_mode both" ;;
            0|false|FALSE|no|NO) ;;
            *) echo "ERROR: STRIP_HEAD must be 1|0|true|false (got: $STRIP_HEAD)"; exit 1 ;;
        esac
    fi
fi

SKIP_BASELINE_FLAG=""
if [ "${SKIP_BASELINE:-0}" = "1" ]; then
    SKIP_BASELINE_FLAG="--skip_baseline"
fi

# ---- Sanity ------------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if [ ! -f "$TRAIN_MANIFEST" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    echo "ERROR: train manifest missing at $TRAIN_MANIFEST"
    echo "       Run the PRE-FLIGHT step (--build_manifest) on the login node first."
    exit 1
fi
if [ ! -f "$TEST_MANIFEST" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    echo "ERROR: test manifest missing at $TEST_MANIFEST"; exit 1
fi
if [ -n "${VITB_CHECKPOINT:-}" ] && [ ! -f "$VITB_CHECKPOINT" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    echo "WARNING: checkpoint not found on submit host: $VITB_CHECKPOINT"
    echo "         (OK if it resolves only on compute nodes)"
fi

mkdir -p "${PROJECT_DIR}/logs" "${OUT_DIR}"

# ---- Output CSV name --------------------------------------------------------
OUT_TAG="${MODEL_NAME}"
[ -n "${ABLATION_TAG:-}" ] && OUT_TAG="${OUT_TAG}_${ABLATION_TAG}"

# Seed list: SEEDS="0 1 2" submits one job per seed, each writing its own CSV.
# Default behavior unchanged: single job at PROBE_SEED.
SEEDS_LIST="${SEEDS:-${PROBE_SEED}}"

# ---- Banner (shared across all seeds) ---------------------------------------
echo
echo "============ UCF101 action-recognition probe ============"
echo "Project dir   : $PROJECT_DIR"
echo "Runner        : $RUNNER"
echo "Train manifest: $TRAIN_MANIFEST"
echo "Test manifest : $TEST_MANIFEST"
echo "Out dir       : $OUT_DIR"
echo "Model         : $MODEL_NAME"
echo "Preprocess    : ${N_FRAMES}f @ ${CROP_SIZE}² @ ${TARGET_FPS}fps   batch=${BATCH_SIZE}"
echo "Probe         : epochs=${PROBE_EPOCHS} lr=${PROBE_LR} wd=${PROBE_WD} bs=${PROBE_BS}"
echo "Seeds         : ${SEEDS_LIST}"
if [ -n "${VITB_CHECKPOINT:-}" ]; then
    if [ -n "${VITB_EVAL_MODE:-}" ]; then
        _MODE="$VITB_EVAL_MODE"
    elif [ "${STRIP_HEAD:-0}" = "1" ]; then
        _MODE="both (STRIP_HEAD=1)"
    else
        _MODE="head"
    fi
    echo "FT checkpoint : $VITB_CHECKPOINT  (mode=${_MODE})"
    echo "Ablation tag  : ${ABLATION_TAG:-<none>}"
else
    echo "FT checkpoint : (none — baseline only)"
fi
echo "Skip baseline : ${SKIP_BASELINE:-0}"
echo "Partition     : $PARTITION   wall=$WALL_TIME   mem=$MEM   cpus=$CPUS_PER_TASK"
echo "Dry run       : ${DRY_RUN:-0}"
echo "=========================================================="

# ---- One sbatch per seed -----------------------------------------------------
for SEED in ${SEEDS_LIST}; do
    OUT_CSV="${OUT_DIR}/ucf101_top1_${OUT_TAG}_seed${SEED}.csv"
    SEED_JOB_NAME="${JOB_NAME}_s${SEED}"

    CMD="\$CONDA_PREFIX/bin/python ${RUNNER} \
        --train_manifest ${TRAIN_MANIFEST} \
        --test_manifest  ${TEST_MANIFEST} \
        --out_csv        ${OUT_CSV} \
        --model_name     ${MODEL_NAME} \
        --batch_size     ${BATCH_SIZE} \
        --n_frames       ${N_FRAMES} \
        --crop_size      ${CROP_SIZE} \
        --target_fps     ${TARGET_FPS} \
        --probe_epochs   ${PROBE_EPOCHS} \
        --probe_lr       ${PROBE_LR} \
        --probe_wd       ${PROBE_WD} \
        --probe_bs       ${PROBE_BS} \
        --probe_seed     ${SEED} \
        ${SKIP_BASELINE_FLAG} \
        ${VITB_FLAGS}"

    WRAP="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
          && conda activate ${CONDA_ENV} \
          && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
          && nvidia-smi -L \
          && cd ${PROJECT_DIR} \
          && ${CMD}"

    echo
    echo "---- seed=${SEED}  →  ${OUT_CSV}"

    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "Would submit with --wrap:"
        echo "  $WRAP"
        continue
    fi

    sbatch \
        --job-name="${SEED_JOB_NAME}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres="gpu:${GPUS}" \
        --ntasks=1 \
        --cpus-per-task="${CPUS_PER_TASK}" \
        --mem="${MEM}" \
        --time="${WALL_TIME}" \
        --output="${PROJECT_DIR}/logs/${SEED_JOB_NAME}_%j.out" \
        --error="${PROJECT_DIR}/logs/${SEED_JOB_NAME}_%j.err" \
        --chdir="${PROJECT_DIR}" \
        --export=ALL \
        --wrap="${WRAP}"
done

echo
echo "Monitor: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %.10l %P %R'"
echo "Logs:    ${PROJECT_DIR}/logs/${JOB_NAME}_s*_*.{out,err}"
echo "Summaries: ${OUT_DIR}/ucf101_top1_${OUT_TAG}_seed*.csv"
