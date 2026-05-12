#!/bin/bash
# Sample-efficiency SLURM sweep for hybrid TimeSformer.
#
# Submits one sbatch per (N_TRIPLETS, SEED) pair. 8 sizes × 3 seeds = 24 jobs.
# Outputs land in $DATA_DIR/results/sample_efficiency/run_n{N}_seed{S}.csv
# Checkpoints in   $DATA_DIR/interim/VideoSimilarityFinetuning/sample_efficiency/model-n{N}_seed{S}/best_model.pt
#
# Target layout on Rockfish:
#   $HOME/code/similarity-judgments-finetuning/
#     ├── finetuning/sample_efficiency_hybrid.py   (runner, deploy from local)
#     └── slurm/submit_sample_efficiency.sh     (THIS FILE)
#
# Usage:
#   # Full 24-job sweep
#   bash slurm/submit_sample_efficiency.sh
#
#   # Preview only (no submission)
#   DRY_RUN=1 bash slurm/submit_sample_efficiency.sh
#
#   # Subset via glob on the run-tag "n{N}_seed{S}"
#   MATCH="n500_seed*"   bash slurm/submit_sample_efficiency.sh   # only N=500
#   MATCH="*_seed0"      bash slurm/submit_sample_efficiency.sh   # only seed=0
#   MATCH="nfull_*"      bash slurm/submit_sample_efficiency.sh   # only full-data runs
#
#   # Partition / account overrides
#   PARTITION=a100 ACCOUNT=lisik3_gpu bash slurm/submit_sample_efficiency.sh
#
#   # Custom conda env (default: sifmri)
#   CONDA_ENV=deepjuice_video bash slurm/submit_sample_efficiency.sh
#
#   # Custom max_steps / early-stop patience passed through
#   MAX_STEPS=20000 PATIENCE=3 bash slurm/submit_sample_efficiency.sh

set -e

# ---- Sweep matrix ----------------------------------------------------------
# Pool size after the 80/20 video split is ~12,239 triplets (not the full 24K
# in train_triplets.csv -- ~50% of triplets cross the train/val video boundary
# and get filtered out). Sizes are log-ish spaced from 500 up to the pool size.
SIZES=(500 1000 2000 4000 6000 8000 10000 full)
SEEDS=(0 1 2)

# ---- Env / paths -----------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/finetuning/sample_efficiency_hybrid.py"

PARTITION="${PARTITION:-ica100,a100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

DATA_DIR_DEFAULT="${PROJECT_DIR}/data"
DATA_DIR="${DATA_DIR:-${DATA_DIR_DEFAULT}}"
INTERIM_DIR="${INTERIM_DIR:-${DATA_DIR}/similarity-judgements/interim}"

MAX_STEPS="${MAX_STEPS:-25000}"
PATIENCE="${PATIENCE:-5}"
VAL_EVERY_STEPS="${VAL_EVERY_STEPS:-500}"

# ---- Epoch ceiling (prevents 200-epoch overfitting at small N) -------------
# When set (>0), takes precedence over MAX_STEPS for total budget. Default 20
# epochs: at N=500 (125 batches/epoch) that's 2500 steps; at N=full (~6000
# batches/epoch) that's 120K steps but still capped by MAX_STEPS=25K.
MAX_EPOCHS="${MAX_EPOCHS:-20}"

# ---- Val-split early-stop (HIGHLY RECOMMENDED for sample efficiency) -------
# Without it, small-N runs have no early-stop signal and the test eval uses
# overfit final-step weights. Defaulted to 1 here. Set USE_VAL_SPLIT=0 to
# disable (matches the old "full-pool, no early-stop" recipe).
USE_VAL_SPLIT="${USE_VAL_SPLIT:-1}"
USE_VAL_SPLIT_FLAG=""
case "$USE_VAL_SPLIT" in
    1|true|TRUE|yes|YES) USE_VAL_SPLIT_FLAG="--use_val_split" ;;
    0|false|FALSE|no|NO|"") ;;
    *) echo "ERROR: USE_VAL_SPLIT must be 1|0|true|false (got: $USE_VAL_SPLIT)"; exit 1 ;;
esac

# ---- Matched-budget caps (forwarded to runner; defaults match headline run) -
# Override via env vars: TRIPLET_CAP=12976 RSA_STEPS=106 bash slurm/...sh
TRIPLET_CAP="${TRIPLET_CAP:-12976}"
RSA_STEPS="${RSA_STEPS:-106}"

MATCH="${MATCH:-*}"

# ---- Sanity checks ---------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"
    echo "       expected $PROJECT_DIR/finetuning/sample_efficiency_hybrid.py"
    exit 1
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Per-size resource budget ---------------------------------------------
# Rationale: with fixed max_steps (default 25K), wall clock is bounded by the
# step budget + RSA sub-steps + periodic val. Larger N doesn't mean more
# training time (same steps), but data-loading overhead grows sublinearly.
# Full-data runs also have more RSA subsample diversity -> a bit more compute.
size_resources() {
    local N="$1"
    case "$N" in
        500|1000|2000)        echo "02:00:00 96G"  ;;
        4000|6000)            echo "02:30:00 128G" ;;
        8000|10000)           echo "03:00:00 128G" ;;
        full)                 echo "04:00:00 160G" ;;
        *)                    echo "03:00:00 128G" ;;
    esac
}

# ---- Build job matrix ------------------------------------------------------
SELECTED=()
for N in "${SIZES[@]}"; do
    for S in "${SEEDS[@]}"; do
        TAG="n${N}_seed${S}"
        # Glob-match via bash [[ ]] with pattern expansion.
        case "$TAG" in
            $MATCH) SELECTED+=("$N $S") ;;
            *) ;;
        esac
    done
done

if [ ${#SELECTED[@]} -eq 0 ]; then
    echo "No jobs match MATCH='${MATCH}'."
    echo "Available tags:"
    for N in "${SIZES[@]}"; do
        for S in "${SEEDS[@]}"; do echo "  n${N}_seed${S}"; done
    done
    exit 0
fi

echo "=============================================================="
echo "SAMPLE-EFFICIENCY SWEEP"
echo "  Runner     : $RUNNER"
echo "  Partition  : $PARTITION"
echo "  Account    : $ACCOUNT"
echo "  Conda env  : $CONDA_ENV"
echo "  DATA_DIR   : $DATA_DIR"
echo "  MAX_STEPS  : $MAX_STEPS"
echo "  MAX_EPOCHS : $MAX_EPOCHS  (epoch ceiling; takes precedence over MAX_STEPS when >0)"
echo "  USE_VAL_SPLIT: $USE_VAL_SPLIT  (early-stop signal — strongly recommended)"
echo "  PATIENCE   : $PATIENCE"
echo "  TRIPLET_CAP: $TRIPLET_CAP   RSA_STEPS: $RSA_STEPS  (per-epoch caps; HARD)"
echo "  Jobs       : ${#SELECTED[@]}"
echo "  MATCH      : $MATCH"
echo "  DRY_RUN    : ${DRY_RUN:-0}"
echo "=============================================================="
echo

# ---- Submit -----------------------------------------------------------------
i=0
for row in "${SELECTED[@]}"; do
    read -r N S <<< "$row"
    i=$((i + 1))
    read -r TIME MEM <<< "$(size_resources "$N")"
    TAG="n${N}_seed${S}"
    JOB="samp-eff-${TAG}"

    echo "[$i/${#SELECTED[@]}] $JOB  (time=$TIME mem=$MEM)"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "    [dry-run] n_triplets=$N seed=$S"
        continue
    fi

    sbatch \
        --job-name="${JOB}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres=gpu:1 \
        --cpus-per-task=$(( ${MEM%G} / 4 + 1 )) \
        --mem="${MEM}" \
        --time="${TIME}" \
        --output="${PROJECT_DIR}/logs/${JOB}_%j.out" \
        --error="${PROJECT_DIR}/logs/${JOB}_%j.err" \
        --chdir="${PROJECT_DIR}" \
        --export=ALL \
        --wrap="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
                && conda activate ${CONDA_ENV} \
                && cd ${PROJECT_DIR} \
                && python ${RUNNER} \
                    --n_triplets ${N} \
                    --seed ${S} \
                    --data_dir ${DATA_DIR} \
                    --interim_dir ${INTERIM_DIR} \
                    --max_steps ${MAX_STEPS} \
                    --max_epochs ${MAX_EPOCHS} \
                    --early_stop_patience ${PATIENCE} \
                    --val_every_steps ${VAL_EVERY_STEPS} \
                    --triplet_constraints_per_epoch ${TRIPLET_CAP} \
                    --rsa_steps_per_epoch ${RSA_STEPS} \
                    ${USE_VAL_SPLIT_FLAG}"
done

echo
echo "Submitted $([ "${DRY_RUN:-0}" = "1" ] && echo 0 || echo ${#SELECTED[@]}) jobs."
echo "Monitor with: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %R'"
echo "Outputs in:   ${DATA_DIR}/results/sample_efficiency/run_n{N}_seed{S}.csv"
echo "Logs in:      ${PROJECT_DIR}/logs/samp-eff-*.{out,err}"
