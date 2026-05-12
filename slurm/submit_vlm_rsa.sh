#!/bin/bash
# Submit VLM behavioral RSA on the 50-video test set. Per-layer Spearman ρ
# vs the human test RSM, byte-for-byte the V-JEPA --protocol per_layer setup.
#
# Usage:
#   bash slurm/submit_vlm_rsa.sh                       # default model
#   bash slurm/submit_vlm_rsa.sh vlm_lfm2_5_vl_450m
#
# Env-var overrides:
#   PARTITION       (default: shared)
#   ACCOUNT         (default: lisik33)
#   USE_GPU         (default: 0)              1 -> ica100/qos_gpu with 1 GPU
#   CONDA_ENV       (default: sifmri)
#   NUM_FRAMES      (default: 8)              matches V-JEPA CLIP_DURATION=8
#   POOL            (default: mean)           mean | cls
#   DISTANCE        (default: correlation)    matches test_rsa_timesformer.py
#   DATA_DIR        (default: $PROJECT_DIR/data)

set -e

MODEL="${1:-vlm_lfm2_5_vl_450m}"

PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/evaluation/test_rsa_vlm.py"

CONDA_ENV="${CONDA_ENV:-sifmri}"
NUM_FRAMES="${NUM_FRAMES:-7}"     # baseline-test default, group-averaged
POOL="${POOL:-mean}"
DISTANCE="${DISTANCE:-correlation}"

DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
INTERIM_DIR="${INTERIM_DIR:-${DATA_DIR}/similarity-judgements/interim}"

# 50 videos x 8 frames = 400 forwards through a 0.45B model -> ~3-5 min on CPU.
# Budget conservatively in case the partition is contended.
if [ "${USE_GPU:-0}" = "1" ]; then
    PARTITION="${PARTITION:-ica100}"
    ACCOUNT="${ACCOUNT:-lisik3_gpu}"
    GRES_LINE="--gres=gpu:1"
    DEVICE="cuda"
    MEM="${MEM:-32G}"
    TIME="${TIME:-00:30:00}"
else
    PARTITION="${PARTITION:-shared}"
    ACCOUNT="${ACCOUNT:-lisik33}"
    GRES_LINE=""
    DEVICE="cpu"
    MEM="${MEM:-32G}"
    TIME="${TIME:-01:00:00}"
fi

if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
mkdir -p "${PROJECT_DIR}/logs"

JOB="vlm-rsa-${MODEL}"
echo "Submitting $JOB"
echo "  partition  = $PARTITION    account = $ACCOUNT    device = $DEVICE"
echo "  time       = $TIME    mem = $MEM"
echo "  num_frames = $NUM_FRAMES    pool = $POOL    distance = $DISTANCE"

sbatch \
    --job-name="${JOB}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    ${GRES_LINE} \
    --cpus-per-task=4 \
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
                --model_name ${MODEL} \
                --data_dir ${DATA_DIR} \
                --interim_dir ${INTERIM_DIR} \
                --num_frames ${NUM_FRAMES} \
                --pool ${POOL} \
                --distance ${DISTANCE} \
                --device ${DEVICE}"

echo
echo "Output → ${DATA_DIR}/results/rsa/test_vlm_rsa_model-${MODEL}.csv"
echo "Logs   → ${PROJECT_DIR}/logs/${JOB}_<jobid>.{out,err}"
