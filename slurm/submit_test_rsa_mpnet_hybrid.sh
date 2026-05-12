#!/bin/bash
# Score the MPNet language-distillation HYBRID checkpoint against the human
# 50-video test RSM. Mirrors the behavioral-hybrid eval protocol (same
# evaluation/test_rsa_vjepa.py runner, same RSM, same Spearman + R² metric) so
# the two rows are directly comparable in the paper table.
#
# Reads:
#   $DATA_DIR/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_\
#     linear_dense_scratch_joint_tcap12976_rstep106_mpnettriplet+rsa/best_model.pt
#
# Writes:
#   $DATA_DIR/results/rsa/ablation_mpnet_test_hybrid_rsa_jepa.csv  (paper row)
#   $DATA_DIR/results/rsa/test_ft_rsa_model-...mpnet_hybrid_t12976_r106.csv  (raw)
#   $DATA_DIR/results/rsa/test_ft_rsa_model-...mpnet_hybrid_t12976_r106_model_sim.csv
#
# Usage:
#   bash slurm/submit_test_rsa_mpnet_hybrid.sh
#   DRY_RUN=1 bash slurm/submit_test_rsa_mpnet_hybrid.sh
#   CHECKPOINT=/path/to/other.pt OUT_NAME=ablation_mpnet_test_other.csv \
#     bash slurm/submit_test_rsa_mpnet_hybrid.sh

set -e

# ---- SLURM resources --------------------------------------------------------
PARTITION="${PARTITION:-l40s}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"
GPUS="${GPUS:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-4}"
MEM="${MEM:-32G}"
TIME="${TIME:-01:00:00}"
JOB_NAME="${JOB_NAME:-rsa-mpnet-hybrid}"

# ---- Project / paths --------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
RUNNER="${PROJECT_DIR}/evaluation/test_rsa_vjepa.py"

# ---- Checkpoint + eval config ----------------------------------------------
MODEL_NAME="${MODEL_NAME:-vjepa2.1-vitb-dist}"
READOUT="${READOUT:-linear_dense}"
PROBE_INIT="${PROBE_INIT:-scratch}"
ABLATION_TAG="${ABLATION_TAG:-mpnet_hybrid_t12976_r106}"

CHECKPOINT="${CHECKPOINT:-${DATA_DIR}/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint_tcap12976_rstep106_mpnettriplet+rsa/best_model.pt}"

# Final paper-named output. The runner writes its own CSV under a long
# auto-generated path; we copy that to OUT_NAME at the end.
OUT_NAME="${OUT_NAME:-ablation_mpnet_test_hybrid_rsa_jepa.csv}"
OUT_PATH="${DATA_DIR}/results/rsa/${OUT_NAME}"

# Path the runner will write to (mirrors test_rsa_vjepa.py:1481-1483 logic).
RAW_TAG="${MODEL_NAME}_${READOUT}_${PROBE_INIT}_${ABLATION_TAG}"
RAW_CSV="${DATA_DIR}/results/rsa/test_ft_rsa_model-${RAW_TAG}.csv"

# ---- Sanity ----------------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"; exit 1
fi
if [ ! -f "$CHECKPOINT" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    echo "ERROR: checkpoint missing on submit host: $CHECKPOINT"
    echo "       (if the training job is still running, wait until it finishes)"
    exit 1
fi

mkdir -p "${PROJECT_DIR}/logs" "${DATA_DIR}/results/rsa"

# ---- Build command ----------------------------------------------------------
CMD="\$CONDA_PREFIX/bin/python ${RUNNER} \
    --data_dir    ${DATA_DIR} \
    --raw_dir     ${DATA_DIR}/raw \
    --interim_dir ${DATA_DIR}/interim \
    --model_name  ${MODEL_NAME} \
    --checkpoint  ${CHECKPOINT} \
    --readout     ${READOUT} \
    --probe_init  ${PROBE_INIT} \
    --ablation_tag ${ABLATION_TAG}"

# After the runner finishes, alias its output to the paper-friendly name.
POST="cp -v ${RAW_CSV} ${OUT_PATH}"

WRAP="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
      && conda activate ${CONDA_ENV} \
      && echo \"Using python: \$(which python) | CONDA_PREFIX=\$CONDA_PREFIX\" \
      && nvidia-smi -L \
      && cd ${PROJECT_DIR} \
      && ${CMD} \
      && ${POST}"

# ---- Banner -----------------------------------------------------------------
echo
echo "=========== TEST RSA: MPNet hybrid checkpoint =========="
echo "Project dir   : $PROJECT_DIR"
echo "Runner        : $RUNNER"
echo "Checkpoint    : $CHECKPOINT"
echo "Model / readout / probe_init : $MODEL_NAME / $READOUT / $PROBE_INIT"
echo "Ablation tag  : $ABLATION_TAG"
echo "Raw output    : $RAW_CSV"
echo "Aliased to    : $OUT_PATH"
echo "Slurm         : partition=$PARTITION  account=$ACCOUNT  gpus=$GPUS"
echo "                cpus=$CPUS_PER_TASK  mem=$MEM  time=$TIME"
echo "Job name      : $JOB_NAME"
echo "Dry run       : ${DRY_RUN:-0}"
echo "========================================================"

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
echo "Monitor: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %.10l %P %R'"
echo "Logs:    ${PROJECT_DIR}/logs/${JOB_NAME}_*.{out,err}"
echo "Result:  ${OUT_PATH}"
