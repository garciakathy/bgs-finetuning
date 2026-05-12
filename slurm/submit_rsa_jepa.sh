ar
#!/bin/bash
# Submit V-JEPA behavioral RSA jobs on Rockfish.
#
# Target layout on Rockfish:
#   $HOME/code/similarity-judgments-finetuning/
#     ├── evaluation/test_rsa_vjepa.py      (runner)
#     ├── slurm/submit_rsa_jepa.sh      (THIS FILE)
#     └── data/interim/similarity/      (human RSM + counts)
#
# Runs evaluation/test_rsa_vjepa.py once per model, each in its own sbatch job.
# Output CSVs land in $DATA_DIR/results/rsa/test_jepa_rsa_model-<model>.csv
#
# Usage:
#   # Submit all 6 V-JEPA models
#   bash slurm/submit_rsa_jepa.sh
#
#   # Submit just one
#   bash slurm/submit_rsa_jepa.sh vjepa2-vitl-k710
#
#   # Submit a subset
#   bash slurm/submit_rsa_jepa.sh vjepa1-vitl-k400 vjepa1-vitl-k400probe
#
#   # Also run extra readouts. Two ways:
#   #   (a) Quick on/off — adds hier_concat (auto-skipped for non-2.1 models):
#   WITH_EXTRAS=1 bash slurm/submit_rsa_jepa.sh
#
#   #   (b) Explicit list — space-separated names from the runner's --extras
#   #       choices. Each is auto-filtered to models whose registry entry
#   #       lists it under supports_extras (so cross-model commands are safe).
#   #       Available: hier_concat | k400_probe |
#   #                  attn_k400 | attn_ssv2 | attn_diving48 | attn_ek100 |
#   #                  linear_dense
#   EXTRAS="hier_concat attn_ssv2 linear_dense" bash slurm/submit_rsa_jepa.sh
#   EXTRAS="attn_ssv2 attn_diving48 attn_ek100" bash slurm/submit_rsa_jepa.sh vjepa2-vitl-k710
#
#   # Partition / account overrides
#   PARTITION=a100 ACCOUNT=lisik3_gpu bash slurm/submit_rsa_jepa.sh
#
#   # Custom data dir
#   DATA_DIR=/scratch4/lisik3/kgarci18/similarity-judgments-finetuning/data \
#     bash slurm/submit_rsa_jepa.sh
#
#   # Force a specific conda env (default: deepjuice)
#   CONDA_ENV=deepjuice_video bash slurm/submit_rsa_jepa.sh
#
#   # -- FINETUNED-CHECKPOINT MODE --
#   # Evaluate a finetune_vjepa_similarity.py checkpoint on the 50-video test set.
#   # Bypasses the pretrained per-layer / paper protocols. Submits ONE short job.
#   #
#   # Required env vars:
#   #   MODEL       e.g. vjepa2-vitl-k710 (must match the finetuning --model tag)
#   #   CHECKPOINT  /abs/path/to/best_model.pt
#   #   READOUT     attn_probe | linear_dense | hier_concat
#   # Optional env vars:
#   #   PROBE_INIT       scratch | ssv2 | diving48 | ek100 | k400   (default: scratch)
#   #   FT_PROTOCOL      single | per_layer | both                  (default: single)
#   #     single    -> just the trained 128-d embedding
#   #     per_layer -> FeatureExtractor sweep across all layers
#   #     both      -> run both
#   #   REGEN            1|0  (default: 1) rebuild test counts + RSM from raw triplets
#   #   TRIPLET_SOURCE   /abs/path/to/all_triplets.csv  (forwarded to --triplet_source)
#   #   FT_TIME          sbatch --time  (default varies by protocol: 30m/2h/3h)
#   #   FT_MEM           sbatch --mem   (default varies by protocol: 96G/160G/160G)
#   #   ABLATION_TAG     e.g. triplet_only|rsa_only|hybrid_t12240_r106
#   #                    Forwarded to --ablation_tag. Appended to output CSV
#   #                    filename and stored as a column so matched-budget
#   #                    runs don't overwrite each other.
#   #   STRIP_HEAD       1|0  (default: 0) bypass the trained 128-d projection
#   #                    head and readout; score the LoRA-adapted backbone only
#   #                    (mean-pooled). Output filenames suffixed with
#   #                    '_encoderonly'. Apples-to-apples with the pretrained
#   #                    baseline path (which also runs norm + backbone +
#   #                    mean-pool); any difference is the LoRA effect.
#   #
#   # Example:
#   #   MODEL=vjepa2-vitl-k710 \
#   #   CHECKPOINT=$DATA_DIR/interim/VideoSimilarityFinetuning/model-vjepa2-vitl-k710_linear_dense_scratch_joint/best_model.pt \
#   #   READOUT=linear_dense \
#   #   bash slurm/submit_rsa_jepa.sh

set -e

# ---- Model list -------------------------------------------------------------
# Format: "MODEL_NAME  TIME  MEM"
# RSA is lighter than neural encoding (no brain-voxel ridge) so walltimes are
# ~1/2 of the neural-encoding budgets.
MODELS_DEFAULT=(
    "vjepa2.1-vitb-dist-384   03:00:00  96G"
    "vjepa2.1-vitl-dist-384   06:00:00  160G"
    "vjepa2-vitl-k710         06:00:00  160G"
    "vjepa2-ac-vitg           12:00:00  200G"   # 1B params -- bigger budget
    "vjepa1-vitl-k400         06:00:00  160G"
    "vjepa1-vitl-k400probe    06:00:00  160G"
)

# ---- Env / paths ------------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/evaluation/test_rsa_vjepa.py"

PARTITION="${PARTITION:-a100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

# Paper-repo data layout. Override DATA_DIR to point elsewhere (e.g. scratch4).
DATA_DIR_DEFAULT="${PROJECT_DIR}/data"
DATA_DIR="${DATA_DIR:-${DATA_DIR_DEFAULT}}"
RAW_DIR="${RAW_DIR:-${DATA_DIR}/similarity-judgements/raw}"
INTERIM_DIR="${INTERIM_DIR:-${DATA_DIR}/similarity-judgements/interim}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-${DATA_DIR}/similarity-judgements/checkpoints}"

# ---- Extras (readouts) ------------------------------------------------------
# Two paths, EXTRAS takes priority:
#   EXTRAS="a b c"   -> --extras a b c   (forwarded verbatim)
#   WITH_EXTRAS=1    -> --extras hier_concat   (back-compat shortcut)
# The runner auto-filters each extra against the model's supports_extras list,
# so e.g. attn_ssv2 will silently no-op on V-JEPA 1 even if requested.
EXTRAS_FLAG=""
if [ -n "${EXTRAS:-}" ]; then
    # Validate against the runner's argparse choices to fail fast.
    _ALLOWED="hier_concat k400_probe attn_k400 attn_ssv2 attn_diving48 attn_ek100 linear_dense"
    for x in $EXTRAS; do
        case " $_ALLOWED " in
            *" $x "*) ;;
            *) echo "ERROR: unknown EXTRAS value '$x'."
               echo "       allowed: $_ALLOWED"
               exit 1 ;;
        esac
    done
    EXTRAS_FLAG="--extras $EXTRAS"
elif [ "${WITH_EXTRAS:-0}" = "1" ]; then
    # hier_concat is silently skipped for non-2.1 models by the runner;
    # k400_probe is auto-applied for the vjepa1-vitl-k400probe tag regardless.
    EXTRAS_FLAG="--extras hier_concat"
fi

# ---- Sanity checks ----------------------------------------------------------
if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"
    echo "       expected $PROJECT_DIR/evaluation/test_rsa_vjepa.py"
    exit 1
fi
if [ ! -d "$DATA_DIR/interim/similarity" ]; then
    echo "WARNING: $DATA_DIR/interim/similarity does not exist on the submit host."
    echo "         (OK if DATA_DIR is only mounted on compute nodes.)"
fi

# ---- Finetuned-checkpoint mode (early exit) --------------------------------
# If CHECKPOINT is set, submit a single RSA evaluation of the finetuned model
# and skip the pretrained-model sweep entirely.
if [ -n "${CHECKPOINT:-}" ]; then
    : "${MODEL:?CHECKPOINT mode requires MODEL=<finetuning model tag>}"
    : "${READOUT:?CHECKPOINT mode requires READOUT=attn_probe|linear_dense|hier_concat}"
    PROBE_INIT="${PROBE_INIT:-scratch}"
    FT_PROTOCOL="${FT_PROTOCOL:-single}"

    # Optional regen of test_df_counts.csv + sim_judg_test_rsm.csv from raw
    # triplets. Defaults to ON (the pre-regen counts file was corrupt) but
    # can be disabled with REGEN=0.
    REGEN="${REGEN:-1}"
    REGEN_FLAGS=""
    if [ "$REGEN" = "1" ]; then
        REGEN_FLAGS="--regen_test_counts --regen_test_rsm"
        if [ -n "${TRIPLET_SOURCE:-}" ]; then
            REGEN_FLAGS="$REGEN_FLAGS --triplet_source=${TRIPLET_SOURCE}"
        fi
    fi

    # per_layer / both take longer -- default to 2h for per_layer, 3h for both.
    case "$FT_PROTOCOL" in
        single)    FT_TIME="${FT_TIME:-00:30:00}"; FT_MEM="${FT_MEM:-96G}"  ;;
        per_layer) FT_TIME="${FT_TIME:-02:00:00}"; FT_MEM="${FT_MEM:-160G}" ;;
        both)      FT_TIME="${FT_TIME:-03:00:00}"; FT_MEM="${FT_MEM:-160G}" ;;
        *) echo "ERROR: FT_PROTOCOL must be single|per_layer|both (got: $FT_PROTOCOL)"; exit 1 ;;
    esac

    case "$READOUT" in
        attn_probe|linear_dense|hier_concat) ;;
        *) echo "ERROR: READOUT must be attn_probe|linear_dense|hier_concat (got: $READOUT)"; exit 1 ;;
    esac
    if [ ! -f "$CHECKPOINT" ] && [ ! -L "$CHECKPOINT" ]; then
        echo "WARNING: CHECKPOINT not readable on submit host: $CHECKPOINT"
        echo "         (OK if the path only resolves on compute nodes.)"
    fi

    ABLATION_FLAG=""
    if [ -n "${ABLATION_TAG:-}" ]; then
        ABLATION_FLAG="--ablation_tag ${ABLATION_TAG}"
    fi

    # STRIP_HEAD=1 -> bypass trained 128-d projection head and readout, score
    # the LoRA-adapted backbone only (mean-pooled). Output filenames suffixed
    # with '_encoderonly' so head + encoder runs don't clobber each other.
    STRIP_HEAD_FLAG=""
    case "${STRIP_HEAD:-0}" in
        1|true|TRUE|yes|YES) STRIP_HEAD_FLAG="--strip_head" ;;
        0|false|FALSE|no|NO|"") ;;
        *) echo "ERROR: STRIP_HEAD must be 1|0|true|false (got: $STRIP_HEAD)"; exit 1 ;;
    esac

    FT_TAG="${MODEL}_${READOUT}_${PROBE_INIT}"
    if [ -n "${ABLATION_TAG:-}" ]; then
        FT_TAG="${FT_TAG}_${ABLATION_TAG}"
    fi
    if [ -n "$STRIP_HEAD_FLAG" ]; then
        FT_TAG="${FT_TAG}_encoderonly"
    fi
    JOB="jepa-rsa-ft-${FT_TAG}"
    echo "Submitting $JOB  (partition=$PARTITION, time=$FT_TIME, mem=$FT_MEM, env=$CONDA_ENV)"
    echo "  checkpoint: $CHECKPOINT"

    mkdir -p "${PROJECT_DIR}/logs"
    sbatch \
        --job-name="${JOB}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres=gpu:1 \
        --cpus-per-task=6 \
        --mem="${FT_MEM}" \
        --time="${FT_TIME}" \
        --output="${PROJECT_DIR}/logs/${JOB}_%j.out" \
        --error="${PROJECT_DIR}/logs/${JOB}_%j.err" \
        --chdir="${PROJECT_DIR}" \
        --export=ALL \
        --wrap="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
                && conda activate ${CONDA_ENV} \
                && cd ${PROJECT_DIR} \
                && python ${RUNNER} \
                    --data_dir ${DATA_DIR} \
                    --raw_dir ${RAW_DIR} \
                    --interim_dir ${INTERIM_DIR} \
                    --checkpoints_dir ${CHECKPOINTS_DIR} \
                    --model_name ${MODEL} \
                    --checkpoint ${CHECKPOINT} \
                    --readout ${READOUT} \
                    --probe_init ${PROBE_INIT} \
                    --ft_protocol ${FT_PROTOCOL} \
                    ${ABLATION_FLAG} \
                    ${STRIP_HEAD_FLAG} \
                    ${REGEN_FLAGS}"

    echo
    echo "Submitted finetuned-checkpoint RSA: $JOB (ft_protocol=$FT_PROTOCOL, regen=$REGEN)"
    echo "Output will land in: ${DATA_DIR}/results/rsa/test_ft_rsa_model-${FT_TAG}.csv"
    exit 0
fi

# ---- CLI parsing ------------------------------------------------------------
REQUESTED=("$@")
if [ ${#REQUESTED[@]} -eq 0 ]; then
    SELECTED_MODELS=("${MODELS_DEFAULT[@]}")
else
    SELECTED_MODELS=()
    for req in "${REQUESTED[@]}"; do
        FOUND=""
        for entry in "${MODELS_DEFAULT[@]}"; do
            name="$(echo "$entry" | awk '{print $1}')"
            if [ "$name" = "$req" ]; then
                SELECTED_MODELS+=("$entry")
                FOUND=1
                break
            fi
        done
        if [ -z "$FOUND" ]; then
            echo "Unknown model: $req"
            echo "Available:"
            for entry in "${MODELS_DEFAULT[@]}"; do
                echo "  $(echo "$entry" | awk '{print $1}')"
            done
            exit 1
        fi
    done
fi

mkdir -p "${PROJECT_DIR}/logs"

# ---- Submit -----------------------------------------------------------------
for entry in "${SELECTED_MODELS[@]}"; do
    NAME=$(echo "$entry"  | awk '{print $1}')
    TIME=$(echo "$entry"  | awk '{print $2}')
    MEM=$(echo "$entry"   | awk '{print $3}')

    JOB="jepa-rsa-${NAME}"
    echo "Submitting $JOB  (partition=$PARTITION, time=$TIME, mem=$MEM, env=$CONDA_ENV)"

    # --chdir to PROJECT_DIR so `from src.mri import Benchmark` resolves.
    sbatch \
        --job-name="${JOB}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres=gpu:1 \
        --cpus-per-task=6 \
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
                    --data_dir ${DATA_DIR} \
                    --raw_dir ${RAW_DIR} \
                    --interim_dir ${INTERIM_DIR} \
                    --checkpoints_dir ${CHECKPOINTS_DIR} \
                    --model_name ${NAME} \
                    ${EXTRAS_FLAG}"
done

echo
echo "All jobs submitted to partition=${PARTITION}."
echo "Monitor with: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %R'"
echo "Logs in:      ${PROJECT_DIR}/logs/jepa-rsa-<model>_<jobid>.{out,err}"
echo "Outputs in:   ${DATA_DIR}/results/rsa/"
