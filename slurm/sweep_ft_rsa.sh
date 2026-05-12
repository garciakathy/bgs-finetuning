#!/bin/bash
# Sweep finetuned-checkpoint RSA over every model-*/best_model.pt under FT_DIR.
#
# For each checkpoint directory, parses the tag into (model, readout,
# probe_init) and submits one sbatch job via submit_rsa_jepa.sh with
# CHECKPOINT mode set.
#
# Tag convention written by finetune_vjepa_similarity.py:
#     model-<MODEL>_<READOUT>_<PROBE_INIT>_<REGIME>
#   where READOUT ∈ {attn_probe, linear_dense, hier_concat}
#         PROBE_INIT ∈ {scratch, ssv2, diving48, ek100, k400}
#         REGIME     ∈ {frozen, joint}
#
# Usage:
#   # Sweep all checkpoints under the default location
#   bash slurm/sweep_ft_rsa.sh
#
#   # Custom checkpoint root
#   FT_DIR=/scratch4/.../VideoSimilarityFinetuning bash slurm/sweep_ft_rsa.sh
#
#   # Preview only -- print parsed configs without submitting
#   DRY_RUN=1 bash slurm/sweep_ft_rsa.sh
#
#   # Limit to a glob (runs only matching tags)
#   MATCH="*linear_dense*" bash slurm/sweep_ft_rsa.sh
#
#   # Pass-through env vars forwarded to submit_rsa_jepa.sh per job:
#   #   PARTITION, ACCOUNT, CONDA_ENV, FT_TIME, FT_MEM, DATA_DIR, PROJECT_DIR
#
# Before running this sweep, run the test-counts regen once so every job
# reads a valid counts file (not the corrupted RSM-masquerading-as-counts):
#
#     python evaluation/test_rsa_vjepa.py \
#         --data_dir $DATA_DIR --raw_dir $RAW_DIR --interim_dir $INTERIM_DIR \
#         --model_name vjepa2-vitl-k710 \
#         --regen_test_counts --regen_test_rsm --regen_only

set -e

# ---- Paths -----------------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
FT_DIR="${FT_DIR:-${DATA_DIR}/interim/VideoSimilarityFinetuning}"
SUBMIT_SCRIPT="${SUBMIT_SCRIPT:-$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")/submit_rsa_jepa.sh}"

if [ ! -d "$FT_DIR" ]; then
    echo "ERROR: FT_DIR does not exist: $FT_DIR"
    exit 1
fi
if [ ! -f "$SUBMIT_SCRIPT" ]; then
    echo "ERROR: submit_rsa_jepa.sh not found at $SUBMIT_SCRIPT"
    echo "       Set SUBMIT_SCRIPT=<path> to override."
    exit 1
fi

MATCH="${MATCH:-*}"

# ---- Gather candidate checkpoints -----------------------------------------
CKPTS=()
SKIPPED=()
for d in "$FT_DIR"/model-${MATCH}; do
    [ -d "$d" ] || continue
    if [ -f "$d/best_model.pt" ]; then
        CKPTS+=("$d")
    else
        SKIPPED+=("$d (no best_model.pt)")
    fi
done

if [ ${#CKPTS[@]} -eq 0 ]; then
    echo "No checkpoints found under $FT_DIR matching 'model-${MATCH}'."
    exit 0
fi

echo "=============================================================="
echo "FT-RSA SWEEP"
echo "  FT_DIR        : $FT_DIR"
echo "  MATCH         : model-${MATCH}"
echo "  candidates    : ${#CKPTS[@]}"
echo "  submit script : $SUBMIT_SCRIPT"
echo "  DRY_RUN       : ${DRY_RUN:-0}"
echo "=============================================================="
echo

# ---- Parse + submit --------------------------------------------------------
PARSED=()
PARSE_FAILED=()

for d in "${CKPTS[@]}"; do
    BASE=$(basename "$d")
    TAG="${BASE#model-}"

    # Regime = last token (frozen|joint)
    REGIME="${TAG##*_}"
    case "$REGIME" in
        frozen|joint) ;;
        *) PARSE_FAILED+=("$TAG [bad regime: $REGIME]"); continue ;;
    esac
    REST1="${TAG%_*}"

    # probe_init = last token of REST1 (any single word)
    PROBE_INIT="${REST1##*_}"
    REST2="${REST1%_*}"

    # readout = trailing linear_dense | attn_probe | hier_concat
    case "$REST2" in
        *_linear_dense) READOUT="linear_dense"; MODEL="${REST2%_linear_dense}" ;;
        *_attn_probe)   READOUT="attn_probe";   MODEL="${REST2%_attn_probe}"   ;;
        *_hier_concat)  READOUT="hier_concat";  MODEL="${REST2%_hier_concat}"  ;;
        *) PARSE_FAILED+=("$TAG [readout not in {linear_dense,attn_probe,hier_concat}]"); continue ;;
    esac

    PARSED+=("$TAG|$MODEL|$READOUT|$PROBE_INIT|$REGIME|$d")
done

echo "Parsed ${#PARSED[@]} / ${#CKPTS[@]} checkpoints"
if [ ${#PARSE_FAILED[@]} -gt 0 ]; then
    echo "Failed to parse:"
    for f in "${PARSE_FAILED[@]}"; do echo "  - $f"; done
fi
if [ ${#SKIPPED[@]} -gt 0 ]; then
    echo "Skipped (no best_model.pt):"
    for s in "${SKIPPED[@]}"; do echo "  - $s"; done
fi
echo

COUNT=0
for row in "${PARSED[@]}"; do
    IFS='|' read -r TAG MODEL READOUT PROBE_INIT REGIME CKPT_DIR <<< "$row"
    CKPT_PATH="$CKPT_DIR/best_model.pt"

    COUNT=$((COUNT + 1))
    echo "[$COUNT/${#PARSED[@]}] $TAG"
    echo "    MODEL=$MODEL  READOUT=$READOUT  PROBE_INIT=$PROBE_INIT  regime=$REGIME"
    echo "    CHECKPOINT=$CKPT_PATH"

    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "    [dry-run] would submit"
        echo
        continue
    fi

    MODEL="$MODEL" \
    READOUT="$READOUT" \
    PROBE_INIT="$PROBE_INIT" \
    CHECKPOINT="$CKPT_PATH" \
    bash "$SUBMIT_SCRIPT"
    echo
done

echo "=============================================================="
echo "Sweep complete. Submitted $([ "${DRY_RUN:-0}" = "1" ] && echo 0 || echo ${#PARSED[@]}) jobs."
echo "Monitor with: squeue -u \$USER -o '%.10i %.40j %.2t %.10M %R'"
echo "Outputs will land in: \$DATA_DIR/results/rsa/test_ft_rsa_model-<tag>.csv"
echo "=============================================================="
