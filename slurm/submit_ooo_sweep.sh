#!/bin/bash
# Submit OOO accuracy sweep on Rockfish.
#
# Evaluates 5 models on the test triplets:
#   1. vjepa2.1-vitb-dist (baseline)
#   2. vjepa2.1-vitb-dist (finetuned -- requires VITB_CHECKPOINT)
#   3. vjepa2-vitl-k710  (baseline)
#   4. vjepa1-vitl-k400  (baseline)
#   5. vlm_lfm2_5_vl_450m
#
# Usage:
#   bash slurm/submit_ooo_sweep.sh
#
#   # With ONE finetuned ViT-B checkpoint:
#   VITB_CHECKPOINT=$DATA_DIR/interim/VideoSimilarityFinetuning/\
#     model-vjepa2.1-vitb-dist_linear_dense_scratch_joint_tcap12976_rstep106/best_model.pt \
#     VITB_READOUT=linear_dense \
#     ABLATION_TAG=hybrid_t12976_r106 \
#     bash slurm/submit_ooo_sweep.sh
#
#   # With MULTIPLE finetuned ViT-B checkpoints (e.g., ablation comparison):
#   VITB_CHECKPOINTS="\
#     $DATA_DIR/interim/.../hybrid_t12976_r106/best_model.pt \
#     $DATA_DIR/interim/.../triplet_only/best_model.pt \
#     $DATA_DIR/interim/.../rsa_only/best_model.pt" \
#     ABLATION_TAGS="hybrid triplet_only rsa_only" \
#     VITB_READOUT=linear_dense \
#     STRIP_HEAD=1 \
#     bash slurm/submit_ooo_sweep.sh
#   # Each checkpoint -> 1 or 2 rows (head/encoder); 3 ckpts × 2 modes = 6 FT rows.
#
#   # Add an "encoder-only" row alongside the trained-head row for each ckpt
#   # (head stripped, mean-pool of LoRA-adapted backbone). Direct comparison
#   # with the pretrained baseline path's mean-pool of the unadapted backbone:
#   STRIP_HEAD=1 VITB_CHECKPOINT=...best_model.pt VITB_READOUT=linear_dense \
#     bash slurm/submit_ooo_sweep.sh
#
#   # Or specify eval mode explicitly:
#   VITB_EVAL_MODE=encoder VITB_CHECKPOINT=...  bash slurm/submit_ooo_sweep.sh   # only encoder
#   VITB_EVAL_MODE=both    VITB_CHECKPOINT=...  bash slurm/submit_ooo_sweep.sh   # both (= STRIP_HEAD=1)
#
#   # Override partition / data dir
#   PARTITION=ica100 DATA_DIR=/path/to/data bash slurm/submit_ooo_sweep.sh
#
# Preprocessing per model (all V-JEPA-pretrain-faithful):
#   * V-JEPA 2.1 ViT-B + V-JEPA 2 ViT-L : 16f @ 256² @ 4 fps  (V-JEPA 2.1 pretrain)
#   * V-JEPA 1 ViT-L (K400)             : 16f @ 224² @ 4 fps  (K400 native crop)
#   * LFM2.5-VL                         : 8f @ 512² (single-image SigLIP2,
#                                          per-frame embeds mean-pooled)

set -e

PROJECT_DIR="${PROJECT_DIR:-${HOME}/code/similarity-judgments-finetuning}"
RUNNER="${PROJECT_DIR}/evaluation/eval_ooo_sweep.py"

PARTITION="${PARTITION:-ica100}"
ACCOUNT="${ACCOUNT:-lisik3_gpu}"
CONDA_ENV="${CONDA_ENV:-sifmri}"

DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
TRIPLETS_CSV="${TRIPLETS_CSV:-${DATA_DIR}/interim/similarity/all_triplets.csv}"
OUT_CSV="${OUT_CSV:-${DATA_DIR}/results/ooo/ooo_sweep.csv}"

# Optional finetuned ViT-B checkpoint(s) — supports multi-checkpoint sweeps.
#   VITB_CHECKPOINTS  space-separated list of best_model.pt paths (preferred)
#   VITB_CHECKPOINT   single path (back-compat alias for one element)
#   ABLATION_TAGS     space-separated list, one tag per checkpoint (preferred)
#   ABLATION_TAG      single tag (back-compat alias for one element)
# If you set VITB_CHECKPOINTS with N paths, set ABLATION_TAGS with N tags
# (in the same order); missing tags fall back to "ablation<i>".
VITB_FLAGS=""
_CKPTS="${VITB_CHECKPOINTS:-${VITB_CHECKPOINT:-}}"
_TAGS="${ABLATION_TAGS:-${ABLATION_TAG:-}}"
if [ -n "$_CKPTS" ]; then
    VITB_FLAGS="--vitb_checkpoint ${_CKPTS}"
    [ -n "${VITB_READOUT:-}" ]    && VITB_FLAGS="${VITB_FLAGS} --vitb_readout ${VITB_READOUT}"
    [ -n "${VITB_PROBE_INIT:-}" ] && VITB_FLAGS="${VITB_FLAGS} --vitb_probe_init ${VITB_PROBE_INIT}"
    [ -n "$_TAGS" ]               && VITB_FLAGS="${VITB_FLAGS} --ablation_tag ${_TAGS}"
    # Eval mode for the finetuned ViT-B row(s). Supports composition via '+':
    #   head             trained 128-d projection           (1 row)
    #   encoder          LoRA backbone meanpool, 768-d      (1 row)
    #   encoder_hier     LoRA backbone + hier_concat, 3072d (1 row, V-JEPA 2.1 only)
    #   head+encoder     2 rows                              (= old STRIP_HEAD=1)
    #   all              head+encoder+encoder_hier (3 rows)
    #
    # Back-compat: STRIP_HEAD=1 maps to 'head+encoder' (old behavior).
    if [ -n "${VITB_EVAL_MODE:-}" ]; then
        # Validate against the runner's expanded choices (incl. composites).
        case "$VITB_EVAL_MODE" in
            head|encoder|encoder_hier|head+encoder|head+encoder_hier|encoder+encoder_hier|all)
                VITB_FLAGS="${VITB_FLAGS} --vitb_eval_mode ${VITB_EVAL_MODE}" ;;
            both)
                # Legacy alias for head+encoder
                VITB_FLAGS="${VITB_FLAGS} --vitb_eval_mode head+encoder" ;;
            *)
                echo "ERROR: VITB_EVAL_MODE must be one of: head|encoder|encoder_hier|"
                echo "       head+encoder|head+encoder_hier|encoder+encoder_hier|all  (got: $VITB_EVAL_MODE)"
                exit 1 ;;
        esac
    elif [ -n "${STRIP_HEAD:-}" ]; then
        case "$STRIP_HEAD" in
            1|true|TRUE|yes|YES) VITB_FLAGS="${VITB_FLAGS} --vitb_eval_mode head+encoder" ;;
            0|false|FALSE|no|NO) ;;
            *) echo "ERROR: STRIP_HEAD must be 1|0|true|false (got: $STRIP_HEAD)"; exit 1 ;;
        esac
    fi
fi

# Resource ask: 1 GPU, fits per-GPU share of ica100 (16 CPUs, 64GB)
# at MaxMemPerCPU=4000. Plenty for 5 models on 50 videos.
JOB="ooo-sweep-jepa-vlm"
TIME="${TIME:-02:00:00}"
MEM="${MEM:-64G}"
CPUS_PER_TASK="${CPUS_PER_TASK:-16}"

# ---- V-JEPA preprocessing knobs (defaults match V-JEPA 2.1 ViT-B pretrain) -
# Override if you need to change the input shape:
#   N_FRAMES=64   for cooldown-spec long-context features
#   CROP_SIZE=224 for V-JEPA 1 native (auto-applied for V-JEPA 1 row only)
#   TARGET_FPS=8  for denser temporal sampling
N_FRAMES="${N_FRAMES:-16}"
CROP_SIZE="${CROP_SIZE:-256}"
TARGET_FPS="${TARGET_FPS:-4.0}"

# ---- Pretrained-baseline readout choice ----
# 'meanpool'    (default): mean-pool of last_hidden_state, 768-d
# 'hier_concat' V-JEPA 2.1 only: concat the 4 distillation `norms_block` heads
#               (model-native interface, NO learned weights), 4×768=3072-d.
#               Falls back to meanpool for non-2.1 models.
BASELINE_READOUT="${BASELINE_READOUT:-meanpool}"
case "$BASELINE_READOUT" in
    meanpool|hier_concat) ;;
    *) echo "ERROR: BASELINE_READOUT must be meanpool|hier_concat (got: $BASELINE_READOUT)"; exit 1 ;;
esac

# ---- Test-time augmentation ----
# 'none' (default), 'flip', '3crop', or 'flip3crop'. Applies to BOTH the
# pretrained baseline AND the finetuned variants for a fair comparison.
TTA_MODE="${TTA_MODE:-none}"
case "$TTA_MODE" in
    none|flip|3crop|flip3crop) ;;
    *) echo "ERROR: TTA_MODE must be none|flip|3crop|flip3crop (got: $TTA_MODE)"; exit 1 ;;
esac

mkdir -p "${PROJECT_DIR}/logs"

if [ ! -f "$RUNNER" ]; then
    echo "ERROR: runner not found at $RUNNER"
    exit 1
fi

echo "=== OOO sweep submission ==="
echo "  partition:    $PARTITION"
echo "  conda env:    $CONDA_ENV"
echo "  data_dir:     $DATA_DIR"
echo "  triplets:     $TRIPLETS_CSV"
echo "  out_csv:      $OUT_CSV"
if [ -n "$_CKPTS" ]; then
    # Count checkpoints (whitespace-tokenize)
    _N_CKPTS=$(echo "$_CKPTS" | wc -w)
    echo "  vitb ckpts:   ${_N_CKPTS} checkpoint(s)  (readout=${VITB_READOUT:-linear_dense})"
    _i=1
    for _ck in $_CKPTS; do
        echo "    [${_i}] $_ck"
        _i=$((_i + 1))
    done
    if [ -n "$_TAGS" ]; then
        echo "  ablation_tags: $_TAGS"
    fi
    if [ -n "${VITB_EVAL_MODE:-}" ]; then
        _MODE="$VITB_EVAL_MODE"
    elif [ "${STRIP_HEAD:-0}" = "1" ] || [ "${STRIP_HEAD:-0}" = "true" ]; then
        _MODE="both (STRIP_HEAD=1)"
    else
        _MODE="head"
    fi
    echo "  vitb mode:    ${_MODE}  (head=trained 128-d, encoder=stripped, both=2 rows per ckpt)"
else
    echo "  vitb ckpts:   (none -- only baselines)"
fi
echo "  v-jepa cfg:   ${N_FRAMES}f @ ${CROP_SIZE}² @ ${TARGET_FPS}fps (V-JEPA 2/2.1)  |  ${N_FRAMES}f @ 224² @ ${TARGET_FPS}fps (V-JEPA 1)"
echo "  baseline:     readout=${BASELINE_READOUT}  (meanpool=768d, hier_concat=4×768=3072d V-JEPA 2.1 distilled heads)"
echo "  tta_mode:     ${TTA_MODE}  (none|flip|3crop|flip3crop)"
echo "  vlm cfg:      8f @ 512² (LFM2.5-VL, mean-pooled per-frame)"
echo "  time/mem/cpu: $TIME / $MEM / $CPUS_PER_TASK"
echo

sbatch \
    --job-name="${JOB}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres=gpu:1 \
    --ntasks=1 \
    --cpus-per-task="${CPUS_PER_TASK}" \
    --mem="${MEM}" \
    --time="${TIME}" \
    --output="${PROJECT_DIR}/logs/${JOB}_%j.out" \
    --error="${PROJECT_DIR}/logs/${JOB}_%j.err" \
    --chdir="${PROJECT_DIR}" \
    --export=ALL \
    --wrap="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
            && conda activate ${CONDA_ENV} \
            && cd ${PROJECT_DIR} \
            && \$CONDA_PREFIX/bin/python ${RUNNER} \
                --data_dir ${DATA_DIR} \
                --triplets_csv ${TRIPLETS_CSV} \
                --out_csv ${OUT_CSV} \
                --n_frames ${N_FRAMES} \
                --crop_size ${CROP_SIZE} \
                --target_fps ${TARGET_FPS} \
                --baseline_readout ${BASELINE_READOUT} \
                --tta_mode ${TTA_MODE} \
                ${VITB_FLAGS}"

echo
echo "Monitor: squeue -u \$USER -o '%.10i %.30j %.2t %.10M %R'"
echo "Log:     ${PROJECT_DIR}/logs/${JOB}_<jobid>.out"
echo "Output:  ${OUT_CSV}"
