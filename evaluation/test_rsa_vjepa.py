#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Behavioral RSA for V-JEPA models on the 50-video test set.

Mirrors Garcia & Isik (arXiv:2510.01502) `evaluation/test_rsa_timesformer.py` — same human
similarity matrix, same 50-video alignment, same flattened-upper-triangle
Spearman metric, same CSV schema — but swaps the TimeSformer + LoRA wrapper
for V-JEPA loading via the DeepJuice registry (as in the sibling
`neural_encoding_vjepa.py`).

Supported models (same set as the neural-encoding runner, minus TRIBE v2):
  * vjepa2.1-vitb-dist-384    (ViT-B distilled 384, optional hier_concat)
  * vjepa2.1-vitl-dist-384    (ViT-L distilled 384, optional hier_concat)
  * vjepa2-vitl-k710          (ViT-L V-JEPA 2 on Kinetics-710)
  * vjepa2-ac-vitg            (ViT-g action-conditioned, 1B params)
  * vjepa1-vitl-k400          (ViT-L V-JEPA 1 on Kinetics-400)
  * vjepa1-vitl-k400probe     (same encoder + official K400 attentive probe)

Finetuned-checkpoint mode (when --checkpoint is set):
  Loads a `best_model.pt` produced by `finetune_vjepa_similarity.py`, rebuilds
  the JEPATripletModel (backbone + readout + 128-d embedding head), and scores
  the single trained 128-d embedding on the 50 test videos. Bypasses the
  per-layer sweep and the CV-locked protocol (those are pretrained-feature
  diagnostics that don't apply to a model already trained end-to-end).

  Accepted --model tags for this mode (from finetune_vjepa_similarity.py's
  registry): vjepa1-vitl-k400, vjepa2-vitl-k710, vjepa2.1-vitb-dist,
  vjepa2.1-vitl-dist, vjepa2-ac-vitg.

Protocol (§3.2):
  * Distance metric: **cosine** (paper Eq. 1), not Pearson-correlation.
  * Layer selection: 5-fold CV on the 200-video train split → lock the layer
    with highest mean Spearman ρ across folds → evaluate on 50-video test.
  * Metric reported: Spearman ρ AND R² = ρ² ("explained variance", Fig. 2).

Video preprocessing (matches V-JEPA 2.1 ViT-B pretrain config):
  * Frames per clip   : 16
  * Spatial crop      : 256x256 (ShortSideScale + CenterCrop)
  * Temporal sampling : 4 fps   (4-second clip + UniformTemporalSubsample(16))
  * Normalization     : ImageNet mean/std (Meta's pretrain values)

Usage:
    # Default runs BOTH the diagnostic per-layer test sweep and the paper §3.2
    # CV-locked protocol:
    python evaluation/test_rsa_vjepa.py \\
        --data_dir $DATA_DIR \\
        --raw_dir  $DATA_DIR/similarity-judgements/raw \\
        --interim_dir $DATA_DIR/similarity-judgements/interim \\
        --model_name vjepa2-vitl-k710

    # Finetuned checkpoint (bypasses the pretrained protocols):
    python evaluation/test_rsa_vjepa.py ... \\
        --model_name vjepa2-vitl-k710 \\
        --checkpoint $DATA_DIR/interim/VideoSimilarityFinetuning/\\
model-vjepa2-vitl-k710_linear_dense_scratch_joint/best_model.pt \\
        --readout linear_dense --probe_init scratch

    # Only the paper protocol (single-row CV-locked result)
    python evaluation/test_rsa_vjepa.py ... --model_name vjepa2-vitl-k710 --protocol paper

    # Only the diagnostic per-layer sweep
    python evaluation/test_rsa_vjepa.py ... --model_name vjepa2-vitl-k710 --protocol per_layer

    # V-JEPA 2.1 with hier-concat readout + paper protocol
    python evaluation/test_rsa_vjepa.py ... --model_name vjepa2.1-vitl-dist-384 --extras hier_concat

    # Finetuned checkpoint, fMRI neural-encoding (brain prediction) instead of RSA:
    python evaluation/test_rsa_vjepa.py ... \\
        --model_name vjepa2-vitl-k710 --checkpoint .../best_model.pt \\
        --readout linear_dense --probe_init scratch \\
        --neural_encoding --fmri_data_dir $SIFMRI_DATA_DIR

Output:
    {data_dir}/results/rsa/test_jepa_rsa_model-{uid}.csv            (per-layer sweep)
    {data_dir}/results/rsa/test_jepa_rsa_model-{uid}-{extra}.csv    (extra passes)
    {data_dir}/results/rsa/paper_jepa_rsa_model-{uid}.csv           (§3.2 summary)
    {data_dir}/results/rsa/paper_jepa_rsa_model-{uid}_cv.csv        (§3.2 CV diag)
    {data_dir}/results/rsa/test_ft_rsa_model-{uid}_{readout}_{probe_init}.csv
                                                                    (finetuned ckpt)
    {data_dir}/results/neural_encoding/model-{uid}_{readout}_{probe_init}.parquet
                                                                    (finetuned fMRI encoding)
"""

import os
import argparse
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.metrics import pairwise_distances
from scipy.stats import spearmanr

# Project/vendor imports -- identical to the official TimeSformer test_rsa_timesformer.py
from src.mri import Benchmark
from src import video_ops
from deepjuice.extraction import FeatureExtractor
from deepjuice.reduction import get_feature_map_srps
from deepjuice.model_zoo.options import get_deepjuice_model

# V-JEPA preprocess stack (matches neural_encoding_vjepa.py)
from pytorchvideo.transforms import (
    ApplyTransformToKey, ShortSideScale, UniformTemporalSubsample,
)
from torchvision.transforms import Compose, Lambda, CenterCrop
from torchvision.transforms._transforms_video import NormalizeVideo

load_dotenv()


# ---------------------------------------------------------------------------
# Model registry -- shared with neural_encoding_vjepa.py (minus tribev2)
# ---------------------------------------------------------------------------
# Meta released depth-4 attentive probes for V-JEPA 2 ViT-L K710 (1024-d) on
# SSv2 / Diving48 / EK100; the same probe family also runs on V-JEPA 2.1 ViT-L
# distilled (1024-d). V-JEPA 1 ViT-L K400 has the depth-1 K400 attn probe.
_META_ATTN_V2  = ['attn_ssv2', 'attn_diving48', 'attn_ek100']
_META_ATTN_V1  = ['attn_k400']      # alias for the existing k400_probe family
_LINEAR_EXTRA  = ['linear_dense']   # random-init Linear(D->128)+mean-pool sanity baseline

MODEL_REGISTRY = {
    'vjepa2.1-vitb-dist-384': {
        'deepjuice_uid': 'jepa_vjepa2_1_vitb_dist_384',
        'family': 'v2_1', 'batch_size': 32, 'embed_dim': 768,
        'supports_extras': ['hier_concat'] + _LINEAR_EXTRA,
    },
    'vjepa2.1-vitl-dist-384': {
        'deepjuice_uid': 'jepa_vjepa2_1_vitl_dist_384',
        'family': 'v2_1', 'batch_size': 8,  'embed_dim': 1024,
        'supports_extras': ['hier_concat'] + _META_ATTN_V2 + _LINEAR_EXTRA,
    },
    'vjepa2-vitl-k710': {
        'deepjuice_uid': 'jepa_vjepa2_vitl16_k710_256',
        'family': 'v2',   'batch_size': 8,  'embed_dim': 1024,
        'supports_extras': _META_ATTN_V2 + _LINEAR_EXTRA,
    },
    'vjepa2-ac-vitg': {
        'deepjuice_uid': 'jepa_vjepa2_ac_vitg_256',
        'family': 'v2',   'batch_size': 4,  'embed_dim': 1408,
        'supports_extras': _LINEAR_EXTRA,   # 1B encoder, no Meta probes match dim
    },
    'vjepa1-vitl-k400': {
        'deepjuice_uid': 'jepa_vjepa1_vitl16_k400',
        'family': 'v1',   'batch_size': 16, 'embed_dim': 1024,
        'supports_extras': ['k400_probe'] + _META_ATTN_V1 + _LINEAR_EXTRA,
    },
    'vjepa1-vitl-k400probe': {
        'deepjuice_uid': 'jepa_vjepa1_vitl16_k400',
        'family': 'v1',   'batch_size': 16, 'embed_dim': 1024,
        'supports_extras': ['k400_probe'] + _META_ATTN_V1 + _LINEAR_EXTRA,
    },
}

# V-JEPA 2.1 ViT-B pretraining recipe (per Meta's released cooldown_2_1 /
# pretrain_2_1 configs):  16 frames per clip, 256x256 crop, 4 fps temporal.
#   * CLIP_DURATION (frames)  = 16    (FeatureExtractor input_shape)
#   * H_RES / W_RES (px)      = 256   (pretrain crop_size)
#   * TARGET_FPS              = 4     (pretrain fps)
#   * CLIP_DURATION_SEC (s)   = 4.0   = CLIP_DURATION / TARGET_FPS
# The pytorchvideo dataloader is given CLIP_DURATION_SEC seconds; the
# UniformTemporalSubsample(CLIP_DURATION) then picks 16 evenly-spaced frames
# within that 4-second window, giving 4 fps by construction.
CLIP_DURATION = 16
CLIP_DURATION_SEC = 4.0
TARGET_FPS = CLIP_DURATION / CLIP_DURATION_SEC   # = 4.0
H_RES = W_RES = 256

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Behavioral RSA for V-JEPA models (human sim × model RSM)")

    p.add_argument('--data_dir', type=str, required=True,
                   help="Path to main data directory (same DATA_DIR as official test_rsa_timesformer.py).")
    p.add_argument('--raw_dir', type=str, required=True,
                   help="Path to similarity-judgements/raw directory.")
    p.add_argument('--interim_dir', type=str, required=True,
                   help="Path to similarity-judgements/interim directory.")
    p.add_argument('--checkpoints_dir', type=str, default=None,
                   help="Path to similarity-judgements/checkpoints (unused for V-JEPA, kept for parity).")

    p.add_argument('--model_name', nargs='+', required=True,
                   help="One or more V-JEPA model tags to run. For pretrained "
                        "evaluation, must be in this script's MODEL_REGISTRY. "
                        "For --checkpoint mode, can also be any tag from "
                        "finetune_vjepa_similarity.py's MODEL_REGISTRY.")
    p.add_argument('--extras', nargs='*', default=[],
                   choices=['hier_concat', 'k400_probe',
                            'attn_k400', 'attn_ssv2', 'attn_diving48', 'attn_ek100',
                            'linear_dense'],
                   help="Extra readout passes (auto-filtered to models that support them). "
                        "Meta-released probes loaded via PROBE_REGISTRY in "
                        "finetune_vjepa_similarity.py: attn_k400 (V-JEPA1 ViT-L K400, depth=1), "
                        "attn_ssv2/attn_diving48/attn_ek100 (V-JEPA2 ViT-L K710 depth=4). "
                        "linear_dense = per-token Linear(D->128)+mean-pool with random init "
                        "(sanity baseline; matches finetune readout shape).")

    # -- Finetuned-checkpoint mode (bypasses per_layer + paper protocols) ----
    p.add_argument('--checkpoint', type=str, default=None,
                   help="Path to best_model.pt from finetune_vjepa_similarity.py. "
                        "When set, rebuilds the trained JEPATripletModel, loads "
                        "the state dict, and scores the 128-d embedding on the "
                        "test set. --readout and --probe_init must match the "
                        "values used during training.")
    p.add_argument('--readout', type=str, default=None,
                   choices=['attn_probe', 'linear_dense', 'hier_concat'],
                   help="Readout used during finetuning (required with --checkpoint).")
    p.add_argument('--ablation_tag', type=str, default=None,
                   help="Optional ablation tag (e.g. 'triplet_only', 'rsa_only', "
                        "'hybrid'). Appended to output filenames and stored as "
                        "a CSV column so matched-budget ablation runs don't "
                        "overwrite each other.")
    p.add_argument('--probe_init', type=str, default='scratch',
                   help="probe_init used during finetuning "
                        "(scratch/ssv2/diving48/ek100/k400). Default: scratch.")
    p.add_argument('--ft_protocol', choices=['single', 'per_layer', 'both'],
                   default='single',
                   help="For --checkpoint mode: 'single' = score just the "
                        "trained 128-d embedding (default, fast); 'per_layer' "
                        "= FeatureExtractor sweep across all intermediate "
                        "layers (matches pretrained per_layer output); 'both' "
                        "= run both.")
    p.add_argument('--strip_head', action='store_true',
                   help="For --checkpoint mode: bypass the trained readout + "
                        "128-d projection head; score the LoRA-adapted backbone "
                        "only (last_hidden_state mean-pooled + L2-normalized). "
                        "Apples-to-apples with the pretrained baseline path. "
                        "Output filename suffixed with '_encoderonly'.")

    # -- Finetuned neural-encoding (fMRI brain-prediction) mode -------------
    p.add_argument('--neural_encoding', action='store_true',
                   help="For --checkpoint mode: instead of (or in addition to) "
                        "the RSA test, run an fMRI neural-encoding sweep. Loads "
                        "the SIfMRI_modeling Benchmark, runs FeatureExtractor "
                        "across all intermediate layers + the trained 128-d "
                        "embedding head, and writes per-voxel encoding scores "
                        "via src.neural_alignment.get_video_benchmarking_results. "
                        "Mirrors SIfMRI_modeling/encoding/neural_encoding_vjepa.py "
                        "but on the finetuned checkpoint.")
    p.add_argument('--fmri_data_dir', type=str,
                   default='/home/kgarci18/scratch4-lisik3/kgarci18/SIfMRI_modeling/data',
                   help="Path to SIfMRI_modeling/data (with interim/ReorganizefMRI/ "
                        "and raw/videos/). Used only when --neural_encoding is set.")
    p.add_argument('--ne_batch_size', type=int, default=16,
                   help="Batch size for the neural-encoding video dataloader "
                        "(default: 8). Decrease for the larger encoders.")
    p.add_argument('--ne_skip_rsa', action='store_true',
                   help="When --neural_encoding is set, skip the FT-RSA passes "
                        "and run only the neural-encoding sweep.")

    # -- Test counts regeneration -----------------------------------------
    p.add_argument('--regen_test_counts', action='store_true',
                   help="Rebuild test_df_counts.csv (integer pair-observation "
                        "counts) from raw triplet data before running RSA. "
                        "Fixes the observed issue where test_df_counts.csv got "
                        "overwritten with probability values, collapsing the "
                        "counts>0 mask.")
    p.add_argument('--regen_test_rsm', action='store_true',
                   help="Also rebuild sim_judg_test_rsm.csv from the same "
                        "triplet source (ensures RSM/counts consistency).")
    p.add_argument('--triplet_source', type=str, default="/home/kgarci18/code/similarity-judgments-finetuning/data/interim/similarity/all_triplets.csv",
                   help="Path to a triplets CSV for regeneration. If unset, "
                        "the script looks for test_triplets.csv / "
                        "all_triplets.csv / triplets.csv under interim/similarity/.")
    p.add_argument('--regen_only', action='store_true',
                   help="Regenerate counts/RSM and exit without running RSA.")

    p.add_argument('--memory_limit', type=str, default='25GB',
                   help="FeatureExtractor memory_limit.")
    p.add_argument('--protocol', choices=['per_layer', 'paper', 'both'], default='both',
                   help="'per_layer' (default) = diagnostic per-layer sweep matching the "
                        "Colab baseline cell 3.4 byte-for-byte; 'paper' = §3.2 protocol: "
                        "5-fold CV on 200-train → locked-layer test-set ρ + R²; "
                        "'both' = run and save both.")
    p.add_argument('--distance', choices=['correlation', 'cosine'], default='correlation',
                   help="Pairwise distance for model RSMs. Default 'correlation' matches "
                        "the Colab cell 3.4 and the released test_rsa_timesformer.py byte-for-byte. "
                        "Paper §3.2 Eq. 1 specifies 'cosine' -- code-vs-paper inconsistency.")
    p.add_argument('--k_folds', type=int, default=5,
                   help="CV folds for the paper protocol (default: 5, matches §3.2).")
    p.add_argument('--seed', type=int, default=42,
                   help="CV fold-split seed (default: 42).")

    return p.parse_args(argv)


def _bootstrap_dirs(args):
    g = globals()
    g['RAW_DIR']      = args.raw_dir.rstrip('/')
    g['INTERIM_DIR']  = args.interim_dir.rstrip('/')
    g['DATA_DIR']     = args.data_dir.rstrip('/')
    g['CHECKPOINTS_DIR'] = (args.checkpoints_dir or args.interim_dir).rstrip('/')

    os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


# ---------------------------------------------------------------------------
# Dataloader + human-RSM alignment -- byte-identical logic to official script
# ---------------------------------------------------------------------------

def _make_vjepa_preprocess():
    """V-JEPA preprocess pipeline (matches neural_encoding_vjepa.py)."""
    return ApplyTransformToKey(key='video', transform=Compose([
        UniformTemporalSubsample(CLIP_DURATION),
        Lambda(lambda x: x / 255.0),
        ShortSideScale(size=H_RES),
        CenterCrop(H_RES),
        NormalizeVideo(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]))


def _build_video_loader(batch_size, split='test'):
    """Build dataloader over the 50-test or 200-train videos.

    split='test' → raw/utils/test_stimulus_data.csv  (50 videos)
    split='train'→ raw/utils/train_stimulus_data.csv (200 videos)
    """
    stim_csv = os.path.join(DATA_DIR, f'raw/utils/{split}_stimulus_data.csv')
    benchmark = Benchmark(stimulus_data=stim_csv)
    benchmark.add_stimulus_path(os.path.join(DATA_DIR, 'raw/videos/'), extension='mp4')
    preprocess = _make_vjepa_preprocess()
    # video_ops.get_video_loader's second positional arg is clip_duration in
    # SECONDS (pytorchvideo's UniformClipSampler). We want a 4-second window
    # so UniformTemporalSubsample(16) below lands on 4 fps exactly.
    dl = video_ops.get_video_loader(benchmark.stimulus_data['stimulus_path'],
                                    CLIP_DURATION_SEC, preprocess, batch_size=batch_size)
    return benchmark, dl


def _align_human_matrix(benchmark, rsm_path, counts_path, mapping_path, split='test'):
    """Load human (sim, counts) matrices and reorder them to dataloader order.

    Returns:
        (human_sim_aligned, human_counts_aligned)   -- both (N, N) ndarrays
    """
    mapping = pd.read_csv(mapping_path, index_col=0)
    dl_paths = list(benchmark.stimulus_data['stimulus_path'])
    dl_ids = []
    for p in dl_paths:
        stem = Path(p).stem + '.mp4'
        match = mapping.index[mapping['video_name'].eq(stem)]
        if len(match) == 0:
            raise ValueError(f"Video {stem} not found in mapping.")
        dl_ids.append(int(match[0]))

    human_sim    = pd.read_csv(rsm_path).values
    human_counts = pd.read_csv(counts_path).values

    split_list = pd.read_csv(os.path.join(DATA_DIR, f"raw/utils/{split}.csv"))
    # test.csv / train.csv provide the row order of the human RSM via 'index'
    split_idx = split_list['index'].astype(int).tolist()

    # Handle pre-sliced (50×50 / 200×200) OR full-matrix (250×250) CSV inputs.
    # When counts was saved as the full 250×250 matrix (as happened on Rockfish),
    # indexing it with dl_pos (values 0..N-1) would silently return a wrong
    # slice (counts for vid_ids 0..N-1 instead of for the split's vid_ids).
    # Slice up front using split_idx so both matrices land in split-index order.
    if human_sim.shape[0] != len(split_idx):
        human_sim = human_sim[np.ix_(split_idx, split_idx)]
    if human_counts.shape[0] != len(split_idx):
        human_counts = human_counts[np.ix_(split_idx, split_idx)]

    pos_in_split = {vid: i for i, vid in enumerate(split_idx)}
    missing = [vid for vid in dl_ids if vid not in pos_in_split]
    if missing:
        raise ValueError(
            f"These dataloader IDs are not in the {split} split: {missing}"
        )
    dl_pos = [pos_in_split[vid] for vid in dl_ids]

    human_sim    = human_sim[np.ix_(dl_pos, dl_pos)]
    human_counts = human_counts[np.ix_(dl_pos, dl_pos)]
    return human_sim, human_counts


def _flatten_mask(human_sim, human_counts):
    """Upper-triangle flatten with counts-based observation mask."""
    n = human_sim.shape[0]
    tri = np.triu_indices(n, k=1)
    mask = human_counts[tri] > 0
    human_flat = human_sim[tri][mask]
    return human_flat, tri, mask


def _align_mask_to_loader(benchmark, rsm_path, counts_path, mapping_path):
    """Backward-compat wrapper: align test RSM + return flattened masked form."""
    human_sim, human_counts = _align_human_matrix(
        benchmark, rsm_path, counts_path, mapping_path, split='test'
    )
    return _flatten_mask(human_sim, human_counts)


# ---------------------------------------------------------------------------
# Test-counts regeneration
# ---------------------------------------------------------------------------
# The saved `test_df_counts.csv` has historically been overwritten with a
# probability matrix instead of an integer pair-observation count matrix. That
# breaks the (counts > 0) mask logic -- pairs that were observed but always
# voted "odd one out" (P=0) get silently dropped. This helper rebuilds the
# integer counts (and optionally the probability RSM) directly from the raw
# test-set triplets, so the mask captures every observed pair.

def _locate_test_triplets(interim_dir, source_csv=None):
    """Return a path to a triplets CSV usable for rebuilding test counts."""
    candidates = ["/home/kgarci18/code/similarity-judgments-finetuning/data/interim/similarity/all_triplets.csv"]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(
        "Could not locate a triplets CSV for regeneration. Looked for:\n  "
        + "\n  ".join(candidates)
        + "\nPass --triplet_source <path> to override."
    )


def _regenerate_test_counts(test_counts_path, test_rsm_path=None,
                            source_csv=None, regen_rsm=False):
    """Rebuild the integer test-counts matrix (and optionally the test RSM)
    from raw triplet data.

    Filters a triplet CSV to pure-test triplets (all 3 stimuli in the 50-video
    test set + choice in the triplet + 3 distinct stimuli), then tallies
    pair-observation counts and similarity counts using the same math as
    `build_rsm_and_counts` in finetune_vjepa_similarity.py.

    Writes a 250x250 integer counts CSV (compatible with _align_human_matrix's
    shape-auto-detect path). If regen_rsm=True, also writes a 50x50 probability
    RSM in the current `sim_judg_test_rsm.csv` format (diag=1, off-diag=P).
    """
    test_ids_csv = os.path.join(DATA_DIR, "raw/utils/test.csv")
    test_ids = sorted(pd.read_csv(test_ids_csv)['index'].astype(int).tolist())
    test_id_set = set(test_ids)
    print(f"[regen] test IDs: {len(test_ids)} videos from {test_ids_csv}")

    src = _locate_test_triplets(INTERIM_DIR, source_csv=source_csv)
    print(f"[regen] reading triplets from {src}")
    trips = pd.read_csv(src)

    cols = ['stim1_name', 'stim2_name', 'stim3_name', 'choice']
    for col in cols:
        if col not in trips.columns:
            raise ValueError(f"[regen] {src} missing column '{col}'")
        trips[col] = pd.to_numeric(trips[col], errors='coerce')
    trips = trips.dropna(subset=cols).copy()
    for col in cols:
        trips[col] = trips[col].astype(int)
    print(f"[regen] total triplets in source: {len(trips)}")

    # Pure-test triplets only
    pure_test = trips[
        trips['stim1_name'].isin(test_id_set) &
        trips['stim2_name'].isin(test_id_set) &
        trips['stim3_name'].isin(test_id_set) &
        trips['choice'].isin(test_id_set)
    ].copy()
    # 3 distinct stimuli + choice in triplet (valid Meadows trial)
    def _is_valid(row):
        s = {int(row['stim1_name']), int(row['stim2_name']), int(row['stim3_name'])}
        return len(s) == 3 and int(row['choice']) in s
    keep = pure_test.apply(_is_valid, axis=1) if len(pure_test) else pd.Series([], dtype=bool)
    pure_test = pure_test[keep].reset_index(drop=True)
    print(f"[regen] pure-test valid triplets: {len(pure_test)}")

    # Tally pair-observation + similarity counts on the full 250x250 grid so
    # _align_human_matrix's shape-detect branch (250,250 -> slice) still works.
    pair_cnt = np.zeros((250, 250), dtype=np.int32)
    sim_cnt  = np.zeros((250, 250), dtype=np.int32)
    for _, row in pure_test.iterrows():
        s1, s2, s3, c = (int(row['stim1_name']), int(row['stim2_name']),
                         int(row['stim3_name']), int(row['choice']))
        for a, b in ((s1, s2), (s1, s3), (s2, s3)):
            pair_cnt[a, b] += 1
            pair_cnt[b, a] += 1
        a, b = list({s1, s2, s3} - {c})
        sim_cnt[a, b] += 1
        sim_cnt[b, a] += 1

    os.makedirs(os.path.dirname(test_counts_path), exist_ok=True)
    pd.DataFrame(pair_cnt, index=range(250), columns=range(250)).to_csv(
        test_counts_path, index=False
    )
    off = pair_cnt[~np.eye(250, dtype=bool)]
    test_slice = pair_cnt[np.ix_(test_ids, test_ids)]
    test_off = test_slice[~np.eye(50, dtype=bool)]
    print(f"[regen] wrote {test_counts_path}")
    print(f"  total off-diag observations: {int(off.sum())}  "
          f"(implied triplets = {int(off.sum() / 6)})")
    print(f"  test-slice pairs observed:   {int((test_off > 0).sum())} / 2450  "
          f"(max obs/pair = {int(test_off.max())})")

    if regen_rsm and test_rsm_path:
        p = np.divide(sim_cnt.astype(np.float32), pair_cnt.astype(np.float32),
                      out=np.zeros_like(sim_cnt, dtype=np.float32),
                      where=pair_cnt > 0)
        np.fill_diagonal(p, 1.0)
        rsm_50 = p[np.ix_(test_ids, test_ids)]
        pd.DataFrame(rsm_50, columns=test_ids).to_csv(test_rsm_path, index=False)
        off_sim = rsm_50[~np.eye(50, dtype=bool)]
        print(f"[regen] wrote {test_rsm_path}")
        print(f"  off-diag nonzero P(similar): {int((off_sim > 0).sum())} / 2450")

    return test_counts_path


# ---------------------------------------------------------------------------
# Extra-pass wrappers -- ported verbatim from neural_encoding_vjepa.py
# ---------------------------------------------------------------------------

class VJEPA21HierConcatPooled(nn.Module):
    """Paper-canonical hier-concat readout for V-JEPA 2.1 (arXiv:2603.14482)."""

    def __init__(self, jepa_model):
        super().__init__()
        self.jepa = jepa_model
        enc = jepa_model.encoder
        assert hasattr(enc, 'norms_block') and hasattr(enc, 'video_mod_embed'), \
            'Wrapper requires V-JEPA 2.1 encoder (VisionTransformerEncoderV21).'
        self.hier_layers = list(enc.hierarchical_layers)
        self.hier_set = set(self.hier_layers)
        self.hier_index = {h: i for i, h in enumerate(self.hier_layers)}
        self.embed_dim = enc.norms_block[0].normalized_shape[0]

    def forward(self, x):
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        enc = self.jepa.encoder
        _, _, T, H, W = x.shape
        T_p = T // enc.tubelet_size
        H_p = H // enc.patch_size
        W_p = W // enc.patch_size
        x = enc.patch_embed(x)
        x = x + enc.video_mod_embed
        outs = []
        for i, blk in enumerate(enc.blocks):
            x = blk(x, T=T_p, H_patches=H_p, W_patches=W_p)
            if i in self.hier_set:
                normed = enc.norms_block[self.hier_index[i]](x)
                outs.append(normed.mean(dim=1))
        return torch.cat(outs, dim=-1)


def _build_k400_probe(dev):
    """Download + load Meta's K400 attentive probe for V-JEPA 1 ViT-L/16."""
    class _MLP(nn.Module):
        def __init__(self, dim, hidden):
            super().__init__()
            self.fc1 = nn.Linear(dim, hidden); self.act = nn.GELU(); self.fc2 = nn.Linear(hidden, dim)
        def forward(self, x): return self.fc2(self.act(self.fc1(x)))

    class CrossAttention(nn.Module):
        def __init__(self, dim, num_heads=16):
            super().__init__()
            self.num_heads = num_heads; self.head_dim = dim // num_heads
            self.scale = self.head_dim ** -0.5
            self.q = nn.Linear(dim, dim); self.kv = nn.Linear(dim, dim * 2); self.proj = nn.Linear(dim, dim)
        def forward(self, q, x):
            B, N, C = q.shape; S = x.shape[1]
            q_out  = self.q(q).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kv_out = self.kv(x).reshape(B, S, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv_out[0], kv_out[1]
            attn = (q_out @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(B, N, C)
            return self.proj(out)

    class CrossAttentionBlock(nn.Module):
        def __init__(self, dim, num_heads=16, mlp_ratio=4.0):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim); self.xattn = CrossAttention(dim, num_heads)
            self.norm2 = nn.LayerNorm(dim); self.mlp = _MLP(dim, int(dim * mlp_ratio))
        def forward(self, q, x):
            q = q + self.xattn(self.norm1(q), x)
            q = q + self.mlp(self.norm2(q))
            return q

    class AttentiveProbe(nn.Module):
        def __init__(self, embed_dim=1024, num_heads=16, num_queries=1, mlp_ratio=4.0):
            super().__init__()
            self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
            nn.init.trunc_normal_(self.query_tokens, std=0.02)
            self.cross_attention_block = CrossAttentionBlock(embed_dim, num_heads, mlp_ratio)
        def forward(self, x):
            q = self.query_tokens.expand(x.shape[0], -1, -1)
            return self.cross_attention_block(q, x).squeeze(1)

    PROBE_URL = 'https://dl.fbaipublicfiles.com/jepa/vitl16/k400-probe.pth.tar'
    cache = os.path.expanduser('~/.cache/torch/hub/checkpoints/vjepa1_vitl16_k400_probe.pth.tar')
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if not os.path.exists(cache):
        print(f'Downloading K400 probe -> {cache}')
        torch.hub.download_url_to_file(PROBE_URL, cache)
    ckpt = torch.load(cache, map_location='cpu', weights_only=False)
    sd = ckpt.get('classifier', ckpt.get('model', ckpt)) if isinstance(ckpt, dict) else ckpt
    cleaned = {}
    for k, v in sd.items():
        key = k
        for prefix in ('module.', 'pooler.', 'classifier.'):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = v
    probe = AttentiveProbe(embed_dim=1024, num_heads=16)
    probe.load_state_dict(cleaned, strict=False)
    return probe.to(dev).eval()


class VJEPAWithProbe(nn.Module):
    def __init__(self, jepa_model, probe):
        super().__init__()
        self.jepa = jepa_model; self.probe = probe

    def forward(self, x):
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        z = self.jepa(x)
        if hasattr(z, 'last_hidden_state'):
            z = z.last_hidden_state
        return self.probe(z)


# ---------------------------------------------------------------------------
# Meta linear-dense + attentive-probe wrappers (paper-faithful from
# finetune_vjepa_similarity.py). For pretrained eval we attach the probe
# without finetuning: the linear-dense readout will be random-init (so it
# functions only as a sanity baseline), while the attentive probes load
# Meta-released checkpoints (SSv2 / Diving48 / EK100 / K400) that were
# trained on action recognition -- their pre-classification embedding is the
# RSA-relevant feature.
# ---------------------------------------------------------------------------

def _import_meta_probe_components():
    """Lazy-import MetaAttentivePooler + PROBE_REGISTRY from the finetune
    runner so we share probe URLs and the exact module layout that the
    released state_dicts expect."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))
    from finetune_vjepa_similarity import (  # noqa: E402
        MetaAttentivePooler, PROBE_REGISTRY, _peek_probe_num_queries,
    )
    return MetaAttentivePooler, PROBE_REGISTRY, _peek_probe_num_queries


def _build_meta_attn_probe(probe_init, embed_dim, dev):
    """Download + load a Meta attentive probe by `probe_init` key
    ('ssv2'|'diving48'|'ek100'|'k400'). Returns the probe in eval mode."""
    MetaAttentivePooler, PROBE_REGISTRY, _peek = _import_meta_probe_components()
    if probe_init not in PROBE_REGISTRY:
        raise ValueError(f'Unknown probe_init {probe_init!r}; '
                         f'available: {sorted(PROBE_REGISTRY)}')
    url, depth, _native_enc, probe_dim = PROBE_REGISTRY[probe_init]
    if probe_dim != embed_dim:
        raise ValueError(
            f'Probe {probe_init!r} embed_dim={probe_dim} != encoder embed_dim={embed_dim}. '
            f'Skip this extra for the current model.'
        )
    cache = os.path.expanduser(
        '~/.cache/torch/hub/checkpoints/' + url.rsplit('/', 1)[-1]
    )
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if not os.path.exists(cache):
        print(f'Downloading Meta {probe_init} probe -> {cache}')
        torch.hub.download_url_to_file(url, cache)
    n_queries = _peek(url, device='cpu')   # EK100=3 (verb/noun/action), else 1
    probe = MetaAttentivePooler(
        num_queries=n_queries, embed_dim=embed_dim,
        num_heads=16, mlp_ratio=4.0, depth=depth,
    )
    ckpt = torch.load(cache, map_location='cpu', weights_only=False)
    sd = ckpt.get('classifier', ckpt.get('model', ckpt)) if isinstance(ckpt, dict) else ckpt
    cleaned = {}
    for k, v in sd.items():
        key = k
        for prefix in ('module.', 'pooler.', 'classifier.'):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = v
    missing, unexpected = probe.load_state_dict(cleaned, strict=False)
    print(f'  Meta probe ({probe_init}, depth={depth}, n_queries={n_queries}): '
          f'missing={len(missing)} unexpected={len(unexpected)}')
    return probe.to(dev).eval()


class VJEPAWithMetaAttnProbe(nn.Module):
    """Encoder + MetaAttentivePooler. Returns the post-probe query-token(s),
    flattened to (B, n_queries * embed_dim) so RSA gets a single vector
    per video (matches finetune_vjepa_similarity.py's attn_probe path)."""
    def __init__(self, jepa_model, probe):
        super().__init__()
        self.jepa = jepa_model
        self.probe = probe

    def forward(self, x):
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        z = self.jepa(x)
        if hasattr(z, 'last_hidden_state'):
            z = z.last_hidden_state
        q = self.probe(z)                   # (B, n_queries, D)
        return q.reshape(q.shape[0], -1)    # flatten queries


class VJEPAWithLinearDense(nn.Module):
    """Per-token Linear(embed_dim -> out_dim) + mean-pool over tokens.
    Mirrors the `linear_dense` readout in finetune_vjepa_similarity.py.
    For pretrained eval the Linear is random-init -- this is a sanity
    baseline showing what the encoder gives through a random projection
    of the same shape as the trained readout."""
    def __init__(self, jepa_model, embed_dim, out_dim=128, seed=0):
        super().__init__()
        g = torch.Generator(device='cpu').manual_seed(seed)
        self.jepa = jepa_model
        self.proj = nn.Linear(embed_dim, out_dim)
        # Deterministic re-init so multiple runs reuse the same random weights.
        with torch.no_grad():
            nn.init.trunc_normal_(self.proj.weight, std=0.02, generator=g)
            nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        z = self.jepa(x)
        if hasattr(z, 'last_hidden_state'):
            z = z.last_hidden_state
        # z: (B, N_tokens, D) -> (B, N, out) -> mean over tokens -> (B, out)
        return self.proj(z).mean(dim=1)


# ---------------------------------------------------------------------------
# Core RSA loop -- same metric / SRP-vs-noSRP contrast as official script
# ---------------------------------------------------------------------------

def _extract_and_score(model_for_extract, model_uid, dataloader,
                       human_flat_masked, tri, mask_obs, memory_limit,
                       distance='correlation'):
    extractor = FeatureExtractor(
        model_for_extract, dataloader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=(CLIP_DURATION, 3, H_RES, W_RES),
    )

    results = {}
    print(f'Starting per-layer RSA for {model_uid} (distance={distance})...')
    for feature_maps in tqdm(extractor, desc='Extractor Batch'):
        for fmap_uid, fmap in tqdm(feature_maps.items(), desc='Model Layer', leave=False):
            no_rsm = 1 - pairwise_distances(fmap.cpu().numpy(), metric=distance)
            fmap_srp = get_feature_map_srps(fmap, device=device)
            rsm      = 1 - pairwise_distances(fmap_srp.cpu().numpy(), metric=distance)

            no_flat  = no_rsm[tri][mask_obs]
            srp_flat = rsm[tri][mask_obs]

            r_srp, p_srp = spearmanr(human_flat_masked, srp_flat)
            r_no,  p_no  = spearmanr(human_flat_masked, no_flat)
            results[fmap_uid] = (r_srp, p_srp, r_no, p_no)

    df = pd.DataFrame(
        results,
        index=["Spearman Correlation", "P-value", "Spearman Correlation No SRP", "P-value No SRP"],
    ).T
    # Paper Fig. 2 reports R² = ρ² ("explained variance"). Signed to flag
    # negative correlations, which still square to positive R² in the paper.
    df["R2"]             = df["Spearman Correlation"] ** 2
    df["R2 No SRP"]      = df["Spearman Correlation No SRP"] ** 2
    df["is_significant"]        = df["P-value"] <= 0.05
    df["is_significant_no_srp"] = df["P-value No SRP"] <= 0.05
    df['model_uid']     = model_uid
    df['ft_set']        = 'pretrained'
    df['train_set']     = 'test'
    df['ft_approach']   = 'none'
    df['ft_epoch']      = 0
    df['date_executed'] = datetime.now().strftime("%Y%m%d-%H%M%S")
    return df


# ---------------------------------------------------------------------------
# Paper protocol (§3.2): 5-fold CV on 200 train → lock best layer → eval on 50
# ---------------------------------------------------------------------------

def _extract_features_by_layer(model_for_extract, dataloader, memory_limit):
    """Run FeatureExtractor and return {layer_uid: (fmap_np, fmap_srp_np)} --
    one entry per layer, each an (N, D) numpy array covering ALL samples the
    dataloader yields.
    """
    extractor = FeatureExtractor(
        model_for_extract, dataloader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=(CLIP_DURATION, 3, H_RES, W_RES),
    )
    features = {}
    for feature_maps in tqdm(extractor, desc='Extractor (layer groups)'):
        for fmap_uid, fmap in feature_maps.items():
            fmap_np     = fmap.cpu().numpy()
            fmap_srp_np = get_feature_map_srps(fmap, device=device).cpu().numpy()
            features[fmap_uid] = (fmap_np, fmap_srp_np)
    return features


def _cv_best_layer(features, human_sim, human_counts, k_folds=5, seed=42,
                   distance='correlation'):
    """5-fold CV over video indices. For each (layer, fold):
        - build model RSM on the 4-fold training-fold videos,
        - compute Spearman ρ against the same subset of the human RSM.
    Return (best_srp_uid, best_no_uid, per_layer_cv_scores).
    """
    n = human_sim.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fold_size = n // k_folds
    folds = []
    for i in range(k_folds):
        start = i * fold_size
        end   = (i + 1) * fold_size if i < k_folds - 1 else n
        folds.append(perm[start:end])

    layer_scores = {}
    for fmap_uid, (fmap_np, fmap_srp_np) in tqdm(features.items(), desc='CV per layer'):
        srp_rhos, no_rhos = [], []
        for test_fold in folds:
            train_mask = np.ones(n, dtype=bool)
            train_mask[test_fold] = False
            tr_ids = np.where(train_mask)[0]

            model_rsm_srp = 1 - pairwise_distances(fmap_srp_np[tr_ids], metric=distance)
            model_rsm_no  = 1 - pairwise_distances(fmap_np[tr_ids],     metric=distance)

            h_sim = human_sim[np.ix_(tr_ids, tr_ids)]
            h_cnt = human_counts[np.ix_(tr_ids, tr_ids)]
            h_flat, tri, mask = _flatten_mask(h_sim, h_cnt)
            if mask.sum() == 0:
                continue
            m_srp = model_rsm_srp[tri][mask]
            m_no  = model_rsm_no[tri][mask]
            r_srp, _ = spearmanr(h_flat, m_srp)
            r_no,  _ = spearmanr(h_flat, m_no)
            srp_rhos.append(r_srp); no_rhos.append(r_no)

        layer_scores[fmap_uid] = {
            'mean_srp': float(np.mean(srp_rhos)) if srp_rhos else np.nan,
            'std_srp':  float(np.std(srp_rhos))  if srp_rhos else np.nan,
            'mean_no':  float(np.mean(no_rhos))  if no_rhos  else np.nan,
            'std_no':   float(np.std(no_rhos))   if no_rhos  else np.nan,
        }

    best_srp = max(layer_scores, key=lambda k: (layer_scores[k]['mean_srp']
                                                if not np.isnan(layer_scores[k]['mean_srp']) else -np.inf))
    best_no  = max(layer_scores, key=lambda k: (layer_scores[k]['mean_no']
                                                if not np.isnan(layer_scores[k]['mean_no']) else -np.inf))
    return best_srp, best_no, layer_scores


def _score_locked_layer(test_features, best_layer_srp, best_layer_no,
                        test_human_sim, test_human_counts, distance='correlation'):
    """Evaluate the CV-selected layer on the 50-test set and return a dict
    ready to serialize as a single-row summary.
    """
    h_flat, tri, mask = _flatten_mask(test_human_sim, test_human_counts)

    srp_np = test_features[best_layer_srp][1]
    rsm_srp = 1 - pairwise_distances(srp_np, metric=distance)
    r_srp, p_srp = spearmanr(h_flat, rsm_srp[tri][mask])

    no_np = test_features[best_layer_no][0]
    rsm_no = 1 - pairwise_distances(no_np, metric=distance)
    r_no, p_no = spearmanr(h_flat, rsm_no[tri][mask])

    return {
        'locked_layer_srp':      best_layer_srp,
        'test_spearman_srp':     float(r_srp),
        'test_pvalue_srp':       float(p_srp),
        'test_R2_srp':           float(r_srp) ** 2,
        'locked_layer_no_srp':   best_layer_no,
        'test_spearman_no_srp':  float(r_no),
        'test_pvalue_no_srp':    float(p_no),
        'test_R2_no_srp':        float(r_no) ** 2,
    }


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_jepa_main(model_name, rsm_path, counts_path, memory_limit,
                  distance='correlation'):
    cfg = MODEL_REGISTRY[model_name]
    print(f"\n🧪 [TEST] V-JEPA RSA (masked) — {model_name} | uid={cfg['deepjuice_uid']}")
    mapping_path = os.path.join(DATA_DIR, 'raw/utils/video_mapping.csv')

    benchmark, dataloader = _build_video_loader(cfg['batch_size'])
    human_flat_masked, tri, mask_obs = _align_mask_to_loader(
        benchmark, rsm_path, counts_path, mapping_path
    )

    print(f"Loading V-JEPA via DeepJuice: {cfg['deepjuice_uid']}")
    jepa, _ = get_deepjuice_model(cfg['deepjuice_uid'])
    jepa.to(device).eval()
    jepa.requires_grad_(False)
    print(f"  Model loaded: {type(jepa).__name__}")

    df = _extract_and_score(jepa, model_name, dataloader,
                            human_flat_masked, tri, mask_obs, memory_limit,
                            distance=distance)

    save_csv = os.path.join(DATA_DIR, f"results/rsa/test_jepa_rsa_model-{model_name}.csv")
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)
    df.to_csv(save_csv)
    print(f"[OK] Saved → {save_csv}")

    # Auto-run K400 probe pass for the 'vjepa1-vitl-k400probe' tag (notebook parity).
    auto_extras = ['k400_probe'] if model_name == 'vjepa1-vitl-k400probe' else []
    for extra in auto_extras:
        run_jepa_extra(model_name, extra, rsm_path, counts_path, memory_limit,
                       preloaded_jepa=jepa, distance=distance)

    return jepa  # returned so caller can reuse for explicit --extras pass


def run_jepa_extra(model_name, extra_type, rsm_path, counts_path, memory_limit,
                   preloaded_jepa=None, distance='correlation'):
    cfg = MODEL_REGISTRY[model_name]
    if extra_type not in cfg['supports_extras']:
        print(f"Skipping extra '{extra_type}' for {model_name} (not supported).")
        return
    print(f"\n🧪 [EXTRA] {model_name} → {extra_type}")

    mapping_path = os.path.join(DATA_DIR, 'raw/utils/video_mapping.csv')
    benchmark, dataloader = _build_video_loader(cfg['batch_size'])
    human_flat_masked, tri, mask_obs = _align_mask_to_loader(
        benchmark, rsm_path, counts_path, mapping_path
    )

    if preloaded_jepa is None:
        jepa, _ = get_deepjuice_model(cfg['deepjuice_uid'])
        jepa.to(device).eval(); jepa.requires_grad_(False)
    else:
        jepa = preloaded_jepa

    if extra_type == 'hier_concat':
        wrapper = VJEPA21HierConcatPooled(jepa).to(device).eval()
    elif extra_type == 'k400_probe':
        # Existing V-JEPA1 K400 attentive-probe path (kept for backwards-compat).
        probe   = _build_k400_probe(device)
        wrapper = VJEPAWithProbe(jepa, probe).to(device).eval()
    elif extra_type in ('attn_k400', 'attn_ssv2', 'attn_diving48', 'attn_ek100'):
        # Meta-released attentive probes via PROBE_REGISTRY.
        probe_init = extra_type.split('_', 1)[1]   # attn_ssv2 -> ssv2
        embed_dim  = cfg['embed_dim']
        probe = _build_meta_attn_probe(probe_init, embed_dim, device)
        wrapper = VJEPAWithMetaAttnProbe(jepa, probe).to(device).eval()
    elif extra_type == 'linear_dense':
        embed_dim = cfg['embed_dim']
        wrapper = VJEPAWithLinearDense(jepa, embed_dim, out_dim=128).to(device).eval()
    else:
        raise ValueError(f"Unknown extra_type {extra_type!r}")

    extra_uid = f"{model_name}-{extra_type}"
    df = _extract_and_score(wrapper, extra_uid, dataloader,
                            human_flat_masked, tri, mask_obs, memory_limit,
                            distance=distance)

    save_csv = os.path.join(DATA_DIR, f"results/rsa/test_jepa_rsa_model-{extra_uid}.csv")
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)
    df.to_csv(save_csv)
    print(f"[OK] Saved → {save_csv}")


def run_jepa_paper_protocol(model_name, train_rsm_path, train_counts_path,
                            test_rsm_path, test_counts_path, memory_limit,
                            k_folds=5, seed=42, preloaded_jepa=None,
                            distance='correlation'):
    """Paper §3.2 protocol:
        1. Extract features on the 200-video train split
        2. 5-fold CV per layer → lock best layer (separately for SRP & no-SRP)
        3. Extract features on the 50-video test split at that locked layer
        4. Report Spearman ρ and R² = ρ² on the test set

    Writes two CSVs:
        results/rsa/paper_jepa_rsa_model-<name>.csv       (single-row summary)
        results/rsa/paper_jepa_rsa_model-<name>_cv.csv    (per-layer CV diagnostics)
    """
    cfg = MODEL_REGISTRY[model_name]
    print(f"\n🧪 [PAPER] V-JEPA RSA CV-locked protocol — {model_name}")
    mapping_path = os.path.join(DATA_DIR, 'raw/utils/video_mapping.csv')

    # --- Load model --------------------------------------------------------
    if preloaded_jepa is None:
        print(f"Loading V-JEPA via DeepJuice: {cfg['deepjuice_uid']}")
        jepa, _ = get_deepjuice_model(cfg['deepjuice_uid'])
        jepa.to(device).eval(); jepa.requires_grad_(False)
    else:
        jepa = preloaded_jepa

    # --- Train: extract features + CV layer selection ---------------------
    print('Building train (200-video) dataloader + human RSM...')
    train_bm, train_dl = _build_video_loader(cfg['batch_size'], split='train')
    train_sim, train_counts = _align_human_matrix(
        train_bm, train_rsm_path, train_counts_path, mapping_path, split='train'
    )
    print('Extracting train features...')
    train_features = _extract_features_by_layer(jepa, train_dl, memory_limit)

    print(f'Running {k_folds}-fold CV per layer...')
    best_srp, best_no, cv_scores = _cv_best_layer(
        train_features, train_sim, train_counts,
        k_folds=k_folds, seed=seed, distance=distance,
    )
    print(f'  Locked (SRP):    {best_srp}  CV mean ρ = {cv_scores[best_srp]["mean_srp"]:.4f}')
    print(f'  Locked (no SRP): {best_no}   CV mean ρ = {cv_scores[best_no]["mean_no"]:.4f}')

    # Free train features before test pass (they can be large).
    del train_features
    import gc as _gc
    _gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Test: extract features + score at locked layer -------------------
    print('Building test (50-video) dataloader + human RSM...')
    test_bm, test_dl = _build_video_loader(cfg['batch_size'], split='test')
    test_sim, test_counts = _align_human_matrix(
        test_bm, test_rsm_path, test_counts_path, mapping_path, split='test'
    )
    print('Extracting test features...')
    test_features = _extract_features_by_layer(jepa, test_dl, memory_limit)

    summary = _score_locked_layer(test_features, best_srp, best_no,
                                  test_sim, test_counts, distance=distance)
    summary.update({
        'model_uid':     model_name,
        'cv_mean_srp':   cv_scores[best_srp]['mean_srp'],
        'cv_std_srp':    cv_scores[best_srp]['std_srp'],
        'cv_mean_no':    cv_scores[best_no]['mean_no'],
        'cv_std_no':     cv_scores[best_no]['std_no'],
        'k_folds':       k_folds,
        'seed':          seed,
        'distance':      distance,
        'ft_set':        'pretrained',
        'ft_approach':   'none',
        'date_executed': datetime.now().strftime("%Y%m%d-%H%M%S"),
    })

    # --- Save summary + per-layer CV diagnostics --------------------------
    summary_csv = os.path.join(DATA_DIR, f"results/rsa/paper_jepa_rsa_model-{model_name}.csv")
    os.makedirs(os.path.dirname(summary_csv), exist_ok=True)
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)
    print(f"[OK] Saved summary → {summary_csv}")

    cv_df = pd.DataFrame.from_dict(cv_scores, orient='index')
    cv_df.index.name = 'layer_uid'
    cv_df['model_uid'] = model_name
    cv_csv = os.path.join(DATA_DIR, f"results/rsa/paper_jepa_rsa_model-{model_name}_cv.csv")
    cv_df.to_csv(cv_csv)
    print(f"[OK] Saved CV diagnostics → {cv_csv}")

    return jepa


# ---------------------------------------------------------------------------
# Finetuned-checkpoint evaluation
# ---------------------------------------------------------------------------

def _strip_ddp_prefix(state_dict, prefix='module.'):
    return {k[len(prefix):] if k.startswith(prefix) else k: v
            for k, v in state_dict.items()}


def _load_finetuned_model(model_name, checkpoint_path, readout, probe_init):
    """Rebuild JEPATripletModel + load checkpoint. Shared between the single
    and per_layer finetuned-eval code paths."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))
    from finetune_vjepa_similarity import JEPATripletModel  # noqa: E402

    model = JEPATripletModel(
        model_name=model_name, readout=readout,
        probe_init=probe_init, probe_frozen=True,
    ).to(device).eval()

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    state = _strip_ddp_prefix(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  loaded: missing={len(missing)} unexpected={len(unexpected)}")
    if missing and len(missing) <= 20:
        for k in missing: print(f"    missing:    {k}")
    if unexpected and len(unexpected) <= 20:
        for k in unexpected: print(f"    unexpected: {k}")
    return model


class _FinetunedEncoderOnly(nn.Module):
    """Wraps a finetuned JEPATripletModel to expose the LoRA-adapted backbone
    only — no readout (probe / linear_dense / hier_concat), no 128-d projection
    head. Replicates JEPATripletModel.forward up to (and not including) the
    readout module: ImageNet norm → backbone last_hidden_state → mean-pool
    over tokens → L2-normalize. Output: (B, embed_dim).

    Use this to evaluate "what the LoRA-adapted encoder learned" independently
    of what the trained projection head learned to project onto. The pretrained
    baseline path uses the same operation (norm + backbone + mean-pool); the
    only difference is whether LoRA + readout training has been applied to the
    backbone.
    """
    def __init__(self, jepa_triplet_model):
        super().__init__()
        self.jtm = jepa_triplet_model

    def forward(self, x):
        # Match JEPATripletModel.forward's normalization buffers.
        x = (x - self.jtm._mean) / (self.jtm._std + 1e-8)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            z = self.jtm.backbone(x)
            if hasattr(z, 'last_hidden_state'):
                z = z.last_hidden_state
            emb = z.mean(dim=1) if z.dim() == 3 else z
        return F.normalize(emb.float(), p=2, dim=-1)


def _load_test_human(test_rsm_path, test_counts_path):
    """Load + slice the 50x50 human test RSM and (optional-250x250) counts."""
    human_df = pd.read_csv(test_rsm_path)
    test_ids = [int(c) for c in human_df.columns]
    human_sim = human_df.values.astype(np.float32)
    assert human_sim.shape == (50, 50), human_sim.shape

    counts_raw = pd.read_csv(test_counts_path).values
    if counts_raw.shape == (250, 250):
        counts = counts_raw[np.ix_(test_ids, test_ids)]
    else:
        counts = counts_raw
    assert counts.shape == (50, 50), counts.shape
    return test_ids, human_sim, counts


def run_jepa_finetuned_per_layer(model_name, checkpoint_path, readout, probe_init,
                                 test_rsm_path, test_counts_path,
                                 memory_limit='25GB', distance='correlation',
                                 ablation_tag=None, strip_head=False):
    """Per-layer RSA sweep on a finetuned V-JEPA checkpoint.

    By default (strip_head=False) hooks all intermediate activations on the
    full JEPATripletModel, including readout and 128-d projection head — the
    sweep includes those head layers as candidate features.

    strip_head=True passes only the LoRA-adapted backbone to FeatureExtractor,
    so the per-layer sweep is limited to encoder blocks (no readout, no head).
    Use this to ask "which encoder layer carries the strongest human-aligned
    signal after LoRA adaptation," directly comparable to the pretrained-baseline
    per-layer sweep where the same backbone-only operation is applied.

    Uses the finetuning-runner's in-memory video cache (16f @ 256² @ 4fps,
    matching V-JEPA 2.1 native pretrain spec). The model's forward() handles
    ImageNet normalization internally; in strip_head mode, _FinetunedEncoderOnly
    applies the same normalization before the backbone.
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))
    from finetune_vjepa_similarity import (  # noqa: E402
        VideoIdDataset, build_video_cache,
    )
    from torch.utils.data import DataLoader

    head_label = 'encoder-only' if strip_head else 'full model'
    print(f"\n🧪 [FT-PER-LAYER] {model_name} / {readout} / probe_init={probe_init} / {head_label}")
    print(f"  checkpoint: {checkpoint_path}")

    test_ids, human_sim, counts = _load_test_human(test_rsm_path, test_counts_path)
    tri = np.triu_indices(50, k=1)
    mask = counts[tri] > 0
    human_flat = human_sim[tri][mask]
    print(f"  pairs observed: {int(mask.sum())} / {mask.size}")

    base_model = _load_finetuned_model(model_name, checkpoint_path, readout, probe_init)
    if strip_head:
        model = _FinetunedEncoderOnly(base_model).to(device).eval()
    else:
        model = base_model

    # -- Dataloader matching training preprocessing (16 frames, [0,1] range) -
    # Mapping path matches finetune_vjepa_similarity.py's expectation.
    mapping_path = os.path.join(DATA_DIR, 'raw/utils/video_mapping.csv')
    video_dir    = os.path.join(DATA_DIR, 'raw/videos')
    build_video_cache(test_ids, video_dir, mapping_path)
    loader = DataLoader(VideoIdDataset(test_ids),
                        batch_size=32, shuffle=False, num_workers=0)

    # -- Per-layer extraction + scoring --------------------------------------
    # Input is (T=16, C=3, H=224, W=224) from build_video_cache (default n_frames=16).
    extractor = FeatureExtractor(
        model, loader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=(CLIP_DURATION, 3, H_RES, W_RES),
    )

    results = {}
    print(f"Starting per-layer RSA for finetuned {model_name} (distance={distance})...")
    for feature_maps in tqdm(extractor, desc='Extractor Batch'):
        for fmap_uid, fmap in tqdm(feature_maps.items(), desc='Model Layer', leave=False):
            no_rsm = 1 - pairwise_distances(fmap.cpu().numpy(), metric=distance)
            fmap_srp = get_feature_map_srps(fmap, device=device)
            rsm      = 1 - pairwise_distances(fmap_srp.cpu().numpy(), metric=distance)

            no_flat  = no_rsm[tri][mask]
            srp_flat = rsm[tri][mask]
            r_srp, p_srp = spearmanr(human_flat, srp_flat)
            r_no,  p_no  = spearmanr(human_flat, no_flat)
            results[fmap_uid] = (r_srp, p_srp, r_no, p_no)

    df = pd.DataFrame(
        results,
        index=["Spearman Correlation", "P-value",
               "Spearman Correlation No SRP", "P-value No SRP"],
    ).T
    df["R2"]             = df["Spearman Correlation"] ** 2
    df["R2 No SRP"]      = df["Spearman Correlation No SRP"] ** 2
    df["is_significant"]        = df["P-value"] <= 0.05
    df["is_significant_no_srp"] = df["P-value No SRP"] <= 0.05
    df['model_uid']     = model_name
    df['readout']       = readout
    df['probe_init']    = probe_init
    df['checkpoint']    = checkpoint_path
    df['head_used']     = 'encoder_only' if strip_head else 'full_model'
    df['ft_set']        = 'similarity_triplets'
    df['train_set']     = 'test'
    df['ft_approach']   = ablation_tag if ablation_tag else 'lora+readout'
    df['ablation_tag']  = ablation_tag if ablation_tag else ''
    df['ft_epoch']      = 0
    df['date_executed'] = datetime.now().strftime("%Y%m%d-%H%M%S")

    tag = f"{model_name}_{readout}_{probe_init}"
    if ablation_tag:
        tag = f"{tag}_{ablation_tag}"
    if strip_head:
        tag = f"{tag}_encoderonly"
    out_csv = os.path.join(DATA_DIR, f"results/rsa/test_ft_rsa_perlayer_model-{tag}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv)
    print(f"[OK] Saved per-layer → {out_csv}")

    # Report best layers
    best_srp = df['Spearman Correlation'].astype(float).idxmax()
    best_no  = df['Spearman Correlation No SRP'].astype(float).idxmax()
    print(f"  Best layer (SRP):     {best_srp}  "
          f"ρ={df.loc[best_srp, 'Spearman Correlation']:.4f}  "
          f"R²={df.loc[best_srp, 'R2']:.4f}")
    print(f"  Best layer (no SRP):  {best_no}  "
          f"ρ={df.loc[best_no, 'Spearman Correlation No SRP']:.4f}  "
          f"R²={df.loc[best_no, 'R2 No SRP']:.4f}")

    return df


def _patch_deepjuice_ridge_eigh_fallback():
    """Monkey-patch TorchRidgeGCV._eigen_decompose_gram with a stable fallback.

    The finetuned model produces a few feature maps that are numerically
    rank-deficient (e.g. the L2-normalized 128-d output head, LoRA-adapted
    layers with near-collinear columns). DeepJuice's CV loop catches the
    `torch.linalg.eigh` "ill-conditioned / repeated eigenvalues" error and
    soft-skips the layer, but the held-out test-eval loop does not — so the
    whole job aborts mid-test.

    Strategy: retry eigh with progressive Tikhonov jitter (eps * mean(diag(K)) * I)
    on GPU; on persistent failure fall back to CPU/float64 eigh of the
    regularized Gram matrix. Both branches preserve the exact API of the
    original `_eigen_decompose_gram`, so downstream alpha selection and
    `predict()` work unchanged.
    """
    from deepjuice import alignment as _da

    if getattr(_da.TorchRidgeCV, '_eigh_fallback_patched', False):
        return  # idempotent

    def _safe_eigen_decompose_gram(self, X, y, sqrt_sw):
        K, X_mean = self._compute_gram(X, sqrt_sw)
        if self.fit_intercept:
            K = K + torch.outer(sqrt_sw, sqrt_sw)
        n = K.shape[0]
        diag_mean = float(torch.diagonal(K).abs().mean().item()) or 1.0

        last_err = None
        for eps in (0.0, 1e-6, 1e-4, 1e-2, 1e-1):
            try:
                if eps == 0.0:
                    K_try = K
                else:
                    K_try = K + (eps * diag_mean) * torch.eye(
                        n, dtype=K.dtype, device=K.device,
                    )
                eigvals, Q = torch.linalg.eigh(K_try)
                if eps > 0.0:
                    print(f'    [eigh-fallback] jitter={eps:.0e} * mean_diag '
                          f'({eps * diag_mean:.3g}) succeeded')
                QT_y = torch.matmul(Q.T, y)
                return X_mean, eigvals, Q, QT_y
            except torch._C._LinAlgError as e:
                last_err = e
                continue

        try:
            K_cpu = (K + (1e-1 * diag_mean) * torch.eye(
                n, dtype=K.dtype, device=K.device,
            )).cpu().double()
            eigvals_cpu, Q_cpu = torch.linalg.eigh(K_cpu)
            eigvals = eigvals_cpu.to(dtype=K.dtype, device=K.device)
            Q = Q_cpu.to(dtype=K.dtype, device=K.device)
            QT_y = torch.matmul(Q.T, y)
            print(f'    [eigh-fallback] CPU/float64 with jitter=1e-1 succeeded')
            return X_mean, eigvals, Q, QT_y
        except Exception:
            raise last_err if last_err is not None else RuntimeError(
                'eigh failed on all jitter levels and CPU fallback'
            )

    _da.TorchRidgeCV._eigen_decompose_gram = _safe_eigen_decompose_gram
    _da.TorchRidgeCV._eigh_fallback_patched = True
    print('  [neural_encoding] patched DeepJuice TorchRidgeGCV with eigh jitter fallback')


def run_neural_encoding_vjepa_finetuned(model_name, checkpoint_path, readout,
                                       probe_init, fmri_data_dir,
                                       memory_limit='25GB', batch_size=32,
                                       ablation_tag=None):
    """fMRI neural-encoding sweep on a finetuned V-JEPA checkpoint.

    Mirrors SIfMRI_modeling/encoding/neural_encoding_vjepa.py's encoder
    pipeline (Benchmark + FeatureExtractor + neural_alignment ridge) but
    swaps the raw V-JEPA backbone for the end-to-end finetuned
    JEPATripletModel loaded from `best_model.pt`. FeatureExtractor walks all
    intermediate layers + the trained 128-d embedding head, and
    `get_video_benchmarking_results` returns per-voxel ridge encoding scores
    on the held-out fMRI test set.

    Preprocessing matches the FT training-time pipeline (8 frames @ 224x224,
    [0,1] range, NO ImageNet normalization here -- the model applies it
    internally in JEPATripletModel.forward).
    """
    from src.mri import Benchmark as fMRIBenchmark
    from src import neural_alignment

    _patch_deepjuice_ridge_eigh_fallback()

    print(f"\n[FT-NEURAL-ENCODING] {model_name} / {readout} / probe_init={probe_init}")
    print(f"  checkpoint:    {checkpoint_path}")
    print(f"  fmri_data_dir: {fmri_data_dir}")

    # --- fMRI benchmark ----------------------------------------------------
    metadata = pd.read_csv(f'{fmri_data_dir}/interim/ReorganizefMRI/metadata.csv')
    response = pd.read_csv(f'{fmri_data_dir}/interim/ReorganizefMRI/response_data.csv.gz')
    stimulus = pd.read_csv(f'{fmri_data_dir}/interim/ReorganizefMRI/stimulus_data.csv')
    benchmark = fMRIBenchmark(metadata, stimulus, response)
    benchmark.add_stimulus_path(f'{fmri_data_dir}/raw/videos/', extension='mp4')
    print(f"  benchmark stim count: {len(benchmark.stimulus_data)}")

    # --- FT-matching preprocessing (no ImageNet norm; model handles it) ---
    ft_preprocess = ApplyTransformToKey(key='video', transform=Compose([
        UniformTemporalSubsample(CLIP_DURATION),
        Lambda(lambda x: x / 255.0),
        ShortSideScale(size=H_RES),
        CenterCrop(H_RES),
    ]))
    dataloader = video_ops.get_video_loader(
        benchmark.stimulus_data['stimulus_path'],
        CLIP_DURATION_SEC, ft_preprocess, batch_size=batch_size,
    )

    # --- Finetuned model --------------------------------------------------
    model = _load_finetuned_model(model_name, checkpoint_path, readout, probe_init)

    # --- FeatureExtractor sweep + ridge encoding --------------------------
    extractor = FeatureExtractor(
        model, dataloader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=(CLIP_DURATION, 3, H_RES, W_RES),
    )
    tag = f"{model_name}_{readout}_{probe_init}"
    if ablation_tag:
        tag = f"{tag}_{ablation_tag}"
    extractor.add_model_uid(tag)

    print(f"Running ridge neural-encoding for finetuned {tag}...")
    results = neural_alignment.get_video_benchmarking_results(
        benchmark, extractor, devices=[device],
        model_name=tag, test_eval=True,
    )

    # Stamp finetune metadata so downstream analysis can filter / merge.
    results['readout']      = readout
    results['probe_init']   = probe_init
    results['checkpoint']   = checkpoint_path
    results['ft_set']       = 'similarity_triplets'
    results['ft_approach']  = ablation_tag if ablation_tag else 'lora+readout'
    results['ablation_tag'] = ablation_tag if ablation_tag else ''
    results['date_executed'] = datetime.now().strftime("%Y%m%d-%H%M%S")

    out_path = os.path.join(DATA_DIR, f"results/neural_encoding/model-{tag}.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results.to_parquet(out_path, compression='gzip')
    print(f"[OK] Saved neural-encoding results -> {out_path} ({len(results)} rows)")
    return results


def run_jepa_finetuned_test(model_name, checkpoint_path, readout, probe_init,
                            test_rsm_path, test_counts_path,
                            ablation_tag=None, strip_head=False):
    """Evaluate a finetuned V-JEPA checkpoint on the 50-video test set.

    The checkpoint was trained end-to-end (LoRA encoder + readout + 128-d
    embedding head) by `finetune_vjepa_similarity.py`. By default scores the
    trained 128-d L2-normalized projection head's output ("head" mode).

    strip_head=True scores the LoRA-adapted backbone only (last_hidden_state
    mean-pooled + L2-normalized), bypassing both the readout (probe /
    linear_dense / hier_concat) and the 128-d projection head. Use this for
    apples-to-apples comparison with the pretrained baseline (which also runs
    norm + backbone + mean-pool); any difference is purely the LoRA effect.

    Uses the finetuning runner's own video cache (16f @ 256² @ 4fps, V-JEPA 2.1
    native spec).
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))
    from finetune_vjepa_similarity import (  # noqa: E402
        VideoIdDataset, build_video_cache, compute_rsm,
    )
    from torch.utils.data import DataLoader

    head_label = 'encoder-only' if strip_head else 'trained head'
    print(f"\n🧪 [FT-TEST] Finetuned V-JEPA checkpoint — "
          f"{model_name} / {readout} / probe_init={probe_init} / {head_label}")
    print(f"  checkpoint: {checkpoint_path}")

    test_ids, human_sim, counts = _load_test_human(test_rsm_path, test_counts_path)
    print(f"  test IDs: {test_ids[:5]}...  pairs observed: "
          f"{int((counts[~np.eye(50, dtype=bool)] > 0).sum())} / 2450")

    base_model = _load_finetuned_model(model_name, checkpoint_path, readout, probe_init)
    if strip_head:
        model = _FinetunedEncoderOnly(base_model).to(device).eval()
    else:
        model = base_model

    # --- Decode 50 test videos (16-frame clips) + forward -----------------
    mapping_path = os.path.join(DATA_DIR, 'raw/utils/video_mapping.csv')
    video_dir    = os.path.join(DATA_DIR, 'raw/videos')
    build_video_cache(test_ids, video_dir, mapping_path)

    loader = DataLoader(VideoIdDataset(test_ids),
                        batch_size=32, shuffle=False, num_workers=0)
    # compute_rsm returns (1 - Z @ Z.T); invert to similarity.
    model_dsm = compute_rsm(model, loader, device).cpu().numpy()
    model_sim = 1.0 - model_dsm
    assert model_sim.shape == (50, 50)

    # --- Masked Spearman RSA ----------------------------------------------
    tri = np.triu_indices(50, k=1)
    mask = counts[tri] > 0
    h_flat = human_sim[tri][mask]
    m_flat = model_sim[tri][mask]
    rho, pval = spearmanr(h_flat, m_flat)
    n_obs = int(mask.sum())

    print(f"\n  Test Spearman ρ: {rho:.4f}   R² = {rho**2:.4f}   "
          f"p = {pval:.2e}   n_pairs = {n_obs}")

    # --- Save single-row summary + model RSM ------------------------------
    tag = f"{model_name}_{readout}_{probe_init}"
    if ablation_tag:
        tag = f"{tag}_{ablation_tag}"
    if strip_head:
        tag = f"{tag}_encoderonly"
    summary_csv = os.path.join(
        DATA_DIR, f"results/rsa/test_ft_rsa_model-{tag}.csv"
    )
    os.makedirs(os.path.dirname(summary_csv), exist_ok=True)
    pd.DataFrame([{
        'model_uid':       model_name,
        'readout':         readout,
        'probe_init':      probe_init,
        'checkpoint':      checkpoint_path,
        'head_used':       'encoder_meanpool' if strip_head else 'trained_128d_head',
        'test_spearman':   float(rho),
        'test_pvalue':     float(pval),
        'test_R2':         float(rho) ** 2,
        'n_obs_pairs':     n_obs,
        'ft_set':          'similarity_triplets',
        'ft_approach':     ablation_tag if ablation_tag else 'lora+readout',
        'ablation_tag':    ablation_tag if ablation_tag else '',
        'date_executed':   datetime.now().strftime("%Y%m%d-%H%M%S"),
    }]).to_csv(summary_csv, index=False)
    print(f"[OK] Saved summary → {summary_csv}")

    rsm_csv = summary_csv.replace('.csv', '_model_sim.csv')
    pd.DataFrame(model_sim, index=test_ids, columns=test_ids).to_csv(rsm_csv)
    print(f"[OK] Saved model RSM → {rsm_csv}")

    return rho, pval


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _args = _parse_args()
    _bootstrap_dirs(_args)

    test_rsm_path    = os.path.join(DATA_DIR, "interim/similarity/sim_judg_test_rsm.csv")
    test_counts_path = os.path.join(DATA_DIR, "interim/similarity/test_df_counts.csv")
    train_rsm_path   = os.path.join(DATA_DIR, "interim/similarity/sim_judg_train_rsm.csv")
    train_counts_path= os.path.join(DATA_DIR, "interim/similarity/train_df_counts.csv")

    import gc

    # ---- Regenerate test counts / RSM (runs before everything else) ------
    if _args.regen_test_counts or _args.regen_test_rsm or _args.regen_only:
        _regenerate_test_counts(
            test_counts_path=test_counts_path,
            test_rsm_path=test_rsm_path,
            source_csv=_args.triplet_source,
            regen_rsm=_args.regen_test_rsm or _args.regen_only,
        )
        if _args.regen_only:
            print("\n--regen_only set; exiting without running RSA.")
            raise SystemExit(0)

    # ---- Finetuned-checkpoint mode (bypasses pretrained protocols) -------
    if _args.checkpoint:
        if _args.readout is None:
            raise SystemExit("--readout is required when --checkpoint is set.")
        if len(_args.model_name) != 1:
            raise SystemExit("--checkpoint requires exactly one --model_name "
                             "(the architecture the checkpoint was trained with).")

        skip_rsa = _args.neural_encoding and _args.ne_skip_rsa
        run_single    = (not skip_rsa) and _args.ft_protocol in ('single', 'both')
        run_ft_per    = (not skip_rsa) and _args.ft_protocol in ('per_layer', 'both')

        if run_single:
            run_jepa_finetuned_test(
                model_name=_args.model_name[0],
                checkpoint_path=_args.checkpoint,
                readout=_args.readout,
                probe_init=_args.probe_init,
                test_rsm_path=test_rsm_path,
                test_counts_path=test_counts_path,
                ablation_tag=_args.ablation_tag,
                strip_head=_args.strip_head,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if run_ft_per:
            run_jepa_finetuned_per_layer(
                model_name=_args.model_name[0],
                checkpoint_path=_args.checkpoint,
                readout=_args.readout,
                probe_init=_args.probe_init,
                test_rsm_path=test_rsm_path,
                test_counts_path=test_counts_path,
                memory_limit=_args.memory_limit,
                distance=_args.distance,
                ablation_tag=_args.ablation_tag,
                strip_head=_args.strip_head,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if _args.neural_encoding:
            run_neural_encoding_vjepa_finetuned(
                model_name=_args.model_name[0],
                checkpoint_path=_args.checkpoint,
                readout=_args.readout,
                probe_init=_args.probe_init,
                fmri_data_dir=_args.fmri_data_dir,
                memory_limit=_args.memory_limit,
                batch_size=_args.ne_batch_size,
                ablation_tag=_args.ablation_tag,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print("\nFinetuned-checkpoint test RSA completed.")
        raise SystemExit(0)

    # ---- Pretrained paths: validate model names against this registry ----
    for mn in _args.model_name:
        if mn not in MODEL_REGISTRY:
            raise SystemExit(
                f"Unknown model '{mn}' for pretrained protocol. Available: "
                f"{sorted(MODEL_REGISTRY)}"
            )

    run_per_layer = _args.protocol in ('per_layer', 'both')
    run_paper     = _args.protocol in ('paper', 'both')

    bm, _ = _build_video_loader(4, split='test')
    h_sim, h_cnt = _align_human_matrix(                                                                           
        bm,                                                                                                         
        f"{DATA_DIR}/interim/similarity/sim_judg_test_rsm.csv",
        f"{DATA_DIR}/interim/similarity/test_df_counts.csv",                                                      
        f"{DATA_DIR}/raw/utils/video_mapping.csv",                                                                
        split='test',
    )

    tri = np.triu_indices_from(h_cnt, k=1)
    print(f"h_sim shape:  {h_sim.shape}")                                                                           
    print(f"h_cnt shape:  {h_cnt.shape}")                                                                           
    print(f"Sum of counts (upper tri):  {h_cnt[tri].sum():.0f}")
    print(f"Nonzero observed pairs:     {(h_cnt[tri]>0).sum()}")                                                    
    print(f"Sim value range:            [{h_sim.min():.3f}, {h_sim.max():.3f}]")                                    
    print(f"Colab reference:            sum=726, nonzero=412")

    for model_name in _args.model_name:
        jepa = None

        if run_per_layer:
            jepa = run_jepa_main(model_name, test_rsm_path, test_counts_path,
                                 _args.memory_limit, distance=_args.distance)
            for extra in _args.extras:
                run_jepa_extra(model_name, extra, test_rsm_path, test_counts_path,
                               _args.memory_limit, preloaded_jepa=jepa,
                               distance=_args.distance)

        if run_paper:
            jepa = run_jepa_paper_protocol(
                model_name,
                train_rsm_path, train_counts_path,
                test_rsm_path,  test_counts_path,
                _args.memory_limit,
                k_folds=_args.k_folds, seed=_args.seed,
                preloaded_jepa=jepa, distance=_args.distance,
            )

        del jepa
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nAll requested V-JEPA RSA tests completed.")