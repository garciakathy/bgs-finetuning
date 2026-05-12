#!/usr/bin/env python
"""Sample-efficiency training runner for V-JEPA 2.1 ViT-B (hybrid triplet + RSA).

Trains a LoRA-adapted V-JEPA 2.1 ViT-B distilled on a RANDOM SUBSET of the
~12K-triplet train pool and reports its test-set RSA on the 50-video held-out
set. One (N_triplets, seed) pair = one sbatch job. Aggregated downstream.

V-JEPA 2.1 ViT-B pretraining regime (matches Meta's `pretrain_2_1.yaml`):
  * 16 frames per clip
  * 256x256 spatial crop
  * 4 fps temporal sampling
  * ImageNet normalization (mean/std applied internally by JEPATripletModel)
  * Reuses build_video_cache + JEPATripletModel from finetune_vjepa_similarity.py
    so preprocessing is BIT-FOR-BIT identical to the full-data finetune.

Matched-budget caps (same flags as the full finetune script):
  * --triplet_constraints_per_epoch: caps the (a,p,n) triplet examples seen
    per epoch; -1 = uncapped. Defaults to 12976 (matches the headline run).
  * --rsa_steps_per_epoch: forces N RSA gradient steps per epoch, overriding
    the rsa_every_frac heuristic; -1 = use rsa_every_frac. Default 106.

Design:
  * Stimulus pool = ALL 200 training videos by default (full ~12K pool).
    --use_val_split carves a 40-video val set for early-stopping (smaller
    pool ~6500 with a clean val signal).
  * Step-budget loop (default 25K), bounded by --max_steps and (with
    --use_val_split) early-stop patience.
  * Per-run checkpoint: .../sample_efficiency/model-n{N}_seed{S}/best_model.pt
  * Per-run output:     .../results/sample_efficiency/run_n{N}_seed{S}.csv

Example:
    python finetuning/sample_efficiency_hybrid.py \\
        --n_triplets 5000 --seed 0 \\
        --data_dir    $DATA_DIR \\
        --interim_dir $DATA_DIR/similarity-judgements/interim \\
        --triplet_constraints_per_epoch 12976 \\
        --rsa_steps_per_epoch 106
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

# Reuse V-JEPA 2.1 model + cached preprocessing from the full finetune runner.
# This guarantees the sample-efficiency sweep uses the EXACT same architecture,
# preprocessing, and loss math as `finetune_vjepa_similarity.py`.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune_vjepa_similarity import (  # noqa: E402
    JEPATripletModel,
    build_video_cache,
    _VIDEO_CACHE,
    VideoIdDataset,
    TripletDataset,
    build_rsm_and_counts,
    compute_rsm,
    corr_loss,
    embed_id_list,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# Input shapes are FIXED ((B, 16, 3, 256, 256)); cudnn.benchmark picks the
# fastest conv kernels once and reuses them — ~5-15% throughput on A100.
torch.backends.cudnn.benchmark = True
# Use 'high' (TF32-equivalent) for matmul precision rather than 'highest'.
# Already implied by allow_tf32, but the explicit setting also covers
# linalg ops that bypass the legacy flag in newer PyTorch.
try:
    torch.set_float32_matmul_precision('high')
except Exception:
    pass

device = "cuda" if torch.cuda.is_available() else "cpu"


def _amp_dtype():
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    except Exception:
        return torch.float16


AMP_DTYPE = _amp_dtype()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n_triplets", type=str, required=True,
                   help="Number of training triplets to subsample, or 'full'.")
    p.add_argument("--seed", type=int, required=True,
                   help="Subsampling seed. Does NOT affect the train/val video "
                        "split (which is fixed at random_state=42).")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--interim_dir", type=str, default=None,
                   help="Similarity-judgements interim dir. Defaults to "
                        "{data_dir}/similarity-judgements/interim.")
    p.add_argument("--max_steps", type=int, default=25000,
                   help="Global optimizer-step budget. Hard ceiling. With "
                        "--use_val_split, early stop may cut short.")
    p.add_argument("--max_epochs", type=int, default=-1,
                   help="Max epochs (passes through train_loader). When set "
                        "(>0), takes precedence over --max_steps for sizing "
                        "the training budget — actual step ceiling becomes "
                        "min(max_steps, max_epochs * len(train_loader)). "
                        "Use this to prevent overfitting at small N: e.g., "
                        "--max_epochs 20 means 20 passes through whatever "
                        "subsampled triplet pool you have, regardless of "
                        "absolute step count.")
    p.add_argument("--use_val_split", action="store_true",
                   help="Carve a 40-video val set out of the 200 training "
                        "videos for early-stopping. STRONGLY RECOMMENDED for "
                        "small-N runs (without it there's no early-stop "
                        "signal and the test eval uses overfit final-step "
                        "weights).")
    p.add_argument("--early_stop_patience", type=int, default=5,
                   help="#val evals without improvement before stopping.")
    p.add_argument("--val_every_steps", type=int, default=500,
                   help="Validation cadence (in optimizer steps).")

    # ---- V-JEPA 2.1 ViT-B finetune config (defaults match pretrain spec) ----
    p.add_argument("--model", type=str, default="vjepa2.1-vitb-dist",
                   help="V-JEPA model tag. Default: vjepa2.1-vitb-dist.")
    p.add_argument("--readout", type=str, default="linear_dense",
                   choices=["attn_probe", "linear_dense", "hier_concat"])
    p.add_argument("--probe_init", type=str, default="scratch")
    p.add_argument("--n_frames", type=int, default=16,
                   help="Frames per clip. V-JEPA 2.1 pretrain=16.")
    p.add_argument("--crop_size", type=int, default=256,
                   help="Spatial crop. V-JEPA 2.1 pretrain=256.")
    p.add_argument("--target_fps", type=float, default=4.0,
                   help="Sampling rate. V-JEPA 2.1 pretrain=4 fps.")

    p.add_argument("--batch_size", type=int, default=8,
                   help="Training triplet batch (each item = 3 video clips). "
                        "Default 8 fits ViT-B + LoRA at 16f@256² in ~10GB on "
                        "A100/ica100 (40GB). Bump to 12-16 on A100-80GB. "
                        "Halving to 4 if you see OOM.")
    p.add_argument("--num_workers", type=int, default=0,
                   help="DataLoader workers. 0 is fine since videos are "
                        "pre-cached in RAM (build_video_cache).")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--k_rsa", type=int, default=24, help="K in RSA step.")
    p.add_argument("--m_rsa", type=int, default=6,  help="M (grad subset) in RSA step.")
    p.add_argument("--alpha", type=float, default=0.7,  help="triplet weight")
    p.add_argument("--beta0", type=float, default=0.3,  help="initial RSA weight")
    p.add_argument("--beta_max", type=float, default=0.7)

    # ---- Matched-budget caps (mirror finetune_vjepa_similarity.py flags) ----
    p.add_argument("--triplet_constraints_per_epoch", type=int, default=12976,
                   help="Cap on the number of triplet (a,p,n) examples seen "
                        "per pass through the train_loader. -1 disables. "
                        "Default 12976 matches the headline finetune run.")
    p.add_argument("--rsa_steps_per_epoch", type=int, default=106,
                   help="Number of RSA gradient steps per epoch. -1 = use "
                        "--rsa_every_frac instead. Default 106 matches the "
                        "headline finetune run.")
    p.add_argument("--rsa_every_frac", type=float, default=1/6,
                   help="Fallback RSA cadence if --rsa_steps_per_epoch=-1.")

    p.add_argument("--skip_training", action="store_true",
                   help="Debug: skip training, only run test eval on existing ckpt.")

    # ---- Speed knobs -------------------------------------------------------
    p.add_argument("--compile", action="store_true",
                   help="torch.compile() the model (mode='reduce-overhead'). "
                        "Adds ~1-2 min one-time warmup but speeds up the "
                        "training loop ~1.3-1.5× on A100 after warmup. "
                        "Off by default since it interacts poorly with "
                        "some LoRA + bf16 paths.")

    # ---- Inline layer-sweep eval (matches test_rsa_vjepa.py:per_layer) ------
    p.add_argument("--skip_layer_sweep", action="store_true",
                   help="Skip the per-layer RSA sweep that runs after the "
                        "head-output test eval. By default the sweep IS run "
                        "so each CSV row carries both the head-output ρ "
                        "(test_spearman) and the best-layer ρ "
                        "(test_layer_sweep_rho), enabling apples-to-apples "
                        "comparison with test_rsa_vjepa.py output.")
    p.add_argument("--layer_sweep_memory_limit", type=str, default="15GB",
                   help="DeepJuice FeatureExtractor memory_limit. NOTE this "
                        "is a HOST-RAM budget: features get pulled to CPU "
                        "after extraction, and the limit caps peak RAM per "
                        "extraction pass. Bigger limit → fewer re-runs of "
                        "the model BUT higher peak RAM (slurmstepd will OOM "
                        "if it exceeds your --mem). 15GB is safe under "
                        "96GB/128GB job mem; raise only if you bumped the "
                        "SLURM --mem allocation. test_rsa_vjepa.py uses 25GB.")
    p.add_argument("--layer_sweep_batch_size", type=int, default=8,
                   help="Batch size for the layer-sweep dataloader. "
                        "FeatureExtractor caches per-layer features so memory "
                        "scales with this × #layers; 8 is safe on 40GB A100.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Test-set RSA (50-video human RDM) -- used post-training
# ---------------------------------------------------------------------------
def _load_human_test(interim_dir, test_ids_order):
    """Load 50x50 human test RDM + counts. Returns (human_sim, human_counts)
    aligned to test_ids_order."""
    rsm_path = "/home/kgarci18/code/similarity-judgments-finetuning/data/interim/similarity/sim_judg_test_rsm.csv"
    cnt_path = "/home/kgarci18/code/similarity-judgments-finetuning/data/interim/similarity/test_df_counts.csv"
    print(f"[test] human RSM: {rsm_path}")
    print(f"[test] counts:    {cnt_path}")

    hr = pd.read_csv(rsm_path)
    if hr.shape[1] in (51, 251):
        hr = hr.iloc[:, 1:]
    human_sim = hr.values.astype(np.float32)

    hc = pd.read_csv(cnt_path)
    if hc.shape[1] in (51, 251):
        hc = hc.iloc[:, 1:]
    human_cnt = hc.values.astype(np.float32)

    if human_sim.shape == (250, 250):
        human_sim = human_sim[np.ix_(test_ids_order, test_ids_order)]
    if human_cnt.shape == (250, 250):
        human_cnt = human_cnt[np.ix_(test_ids_order, test_ids_order)]

    assert human_sim.shape == (50, 50), human_sim.shape
    assert human_cnt.shape == (50, 50), human_cnt.shape
    if np.allclose(np.diag(human_sim), 1.0):
        human_sim = 1.0 - human_sim
        np.fill_diagonal(human_sim, 0.0)
    return human_sim, human_cnt


def evaluate_test(model, test_ids, interim_dir):
    """Compute Spearman ρ + R² of model RDM vs masked human test RDM.

    Reuses the in-memory _VIDEO_CACHE populated by build_video_cache; the test
    videos must already be cached before calling this.
    """
    human_sim, human_cnt = _load_human_test(interim_dir, test_ids)

    dl = DataLoader(VideoIdDataset(test_ids),
                    batch_size=8, shuffle=False, pin_memory=False, num_workers=0)
    rdm = compute_rsm(model, dl, device).cpu().numpy()
    assert rdm.shape == (50, 50)

    tri = np.triu_indices(50, k=1)
    mask = human_cnt[tri] > 0
    if not mask.any():
        raise RuntimeError("No observed test pairs (counts mask is empty)")
    rho, p = spearmanr(rdm[tri][mask], human_sim[tri][mask])
    return float(rho), float(p), int(mask.sum())


def evaluate_test_layer_sweep(model, test_ids, interim_dir,
                              n_frames=16, crop_size=256,
                              memory_limit='25GB', batch_size=4):
    """Per-layer RSA sweep on the held-out 50-video test set.

    Mirrors test_rsa_vjepa.py:run_jepa_finetuned_per_layer's full-model path:
    hooks every intermediate activation in `model` (backbone blocks, readout,
    and 128-d head), SRP-projects each, builds a 50×50 correlation-distance
    RDM, and Spearman-correlates the masked upper triangle against the human
    test RDM. Returns the layer that maximizes ρ.

    Returns:
        dict with keys
          best_rho, best_p, best_layer, n_layers, n_pairs,
          all_layer_scores  (DataFrame: layer_uid -> rho, p)
    """
    from deepjuice.extraction import FeatureExtractor
    from deepjuice.reduction import get_feature_map_srps
    from sklearn.metrics import pairwise_distances

    human_sim, human_cnt = _load_human_test(interim_dir, test_ids)
    tri  = np.triu_indices(50, k=1)
    mask = human_cnt[tri] > 0
    if not mask.any():
        raise RuntimeError("No observed test pairs (counts mask is empty)")
    human_flat = human_sim[tri][mask]
    n_pairs    = int(mask.sum())

    loader = DataLoader(VideoIdDataset(test_ids),
                        batch_size=batch_size, shuffle=False,
                        pin_memory=False, num_workers=0)
    extractor = FeatureExtractor(
        model, loader,
        memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=(n_frames, 3, crop_size, crop_size),
    )

    scores = {}    # layer_uid -> (rho, p)
    print(f"[layer-sweep] starting per-layer RSA over test set "
          f"(n_pairs={n_pairs})...")
    # NOTE: human_sim from _load_human_test is DISSIMILARITY (diag=0,
    # post-flip), matching the convention compute_rsm uses
    # (1 - Z@Z.T). To compare apples-to-apples, build the per-layer
    # RDM as DISSIMILARITY too — i.e. just pairwise_distances(metric=
    # 'correlation'), without the (1 - x) flip. Without this, you'd
    # spearman a similarity matrix against a dissimilarity matrix and
    # idxmax over mostly-negative ρ would surface noise (~+0.04
    # observed) instead of the true best-layer alignment (~+0.36+).
    for feature_maps in tqdm(extractor, desc='Extractor Batch'):
        for fmap_uid, fmap in feature_maps.items():
            fmap_srp = get_feature_map_srps(fmap, device=device)
            rdm = pairwise_distances(fmap_srp.cpu().numpy(),
                                     metric='correlation')
            r, p = spearmanr(human_flat, rdm[tri][mask])
            scores[fmap_uid] = (float(r), float(p))

    df = pd.DataFrame(
        [(uid, r, p) for uid, (r, p) in scores.items()],
        columns=['layer', 'rho', 'p'],
    )
    if df.empty:
        raise RuntimeError("FeatureExtractor produced no layer features")
    best_idx   = df['rho'].astype(float).idxmax()
    best_layer = str(df.loc[best_idx, 'layer'])
    best_rho   = float(df.loc[best_idx, 'rho'])
    best_p     = float(df.loc[best_idx, 'p'])

    print(f"[layer-sweep] best layer = {best_layer}  "
          f"ρ={best_rho:.4f}  R²={best_rho**2:.4f}  "
          f"(swept {len(df)} layers)")
    return {
        'best_rho':   best_rho,
        'best_p':     best_p,
        'best_layer': best_layer,
        'n_layers':   int(len(df)),
        'n_pairs':    n_pairs,
        'all_layer_scores': df,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    interim_dir = args.interim_dir or f"{args.data_dir}/similarity-judgements/interim"
    mapping_path = f"{args.data_dir}/raw/utils/video_mapping.csv"
    video_dir    = f"{args.data_dir}/raw/videos"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # --- Load triplets + coerce dtypes ---------------------------------------
    triplet_df = pd.read_csv(
        f"{args.data_dir}/interim/similarity/train_triplets.csv")
    trip_cols = ["stim1_name", "stim2_name", "stim3_name", "choice"]
    for c in trip_cols:
        triplet_df[c] = pd.to_numeric(triplet_df[c], errors="coerce")
    triplet_df = triplet_df.dropna(subset=trip_cols).copy()
    triplet_df[trip_cols] = triplet_df[trip_cols].astype(int)

    # --- Video split ---------------------------------------------------------
    trip_ids = sorted(set(pd.unique(triplet_df[trip_cols].values.ravel())))
    if args.use_val_split:
        train_ids, val_ids = train_test_split(
            trip_ids, test_size=0.20, random_state=42)
        train_id_set, val_id_set = set(train_ids), set(val_ids)
        print(f"[split] use_val_split=ON  -> {len(train_ids)} train / "
              f"{len(val_ids)} val videos")
    else:
        train_ids = list(trip_ids)
        val_ids   = []
        train_id_set, val_id_set = set(train_ids), set()
        print(f"[split] use_val_split=OFF -> all {len(train_ids)} train videos")

    # --- Training pool = triplets fully inside train_ids ---------------------
    train_pool = triplet_df[
        triplet_df["stim1_name"].isin(train_id_set)
        & triplet_df["stim2_name"].isin(train_id_set)
        & triplet_df["stim3_name"].isin(train_id_set)
        & triplet_df["choice"].isin(train_id_set)
    ].copy()
    print(f"[pool] {len(train_pool)} training triplets after split filter")

    # --- Subsample by --n_triplets ------------------------------------------
    if str(args.n_triplets).lower() == "full":
        train_set_df = train_pool.reset_index(drop=True)
        N = len(train_set_df)
    else:
        N_req = int(args.n_triplets)
        if N_req > len(train_pool):
            print(f"⚠️  --n_triplets={N_req} > pool {len(train_pool)}; clipping to full.")
            train_set_df = train_pool.reset_index(drop=True)
            N = len(train_set_df)
        else:
            train_set_df = train_pool.sample(n=N_req, random_state=args.seed).reset_index(drop=True)
            N = N_req
    unique_videos = int(pd.unique(
        train_set_df[trip_cols].values.ravel()
    ).size)
    print(f"[subsample] N={N} triplets (seed={args.seed}); "
          f"n_unique_videos_seen={unique_videos}")

    # Also build val triplet set if applicable
    val_set_df = triplet_df[
        triplet_df["stim1_name"].isin(val_id_set)
        & triplet_df["stim2_name"].isin(val_id_set)
        & triplet_df["stim3_name"].isin(val_id_set)
        & triplet_df["choice"].isin(val_id_set)
    ].copy() if val_id_set else triplet_df.iloc[0:0].copy()

    # --- Human train/val RDMs ------------------------------------------------
    human_rsm_train, counts_train_df = build_rsm_and_counts(triplet_df, train_ids)
    pos_train = {v: i for i, v in enumerate(list(human_rsm_train.index))}
    if val_ids:
        human_rsm_val, counts_val_df = build_rsm_and_counts(triplet_df, val_ids)
        print(f"[rsm] train={human_rsm_train.shape}, val={human_rsm_val.shape}")
    else:
        human_rsm_val, counts_val_df = None, None
        print(f"[rsm] train={human_rsm_train.shape}, no val set")

    # --- Test IDs (50-video held-out) needed for cache build + final eval ----
    test_csv = Path(args.data_dir) / "raw/utils/test.csv"
    if not test_csv.exists():
        test_csv = Path(interim_dir) / "utils" / "test.csv"
    test_list = pd.read_csv(test_csv)
    if "vid_id" in test_list.columns:
        test_ids = test_list["vid_id"].astype(int).tolist()
    elif "index" in test_list.columns:
        test_ids = test_list["index"].astype(int).tolist()
    else:
        raise RuntimeError(f"test.csv has no vid_id/index column: {list(test_list.columns)}")
    assert len(test_ids) == 50, f"Expected 50 test videos, got {len(test_ids)}"

    # --- Pre-cache videos at V-JEPA 2.1 pretrain spec (16f @ 256² @ 4fps) ---
    # Cache covers train + val + test so we can serve all three from the same
    # in-memory dict via VideoIdDataset / TripletDataset (zero re-decoding).
    all_video_ids = sorted(set(train_ids) | set(val_ids) | set(test_ids))
    build_video_cache(
        all_video_ids, video_dir, mapping_path,
        n_frames=args.n_frames,
        size=(args.crop_size, args.crop_size),
        target_fps=args.target_fps,
    )

    # --- Output path (CSV only — checkpoints kept in RAM, never written) ---
    # The sample-efficiency analysis only needs (N, seed, test_ρ); the
    # 350 MB checkpoints across 24 jobs (~8 GB) are dead weight after the
    # test eval runs. We hold the best state_dict in `best_state_dict`
    # across the train loop and reload it for test eval without disk I/O.
    run_tag = f"n{N}_seed{args.seed}"
    best_state_dict = None   # in-memory replacement for ckpt_path

    results_dir = Path(f"{args.data_dir}/results/sample_efficiency")
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"run_{run_tag}.csv"

    # --- Build model + loaders -----------------------------------------------
    model = JEPATripletModel(
        model_name=args.model,
        readout=args.readout,
        probe_init=args.probe_init,
        probe_frozen=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    ).to(device)
    if args.compile:
        try:
            model = torch.compile(model, mode='reduce-overhead', fullgraph=False)
            print("[perf] torch.compile() enabled (mode=reduce-overhead).")
        except Exception as e:
            print(f"[perf] torch.compile() failed → continuing uncompiled "
                  f"({type(e).__name__}: {e})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5)
    scaler = torch.amp.GradScaler("cuda")

    triplet_loss_fn = nn.TripletMarginWithDistanceLoss(
        distance_function=lambda x, y: 1 - F.cosine_similarity(x, y),
        margin=0.2,
    )

    train_set = TripletDataset(train_set_df)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, pin_memory=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
    )
    if val_ids:
        rsm_val_full_loader = DataLoader(
            VideoIdDataset(val_ids),
            batch_size=8, shuffle=False, pin_memory=True,
            num_workers=args.num_workers,
            persistent_workers=(args.num_workers > 0),
        )
    else:
        rsm_val_full_loader = None

    # ---- Resolve matched-budget caps ---------------------------------------
    # max_rsa_steps: HARD per-epoch cap on RSA gradient steps. Mirrors the
    # in-epoch counter pattern used for the triplet cap. This makes
    # --rsa_steps_per_epoch behave consistently regardless of train_loader
    # length: at small N where len(train_loader) < rsa_steps_per_epoch, we
    # still only fire up to rsa_steps_per_epoch RSA steps per epoch (not
    # one-per-batch as the old `rsa_every=1` clamp produced).
    # rsa_every is still computed as a cadence hint, but the in-epoch counter
    # is the binding cap.
    if args.rsa_steps_per_epoch > 0:
        max_rsa_steps = args.rsa_steps_per_epoch
        rsa_every = max(1, len(train_loader) // args.rsa_steps_per_epoch)
    else:
        max_rsa_steps = None
        rsa_every = max(1, int(len(train_loader) * args.rsa_every_frac))

    # max_triplet_steps: cap on triplet (a,p,n) batches per epoch.
    #   triplet_constraints_per_epoch counts INDIVIDUAL triplets, not batches,
    #   so divide by batch_size to get the batch-step cap.
    if args.triplet_constraints_per_epoch > 0:
        max_triplet_steps = max(1, args.triplet_constraints_per_epoch // args.batch_size)
    else:
        max_triplet_steps = None

    # ---- Resolve effective step ceiling -------------------------------------
    # If --max_epochs > 0, take min(max_steps, max_epochs * len(train_loader))
    # so small-N runs don't blast through 200 epochs of overfit training.
    if args.max_epochs > 0:
        epoch_step_cap = args.max_epochs * len(train_loader)
        effective_max_steps = min(args.max_steps, epoch_step_cap)
        print(f"[train] --max_epochs={args.max_epochs} → epoch_step_cap={epoch_step_cap}; "
              f"effective_max_steps = min({args.max_steps}, {epoch_step_cap}) = {effective_max_steps}")
    else:
        effective_max_steps = args.max_steps

    print(f"[train] len(train_loader)={len(train_loader)}, "
          f"rsa_every={rsa_every}, max_rsa_steps_per_epoch={max_rsa_steps} "
          f"(from rsa_steps_per_epoch={args.rsa_steps_per_epoch}), "
          f"max_triplet_steps={max_triplet_steps} "
          f"(from triplet_cap={args.triplet_constraints_per_epoch}), "
          f"effective_max_steps={effective_max_steps}, val_every={args.val_every_steps}")

    # --- Step-budget training loop ------------------------------------------
    best_val = -float("inf")
    steps_to_best = 0
    early_stop = 0
    step = 0
    hit_max = False

    if not args.skip_training:
        done = False
        epoch = 0
        while not done:
            model.train()
            beta = min(args.beta_max, args.beta0 + 0.1 * epoch)
            in_epoch_triplet_step = 0
            in_epoch_rsa_step     = 0
            for (a, p, n) in tqdm(train_loader,
                                  desc=f"steps [{step}/{effective_max_steps}] epoch={epoch}",
                                  leave=False):
                if step >= effective_max_steps:
                    hit_max = True
                    done = True
                    break

                # Per-epoch triplet cap: only do triplet forward if under cap.
                do_triplet = (max_triplet_steps is None
                              or in_epoch_triplet_step < max_triplet_steps)
                # Per-epoch RSA cap (HARD): cadence hint (rsa_every) AND
                # in-epoch counter must both allow it. The counter is the
                # binding cap when len(train_loader) is too short for the
                # cadence to space out the requested rsa_steps_per_epoch.
                do_rsa = (
                    (step % rsa_every) == 0
                    and (max_rsa_steps is None or in_epoch_rsa_step < max_rsa_steps)
                )

                if not do_triplet and not do_rsa:
                    # Nothing to do this batch — skip to next without
                    # incrementing global step counter (no gradient update).
                    continue

                a = a.to(device, non_blocking=True)
                p = p.to(device, non_blocking=True)
                n = n.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                if do_triplet:
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                        ea, ep, en = model(a), model(p), model(n)
                        triplet = triplet_loss_fn(ea, ep, en)
                    in_epoch_triplet_step += 1
                else:
                    triplet = torch.tensor(0.0, device=device)

                loss_rsa = torch.tensor(0.0, device=device)
                if do_rsa:
                    in_epoch_rsa_step += 1
                    K_eff = min(args.k_rsa, len(train_ids))
                    subset = np.random.choice(train_ids, size=K_eff, replace=False)
                    m_eff = min(args.m_rsa, K_eff)
                    grad_ids  = subset[:m_eff].tolist()
                    const_ids = subset[m_eff:].tolist()

                    E_grad  = embed_id_list(model, grad_ids, device,
                                            grad=True,  batch_size=8)
                    if const_ids:
                        E_const = embed_id_list(model, const_ids, device,
                                                grad=False, batch_size=8)
                        E_all = torch.cat([E_grad.detach(), E_const], dim=0)
                    else:
                        E_all = E_grad.detach()

                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                        if m_eff >= 2:
                            sim_tt = E_grad @ E_grad.T
                            i_u, j_u = torch.triu_indices(m_eff, m_eff, offset=1, device=sim_tt.device)
                            d_tt = 1.0 - sim_tt[i_u, j_u]
                            pairs_tt = [(grad_ids[i.item()], grad_ids[j.item()])
                                        for i, j in zip(i_u, j_u)]
                        else:
                            d_tt = torch.empty(0, device=device)
                            pairs_tt = []
                        sim_tA = E_grad @ E_all.T
                        d_tA = 1.0 - sim_tA

                    pairs_tA = []
                    grad_set = set(grad_ids)
                    for ii in range(m_eff):
                        for jj in range(K_eff):
                            id_j = int(subset[jj])
                            if id_j in grad_set:
                                continue
                            pairs_tA.append((grad_ids[ii], id_j))

                    def _gather(pairs):
                        if not pairs:
                            return (torch.empty(0, device=device),
                                    torch.empty(0, device=device, dtype=torch.bool))
                        ps = np.asarray(pairs, dtype=int)
                        rows = np.fromiter(
                            (pos_train[i] for i in ps[:, 0]), dtype=int, count=len(ps))
                        cols = np.fromiter(
                            (pos_train[j] for j in ps[:, 1]), dtype=int, count=len(ps))
                        hi = human_rsm_train.values[rows, cols]
                        ci = counts_train_df.values[rows, cols]
                        return (torch.tensor(hi, dtype=torch.float32, device=device),
                                torch.tensor(ci > 0, dtype=torch.bool, device=device))

                    def _flatten_model():
                        parts = []
                        if len(pairs_tt):
                            parts.append(d_tt)
                        if len(pairs_tA):
                            idx_grad = {gid: i for i, gid in enumerate(grad_ids)}
                            vecs = []
                            for gi, aj in pairs_tA:
                                i = idx_grad[gi]
                                j = int(np.where(subset == aj)[0][0])
                                if j < m_eff:
                                    continue
                                vecs.append(d_tA[i, j])
                            if vecs:
                                parts.append(torch.stack(vecs, dim=0))
                        return torch.cat(parts, dim=0) if parts else torch.empty(0, device=device)

                    h_tt, m_tt = _gather(pairs_tt)
                    h_tA, m_tA = _gather(pairs_tA)
                    mvec = _flatten_model()
                    hvec = torch.cat([h_tt, h_tA], dim=0) if (h_tt.numel() or h_tA.numel()) else torch.empty(0, device=device)
                    mask = torch.cat([m_tt, m_tA], dim=0) if (m_tt.numel() or m_tA.numel()) else torch.empty(0, device=device, dtype=torch.bool)
                    if mvec.numel() > 0 and mask.any():
                        loss_rsa = corr_loss(mvec[mask], hvec[mask])

                # Skip backward if no gradient term has gradient (rsa_only-ish path)
                if not do_triplet and not loss_rsa.requires_grad:
                    continue

                loss = args.alpha * triplet + beta * loss_rsa
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                # ---- Periodic validation / snapshot --------------------------
                if step % args.val_every_steps == 0:
                    if val_ids:
                        with torch.no_grad():
                            model.eval()
                            val_rsm = compute_rsm(model, rsm_val_full_loader, device)
                            Nv = len(val_ids)
                            human_val = torch.tensor(
                                human_rsm_val.loc[val_ids, val_ids].values,
                                device=device, dtype=torch.float32)
                            counts_val = torch.tensor(
                                counts_val_df.loc[val_ids, val_ids].values, device=device)
                            val_tri = torch.triu_indices(Nv, Nv, offset=1, device=device)
                            mask_val = counts_val[val_tri[0], val_tri[1]] > 0
                            if mask_val.any():
                                vm = val_rsm[val_tri[0], val_tri[1]][mask_val].detach().cpu().numpy()
                                vh = human_val[val_tri[0], val_tri[1]][mask_val].detach().cpu().numpy()
                            else:
                                vm = val_rsm[val_tri[0], val_tri[1]].detach().cpu().numpy()
                                vh = human_val[val_tri[0], val_tri[1]].detach().cpu().numpy()
                            val_corr, _ = spearmanr(vh, vm)
                            print(f"[val step {step}] Spearman={val_corr:.4f}  beta={beta:.2f}")
                            scheduler.step(val_corr)

                            if val_corr > best_val:
                                best_val = val_corr
                                steps_to_best = step
                                early_stop = 0
                                # Snapshot best weights to RAM (no disk I/O).
                                # .clone() each tensor so subsequent training
                                # updates don't mutate this snapshot.
                                best_state_dict = {
                                    k: v.detach().cpu().clone()
                                    for k, v in model.state_dict().items()
                                }
                            else:
                                early_stop += 1
                                if early_stop >= args.early_stop_patience:
                                    print(f"⛔ Early stop at step {step}")
                                    done = True
                                    break
                        model.train()
                    else:
                        # No-val mode: snapshot the latest weights to RAM at
                        # each val_every_steps interval so test eval has a
                        # state to load. "best" here is just "most recent".
                        best_state_dict = {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                        }
                        steps_to_best = step
                        print(f"[snapshot step {step}] held in RAM  beta={beta:.2f}")
            epoch += 1

    # No-val mode: ensure final state is captured in RAM
    if not args.skip_training and not val_ids:
        best_state_dict = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        steps_to_best = step
        print(f"[final-snapshot] held final weights in RAM @ step {step}")

    if val_ids:
        print(f"\n✅ Finished. best_val={best_val:.4f} at step {steps_to_best}; hit_max={hit_max}")
    else:
        print(f"\n✅ Finished. (no val) trained {step} steps; hit_max={hit_max}; "
              f"final ckpt @ step {steps_to_best}")

    # --- Test eval -----------------------------------------------------------
    # Reload best weights from RAM (no disk read). best_state_dict was
    # populated during training (best-val for use_val_split mode, latest
    # snapshot otherwise). If --skip_training was set we use whatever's
    # currently loaded into the model.
    if best_state_dict is None and not args.skip_training:
        raise RuntimeError("Training produced no best_state_dict snapshot "
                           "(val never improved past -inf and val_split was off?)")
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict, strict=False)
    model.eval()

    test_rho, test_p, n_obs = evaluate_test(model, test_ids, interim_dir)
    test_r2 = float(test_rho) ** 2
    print(f"\n================ TEST RSA (head output) ================")
    print(f"  Spearman ρ: {test_rho:.4f}    R² = ρ²: {test_r2:.4f}")
    print(f"  p-value:    {test_p:.2e}    n_pairs: {n_obs}")
    print(f"========================================================")

    # --- Inline layer-sweep test RSA (best-layer comparison) ----------------
    # The head-output ρ above is what training optimizes; the layer-sweep ρ
    # is what test_rsa_vjepa.py reports. Keeping both per-row makes the sweep
    # directly comparable to the headline finetune's per-layer table.
    layer_sweep_rho      = float('nan')
    layer_sweep_p        = float('nan')
    layer_sweep_best     = ''
    layer_sweep_n_layers = -1
    if not args.skip_layer_sweep:
        try:
            ls = evaluate_test_layer_sweep(
                model, test_ids, interim_dir,
                n_frames=args.n_frames, crop_size=args.crop_size,
                memory_limit=args.layer_sweep_memory_limit,
                batch_size=args.layer_sweep_batch_size,
            )
            layer_sweep_rho      = ls['best_rho']
            layer_sweep_p        = ls['best_p']
            layer_sweep_best     = ls['best_layer']
            layer_sweep_n_layers = ls['n_layers']
            print(f"\n=========== TEST RSA (layer sweep) ==========")
            print(f"  best ρ:    {layer_sweep_rho:.4f}   "
                  f"R² = ρ²: {layer_sweep_rho**2:.4f}")
            print(f"  layer:     {layer_sweep_best}")
            print(f"  layers:    {layer_sweep_n_layers}   p={layer_sweep_p:.2e}")
            print(f"==============================================")
        except Exception as e:
            print(f"[WARN] layer-sweep eval failed: {type(e).__name__}: {e}")
            print(f"       proceeding with head-output ρ only.")

    # --- Write one-row CSV ---------------------------------------------------
    row = {
        "n_triplets":            N,
        "seed":                  args.seed,
        "n_unique_videos_seen":  unique_videos,
        "steps_to_best":         steps_to_best,
        "max_steps_used":        int(hit_max),
        "val_split_used":        int(bool(val_ids)),
        "val_spearman_best":     float(best_val) if val_ids else float("nan"),
        "test_spearman":         test_rho,
        "test_R2":               test_r2,
        "test_pvalue":           test_p,
        "n_obs_pairs":           n_obs,
        # Layer-sweep RSA (NaN if --skip_layer_sweep). Matches the metric
        # reported by test_rsa_vjepa.py:run_jepa_finetuned_per_layer (best
        # layer among full-model intermediate features, SRP-projected,
        # correlation-distance RDM, masked Spearman vs human test RDM).
        "test_layer_sweep_rho":  layer_sweep_rho,
        "test_layer_sweep_R2":   layer_sweep_rho ** 2 if layer_sweep_rho == layer_sweep_rho else float('nan'),
        "test_layer_sweep_p":    layer_sweep_p,
        "test_layer_sweep_best": layer_sweep_best,
        "test_layer_sweep_n_layers": layer_sweep_n_layers,
        "checkpoint":            "",  # checkpoints kept in RAM only, not on disk
        "max_steps":             args.max_steps,
        # Cap + preprocessing config so each row carries its provenance:
        "model":                 args.model,
        "readout":               args.readout,
        "n_frames":              args.n_frames,
        "crop_size":             args.crop_size,
        "target_fps":            args.target_fps,
        "triplet_cap":           args.triplet_constraints_per_epoch,
        "rsa_steps_per_epoch":   args.rsa_steps_per_epoch,
        "max_triplet_steps":     max_triplet_steps if max_triplet_steps is not None else -1,
        "rsa_every":             rsa_every,
        "lora_r":                args.lora_r,
        "lora_alpha":            args.lora_alpha,
        "alpha":                 args.alpha,
        "beta_max":              args.beta_max,
        "date_executed":         datetime.now().strftime("%Y%m%d-%H%M%S"),
    }
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    print(f"💾 Saved run summary → {csv_path}")


if __name__ == "__main__":
    main()
