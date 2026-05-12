#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Voxel-encoding RSA (eRSA) for V-JEPA — baseline + finetuned.

Ports the user's colab `Weighted RSA (eRSA)` cell to the repo. For each
(subject, ROI), fits a ridge encoder from per-stimulus model features
(X_all) onto voxel betas (Y_all) on the 200-stimulus train split, predicts
voxel patterns on the 50-stimulus held-out test split, builds RSMs (1 -
correlation distance) on the test split for predicted vs. true voxel
patterns, scores eRSA = Spearman ρ on the upper-triangle, and runs a
stimulus-label permutation test for a p-value.

Modes
-----
--mode pretrained   Loads V-JEPA via DeepJuice (test_rsa_vjepa.MODEL_REGISTRY).
                    Optional --extra wraps the encoder in hier_concat /
                    k400_probe / attn_* / linear_dense.
--mode finetuned    Rebuilds JEPATripletModel and loads best_model.pt
                    (like neural_encoding_vjepa_finetuned.py). Optional
                    --strip_head bypasses readout + 128-d projection head.

Features come from a single FeatureExtractor layer chosen via --target_layer
(use save_best_layer_features.py --list_layers to discover UIDs). The
script extracts the (250, D) feature matrix in one pass over the SIfMRI
stimulus set.

Usage
-----
    # Baseline (V-JEPA 2.1 ViT-B with linear_dense readout, best layer):
    python encoding/voxel_ersa.py \\
        --mode pretrained \\
        --model_name vjepa2.1-vitb-dist-384 \\
        --extra linear_dense \\
        --target_layer LayerNorm-5-35 \\
        --out_csv $DATA_DIR/results/neural_encoding/ersa_vjepa21-vitb-dist-384-linear_dense.csv

    # Finetuned:
    python encoding/voxel_ersa.py \\
        --mode finetuned \\
        --model_name vjepa2.1-vitb-dist \\
        --checkpoint $DATA_DIR/interim/VideoSimilarityFinetuning/.../best_model.pt \\
        --readout linear_dense --probe_init scratch \\
        --target_layer LayerNorm-2-3 \\
        --out_csv $DATA_DIR/results/neural_encoding/ersa_ft_vjepa21-vitb-dist_linear_dense.csv
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from sklearn.linear_model import RidgeCV
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

from pytorchvideo.transforms import (
    ApplyTransformToKey, ShortSideScale, UniformTemporalSubsample,
)
from torchvision.transforms import Compose, Lambda, CenterCrop
from torchvision.transforms._transforms_video import NormalizeVideo

from src.mri import Benchmark as fMRIBenchmark
from src import video_ops
from deepjuice.extraction import FeatureExtractor
from deepjuice.model_zoo.options import get_deepjuice_model

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'evaluation'))
from test_rsa_vjepa import (  # noqa: E402
    MODEL_REGISTRY, CLIP_DURATION, CLIP_DURATION_SEC, H_RES, W_RES,
    VJEPA21HierConcatPooled, VJEPAWithProbe, VJEPAWithMetaAttnProbe,
    VJEPAWithLinearDense,
    _build_k400_probe, _build_meta_attn_probe,
    _load_finetuned_model, _FinetunedEncoderOnly,
)


device = 'cuda' if torch.cuda.is_available() else 'cpu'

DEFAULT_SUBJECTS = [1, 2, 3, 4]
DEFAULT_ROIS = ['EVC', 'EBA', 'LOC', 'MT', 'pSTS', 'face-pSTS', 'aSTS', 'FFA', 'PPA']
DEFAULT_SIFMRI_DIR = '/home/kgarci18/scr4_lisik3/kgarci18/SIfMRI_modeling/data'


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _make_pretrained_preprocess():
    """16f @ 256² @ 4fps with ImageNet normalization (V-JEPA 2.1 pretrain spec)."""
    return ApplyTransformToKey(key='video', transform=Compose([
        UniformTemporalSubsample(CLIP_DURATION),
        Lambda(lambda x: x / 255.0),
        ShortSideScale(size=H_RES),
        CenterCrop(H_RES),
        NormalizeVideo(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]))


def _make_finetuned_preprocess():
    """Same temporal/spatial spec, no normalize — JEPATripletModel.forward()
    (or _FinetunedEncoderOnly.forward) normalizes internally."""
    return ApplyTransformToKey(key='video', transform=Compose([
        UniformTemporalSubsample(CLIP_DURATION),
        Lambda(lambda x: x / 255.0),
        ShortSideScale(size=H_RES),
        CenterCrop(H_RES),
    ]))


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def _build_pretrained(model_name, extra):
    """Mirror save_best_layer_features.py:_build_pretrained."""
    if model_name not in MODEL_REGISTRY:
        raise SystemExit(
            f"Unknown pretrained model '{model_name}'. "
            f"Available: {sorted(MODEL_REGISTRY)}"
        )
    cfg = MODEL_REGISTRY[model_name]
    print(f"Loading V-JEPA via DeepJuice: {cfg['deepjuice_uid']}")
    jepa, _ = get_deepjuice_model(cfg['deepjuice_uid'])
    jepa.to(device).eval(); jepa.requires_grad_(False)

    if extra is None:
        return jepa, cfg, model_name

    if extra not in cfg['supports_extras']:
        raise SystemExit(
            f"Extra '{extra}' not supported by {model_name}. "
            f"Supports: {cfg['supports_extras']}"
        )

    if extra == 'hier_concat':
        wrapper = VJEPA21HierConcatPooled(jepa).to(device).eval()
    elif extra == 'k400_probe':
        probe = _build_k400_probe(device)
        wrapper = VJEPAWithProbe(jepa, probe).to(device).eval()
    elif extra in ('attn_k400', 'attn_ssv2', 'attn_diving48', 'attn_ek100'):
        probe_init = extra.split('_', 1)[1]
        probe = _build_meta_attn_probe(probe_init, cfg['embed_dim'], device)
        wrapper = VJEPAWithMetaAttnProbe(jepa, probe).to(device).eval()
    elif extra == 'linear_dense':
        wrapper = VJEPAWithLinearDense(jepa, cfg['embed_dim'], out_dim=128).to(device).eval()
    else:
        raise ValueError(f"Unknown extra {extra!r}")

    return wrapper, cfg, f"{model_name}-{extra}"


# ---------------------------------------------------------------------------
# Feature extraction at one target layer
# ---------------------------------------------------------------------------

def _extract_features(model, dataloader, target_layer, memory_limit, n_expected):
    """Run FeatureExtractor and return the (n_expected, D) matrix at target_layer."""
    extractor = FeatureExtractor(
        model, dataloader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=(CLIP_DURATION, 3, H_RES, W_RES),
    )

    print(f"Scanning extractor for target_layer = {target_layer!r}")
    chunks = []
    seen = set()
    for feature_maps in tqdm(extractor, desc='Extractor Batch'):
        if target_layer in feature_maps:
            chunks.append(feature_maps[target_layer].cpu().numpy())
        # log uids on the first batch so the user can recover when target_layer is wrong
        if not seen:
            seen.update(feature_maps.keys())

    if not chunks:
        print(f"\n[ERROR] target_layer {target_layer!r} not found. First-batch uids:")
        for u in list(seen)[:30]:
            print(f"  {u}")
        if len(seen) > 30:
            print(f"  ... ({len(seen) - 30} more)")
        raise SystemExit(1)

    X = np.concatenate(chunks, axis=0).astype(np.float32)
    if X.shape[0] != n_expected:
        raise SystemExit(
            f"Feature extraction returned {X.shape[0]} rows; expected "
            f"{n_expected} (one per stimulus). Did the dataloader drop videos?"
        )
    print(f"  X_all: {X.shape}  dtype={X.dtype}")
    return X


# ---------------------------------------------------------------------------
# eRSA core
# ---------------------------------------------------------------------------

def _ersa_one(X_all, Y_all, train_idx, test_idx, alphas, num_permutations, rng):
    X_train, X_test = X_all[train_idx], X_all[test_idx]
    Y_train, Y_test = Y_all[train_idx], Y_all[test_idx]

    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    reg = RidgeCV(alphas=alphas, fit_intercept=True)
    reg.fit(X_train_s, Y_train)
    Y_pred_test = reg.predict(X_test_s)

    brain_rsm = 1 - pairwise_distances(Y_test,      metric='correlation')
    pred_rsm  = 1 - pairwise_distances(Y_pred_test, metric='correlation')

    iu = np.triu_indices_from(brain_rsm, k=1)
    brain_flat = brain_rsm[iu]
    ersa = spearmanr(pred_rsm[iu], brain_flat).correlation

    if num_permutations > 0:
        n_test = brain_rsm.shape[0]
        perm_scores = np.empty(num_permutations, dtype=np.float64)
        for j in range(num_permutations):
            perm = rng.permutation(n_test)
            perm_rsm = pred_rsm[np.ix_(perm, perm)]
            perm_scores[j] = spearmanr(perm_rsm[iu], brain_flat).correlation
        p_value = (np.sum(perm_scores >= ersa) + 1) / (num_permutations + 1)
    else:
        p_value = float('nan')

    return ersa, p_value, float(reg.alpha_)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run(args):
    sifmri_dir = Path(args.sifmri_dir).resolve()
    data_dir   = Path(args.data_dir).resolve() if args.data_dir else None

    # ---------- fMRI tables + stimulus order -------------------------------
    meta_csv = sifmri_dir / 'interim/ReorganizefMRI/metadata.csv'
    resp_csv = sifmri_dir / 'interim/ReorganizefMRI/response_data.csv.gz'
    stim_csv = sifmri_dir / 'interim/ReorganizefMRI/stimulus_data.csv'

    print(f"[fMRI] metadata: {meta_csv}")
    metadata  = pd.read_csv(meta_csv)
    responses = pd.read_csv(resp_csv)
    stimulus  = pd.read_csv(stim_csv)
    benchmark = fMRIBenchmark(metadata, stimulus, responses)
    benchmark.add_stimulus_path(str(sifmri_dir / 'raw/videos') + '/', extension='mp4')
    n_stim = len(benchmark.stimulus_data)
    print(f"  n_stimuli: {n_stim}, n_voxels: {len(metadata)}, "
          f"responses shape: {responses.shape}")
    if responses.shape[1] != n_stim:
        raise SystemExit(
            f"responses has {responses.shape[1]} columns but stimulus_data has "
            f"{n_stim} rows — order is ambiguous, refusing to proceed."
        )

    # ---------- train/test split (this repo's split) -----------------------
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / 'data'
    test_csv = data_dir / 'raw/utils/test.csv'
    print(f"[split] test indices from: {test_csv}")
    test_idx = sorted(pd.read_csv(test_csv)['index'].astype(int).tolist())
    if len(test_idx) != 50 or max(test_idx) >= n_stim or min(test_idx) < 0:
        raise SystemExit(
            f"test_idx malformed: len={len(test_idx)}, max={max(test_idx)}, "
            f"min={min(test_idx)}, n_stim={n_stim}"
        )
    train_idx = [i for i in range(n_stim) if i not in set(test_idx)]
    print(f"  train_idx: {len(train_idx)}, test_idx: {len(test_idx)}")

    # ---------- model + dataloader -----------------------------------------
    if args.mode == 'pretrained':
        if args.checkpoint or args.readout:
            print("[warn] --checkpoint / --readout ignored in pretrained mode.")
        model, cfg, uid_for_filename = _build_pretrained(args.model_name, args.extra)
        preprocess = _make_pretrained_preprocess()
        batch_size = args.batch_size or cfg['batch_size']
        tag = uid_for_filename
    else:  # finetuned
        if not args.checkpoint or not args.readout:
            raise SystemExit("--checkpoint and --readout are required for --mode finetuned.")
        base_model = _load_finetuned_model(
            args.model_name, args.checkpoint, args.readout, args.probe_init,
        )
        if args.strip_head:
            model = _FinetunedEncoderOnly(base_model).to(device).eval()
        else:
            model = base_model
        preprocess = _make_finetuned_preprocess()
        batch_size = args.batch_size or 16
        tag = f"ft_{args.model_name}_{args.readout}_{args.probe_init}"
        if args.ablation_tag:
            tag = f"{tag}_{args.ablation_tag}"
        if args.strip_head:
            tag = f"{tag}_encoderonly"

    dataloader = video_ops.get_video_loader(
        benchmark.stimulus_data['stimulus_path'],
        CLIP_DURATION_SEC, preprocess, batch_size=batch_size,
    )

    # ---------- extract features at target_layer ---------------------------
    X_all = _extract_features(
        model, dataloader, args.target_layer, args.memory_limit, n_expected=n_stim,
    )

    # ---------- eRSA loop --------------------------------------------------
    alphas = np.logspace(args.alphas_logspace[0], args.alphas_logspace[1],
                         int(args.alphas_logspace[2]))
    rng = np.random.default_rng(args.seed)
    rows = []
    created_at = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

    print(f"\n[eRSA] alphas={alphas}, num_permutations={args.num_permutations}")
    t0 = time.time()
    for sub in args.subjects:
        for roi in args.rois:
            voxel_ids = metadata[
                (metadata['subj_id'] == sub) & (metadata['roi_name'] == roi)
            ]['voxel_id'].astype(int).tolist()
            if not voxel_ids:
                print(f"  Sub {sub} | {roi}: no voxels, skipping.")
                continue
            Y_all = responses.iloc[voxel_ids].T.values.astype(np.float32)  # (n_stim, n_vox)

            ersa, p_value, alpha_sel = _ersa_one(
                X_all, Y_all, train_idx, test_idx,
                alphas, args.num_permutations, rng,
            )

            rows.append({
                'Subject': str(sub),
                'ROI': roi,
                'eRSA_Spearman': ersa,
                'Explained_Variance': ersa ** 2,
                'P_value': p_value,
                'alpha_selected': alpha_sel,
                'n_voxels': len(voxel_ids),
                'mode': args.mode,
                'model_name': args.model_name,
                'target_layer': args.target_layer,
                'extra': args.extra or '',
                'readout': args.readout or '',
                'probe_init': args.probe_init or '',
                'checkpoint': args.checkpoint or '',
                'ablation_tag': args.ablation_tag or '',
                'strip_head': bool(args.strip_head),
                'num_permutations': args.num_permutations,
                'seed': args.seed,
                'tag': tag,
                'created_at': created_at,
            })
            print(f"  Sub {sub} | {roi}: eRSA={ersa:.4f} "
                  f"(alpha={alpha_sel:g}) p={p_value:.4f} "
                  f"[n_vox={len(voxel_ids)}]")

    elapsed = time.strftime('%H:%M:%S', time.gmtime(time.time() - t0))
    print(f"\n[eRSA] done in {elapsed}")

    # ---------- write CSV --------------------------------------------------
    out_csv = Path(args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(
        ['Subject', 'eRSA_Spearman'], ascending=[True, False],
    )
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved eRSA → {out_csv} ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n', 1)[0])

    p.add_argument('--mode', choices=['pretrained', 'finetuned'], required=True)
    p.add_argument('--model_name', type=str, required=True)
    p.add_argument('--target_layer', type=str, required=True,
                   help="FeatureExtractor layer UID. Use save_best_layer_features.py "
                        "--list_layers to discover.")

    # pretrained-only
    p.add_argument('--extra', type=str, default=None,
                   choices=['hier_concat', 'k400_probe',
                            'attn_k400', 'attn_ssv2', 'attn_diving48', 'attn_ek100',
                            'linear_dense'])

    # finetuned-only
    p.add_argument('--checkpoint', type=str, default=None)
    p.add_argument('--readout', type=str, default=None,
                   choices=['attn_probe', 'linear_dense', 'hier_concat'])
    p.add_argument('--probe_init', type=str, default='scratch')
    p.add_argument('--ablation_tag', type=str, default=None)
    p.add_argument('--strip_head', action='store_true')

    # eRSA params
    p.add_argument('--num_permutations', type=int, default=5000)
    p.add_argument('--no_permutation', action='store_true',
                   help="Shortcut for --num_permutations 0.")
    p.add_argument('--subjects', nargs='+', type=int, default=DEFAULT_SUBJECTS)
    p.add_argument('--rois', nargs='+', type=str, default=DEFAULT_ROIS)
    p.add_argument('--alphas_logspace', nargs=3, type=float, default=[-2, 6, 9],
                   metavar=('LOW', 'HIGH', 'NUM'),
                   help="Passed to numpy.logspace for RidgeCV alpha grid. "
                        "Default: -2 6 9 (matches colab).")
    p.add_argument('--seed', type=int, default=0)

    # I/O
    p.add_argument('--sifmri_dir', type=str, default=DEFAULT_SIFMRI_DIR,
                   help="Path to SIfMRI_modeling/data (with interim/ReorganizefMRI/ "
                        "and raw/videos/).")
    p.add_argument('--data_dir', type=str, default=None,
                   help="This repo's data dir (for raw/utils/test.csv). "
                        "Default: <repo>/data.")
    p.add_argument('--out_csv', type=str, required=True)
    p.add_argument('--memory_limit', type=str, default='25GB')
    p.add_argument('--batch_size', type=int, default=None,
                   help="Override the default batch size. Pretrained: registry default. "
                        "Finetuned: 16.")

    args = p.parse_args(argv)
    if args.no_permutation:
        args.num_permutations = 0
    return args


if __name__ == '__main__':
    args = _parse_args()
    print(f"[device] resolved device = {device}")
    print(f"[args]   mode={args.mode}  model_name={args.model_name}  "
          f"target_layer={args.target_layer}")
    run(args)
    print(f"\nDone. {datetime.now().strftime('%Y%m%d-%H%M%S')}")
