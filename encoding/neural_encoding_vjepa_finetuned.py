#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""fMRI neural-encoding sweep on a FINETUNED V-JEPA checkpoint.

Runs ridge encoding (per-layer) on a `best_model.pt` produced by
`finetune_vjepa_similarity.py`. Two modes:

  * --no-strip_head (default): walk all layers of the full JEPATripletModel
    (backbone + readout + 128-d projection head). Per-layer ridge sweep
    includes the trained head as a candidate feature.

  * --strip_head: walk the LoRA-adapted backbone only (head + readout
    bypassed). Apples-to-apples with neural_encoding_vjepa.py's
    pretrained per-layer sweep — same operation (norm + backbone +
    mean-pool), only the encoder weights differ (LoRA-adapted vs. raw
    pretrain). Output filename suffixed with `_encoderonly`.

Preprocessing matches V-JEPA 2.1 ViT-B pretrain spec:
  * 16 frames @ 256x256 @ 4 fps
  * ImageNet normalization (applied internally by JEPATripletModel.forward
    or _FinetunedEncoderOnly.forward — NOT by the dataloader)

SIfMRI fMRI paths are HARDCODED to the Rockfish layout:
    /home/kgarci18/scr4_lisik3/kgarci18/SIfMRI_modeling/data/...

Usage:
    python encoding/neural_encoding_vjepa_finetuned.py \\
        --model_name vjepa2.1-vitb-dist \\
        --checkpoint  $DATA_DIR/interim/VideoSimilarityFinetuning/.../best_model.pt \\
        --readout     linear_dense \\
        --probe_init  scratch \\
        --ablation_tag hybrid_t12976_r106 \\
        --out_dir     $DATA_DIR/results/neural_encoding

    # Encoder-only (head stripped)
    python encoding/neural_encoding_vjepa_finetuned.py ... --strip_head

Output:
    {out_dir}/model-{model}_{readout}_{probe_init}_{ablation_tag}.parquet           (head)
    {out_dir}/model-{model}_{readout}_{probe_init}_{ablation_tag}_encoderonly.parquet  (encoder)
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# pytorchvideo transforms used by every V-JEPA cell
from pytorchvideo.transforms import (
    ApplyTransformToKey, ShortSideScale, UniformTemporalSubsample,
)
from torchvision.transforms import Compose, Lambda, CenterCrop

from src.mri import Benchmark as fMRIBenchmark
from src import neural_alignment, video_ops
from deepjuice.extraction import FeatureExtractor

# Project imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))
from finetune_vjepa_similarity import JEPATripletModel  # noqa: E402

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---------------------------------------------------------------------------
# Constants — V-JEPA 2.1 ViT-B pretrain spec (16f @ 256² @ 4fps)
# ---------------------------------------------------------------------------
CLIP_DURATION     = 16     # frames (FeatureExtractor input_shape)
CLIP_DURATION_SEC = 4.0    # seconds (pytorchvideo clip sampler)
H_RES = W_RES     = 256

# SIfMRI hardcoded paths (Rockfish layout)
_SIFMRI_BASE  = '/home/kgarci18/scr4_lisik3/kgarci18/SIfMRI_modeling/data'
_META_CSV     = f'{_SIFMRI_BASE}/interim/ReorganizefMRI/metadata.csv'
_RESP_CSV     = f'{_SIFMRI_BASE}/interim/ReorganizefMRI/response_data.csv.gz'
_STIM_CSV     = f'{_SIFMRI_BASE}/interim/ReorganizefMRI/stimulus_data.csv'
_VIDEO_DIR    = f'{_SIFMRI_BASE}/raw/videos/'


# ---------------------------------------------------------------------------
# Encoder-only wrapper (mirrors test_rsa_vjepa.py:_FinetunedEncoderOnly)
# ---------------------------------------------------------------------------

class _FinetunedEncoderOnly(nn.Module):
    """Wraps a finetuned JEPATripletModel to expose the LoRA-adapted backbone
    only — no readout, no 128-d projection head. Replicates
    JEPATripletModel.forward up to (but not through) the readout: ImageNet
    norm → backbone last_hidden_state → mean-pool tokens → L2-normalize.
    Output: (B, embed_dim).
    """
    def __init__(self, jepa_triplet_model):
        super().__init__()
        self.jtm = jepa_triplet_model

    def forward(self, x):
        x = (x - self.jtm._mean) / (self.jtm._std + 1e-8)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            z = self.jtm.backbone(x)
            if hasattr(z, 'last_hidden_state'):
                z = z.last_hidden_state
            emb = z.mean(dim=1) if z.dim() == 3 else z
        return F.normalize(emb.float(), p=2, dim=-1)


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def _strip_ddp_prefix(state_dict, prefix='module.'):
    return {k[len(prefix):] if k.startswith(prefix) else k: v
            for k, v in state_dict.items()}


def _load_finetuned_model(model_name, checkpoint_path, readout, probe_init):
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


# ---------------------------------------------------------------------------
# DeepJuice ridge eigh fallback (some FT layers are rank-deficient; without
# this patch, the held-out test eval crashes mid-sweep)
# ---------------------------------------------------------------------------

def _patch_deepjuice_ridge_eigh_fallback():
    """Monkey-patch TorchRidgeGCV._eigen_decompose_gram with progressive
    Tikhonov jitter + CPU/float64 fallback. Idempotent."""
    from deepjuice import alignment as _da

    if getattr(_da.TorchRidgeCV, '_eigh_fallback_patched', False):
        return

    def _safe_eigen_decompose_gram(self, X, y, sqrt_sw):
        K, X_mean = self._compute_gram(X, sqrt_sw)
        if self.fit_intercept:
            K = K + torch.outer(sqrt_sw, sqrt_sw)
        n = K.shape[0]
        diag_mean = float(torch.diagonal(K).abs().mean().item()) or 1.0

        last_err = None
        for eps in (0.0, 1e-6, 1e-4, 1e-2, 1e-1):
            try:
                K_try = K if eps == 0.0 else K + (eps * diag_mean) * torch.eye(
                    n, dtype=K.dtype, device=K.device,
                )
                eigvals, Q = torch.linalg.eigh(K_try)
                if eps > 0.0:
                    print(f'    [eigh-fallback] jitter={eps:.0e} succeeded')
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
            print(f'    [eigh-fallback] CPU/float64 succeeded')
            return X_mean, eigvals, Q, QT_y
        except Exception:
            raise last_err if last_err is not None else RuntimeError(
                'eigh failed on all jitter levels and CPU fallback'
            )

    _da.TorchRidgeCV._eigen_decompose_gram = _safe_eigen_decompose_gram
    _da.TorchRidgeCV._eigh_fallback_patched = True
    print('  [patched] DeepJuice TorchRidgeGCV with eigh jitter fallback')


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(args):
    _patch_deepjuice_ridge_eigh_fallback()

    head_label = 'encoder-only' if args.strip_head else 'full model'
    print(f"\n[FT-NEURAL-ENCODING] {args.model_name} / {args.readout} / "
          f"probe_init={args.probe_init} / {head_label}")
    print(f"  checkpoint:    {args.checkpoint}")
    print(f"  metadata:      {_META_CSV}")
    print(f"  videos:        {_VIDEO_DIR}")

    # --- fMRI benchmark ---------------------------------------------------
    metadata = pd.read_csv(_META_CSV)
    response = pd.read_csv(_RESP_CSV)
    stimulus = pd.read_csv(_STIM_CSV)
    benchmark = fMRIBenchmark(metadata, stimulus, response)
    benchmark.add_stimulus_path(_VIDEO_DIR, extension='mp4')
    print(f"  benchmark stim count: {len(benchmark.stimulus_data)}")

    # --- Preprocessing (must match the model's training-time spec) ---------
    # Driven by --n_frames / --target_fps / --crop_size; defaults are V-JEPA
    # 2.1 pretrain (16f @ 256² @ 4fps). pytorchvideo's clip sampler takes
    # duration in *seconds*; with N frames at target FPS that's N / fps.
    n_frames     = int(args.n_frames)
    crop_size    = int(args.crop_size)
    target_fps   = float(args.target_fps)
    clip_seconds = n_frames / target_fps
    print(f"  preprocessing: {n_frames}f @ {crop_size}² @ {target_fps:.2f}fps "
          f"(clip_seconds={clip_seconds:.3f})")

    ft_preprocess = ApplyTransformToKey(key='video', transform=Compose([
        UniformTemporalSubsample(n_frames),
        Lambda(lambda x: x / 255.0),
        ShortSideScale(size=crop_size),
        CenterCrop(crop_size),
    ]))
    dataloader = video_ops.get_video_loader(
        benchmark.stimulus_data['stimulus_path'],
        clip_seconds, ft_preprocess, batch_size=args.batch_size,
    )

    # --- Load model -------------------------------------------------------
    base_model = _load_finetuned_model(
        args.model_name, args.checkpoint, args.readout, args.probe_init
    )
    if args.strip_head:
        model = _FinetunedEncoderOnly(base_model).to(device).eval()
    else:
        model = base_model

    # --- FeatureExtractor + ridge encoding --------------------------------
    extractor = FeatureExtractor(
        model, dataloader, memory_limit=args.memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=(n_frames, 3, crop_size, crop_size),
    )
    tag = f"{args.model_name}_{args.readout}_{args.probe_init}"
    if args.ablation_tag:
        tag = f"{tag}_{args.ablation_tag}"
    if args.strip_head:
        tag = f"{tag}_encoderonly"
    extractor.add_model_uid(tag)

    print(f"Running ridge neural-encoding for finetuned {tag}...")
    results = neural_alignment.get_video_benchmarking_results(
        benchmark, extractor, devices=[device],
        model_name=tag, test_eval=True,
    )

    # --- Stamp metadata ---------------------------------------------------
    results['readout']      = args.readout
    results['probe_init']   = args.probe_init
    results['checkpoint']   = args.checkpoint
    results['head_used']    = 'encoder_only' if args.strip_head else 'full_model'
    results['ft_set']       = 'similarity_triplets'
    results['ft_approach']  = args.ablation_tag if args.ablation_tag else 'lora+readout'
    results['ablation_tag'] = args.ablation_tag if args.ablation_tag else ''
    results['n_frames']     = n_frames
    results['target_fps']   = target_fps
    results['crop_size']    = crop_size
    results['date_executed'] = datetime.now().strftime("%Y%m%d-%H%M%S")

    out_path = Path(args.out_dir) / f"model-{tag}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out_path, compression='gzip')
    print(f"[OK] Saved → {out_path} ({len(results)} rows)")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_name', type=str, required=True,
                    help="V-JEPA model tag (matches finetune_vjepa_similarity.py: "
                         "vjepa2.1-vitb-dist, vjepa2.1-vitl-dist, vjepa2-vitl-k710, "
                         "vjepa1-vitl-k400, vjepa2-ac-vitg).")
    ap.add_argument('--checkpoint', type=str, required=True,
                    help="Path to best_model.pt from finetune_vjepa_similarity.py.")
    ap.add_argument('--readout', type=str, required=True,
                    choices=['attn_probe', 'linear_dense', 'hier_concat'],
                    help="Readout used during finetuning (must match the trained checkpoint).")
    ap.add_argument('--probe_init', type=str, default='scratch',
                    help="Probe init used during finetuning. Default: scratch.")
    ap.add_argument('--strip_head', action='store_true',
                    help="Bypass readout + 128-d projection head; ridge-encode "
                         "the LoRA-adapted backbone mean-pool only. Filename "
                         "suffixed with '_encoderonly'.")
    ap.add_argument('--ablation_tag', type=str, default='',
                    help="Tag stamped into output filename + parquet column.")
    ap.add_argument('--out_dir', type=str, required=True,
                    help="Output directory for the parquet.")
    ap.add_argument('--batch_size', type=int, default=16,
                    help="Dataloader batch (default 16; safe for ViT-B at "
                         "16f@256² on A100 40GB). Decrease for ViT-L/ViT-g.")
    ap.add_argument('--memory_limit', type=str, default='25GB',
                    help="FeatureExtractor memory_limit. Default 25GB.")
    # ---- Preprocessing (must match the model's training-time spec) --------
    # Defaults below = V-JEPA 2.1 pretrain spec (16f @ 256² @ 4 fps). Override
    # for other JEPA variants — V-JEPA 2 / V-JEPA 1 typically use 2 fps, and
    # ViT-L cooldowns may use 64 frames at higher resolution.
    ap.add_argument('--n_frames', type=int, default=16,
                    help="Frames per clip (UniformTemporalSubsample target). "
                         "Default 16 (V-JEPA 2.1 pretrain). Use 64 for the "
                         "V-JEPA 2.1 cooldown spec.")
    ap.add_argument('--target_fps', type=float, default=4.0,
                    help="Target temporal sampling rate. PyTorchVideo's "
                         "clip_duration_seconds = n_frames / target_fps. "
                         "Default 4.0 (V-JEPA 2.1). Use 2.0 for V-JEPA 1 "
                         "(K400 pretrain) and V-JEPA 2 (K710 pretrain).")
    ap.add_argument('--crop_size', type=int, default=256,
                    help="Spatial crop size (square). Default 256. Use 224 "
                         "for V-JEPA 1 K400 native pretrain; 384 for the "
                         "V-JEPA 2.1 distilled variants if you want native "
                         "input rather than the 256 retrain spec.")
    args = ap.parse_args()

    run(args)


if __name__ == '__main__':
    main()
