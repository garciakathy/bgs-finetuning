#!/usr/bin/env python
"""Attention-rollout comparison (baseline vs finetuned) for TimeSformer (HF).

Spatial-only rollout: TimeSformer uses divided space-time attention, so each
layer has a per-frame spatial attention block (B*T, H, P+1, P+1) over CLS +
196 patches. We compose these across the 12 layers independently per frame
and read the saliency from the CLS row R[0, 1:], which is the standard ViT
rollout anchor. Temporal attention is intentionally not folded in — that
would mix tokens across frames and obscure the per-frame heatmap.

Usage:

    python attention_rollout_timesformer.py \\
        --videos 1AIVH5cEWrI_35.mp4 3PJaYWt0cws_5.mp4
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image
from torchvision import transforms
from transformers import TimesformerModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mi.models import TimeSformerTripletModel  # noqa: E402


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = '/home/kgarci18/code/similarity-judgments-finetuning/data'
DEFAULT_VIDEO_DIR = f'{DEFAULT_DATA_DIR}/raw/videos'
DEFAULT_CHECKPOINT = (
    f'{DEFAULT_DATA_DIR}/interim/VideoSimilarityFinetuning/'
    'model-timesformer-hybrid-ft/best_model.pt'
)
DEFAULT_OUTPUT_DIR = f'{DEFAULT_DATA_DIR}/results/attention_rollout'
DEFAULT_HF_BACKBONE = 'facebook/timesformer-base-finetuned-k400'

# TimeSformer normalization (matches mi/models.py forward)
TS_MEAN = torch.tensor([0.45, 0.45, 0.45]).view(1, 1, 3, 1, 1)
TS_STD = torch.tensor([0.225, 0.225, 0.225]).view(1, 1, 3, 1, 1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _strip_ddp_prefix(state_dict, prefix='module.'):
    return {k[len(prefix):] if k.startswith(prefix) else k: v
            for k, v in state_dict.items()}


def build_baseline(hf_backbone, device):
    """Vanilla pretrained TimeSformer encoder."""
    model = TimesformerModel.from_pretrained(hf_backbone)
    model.to(device).eval()
    return model


def build_finetuned(hf_backbone, checkpoint_path, device):
    """Recreate TimeSformerTripletModel and load the saved state-dict."""
    model = TimeSformerTripletModel(model_name=hf_backbone).to(device).eval()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    state = _strip_ddp_prefix(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'  loaded ckpt: missing={len(missing)} unexpected={len(unexpected)}')
    return model


def encoder_of(model):
    """Return the underlying TimesformerModel regardless of LoRA wrapping."""
    if isinstance(model, TimesformerModel):
        return model
    bb = getattr(model, 'backbone', model)
    # PEFT wrap: PeftModel -> base_model (LoraModel) -> model (TimesformerModel)
    if hasattr(bb, 'base_model') and hasattr(bb.base_model, 'model'):
        return bb.base_model.model
    return bb


# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------

def load_video_clip(video_path, n_frames=8, size=224):
    """Sample `n_frames` evenly across the clip and return both PIL frames
    and the (C, T, H, W) tensor (matches finetune_timesformer_similarity.TripletDataset)."""
    vr = VideoReader(video_path, ctx=cpu(0))
    idxs = np.linspace(0, len(vr) - 1, n_frames).astype(int)
    resize = transforms.Resize((size, size))
    to_tensor = transforms.ToTensor()
    pil_frames, tensor_frames = [], []
    for i in idxs:
        f = vr[int(i)]
        f = f.asnumpy() if hasattr(f, 'asnumpy') else f.cpu().numpy()
        pil = resize(Image.fromarray(f))
        pil_frames.append(pil)
        tensor_frames.append(to_tensor(pil))

    video = torch.stack(tensor_frames).permute(1, 0, 2, 3).contiguous()
    return video, pil_frames


def normalize_for_timesformer(video, device):
    """Normalize a (C, T, H, W) clip and return (B=1, T, C, H, W) — the
    layout HF TimesformerModel expects."""
    x = video.unsqueeze(0).to(device).float()       # (1, C, T, H, W)
    x = x.permute(0, 2, 1, 3, 4)                    # (1, T, C, H, W)
    mean = TS_MEAN.to(device)
    std = TS_STD.to(device)
    return (x - mean) / (std + 1e-8)


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

def attention_rollout(attn_layers, add_residual=True):
    """Abnar & Zuidema (2020) rollout, optionally with the +I residual term."""
    R = None
    for A in attn_layers:
        if add_residual:
            I = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
            A = 0.5 * A + 0.5 * I
            A = A / A.sum(dim=-1, keepdim=True)
        R = A if R is None else A @ R
    return R


def per_frame_rollout(attentions, B, T, add_residual=True, last_blocks=0):
    """Compose spatial attention across layers, independently per frame.

    attentions: tuple of L tensors, each (B*T, H, P+1, P+1) — head-axis still
                present.
    Returns:    (B, T, P+1, P+1) rollout matrices.
    """
    if last_blocks > 0:
        attentions = attentions[-last_blocks:]
    head_avg = [a.mean(dim=1) for a in attentions]   # each (B*T, P+1, P+1)
    rollouts = attention_rollout(head_avg, add_residual=add_residual)
    P1 = rollouts.shape[-1]
    return rollouts.reshape(B, T, P1, P1)


def saliency_volume(rollouts_bt, H_p, W_p, anchor='cls'):
    """Reduce (B=1, T, P+1, P+1) rollouts to a (T, H_p, W_p) saliency volume.

    anchor:
      * 'cls'  — R[0, 1:]: the standard ViT rollout, "what does CLS attend to"
                 within each frame. Recommended default.
      * 'mean' — R[1:, 1:].mean(0): average attention received per spatial
                 token (drops CLS row/col).
    """
    R_bt = rollouts_bt[0]                            # (T, P+1, P+1)
    T = R_bt.shape[0]
    sal = np.empty((T, H_p, W_p), dtype=np.float32)
    for t in range(T):
        R = R_bt[t]                                  # (P+1, P+1)
        if anchor == 'cls':
            raw = R[0, 1:]
        elif anchor == 'mean':
            raw = R[1:, 1:].mean(dim=0)
        else:
            raise ValueError(f'unknown anchor: {anchor}')
        raw = raw.detach().cpu().numpy().astype(np.float32)
        s = raw.reshape(H_p, W_p)
        rng = s.max() - s.min()
        sal[t] = (s - s.min()) / (rng + 1e-6) if rng > 0 else np.zeros_like(s)
    return sal


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_JET = cm.get_cmap('jet')


def overlay_heatmap(cam, frame_pil):
    cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (frame_pil.width, frame_pil.height), Image.BILINEAR,
    )
    heat = (_JET(np.asarray(cam_pil) / 255.0)[..., :3] * 255).astype(np.uint8)
    return (0.4 * np.array(frame_pil) + 0.6 * heat).astype(np.uint8)


def plot_comparison(base_sal, ft_sal, frames, out_path, title=None):
    T = base_sal.shape[0]
    fig, axes = plt.subplots(T, 2, figsize=(10, 2.8 * T))
    if T == 1:
        axes = np.array([axes])
    axes[0, 0].set_title('Baseline', fontsize=22, pad=20)
    axes[0, 1].set_title('Finetuned', fontsize=22, pad=20)
    for t in range(T):
        frame = frames[t]
        axes[t, 0].imshow(overlay_heatmap(base_sal[t], frame))
        axes[t, 1].imshow(overlay_heatmap(ft_sal[t], frame))
        axes[t, 0].axis('off')
        axes[t, 1].axis('off')
    if title:
        fig.suptitle(title, fontsize=22, y=1.005)
    plt.tight_layout()
    if title:
        fig.subplots_adjust(top=0.96)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-video pipeline
# ---------------------------------------------------------------------------

@torch.no_grad()
def rollout_for_model(model, x_norm, add_residual, last_blocks=0, anchor='cls'):
    """Forward pass through encoder with output_attentions=True; returns
    (T, H_p, W_p) saliency volume."""
    enc = encoder_of(model)
    cfg = enc.config
    B, T, C, H, W = x_norm.shape
    H_p = H // cfg.patch_size
    W_p = W // cfg.patch_size

    out = enc(pixel_values=x_norm, output_attentions=True, return_dict=True)
    # Tuple of L tensors, each (B*T, num_heads, P+1, P+1).
    attentions = out.attentions

    rollouts = per_frame_rollout(attentions, B=B, T=T,
                                 add_residual=add_residual, last_blocks=last_blocks)
    return saliency_volume(rollouts, H_p, W_p, anchor=anchor)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--videos', nargs='+', default=None,
                   help='One or more video filenames (joined to --video_dir). '
                        'If omitted, processes every .mp4 under --video_dir.')
    p.add_argument('--video_dir', default=DEFAULT_VIDEO_DIR)
    p.add_argument('--hf_backbone', default=DEFAULT_HF_BACKBONE)
    p.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    p.add_argument('--n_frames', type=int, default=8,
                   help='Number of frames; must equal config.num_frames (8 for k400).')
    p.add_argument('--crop_size', type=int, default=224)
    p.add_argument('--no-residual', dest='residual', action='store_false',
                   help='Disable the +I/2 residual term in the rollout.')
    p.set_defaults(residual=True)
    p.add_argument('--last_blocks', type=int, default=0,
                   help='Only use the final N blocks for the rollout. 0 = all.')
    p.add_argument('--anchor', default='cls', choices=['cls', 'mean'],
                   help='cls: R[0, 1:] (ViT default). mean: R[1:, 1:].mean(0).')
    p.add_argument('--rank_csv', default=None,
                   help='Optional CSV path to dump per-video baseline-vs-'
                        'finetuned divergence (1 - mean per-frame Pearson r).')
    p.add_argument('--output_dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    if args.videos is None:
        args.videos = sorted(f.name for f in Path(args.video_dir).glob('*.mp4'))
        if not args.videos:
            raise SystemExit(f'No .mp4 files found under {args.video_dir}')

    run_tag = Path(args.checkpoint).parent.name.replace('model-', '')
    print(f'\n🎯 Attention rollout: baseline vs {run_tag}')
    print(f'   videos: {len(args.videos)} | residual: {args.residual} | '
          f'last_blocks: {args.last_blocks or "all"} | anchor: {args.anchor}')
    print(f'   {args.n_frames}f @ {args.crop_size}²')

    print('\n📦 Loading models...')
    baseline = build_baseline(args.hf_backbone, args.device)
    finetuned = build_finetuned(args.hf_backbone, args.checkpoint, args.device)

    rollout_kwargs = dict(
        add_residual=args.residual,
        last_blocks=args.last_blocks,
        anchor=args.anchor,
    )

    suffix_parts = ['res' if args.residual else 'nores']
    if args.last_blocks > 0:
        suffix_parts.append(f'last{args.last_blocks}')
    if args.anchor != 'cls':
        suffix_parts.append(args.anchor)
    suffix = '_'.join(suffix_parts)

    divergences = []
    for name in args.videos:
        video_path = os.path.join(args.video_dir, name)
        print(f'\n🎞  {name}')
        video, frames = load_video_clip(
            video_path, n_frames=args.n_frames, size=args.crop_size,
        )
        x = normalize_for_timesformer(video, args.device)

        base_sal = rollout_for_model(baseline, x, **rollout_kwargs)
        ft_sal = rollout_for_model(finetuned, x, **rollout_kwargs)

        per_frame_r = []
        for t in range(base_sal.shape[0]):
            a, b = base_sal[t].flatten(), ft_sal[t].flatten()
            if a.std() > 0 and b.std() > 0:
                per_frame_r.append(float(np.corrcoef(a, b)[0, 1]))
        mean_r = float(np.mean(per_frame_r)) if per_frame_r else 1.0
        divergence = 1.0 - mean_r
        divergences.append((name, mean_r, divergence))

        print(f'   saliency volume: {base_sal.shape} (T, H_p, W_p) | '
              f'divergence (1-r)={divergence:+.3f}')

        stem = Path(name).stem
        out_path = os.path.join(
            args.output_dir,
            f'timesformer_baseline_vs_{run_tag}_{stem}_{suffix}.png',
        )
        plot_comparison(
            base_sal, ft_sal, frames, out_path,
            title=f'TimeSformer attention rollout — {stem}',
        )
        print(f'   💾 {out_path}')

    if divergences:
        ranked = sorted(divergences, key=lambda x: -x[2])
        print('\n📊 Baseline-vs-finetuned divergence (most different first):')
        print(f'   {"video":<60} {"mean r":>8}  {"1 - r":>8}')
        for name, r, d in ranked:
            print(f'   {name:<60} {r:>+8.3f}  {d:>+8.3f}')
        if args.rank_csv:
            Path(args.rank_csv).parent.mkdir(parents=True, exist_ok=True)
            with open(args.rank_csv, 'w') as f:
                f.write('video,mean_pearson_r,divergence\n')
                for name, r, d in ranked:
                    f.write(f'{name},{r:.6f},{d:.6f}\n')
            print(f'   💾 ranking → {args.rank_csv}')

    print('\n✅ Done.')


if __name__ == '__main__':
    main()
