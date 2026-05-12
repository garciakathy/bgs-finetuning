#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Attention-rollout comparison (baseline vs finetuned) for V-JEPA 2.1 ViT-B.

Mirrors the TimeSformer attention-rollout notebook cell, but adapted for
V-JEPA 2.1 which (a) uses RoPE attention with no CLS token, and (b) calls
F.scaled_dot_product_attention internally so the (B,H,N,N) attention matrix
is never materialized. We monkey-patch RoPEAttention.forward to capture
softmax weights at inference time, run the rollout (with optional residual
identity term), reduce to per-token saliency by averaging over query rows,
reshape to the (T_p, H_p, W_p) patch grid, and overlay each tubelet's spatial
map on the first input frame of the corresponding tubelet pair.

Usage (videos required, everything else has sensible defaults):

    python attention_rollout_vjepa.py \\
        --videos 1AIVH5cEWrI_35.mp4 3PJaYWt0cws_5.mp4

The default checkpoint is `model-vjepa2.1-vitb-dist_linear_dense_scratch_joint`
under `data/interim/VideoSimilarityFinetuning/`. Defaults match the V-JEPA 2.1
training preprocessing (16f / 256² / 4 fps).
"""

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from decord import VideoReader, cpu
from PIL import Image
from torchvision import transforms

# Local imports (same directory)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))
from finetune_vjepa_similarity import JEPATripletModel, MODEL_REGISTRY  # noqa: E402

from deepjuice.model_zoo.options import get_deepjuice_model  # noqa: E402
from deepjuice.model_zoo.model_code.jepa_models.loaders import RoPEAttention  # noqa: E402


# ---------------------------------------------------------------------------
# Defaults (match finetune_vjepa_similarity.py preprocessing)
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = '/home/kgarci18/code/similarity-judgments-finetuning/data'
DEFAULT_VIDEO_DIR = f'{DEFAULT_DATA_DIR}/raw/videos'
DEFAULT_CHECKPOINT = (
    f'{DEFAULT_DATA_DIR}/interim/VideoSimilarityFinetuning/'
    'model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt'
)
DEFAULT_OUTPUT_DIR = f'{DEFAULT_DATA_DIR}/results/attention_rollout'

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)


# ---------------------------------------------------------------------------
# Attention capture: monkey-patch RoPEAttention.forward to materialize weights
# ---------------------------------------------------------------------------

def _patched_rope_forward(self, x, T, H_patches, W_patches):
    """Replacement for RoPEAttention.forward that materializes the softmax
    matrix and stashes it on the module as `self._captured_attn` (bf16/fp32
    on the same device as q,k,v). Algorithm matches the original exactly up
    through RoPE rotation; only the SDPA call is replaced with the explicit
    (q @ k.T) * scale -> softmax -> @ v path.
    """
    from deepjuice.model_zoo.model_code.jepa_models.loaders import _rotate_queries_or_keys

    B, N, C = x.shape
    qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, self.head_dim))
    qkv = qkv.permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    d_pos, h_pos, w_pos = self._positions(T, H_patches, W_patches, x.device)
    if self.interpolate_rope:
        denom_h = max(H_patches - 1, 1)
        denom_w = max(W_patches - 1, 1)
        h_pos = h_pos * (self.pretrained_grid_size - 1) / denom_h
        w_pos = w_pos * (self.pretrained_grid_size - 1) / denom_w

    s = 0
    qd = _rotate_queries_or_keys(q[..., s:s + self.d_dim], d_pos)
    kd = _rotate_queries_or_keys(k[..., s:s + self.d_dim], d_pos)
    s += self.d_dim
    qh = _rotate_queries_or_keys(q[..., s:s + self.h_dim], h_pos)
    kh = _rotate_queries_or_keys(k[..., s:s + self.h_dim], h_pos)
    s += self.h_dim
    qw = _rotate_queries_or_keys(q[..., s:s + self.w_dim], w_pos)
    kw = _rotate_queries_or_keys(k[..., s:s + self.w_dim], w_pos)
    s += self.w_dim
    if s < self.head_dim:
        q = torch.cat([qd, qh, qw, q[..., s:]], dim=-1)
        k = torch.cat([kd, kh, kw, k[..., s:]], dim=-1)
    else:
        q = torch.cat([qd, qh, qw], dim=-1)
        k = torch.cat([kd, kh, kw], dim=-1)

    attn = (q @ k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)
    self._captured_attn = attn.detach().to(torch.float32).mean(dim=1).cpu()  # (B, N, N)
    out = attn @ v
    out = out.transpose(1, 2).reshape(B, N, C)
    return self.proj(out)


def _iter_rope_attentions(model):
    """Yield (name, module) pairs for every RoPEAttention in the model,
    regardless of nesting (handles PEFT-wrapped backbones)."""
    for name, mod in model.named_modules():
        if isinstance(mod, RoPEAttention):
            yield name, mod


@contextmanager
def capture_rope_attentions(model):
    """Context manager that replaces every RoPEAttention.forward with a
    capturing variant and yields a callable returning the ordered list of
    captured (B, N, N) head-averaged attention tensors. Restores the original
    forwards on exit and clears the per-module cache."""
    modules = [mod for _, mod in _iter_rope_attentions(model)]
    originals = {id(m): m.forward for m in modules}
    for m in modules:
        m._captured_attn = None
        m.forward = _patched_rope_forward.__get__(m, m.__class__)

    def get_captured():
        return [m._captured_attn for m in modules]

    try:
        yield get_captured
    finally:
        for m in modules:
            m.forward = originals[id(m)]
            m._captured_attn = None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _strip_ddp_prefix(state_dict, prefix='module.'):
    return {k[len(prefix):] if k.startswith(prefix) else k: v
            for k, v in state_dict.items()}


def build_baseline(model_name, device):
    """Vanilla pretrained V-JEPA 2.1 backbone (no LoRA, no readout, no head).
    We only need the encoder for attention rollout, but keep the JEPAModel
    wrapper so any future change in backbone wrapping doesn't break us."""
    cfg = MODEL_REGISTRY[model_name]
    backbone, _ = get_deepjuice_model(cfg['deepjuice_uid'])
    if hasattr(backbone, 'predictor'):
        del backbone.predictor
    backbone.to(device).eval()
    return backbone


def build_finetuned(model_name, readout, probe_init, checkpoint_path, device):
    """Recreate JEPATripletModel and load the saved state-dict. Only the
    encoder forward is exercised here (we read attention from inside the
    encoder), but instantiating the full model lets us load the checkpoint
    cleanly without state-dict surgery."""
    model = JEPATripletModel(
        model_name=model_name, readout=readout,
        probe_init=probe_init, probe_frozen=True,
    ).to(device).eval()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    state = _strip_ddp_prefix(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'  loaded ckpt: missing={len(missing)} unexpected={len(unexpected)}')
    return model


def encoder_of(model):
    """Return the V-JEPA encoder regardless of LoRA/PEFT wrapping.
    Handles three cases: bare JEPAModel (baseline), JEPATripletModel with
    PEFT-wrapped backbone, JEPATripletModel with frozen backbone."""
    if hasattr(model, 'encoder'):
        return model.encoder
    bb = getattr(model, 'backbone', model)
    if hasattr(bb, 'base_model') and hasattr(bb.base_model, 'model'):
        return bb.base_model.model.encoder
    return bb.encoder


# ---------------------------------------------------------------------------
# Video loading (single-clip, returns both raw PIL frames and model tensor)
# ---------------------------------------------------------------------------

def load_video_clip(video_path, n_frames=16, size=256, target_fps=4.0):
    """Match build_video_cache logic from finetune_vjepa_similarity.py but
    return both the PIL frames (for overlay) and the (C, T, H, W) tensor."""
    vr = VideoReader(video_path, ctx=cpu(0))
    src_fps = float(vr.get_avg_fps())
    stride = max(1, int(round(src_fps / target_fps)))
    clip_len = n_frames * stride
    total = len(vr)
    if total >= clip_len:
        start = (total - clip_len) // 2
        idxs = np.arange(start, start + clip_len, stride)[:n_frames]
    else:
        idxs = np.arange(0, total, stride)
        if len(idxs) < n_frames:
            idxs = np.concatenate([idxs, np.full(n_frames - len(idxs), idxs[-1])])
        idxs = idxs[:n_frames]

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


def normalize_for_jepa(video, device):
    """ImageNet-normalize a (C, T, H, W) clip and add a batch dim."""
    x = video.unsqueeze(0).to(device).float()
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (x - mean) / (std + 1e-8)


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

def attention_rollout(attn_layers, add_residual=True):
    """Abnar & Zuidema (2020) rollout, optionally with the +I residual term.
    Inputs are head-averaged (B, N, N) attention matrices. Output is the
    composed (B, N, N) rollout matrix."""
    R = None
    for A in attn_layers:
        if add_residual:
            I = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
            A = 0.5 * A + 0.5 * I
            A = A / A.sum(dim=-1, keepdim=True)
        R = A if R is None else A @ R
    return R


def saliency_volume(rollout, T_p, H_p, W_p, anchor='mean', suppress_sinks=0):
    """Reduce (1, N, N) rollout to a (T_p, H_p, W_p) saliency volume.

    anchor:
      * 'mean'              — R.mean(dim=1): average attention received per
                              token (default, dominated by sinks in CLS-free
                              ViTs).
      * 'center'            — single row of R for the centermost spatial token
                              at the centermost frame; gives "what does the
                              center of the clip attend to" everywhere.
      * 'center_per_frame'  — per-tubelet centermost-token row, sliced to that
                              tubelet's spatial keys; gives a per-frame
                              "what does the center attend to within this
                              frame" map.

    suppress_sinks: zero out the top-K tokens by raw saliency before reshape
    & per-frame normalization (rough register-token suppression).
    """
    R = rollout[0]                          # (N, N)
    N = R.shape[0]
    spatial = H_p * W_p
    cx, cy = H_p // 2, W_p // 2
    center_spatial = cx * W_p + cy          # spatial offset of the centermost patch

    if anchor == 'mean':
        raw = R.mean(dim=0)                 # (N,) average attention received
    elif anchor == 'center':
        anchor_idx = (T_p // 2) * spatial + center_spatial
        raw = R[anchor_idx]                 # (N,) row of the global-center token
    elif anchor == 'center_per_frame':
        raw = torch.zeros(N, dtype=R.dtype)
        for t in range(T_p):
            anchor_idx = t * spatial + center_spatial
            row = R[anchor_idx]             # (N,)
            raw[t * spatial:(t + 1) * spatial] = row[t * spatial:(t + 1) * spatial]
    else:
        raise ValueError(f'unknown anchor: {anchor}')

    raw = raw.cpu().numpy().astype(np.float32)
    if suppress_sinks > 0:
        topk_idx = np.argpartition(raw, -suppress_sinks)[-suppress_sinks:]
        raw[topk_idx] = 0.0

    sal = raw.reshape(T_p, H_p, W_p)
    out = np.empty_like(sal)
    for t in range(T_p):
        s = sal[t]
        rng = s.max() - s.min()
        out[t] = (s - s.min()) / (rng + 1e-6) if rng > 0 else np.zeros_like(s)
    return out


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


def plot_comparison(base_sal, ft_sal, frames, tubelet_size, out_path, title=None):
    T_p = base_sal.shape[0]
    fig, axes = plt.subplots(T_p, 2, figsize=(10, 2.8 * T_p))
    if T_p == 1:
        axes = np.array([axes])
    axes[0, 0].set_title('Baseline', fontsize=22, pad=20)
    axes[0, 1].set_title('Finetuned', fontsize=22, pad=20)
    for t in range(T_p):
        frame = frames[min(t * tubelet_size, len(frames) - 1)]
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
def rollout_for_model(model, video_norm, add_residual,
                      last_blocks=0, anchor='mean', suppress_sinks=0):
    """Forward pass through the encoder while capturing attention; returns
    the (T_p, H_p, W_p) saliency volume.

    last_blocks: 0 = use all blocks (full rollout). N>0 = use only the final
    N blocks (helps avoid sink accumulation; N=1 collapses to a single
    head-mean attention map of the last block).
    """
    enc = encoder_of(model)
    with capture_rope_attentions(model) as get_attn:
        _ = enc(video_norm)
        attn_layers = get_attn()
    if last_blocks > 0:
        attn_layers = attn_layers[-last_blocks:]
    rollout = attention_rollout(attn_layers, add_residual=add_residual)

    _, _, T, H, W = video_norm.shape
    T_p = T // enc.tubelet_size
    H_p = H // enc.patch_size
    W_p = W // enc.patch_size
    sal = saliency_volume(rollout, T_p, H_p, W_p,
                          anchor=anchor, suppress_sinks=suppress_sinks)
    return sal, enc.tubelet_size


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--videos', nargs='+', required=True,
                   help='One or more video filenames (joined to --video_dir).')
    p.add_argument('--video_dir', default=DEFAULT_VIDEO_DIR)
    p.add_argument('--model', default='vjepa2.1-vitb-dist',
                   choices=sorted(MODEL_REGISTRY))
    p.add_argument('--readout', default='linear_dense',
                   choices=['attn_probe', 'linear_dense', 'hier_concat'])
    p.add_argument('--probe_init', default='scratch',
                   choices=['scratch', 'k400', 'ssv2', 'diving48', 'ek100'])
    p.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    p.add_argument('--n_frames', type=int, default=16)
    p.add_argument('--crop_size', type=int, default=256)
    p.add_argument('--target_fps', type=float, default=4.0)
    p.add_argument('--no-residual', dest='residual', action='store_false',
                   help='Disable the +I/2 residual term in the rollout '
                        '(matches the TimeSformer notebook math exactly).')
    p.set_defaults(residual=True)
    p.add_argument('--last_blocks', type=int, default=0,
                   help='Only use the final N blocks for the rollout. 0 = all. '
                        '1 = single-block head-mean (no chained rollout). '
                        'Helps avoid attention-sink pile-up over depth.')
    p.add_argument('--suppress_sinks', type=int, default=0,
                   help='Zero out the top-K tokens by raw saliency before '
                        'reshape & normalization (register-token suppression).')
    p.add_argument('--anchor', default='mean',
                   choices=['mean', 'center', 'center_per_frame'],
                   help='Saliency reduction. mean=avg attention received '
                        '(default); center=row of centermost token at '
                        'centermost frame; center_per_frame=per-tubelet '
                        'centermost-token row (within-frame).')
    p.add_argument('--rank_csv', default=None,
                   help='Optional CSV path to dump per-video baseline-vs-'
                        'finetuned divergence (1 - mean per-frame Pearson r).')
    p.add_argument('--output_dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    run_tag = Path(args.checkpoint).parent.name.replace('model-', '')
    print(f'\n🎯 Attention rollout: baseline vs {run_tag}')
    print(f'   videos: {len(args.videos)} | residual: {args.residual} | '
          f'last_blocks: {args.last_blocks or "all"} | anchor: {args.anchor} | '
          f'suppress_sinks: {args.suppress_sinks}')
    print(f'   {args.n_frames}f @ {args.crop_size}² @ {args.target_fps}fps')

    print('\n📦 Loading models...')
    baseline = build_baseline(args.model, args.device)
    finetuned = build_finetuned(args.model, args.readout, args.probe_init,
                                args.checkpoint, args.device)

    rollout_kwargs = dict(
        add_residual=args.residual,
        last_blocks=args.last_blocks,
        anchor=args.anchor,
        suppress_sinks=args.suppress_sinks,
    )

    suffix_parts = ['res' if args.residual else 'nores']
    if args.last_blocks > 0:
        suffix_parts.append(f'last{args.last_blocks}')
    if args.anchor != 'mean':
        suffix_parts.append(args.anchor)
    if args.suppress_sinks > 0:
        suffix_parts.append(f'sup{args.suppress_sinks}')
    suffix = '_'.join(suffix_parts)

    divergences = []  # (name, mean_pearson_r, divergence)
    for name in args.videos:
        video_path = os.path.join(args.video_dir, name)
        print(f'\n🎞  {name}')
        video, frames = load_video_clip(
            video_path, n_frames=args.n_frames,
            size=args.crop_size, target_fps=args.target_fps,
        )
        x = normalize_for_jepa(video, args.device)

        base_sal, tubelet = rollout_for_model(baseline, x, **rollout_kwargs)
        ft_sal, _ = rollout_for_model(finetuned, x, **rollout_kwargs)

        per_frame_r = []
        for t in range(base_sal.shape[0]):
            a, b = base_sal[t].flatten(), ft_sal[t].flatten()
            if a.std() > 0 and b.std() > 0:
                per_frame_r.append(float(np.corrcoef(a, b)[0, 1]))
        mean_r = float(np.mean(per_frame_r)) if per_frame_r else 1.0
        divergence = 1.0 - mean_r
        divergences.append((name, mean_r, divergence))

        print(f'   saliency volume: {base_sal.shape} (T_p, H_p, W_p), '
              f'tubelet_size={tubelet} | divergence (1-r)={divergence:+.3f}')

        stem = Path(name).stem
        out_path = os.path.join(
            args.output_dir,
            f'vjepa2.1_baseline_vs_{run_tag}_{stem}_{suffix}.png',
        )
        plot_comparison(
            base_sal, ft_sal, frames, tubelet, out_path,
            title=f'V-JEPA 2.1 attention rollout — {stem}',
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
