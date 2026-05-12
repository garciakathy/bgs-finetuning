#!/usr/bin/env python
"""3-column grid (raw frame | baseline | finetuned) for hand-picked or top-N
divergent videos, reusing the rollout pipeline from attention_rollout_timesformer.py.

By default, picks the top 5 most-divergent videos from the divergence CSV
produced by attention_rollout_timesformer.py --rank_csv. Use --selections to
hand-pick instead: --selections vid1.mp4:3 vid2.mp4:5 ...
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_rollout_timesformer import (  # noqa: E402
    DEFAULT_CHECKPOINT, DEFAULT_HF_BACKBONE, DEFAULT_OUTPUT_DIR,
    DEFAULT_VIDEO_DIR, build_baseline, build_finetuned, load_video_clip,
    normalize_for_timesformer, overlay_heatmap, rollout_for_model,
)


CROP = 224
DEFAULT_RANK_CSV = f'{DEFAULT_OUTPUT_DIR}/divergence_ranking.csv'


def _force_crop(pil, size=CROP):
    return pil if pil.size == (size, size) else pil.resize((size, size), Image.BILINEAR)


def _video_divergence(base_sal, ft_sal):
    """1 − mean Pearson r over frames (matches the rank-CSV metric)."""
    rs = []
    for ti in range(base_sal.shape[0]):
        a, b = base_sal[ti].flatten(), ft_sal[ti].flatten()
        if a.std() > 0 and b.std() > 0:
            rs.append(float(np.corrcoef(a, b)[0, 1]))
    return 1.0 - (float(np.mean(rs)) if rs else 1.0)


def _peak_divergence_frame(base_sal, ft_sal):
    """Index of the frame with the largest baseline-vs-finetuned disagreement
    (smallest Pearson r). Falls back to the middle frame if nothing varies."""
    rs = []
    for ti in range(base_sal.shape[0]):
        a, b = base_sal[ti].flatten(), ft_sal[ti].flatten()
        if a.std() > 0 and b.std() > 0:
            rs.append(float(np.corrcoef(a, b)[0, 1]))
        else:
            rs.append(1.0)
    return int(np.argmin(rs))


def _load_top_n_from_csv(csv_path, n):
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            name = Path(r['video']).name
            rows.append((name, float(r['divergence'])))
    rows.sort(key=lambda x: -x[1])
    return [name for name, _ in rows[:n]]


def _parse_selections(spec_list):
    """Parse 'vid.mp4:3' style selections. Frame index is 1-based; None = peak."""
    out = []
    for s in spec_list:
        if ':' in s:
            name, fnum = s.rsplit(':', 1)
            out.append((name, int(fnum)))
        else:
            out.append((s, None))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--selections', nargs='+', default=None,
                   help='Hand-picked entries as vid.mp4:frame (1-indexed). '
                        'Omit :frame to auto-pick the peak-divergence frame. '
                        'If --selections is omitted entirely, uses top-N from --rank_csv.')
    p.add_argument('--rank_csv', default=DEFAULT_RANK_CSV,
                   help='Divergence CSV from attention_rollout_timesformer.py.')
    p.add_argument('--top_n', type=int, default=5,
                   help='Number of top-divergent videos to plot when '
                        '--selections is omitted.')
    p.add_argument('--video_dir', default=DEFAULT_VIDEO_DIR)
    p.add_argument('--hf_backbone', default=DEFAULT_HF_BACKBONE)
    p.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    p.add_argument('--n_frames', type=int, default=8)
    p.add_argument('--crop_size', type=int, default=CROP)
    p.add_argument('--anchor', default='cls', choices=['cls', 'mean'])
    p.add_argument('--last_blocks', type=int, default=0)
    p.add_argument('--no-residual', dest='residual', action='store_false')
    p.set_defaults(residual=True)
    p.add_argument('--output_dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--out_name', default='attention_rollout_grid_top5_timesformer')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    if args.selections is None:
        if not Path(args.rank_csv).exists():
            raise SystemExit(f'No --selections given and rank CSV not found: {args.rank_csv}')
        names = _load_top_n_from_csv(args.rank_csv, args.top_n)
        selections = [(n, None) for n in names]
        print(f'📊 Top {len(selections)} most-divergent videos from {args.rank_csv}')
    else:
        selections = _parse_selections(args.selections)

    rollout_kwargs = dict(
        add_residual=args.residual,
        last_blocks=args.last_blocks,
        anchor=args.anchor,
    )

    device = args.device
    print('📦 Loading models...')
    baseline = build_baseline(args.hf_backbone, device)
    finetuned = build_finetuned(args.hf_backbone, args.checkpoint, device)

    n = len(selections)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.7 * n + 0.6))
    if n == 1:
        axes = np.array([axes])
    axes[0, 0].set_title('Original frame', fontsize=22, pad=14)
    axes[0, 1].set_title('Baseline', fontsize=22, pad=14)
    axes[0, 2].set_title('Finetuned', fontsize=22, pad=14)

    divergences = []
    for row, (name, frame_num) in enumerate(selections):
        video_path = os.path.join(args.video_dir, name)
        print(f'  {name}  frame {frame_num if frame_num is not None else "(peak)"}')
        video, frames = load_video_clip(video_path, n_frames=args.n_frames,
                                        size=args.crop_size)
        x = normalize_for_timesformer(video, device)
        base_sal = rollout_for_model(baseline, x, **rollout_kwargs)
        ft_sal = rollout_for_model(finetuned, x, **rollout_kwargs)

        t = (frame_num - 1) if frame_num is not None else _peak_divergence_frame(base_sal, ft_sal)
        t = max(0, min(t, base_sal.shape[0] - 1))
        frame_pil = _force_crop(frames[t], size=args.crop_size)
        divergences.append(_video_divergence(base_sal, ft_sal))

        axes[row, 0].imshow(np.array(frame_pil))
        axes[row, 1].imshow(overlay_heatmap(base_sal[t], frame_pil))
        axes[row, 2].imshow(overlay_heatmap(ft_sal[t], frame_pil))
        for c in range(3):
            ax = axes[row, c]
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_aspect('equal')

    fig.subplots_adjust(left=0.16, right=0.98, top=0.96, bottom=0.08,
                        wspace=0.04, hspace=0.04)

    for row, divergence in enumerate(divergences):
        bbox = axes[row, 0].get_position()
        y = (bbox.y0 + bbox.y1) / 2
        fig.text(0.13, y, f'1−r = {divergence:.2f}', fontsize=15,
                 ha='right', va='center')

    sm = cm.ScalarMappable(norm=Normalize(0, 1), cmap='jet')
    sm.set_array([])
    cbar_ax = fig.add_axes([0.34, 0.04, 0.40, 0.012])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Attention rollout saliency (per-frame min–max normalized)',
                   fontsize=12)
    cbar.set_ticks([0.0, 0.5, 1.0])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f'{args.out_name}.png'
    out_pdf = out_dir / f'{args.out_name}.pdf'
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f'\n💾 {out_png}\n💾 {out_pdf}')


if __name__ == '__main__':
    main()
