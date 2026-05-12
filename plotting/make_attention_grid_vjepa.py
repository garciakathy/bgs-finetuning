#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""5x3 grid (raw frame | baseline | finetuned) for hand-picked example videos,
reusing the rollout pipeline from attention_rollout_vjepa.py."""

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
from attention_rollout_vjepa import (  # noqa: E402
    DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_DIR, DEFAULT_VIDEO_DIR,
    build_baseline, build_finetuned, load_video_clip, normalize_for_jepa,
    overlay_heatmap, rollout_for_model,
)


CROP = 256


def _force_crop(pil, size=CROP):
    return pil if pil.size == (size, size) else pil.resize((size, size), Image.BILINEAR)


def _video_divergence(base_sal, ft_sal):
    """1 − mean Pearson r over tubelets (matches the rank-CSV metric)."""
    rs = []
    for ti in range(base_sal.shape[0]):
        a, b = base_sal[ti].flatten(), ft_sal[ti].flatten()
        if a.std() > 0 and b.std() > 0:
            rs.append(float(np.corrcoef(a, b)[0, 1]))
    return 1.0 - (float(np.mean(rs)) if rs else 1.0)


# (video filename, frame number 1-indexed as it appears in the per-video PNG)
SELECTIONS = [
    ('yt-M1SHOxaP24s_29.mp4', 2),
    ('yt-b6BhSLVUPuc_188.mp4', 5),
    ('flickr_R-1-2-8-9-1-4-3-5-4212891435_36.mp4', 3),
    ('flickr-1-9-7-9-4-8-8-5-5319794885_45.mp4', 4),
    ('vine-MKEjBiBY6Fw_1.mp4', 7),
]

ROLLOUT_KWARGS = dict(
    add_residual=True,
    last_blocks=3,
    anchor='center_per_frame',
    suppress_sinks=5,
)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('📦 Loading models...')
    baseline = build_baseline('vjepa2.1-vitb-dist', device)
    finetuned = build_finetuned('vjepa2.1-vitb-dist', 'linear_dense', 'scratch',
                                DEFAULT_CHECKPOINT, device)

    n = len(SELECTIONS)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.7 * n + 0.6))
    axes[0, 0].set_title('Original frame', fontsize=22, pad=14)
    axes[0, 1].set_title('Baseline', fontsize=22, pad=14)
    axes[0, 2].set_title('Finetuned', fontsize=22, pad=14)

    divergences = []
    for row, (name, frame_num) in enumerate(SELECTIONS):
        print(f'  {name}  frame {frame_num}')
        video, frames = load_video_clip(os.path.join(DEFAULT_VIDEO_DIR, name))
        x = normalize_for_jepa(video, device)
        base_sal, tubelet = rollout_for_model(baseline, x, **ROLLOUT_KWARGS)
        ft_sal, _ = rollout_for_model(finetuned, x, **ROLLOUT_KWARGS)

        t = frame_num - 1
        frame_pil = _force_crop(frames[min(t * tubelet, len(frames) - 1)])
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

    # Row labels (1−r) placed in the figure margin so axis_off doesn't clip them.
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

    out_dir = Path(DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / 'attention_rollout_grid_top5.png'
    out_pdf = out_dir / 'attention_rollout_grid_top5.pdf'
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f'\n💾 {out_png}\n💾 {out_pdf}')


if __name__ == '__main__':
    main()
