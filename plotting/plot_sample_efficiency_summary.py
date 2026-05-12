#!/usr/bin/env python
"""Plot org_sample_efficiency_summary.csv (pre-aggregated per-N summary).

NeurIPS/ICLR-style formatting matching the paper's RSA/modality figures:
hidden top/right spines, dotted y-grid, framed legend, white-box annotations,
gray dashed reference lines for noise ceiling and frozen baseline.

Schema:
    n_triplets, test_R2_mean, test_R2_sem,
    val_spearman_mean, val_spearman_sem,
    n_seeds, steps_to_best_mean, n_unique_videos_min, gains_fraction
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = {
    'test_R2':       ('test_R2_mean',       'test_R2_sem',       r'Explained Variance (R²)'),
    'val_spearman':  ('val_spearman_mean',  'val_spearman_sem',  r'Val Spearman ρ'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, type=Path)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--metric', default='test_R2', choices=list(METRICS))
    ap.add_argument('--frozen_value', type=float, default=None,
                    help="Frozen baseline (same units as --metric). Prepends "
                         "an N=0 anchor and switches x to symlog.")
    ap.add_argument('--frozen_label', type=str, default='Baseline (V-JEPA-2.1)')
    ap.add_argument('--noise_ceiling', type=float, default=None,
                    help="Split-half R² ceiling. Drawn as gray dashed line.")
    ap.add_argument('--full_size_for_plot', type=int, default=12239)
    ap.add_argument('--x_power', type=float, default=0.7,
                    help="Exponent for the x-axis power transform. "
                         "0.5 = sqrt (heavy small-N stretch); 1.0 = linear; "
                         "0.7 (default) is a moderate stretch.")
    ap.add_argument('--title', type=str, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    mean_col, sem_col, ylabel = METRICS[args.metric]
    if mean_col not in df.columns:
        sys.exit(f"missing column '{mean_col}' in {args.csv}")
    df = df.dropna(subset=['n_triplets', mean_col]).sort_values('n_triplets')

    if args.frozen_value is not None:
        baseline_row = {c: float('nan') for c in df.columns}
        baseline_row['n_triplets'] = 0
        baseline_row[mean_col] = args.frozen_value
        df = pd.concat([pd.DataFrame([baseline_row]), df], ignore_index=True)

    # ---- Paper-style rcParams (single-column-friendly) -----------------------
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    # 1-column width (NeurIPS/ICLR two-column layout ≈ 3.25–3.5")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    curve_color = 'tab:cyan'       # finetuned curve
    anchor_color = 'royalblue'     # frozen baseline anchor (darker blue)
    ref_color = 'gray'

    # ---- Curve ----------------------------------------------------------------
    ax.plot(df['n_triplets'], df[mean_col],
            marker='o', markersize=6, linewidth=1.8,
            color=curve_color, markerfacecolor=curve_color,
            markeredgecolor='black', markeredgewidth=0.5,
            label='Finetuned (V-JEPA-2.1)', zorder=4)

    # ---- N=0 frozen anchor ----------------------------------------------------
    if args.frozen_value is not None:
        ax.scatter([0], [args.frozen_value],
                   s=55, marker='s',
                   facecolor=anchor_color, edgecolor='black', linewidths=0.5,
                   zorder=5, clip_on=False, label=args.frozen_label)

    # ---- SEM band -------------------------------------------------------------
    if sem_col in df.columns and df[sem_col].notna().any():
        sub = df.dropna(subset=[sem_col])
        ax.fill_between(sub['n_triplets'],
                        sub[mean_col] - sub[sem_col],
                        sub[mean_col] + sub[sem_col],
                        alpha=0.18, color=curve_color, linewidth=0,
                        label='±1 SEM', zorder=3)

    # ---- Frozen-baseline reference line --------------------------------------
    if args.frozen_value is not None:
        ax.axhline(args.frozen_value, linestyle='--', linewidth=1.0,
                   color=ref_color, alpha=0.6, zorder=0)

    # ---- Y limits + noise ceiling --------------------------------------------
    y_top_candidates = [df[mean_col].max()]
    if args.noise_ceiling is not None:
        y_top_candidates.append(args.noise_ceiling)
    ax.set_ylim(0, max(y_top_candidates) * 1.10)

    if args.noise_ceiling is not None:
        ax.axhline(args.noise_ceiling, linestyle='--', linewidth=1.0,
                   color=ref_color, alpha=0.6, zorder=0)
        ax.text(0.98, args.noise_ceiling + 0.005,
                f"Split-half R² ({args.noise_ceiling:.3f})",
                transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=7, color=ref_color)

    if args.frozen_value is not None:
        ax.text(0.98, args.frozen_value + 0.005,
                f"Baseline R² ({args.frozen_value:.3f})",
                transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=7, color=ref_color)

    # ---- X axis: sqrt scale (stretches the small-N region), ticks at data ----
    xticks = sorted(df['n_triplets'].astype(int).unique().tolist())

    def _fmt_n(n):
        if n == 0:
            return '0'
        if n % 1000 == 0:
            return f'{n // 1000}k'
        return f'{n / 1000:.1f}k'

    p = float(args.x_power)
    fwd = lambda x, p=p: np.power(np.maximum(x, 0), p)
    inv = lambda x, p=p: np.power(np.maximum(x, 0), 1.0 / p)
    ax.set_xscale('function', functions=(fwd, inv))
    ax.set_xticks(xticks)
    ax.set_xticklabels([_fmt_n(n) for n in xticks], rotation=90, ha='center')
    ax.set_xlim(left=0, right=max(xticks) * 1.03)
    ax.set_xlabel('# training triplets')

    ax.set_ylabel(ylabel)
    if args.title:
        ax.set_title(args.title)

    # ---- Spines, grid ---------------------------------------------------------
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.grid(axis='y', linestyle=':', linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)

    # ---- Legend ---------------------------------------------------------------
    ax.legend(
        frameon=True, fancybox=True, framealpha=0.9,
        loc='lower right', fontsize=7, markerscale=0.9,
    )

    fig.tight_layout()

    out = Path(args.out) if args.out else \
        args.csv.parent / f'org_sweep_{args.metric}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.2)
    fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight', pad_inches=0.2)
    print(f"Saved → {out}")
    print(f"Saved → {out.with_suffix('.pdf')}")


if __name__ == '__main__':
    main()
