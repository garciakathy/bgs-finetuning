#!/usr/bin/env python
"""Plot the V-JEPA 2.1 sample-efficiency sweep.

Reads every CSV in <results_dir> matching run_n*_seed*.csv (one row per
(N_triplets, seed) job, written by sample_efficiency_hybrid.py) and renders
mean across seeds + ±1 SD band + per-seed dots in NeurIPS/ICLR paper style.

Matches plot_sample_efficiency_summary.py formatting (single-column figure,
power-transformed x-axis with vertical labels at actual N values, gray
dashed reference lines for frozen baseline and noise ceiling).
"""
import argparse
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRIC_LABELS = {
    'test_spearman':        'Test Spearman ρ',
    'test_R2':              r'Explained Variance (R²)',
    'val_spearman_best':    'Best val Spearman ρ',
    'test_layer_sweep_rho': 'Test Spearman ρ (layer sweep best)',
    'test_layer_sweep_R2':  r'Test R² (layer sweep best)',
}


def load_runs(results_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(results_dir / "run_n*_seed*.csv")))
    if not files:
        sys.exit(f"No run_n*_seed*.csv files found in {results_dir}")
    rows = []
    for f in files:
        try:
            rows.append(pd.read_csv(f))
        except Exception as e:
            print(f"  [warn] skipping {f}: {e}")
    df = pd.concat(rows, ignore_index=True)
    print(f"  loaded {len(df)} rows from {len(files)} CSVs")
    return df


def coerce_n_triplets(df: pd.DataFrame, full_size: int) -> pd.DataFrame:
    """n_triplets may be int or the literal 'full' depending on CLI input."""
    df = df.copy()
    is_full = df['n_triplets'].astype(str).str.lower() == 'full'
    df['n_triplets_num'] = pd.to_numeric(
        df['n_triplets'].where(~is_full, full_size), errors='coerce'
    )
    df['is_full'] = is_full
    if df['n_triplets_num'].isna().any():
        bad = df[df['n_triplets_num'].isna()]
        print(f"  [warn] {len(bad)} rows had unparseable n_triplets:",
              bad['n_triplets'].unique())
        df = df.dropna(subset=['n_triplets_num'])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', required=True, type=Path,
                    help="Directory of run_n{N}_seed{S}.csv files.")
    ap.add_argument('--out', type=str, default=None,
                    help="Output path. Default: <results_dir>/sweep_<metric>.png")
    ap.add_argument('--metric', default='test_R2',
                    choices=list(METRIC_LABELS),
                    help="Y-axis metric. Default test_R2.")
    ap.add_argument('--frozen_value', type=float, default=None,
                    help="Frozen baseline (same units as --metric). Prepends "
                         "an N=0 anchor and a gray dashed reference line.")
    ap.add_argument('--frozen_label', type=str, default='Baseline (V-JEPA-2.1)')
    ap.add_argument('--noise_ceiling', type=float, default=None,
                    help="Split-half ceiling. Drawn as gray dashed line.")
    ap.add_argument('--full_size_for_plot', type=int, default=12239)
    ap.add_argument('--x_power', type=float, default=0.7,
                    help="Exponent for the x-axis power transform. "
                         "0.5 = sqrt; 1.0 = linear; 0.7 (default) is moderate.")
    ap.add_argument('--title', type=str, default=None)
    args = ap.parse_args()

    df = load_runs(args.results_dir)
    df = coerce_n_triplets(df, full_size=args.full_size_for_plot)
    if args.metric not in df.columns:
        sys.exit(f"metric '{args.metric}' not in CSVs. columns={list(df.columns)}")

    # ---- Aggregate across seeds ---------------------------------------------
    agg = (df.groupby('n_triplets_num')[args.metric]
             .agg(['mean', 'std', 'count'])
             .reset_index()
             .sort_values('n_triplets_num'))
    agg['std'] = agg['std'].fillna(0.0)
    print("\nPer-N summary:")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- Paper-style rcParams (single-column-friendly) ----------------------
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    curve_color = 'tab:cyan'
    anchor_color = 'royalblue'
    ref_color = 'gray'

    # ---- Per-seed dots ------------------------------------------------------
    ax.scatter(df['n_triplets_num'], df[args.metric],
               s=14, alpha=0.45, facecolor=curve_color,
               edgecolor='black', linewidths=0.3,
               zorder=2, label=f'Per-seed (n={int(agg["count"].max())})')

    # ---- ±1 SD shaded band --------------------------------------------------
    ax.fill_between(agg['n_triplets_num'],
                    agg['mean'] - agg['std'],
                    agg['mean'] + agg['std'],
                    alpha=0.18, color=curve_color, linewidth=0,
                    label='±1 SD', zorder=3)

    # ---- Mean line ----------------------------------------------------------
    ax.plot(agg['n_triplets_num'], agg['mean'],
            marker='o', markersize=5, linewidth=1.6,
            color=curve_color, markerfacecolor=curve_color,
            markeredgecolor='black', markeredgewidth=0.5,
            label='Mean (Finetuned)', zorder=4)

    # ---- N=0 frozen anchor --------------------------------------------------
    if args.frozen_value is not None:
        ax.scatter([0], [args.frozen_value],
                   s=55, marker='s',
                   facecolor=anchor_color, edgecolor='black', linewidths=0.5,
                   zorder=5, clip_on=False, label=args.frozen_label)
        ax.axhline(args.frozen_value, linestyle='--', linewidth=1.0,
                   color=ref_color, alpha=0.6, zorder=0)

    # ---- Y-limits + noise ceiling ------------------------------------------
    y_top = max(agg['mean'].max() + agg['std'].max(),
                args.noise_ceiling or 0,
                args.frozen_value or 0)
    ax.set_ylim(0, y_top * 1.10)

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

    # ---- X axis: power transform with ticks at actual triplet counts -------
    xticks = sorted(agg['n_triplets_num'].astype(int).unique().tolist())
    if args.frozen_value is not None and 0 not in xticks:
        xticks = [0] + xticks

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

    ax.set_ylabel(METRIC_LABELS[args.metric])
    if args.title:
        ax.set_title(args.title)

    # ---- Spines, grid -------------------------------------------------------
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.grid(axis='y', linestyle=':', linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)

    ax.legend(
        frameon=True, fancybox=True, framealpha=0.9,
        loc='lower right', fontsize=7, markerscale=0.9,
    )

    fig.tight_layout()

    # ---- Save ---------------------------------------------------------------
    out = Path(args.out) if args.out else \
        args.results_dir / f'sweep_{args.metric}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.2)
    fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight', pad_inches=0.2)
    print(f"\nSaved → {out}")
    print(f"Saved → {out.with_suffix('.pdf')}")


if __name__ == '__main__':
    main()
