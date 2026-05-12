#!/usr/bin/env python
"""Plot PHASE OOD-classification results in a NeurIPS/ICLR-style format.

Reads every `summary_<run_tag>.csv` (one-row schema written by
`phase_ood_probe.py`) in --results_dir and renders:

  Panel A: genset accuracy bars, V-JEPA conditions vs. Malik & Isik
           (2023) Fig. 5a baselines, with chance and human-agreement
           reference lines.
  Panel B: per-class F1 on genset (friendly / neutral / adversarial),
           grouped bars per V-JEPA run.
  Panel C (optional, --confusion): row-normalized 3x3 confusion matrix
           per V-JEPA run.

Usage:
    python plotting/plot_phase_results.py \\
        --results_dir $DATA_DIR/results/phase_ood
"""
import argparse
import fnmatch
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

CLASSES = ['friendly', 'neutral', 'adversarial']
F1_COLS = [f'genset_f1_{c}' for c in CLASSES]
CM_KEYS = [(t, p) for t in CLASSES for p in CLASSES]   # row-major

# Reference values from Malik & Isik (2023), Nat. Comms. — Fig. 5a:
REF_SIMPLE          = 0.83  # Inverse Planning (SiMPLE)
REF_SOCIALGNN       = 0.76  # SocialGNN
REF_VISUALRNN       = 0.48  # VisualRNN
REF_HUMAN_AGREEMENT = 0.83  # estimate from Fig. 5a

# ---------------------------------------------------------------------------
# NeurIPS / ICLR style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 120,
})

# Single shared color palette across panels.
C = {
    "this_work":  "tab:cyan",     # V-JEPA conditions (default)
    "paper":      "lightgray",    # Malik & Isik (2023) baselines
    "friendly":   "tab:green",
    "neutral":    "tab:gray",
    "adversarial": "tomato",
    "chance":     "darkgray",
    "human":      "black",
}

# Per-tag bar color overrides for Panel A (after --rename is applied).
TAG_COLOR_OVERRIDES = {}


def _wilson_ci(k, n, alpha=0.05):
    """Wilson score 95% CI for a binomial proportion."""
    from scipy.stats import norm
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    z = norm.ppf(1 - alpha / 2)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)


def load_summaries(results_dir: Path, match: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(results_dir / "summary_*.csv")))
    if not files:
        sys.exit(f"No summary_*.csv files found in {results_dir}")
    rows = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"[warn] skipping {f}: {e}"); continue
        if len(df) != 1:
            print(f"[warn] {f} has {len(df)} rows; expected 1"); continue
        if not fnmatch.fnmatch(df.iloc[0]['run_tag'], match):
            continue
        rows.append(df)
    if not rows:
        sys.exit(f"No summaries matched MATCH='{match}' in {results_dir}")
    out = pd.concat(rows, ignore_index=True)
    print(f"loaded {len(out)} runs:")
    for tag in out['run_tag']:
        print(f"  {tag}")
    return out


def _confusion_matrix(row) -> np.ndarray:
    cm = np.zeros((3, 3), dtype=int)
    for i, t in enumerate(CLASSES):
        for j, p in enumerate(CLASSES):
            cm[i, j] = int(row[f'cm_{t}_{p}'])
    return cm


def plot_accuracy_and_f1(df: pd.DataFrame, out_path: Path,
                         ref_human: float = -1):
    """Two-panel PHASE plot in NeurIPS style."""
    n  = len(df)
    width_A = max(4.6, 0.55 * n + 2.6)
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(width_A + 5.2, 4.6),
        gridspec_kw={'width_ratios': [1.0, 1.0]},
    )

    # ---- Panel A: genset accuracy ---------------------------------------
    x        = np.arange(n)
    gen_acc  = df['genset_acc'].astype(float).values
    is_paper = df['source'].fillna('vjepa').astype(str).values == 'paper'
    tags     = df['run_tag'].astype(str).values
    colors   = [
        TAG_COLOR_OVERRIDES.get(t, C['paper'] if p else C['this_work'])
        for t, p in zip(tags, is_paper)
    ]

    bars = axA.bar(x, gen_acc, width=0.65, color=colors,
                   edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, gen_acc):
        axA.text(b.get_x() + b.get_width() / 2., b.get_height() + 0.012,
                 f"{v:.2f}", ha="center", va="bottom", fontsize=10)

    # Chance and human-agreement reference lines.
    axA.axhline(1 / 3, linestyle=":", linewidth=1.5,
                color=C['chance'], alpha=0.85, zorder=3)
    axA.text(0.02, 1 / 3 + 0.012, "Chance (0.33)",
             ha="left", va="bottom", transform=axA.get_yaxis_transform(),
             fontsize=9, color="gray")

    if ref_human is not None and ref_human > 0:
        axA.axhline(ref_human, linestyle="--", linewidth=1.5,
                    color=C['human'], alpha=0.85, zorder=3)
        axA.text(0.98, ref_human + 0.012,
                 "Avg Human Agreement",
                 ha="right", va="bottom", transform=axA.get_yaxis_transform(),
                 fontsize=9, color="gray")

    axA.set_xticks(x)
    axA.set_xticklabels(df['run_tag'], rotation=30, ha='right')
    axA.set_ylim(0, 1.05)
    axA.set_ylabel("Accuracy (PHASE genset, n=100)")
    axA.margins(x=0.05)
    _style_axes(axA)

    # Top legend (on Panel A only).
    legend_handles = [
        Patch(facecolor=C['this_work'], edgecolor="black",
              label="This work (V-JEPA)"),
        Patch(facecolor=C['paper'], edgecolor="black",
              label="Malik & Isik (2023)"),
    ]
    axA.legend(handles=legend_handles,
               frameon=True, loc="lower center",
               bbox_to_anchor=(0.5, 1.02),
               ncol=2, columnspacing=1.2, handlelength=1.5)

    # ---- Panel B: per-class F1 ------------------------------------------
    has_f1 = df[F1_COLS].notna().all(axis=1).values
    df_b   = df[has_f1].reset_index(drop=True)
    nb     = len(df_b)

    if nb == 0:
        axB.text(0.5, 0.5,
                 "No per-class F1 available\n"
                 "(paper baselines have no F1 columns)",
                 ha="center", va="center", transform=axB.transAxes,
                 fontsize=11, color="gray")
        axB.set_xticks([]); axB.set_yticks([])
        for s in ("top", "right", "left", "bottom"):
            axB.spines[s].set_visible(False)
    else:
        xb     = np.arange(nb)
        bar_w  = 0.25
        offs   = [-bar_w, 0, bar_w]
        f1_cs  = [C['friendly'], C['neutral'], C['adversarial']]
        for i, (col, off, c) in enumerate(zip(F1_COLS, offs, f1_cs)):
            vals = df_b[col].astype(float).values
            bars = axB.bar(xb + off, vals, bar_w, color=c,
                           edgecolor="black", linewidth=0.8,
                           label=CLASSES[i].capitalize())
            for b, v in zip(bars, vals):
                axB.text(b.get_x() + b.get_width() / 2., b.get_height() + 0.012,
                         f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        axB.set_xticks(xb)
        axB.set_xticklabels(df_b['run_tag'], rotation=30, ha='right')
        axB.set_ylim(0, 1.05)
        axB.set_ylabel("F1 (genset)")
        axB.margins(x=0.05)
        _style_axes(axB)
        axB.legend(frameon=True, loc="lower center",
                   bbox_to_anchor=(0.5, 1.02),
                   ncol=3, columnspacing=1.2, handlelength=1.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    fig.savefig(out_path.with_suffix(".pdf"),
                bbox_inches="tight", pad_inches=0.2)
    print(f"saved → {out_path}")
    print(f"saved → {out_path.with_suffix('.pdf')}")


def plot_confusion_matrices(df: pd.DataFrame, out_path: Path):
    n    = len(df)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows),
                             squeeze=False)
    for i, (_, row) in enumerate(df.iterrows()):
        ax = axes[i // cols, i % cols]
        cm      = _confusion_matrix(row).astype(float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(CLASSES, rotation=30, ha="right")
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{row['run_tag']}  acc={row['genset_acc']:.2f}")
        for ti in range(3):
            for pj in range(3):
                ax.text(pj, ti,
                        f"{int(cm[ti, pj])}\n{cm_norm[ti, pj]:.2f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if cm_norm[ti, pj] > 0.5 else "black")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis("off")
    fig.suptitle("PHASE genset confusion matrices (row-normalized)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    fig.savefig(out_path.with_suffix(".pdf"),
                bbox_inches="tight", pad_inches=0.2)
    print(f"saved → {out_path}")
    print(f"saved → {out_path.with_suffix('.pdf')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', required=True, type=Path,
                    help="Directory of summary_*.csv from phase_ood_probe.py")
    ap.add_argument('--match', type=str, default='*',
                    help="Glob filter on run_tag (e.g. 'vjepa*'). Default '*'.")
    ap.add_argument('--exclude', type=str, default='baseline',
                    help="Comma-separated run_tags to drop after loading. "
                         "Default 'baseline' (redundant with vjepa21_vitb_base). "
                         "Pass empty string to keep everything.")
    ap.add_argument('--out', type=str, default=None,
                    help="Output basename. Default <results_dir>/phase_summary_neurips.png")
    ap.add_argument('--confusion', action='store_true',
                    help="Also render per-run confusion-matrix grid.")
    ap.add_argument('--sort_by', default='genset_acc',
                    help="Sort runs by this column (default genset_acc, desc).")
    ap.add_argument('--baseline_bars', type=str,
                    default=f"SocialGNN={REF_SOCIALGNN},"
                            f"VisualRNN={REF_VISUALRNN},"
                            f"SiMPLE={REF_SIMPLE}",
                    help="Comma-separated 'Name=accuracy' pairs for paper "
                         "baselines on Panel A. Pass empty string to disable.")
    ap.add_argument('--baseline_n', type=int, default=100,
                    help="N for the Wilson CI on baseline bars. Default 100.")
    ap.add_argument('--reference_human', type=float, default=REF_HUMAN_AGREEMENT,
                    help="Optional dashed human-agreement line on Panel A. "
                         f"Default {REF_HUMAN_AGREEMENT}. Set 0 to disable.")
    ap.add_argument('--rename', type=str,
                    default="encoder_ft=V-JEPA-2.1_FT,"
                            "vjepa21_vitb_base=V-JEPA-2.1-Base",
                    help="Comma-separated 'old=new' pairs to rename run_tags. "
                         "Pass empty string to disable.")
    args = ap.parse_args()

    df = load_summaries(args.results_dir, args.match)

    if args.exclude.strip():
        drop = {t.strip() for t in args.exclude.split(',') if t.strip()}
        before = len(df)
        df = df[~df['run_tag'].isin(drop)].reset_index(drop=True)
        print(f"Excluded {before - len(df)} rows: {sorted(drop)}")

    df['source'] = 'vjepa'

    if args.rename.strip():
        rename_map = {}
        for tok in args.rename.split(','):
            if '=' not in tok:
                continue
            old, new = tok.split('=', 1)
            rename_map[old.strip()] = new.strip()
        df['run_tag'] = df['run_tag'].map(lambda t: rename_map.get(t, t))
        if rename_map:
            print(f"Renamed run_tags: {rename_map}")

    if args.baseline_bars.strip():
        baselines = []
        for tok in args.baseline_bars.split(','):
            if '=' not in tok:
                continue
            name, val = tok.split('=', 1)
            try:
                baselines.append((name.strip(), float(val.strip())))
            except ValueError:
                print(f"[warn] skipping malformed baseline '{tok}'")
        for name, acc in baselines:
            row = {col: float('nan') for col in df.columns}
            row['run_tag']    = name
            row['genset_acc'] = acc
            row['n_genset']   = args.baseline_n
            row['source']     = 'paper'
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        print(f"Injected {len(baselines)} paper-baseline bars: "
              f"{[(n, f'{v:.2f}') for n, v in baselines]}")

    if args.sort_by in df.columns:
        df = df.sort_values(args.sort_by, ascending=False).reset_index(drop=True)

    print("\nSummary table (sorted):")
    show_cols = ['run_tag', 'source', 'cv_main_acc_mean', 'cv_main_acc_std',
                 'genset_acc', 'genset_f1_macro'] + F1_COLS + ['n_genset']
    show_cols = [c for c in show_cols if c in df.columns]
    print(df[show_cols].to_string(index=False,
                                  float_format=lambda x: f"{x:.4f}"
                                  if isinstance(x, float) else x))

    out_base = (Path(args.out) if args.out
                else args.results_dir / 'phase_summary_neurips')
    plot_accuracy_and_f1(
        df, out_base.with_suffix('.png'),
        ref_human=args.reference_human,
    )
    if args.confusion:
        df_cm = df[df['source'] == 'vjepa'].reset_index(drop=True)
        plot_confusion_matrices(
            df_cm,
            out_base.with_name(out_base.name + '_confusion').with_suffix('.png'))


if __name__ == '__main__':
    main()
