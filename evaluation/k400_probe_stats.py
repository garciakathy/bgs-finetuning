#!/usr/bin/env python3
"""Aggregate the V-JEPA 2.1 K400 linear-probe results across seeds.

Deliberately NOT the Wilson/McNemar path in k400_stats.py. That treated the
test set as the only source of randomness, which was right for the TimeSformer
head-reuse eval (deterministic forward pass, no training). Here the probe is
trained, so the seed-to-seed spread of probe training is the relevant
uncertainty and we report mean +/- std over seeds, matching the UCF101 table.

Accuracies are recomputed from the per-clip files rather than read out of the
per-seed summary, so the summary and the per-clip logs cannot silently diverge.
The per-clip files hold the best-epoch predictions, so the top1/top5 reported
here reproduce top1_best/top5_best in k400_probe_per_seed.csv -- the same
best-epoch convention ucf101_action_probe.py uses for Table 1. The leak-free
final-epoch numbers live in the per-seed CSV alongside them.

Usage:
    python evaluation/k400_probe_stats.py \
        --per_clip_dir  $RESULTS/k400_vjepa/per_clip \
        --out_csv       $RESULTS/k400_vjepa/k400_probe_summary.csv
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_per_clip(per_clip_dir, variants, seeds):
    """Expand the per-clip glob IN PROCESS.

    A shell glob that matches nothing expands to the literal pattern and gets
    handed to pandas as a filename -- which fails far away from the cause. So
    the pattern is resolved here and an empty match is a hard, named error.
    """
    per_clip_dir = Path(per_clip_dir)
    if not per_clip_dir.is_dir():
        raise SystemExit(f"per_clip_dir does not exist: {per_clip_dir}")

    found = sorted(per_clip_dir.glob('*_seed*.csv'))
    if not found:
        raise SystemExit(
            f"no per-clip CSVs matched {per_clip_dir}/*_seed*.csv\n"
            f"  dir contains: {sorted(p.name for p in per_clip_dir.iterdir())[:10]}\n"
            f"  Did --probe run, and did it write to this same --per_clip_dir?")

    pat = re.compile(r'^(?P<variant>.+)_seed(?P<seed>\d+)\.csv$')
    frames = []
    for p in found:
        m = pat.match(p.name)
        if not m:
            print(f"[warn] skipping unparseable filename: {p.name}")
            continue
        v, s = m['variant'], int(m['seed'])
        if variants and v not in variants:
            continue
        if seeds and s not in seeds:
            continue
        df = pd.read_csv(p)
        missing = {'clip_id', 'correct_top1', 'correct_top5'} - set(df.columns)
        if missing:
            raise SystemExit(f"{p} is missing columns: {sorted(missing)}")
        df['variant'], df['seed'] = v, s
        frames.append(df)

    if not frames:
        raise SystemExit(f"per-clip files exist in {per_clip_dir} but none matched "
                         f"variants={variants} seeds={seeds}")
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per_clip_dir', required=True,
                    help='Same value passed to k400_action_probe.py --per_clip_dir.')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--variants', nargs='*', default=['base', 'hybrid'])
    ap.add_argument('--seeds', type=int, nargs='*', default=None)
    ap.add_argument('--reference', default='base',
                    help='Variant the retention ratio is taken against.')
    ap.add_argument('--train_subset_note', default='',
                    help='Free text recorded in the summary, e.g. the shard count.')
    args = ap.parse_args()

    pc = load_per_clip(args.per_clip_dir, args.variants, args.seeds)

    # Per (variant, seed) accuracy, then mean/std across seeds.
    per_seed = (pc.groupby(['variant', 'seed'])
                  .agg(top1=('correct_top1', 'mean'),
                       top5=('correct_top5', 'mean'),
                       n_clips=('clip_id', 'size'))
                  .reset_index())
    per_seed[['top1', 'top5']] *= 100.0

    n_clips = per_seed['n_clips'].unique()
    if len(n_clips) != 1:
        raise SystemExit(f"variants/seeds were scored on different clip counts: "
                         f"{per_seed[['variant','seed','n_clips']].to_dict('records')}")

    agg = (per_seed.groupby('variant')
                   .agg(top1_mean=('top1', 'mean'), top1_std=('top1', 'std'),
                        top5_mean=('top5', 'mean'), top5_std=('top5', 'std'),
                        n_seeds=('seed', 'nunique'), n_clips=('n_clips', 'first'))
                   .reset_index())
    # std of a single seed is NaN; 0.0 is the honest report for "no spread measured".
    agg[['top1_std', 'top5_std']] = agg[['top1_std', 'top5_std']].fillna(0.0)

    ref = agg[agg['variant'] == args.reference]
    if ref.empty:
        raise SystemExit(f"reference variant {args.reference!r} not found in "
                         f"{sorted(agg['variant'])}")
    r1 = float(ref['top1_mean'].iloc[0])
    r5 = float(ref['top5_mean'].iloc[0])
    agg['delta_top1_pp'] = agg['top1_mean'] - r1
    agg['delta_top5_pp'] = agg['top5_mean'] - r5
    agg['retention_top1_pct'] = agg['top1_mean'] / r1 * 100.0
    agg['retention_top5_pct'] = agg['top5_mean'] / r5 * 100.0
    agg['train_subset'] = args.train_subset_note

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out, index=False)
    per_seed.to_csv(out.with_name(out.stem + '_per_seed.csv'), index=False)

    print("\n=== per seed ===")
    print(per_seed.to_string(index=False))
    print(f"\n=== K400 linear probe, mean +/- std over {int(agg['n_seeds'].max())} seeds "
          f"({int(agg['n_clips'].iloc[0])} val clips) ===")
    for _, r in agg.iterrows():
        print(f"  {r['variant']:<8} top-1 {r['top1_mean']:6.2f} +/- {r['top1_std']:.2f}   "
              f"top-5 {r['top5_mean']:6.2f} +/- {r['top5_std']:.2f}   "
              f"retention(top-1) {r['retention_top1_pct']:6.2f}%   "
              f"delta {r['delta_top1_pp']:+.2f}pp")
    print(f"\n[OK] -> {out}")


if __name__ == '__main__':
    main()
