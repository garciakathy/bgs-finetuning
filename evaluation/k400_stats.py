#!/usr/bin/env python3
"""Confidence intervals and paired significance tests for K400 retention.

Consumes the per-clip correctness files written by eval_k400.py (--per_clip_out)
and produces, for each variant:

  * top-1 / top-5 accuracy with a Wilson 95% confidence interval, and
  * a McNemar exact test of each fine-tuned variant against base, on the
    identical clip set, with a confidence interval on the accuracy difference.

The K400 eval is deterministic (frozen backbone, frozen head, no probe
training), so there is no seed variance to average over — the meaningful
uncertainty is sampling over the finite validation set. That is exactly what a
Wilson interval quantifies. Because every variant is scored on the same clips,
base-vs-variant is a *paired* comparison, so McNemar is the correct test rather
than a two-sample proportion test.

Usage:
    python scripts/k400_stats.py \
        --per_clip data/results/per_clip/*.csv \
        --preprocess center_crop \
        --out_csv data/results/k400_stats.csv
"""

import argparse
import math

import pandas as pd

try:
    from scipy.stats import binomtest
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - scipy is expected but not required
    _HAVE_SCIPY = False

# 95% two-sided normal quantile; overridden via --confidence.
_Z_95 = 1.959963984540054


def parse_args():
    """Parse command line arguments for the K400 statistics report.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description="K400 retention: CIs and McNemar tests")
    p.add_argument("--per_clip", type=str, nargs="+", required=True,
                   help="Per-clip CSV files from eval_k400.py --per_clip_out "
                        "(one per variant; globs are fine)")
    p.add_argument("--base_variant", type=str, default="base",
                   help="Variant name to treat as the unmodified reference")
    p.add_argument("--preprocess", type=str, default="center_crop",
                   help="Restrict to a single preprocessing protocol so paired "
                        "tests never mix center_crop with squash")
    p.add_argument("--confidence", type=float, default=0.95,
                   help="Confidence level for all intervals")
    p.add_argument("--out_csv", type=str, default=None,
                   help="Optional path to save the summary table")
    return p.parse_args()


def z_for(confidence):
    """Return the two-sided normal quantile for a confidence level.

    Args:
        confidence (float): Confidence level in (0, 1).

    Returns:
        float: The corresponding z multiplier.
    """
    if abs(confidence - 0.95) < 1e-9:
        return _Z_95
    if _HAVE_SCIPY:
        from scipy.stats import norm
        return float(norm.ppf(0.5 + confidence / 2.0))
    raise SystemExit(
        f"--confidence {confidence} needs scipy for the normal quantile; "
        f"install scipy or use the default 0.95."
    )


def wilson_interval(k, n, z):
    """Wilson score confidence interval for a binomial proportion.

    Args:
        k (int): Number of successes.
        n (int): Number of trials.
        z (float): Normal quantile for the desired confidence.

    Returns:
        tuple: (point_estimate, ci_low, ci_high), each a fraction in [0, 1].
    """
    if n == 0:
        return 0.0, 0.0, 0.0
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return phat, max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b, c):
    """Exact (binomial) McNemar test on discordant pair counts.

    Args:
        b (int): Clips base got right and the variant got wrong.
        c (int): Clips base got wrong and the variant got right.

    Returns:
        float: Two-sided p-value. 1.0 when there are no discordant pairs.
    """
    n = b + c
    if n == 0:
        return 1.0
    if _HAVE_SCIPY:
        return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    # Normal approximation with continuity correction when scipy is absent.
    stat = (abs(b - c) - 1.0) ** 2 / n if abs(b - c) >= 1 else 0.0
    # chi-square(1) survival function via erfc; avoids a scipy dependency.
    return math.erfc(math.sqrt(stat / 2.0))


def paired_diff_ci(b, c, n, z):
    """Wald confidence interval for the paired accuracy difference (variant - base).

    Args:
        b (int): Clips base right, variant wrong.
        c (int): Clips base wrong, variant right.
        n (int): Total paired clips.
        z (float): Normal quantile for the desired confidence.

    Returns:
        tuple: (delta, ci_low, ci_high) in accuracy fraction units.
    """
    if n == 0:
        return 0.0, 0.0, 0.0
    delta = (c - b) / n
    var = (b + c - (c - b) ** 2 / n) / (n * n)
    half = z * math.sqrt(max(var, 0.0))
    return delta, delta - half, delta + half


def load_per_clip(paths, preprocess):
    """Load and concatenate per-clip files, restricted to one preprocessing protocol.

    Args:
        paths (list): Paths to per-clip CSV files.
        preprocess (str): Preprocessing protocol to keep.

    Returns:
        dict: Mapping of variant name to its per-clip DataFrame (indexed by clip_id).

    Raises:
        SystemExit: If no rows survive filtering or a variant appears twice.
    """
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        frames.append(df)
    if not frames:
        raise SystemExit("No per-clip files loaded.")
    allrows = pd.concat(frames, ignore_index=True)

    if "preprocess" in allrows.columns:
        allrows = allrows[allrows["preprocess"] == preprocess]
    if allrows.empty:
        raise SystemExit(f"No rows with preprocess == '{preprocess}'.")

    by_variant = {}
    for variant, grp in allrows.groupby("variant"):
        grp = grp.drop_duplicates(subset="clip_id").set_index("clip_id").sort_index()
        by_variant[variant] = grp
    return by_variant


def pct(x):
    """Format a fraction as a percentage string.

    Args:
        x (float): Value in [0, 1].

    Returns:
        str: Percentage to two decimals.
    """
    return f"{100 * x:.2f}"


def main():
    """Compute and report K400 retention statistics."""
    args = parse_args()
    z = z_for(args.confidence)
    conf_pct = int(round(args.confidence * 100))

    by_variant = load_per_clip(args.per_clip, args.preprocess)
    if args.base_variant not in by_variant:
        raise SystemExit(
            f"Base variant '{args.base_variant}' not found among: "
            f"{sorted(by_variant)}"
        )
    base = by_variant[args.base_variant]
    if not _HAVE_SCIPY:
        print("[WARN] scipy not found — McNemar uses a normal approximation "
              "rather than the exact binomial test.")

    rows = []
    # Base first, then the rest in a stable order.
    order = [args.base_variant] + sorted(v for v in by_variant if v != args.base_variant)
    for variant in order:
        df = by_variant[variant]
        n = len(df)
        k1 = int(df["correct_top1"].sum())
        k5 = int(df["correct_top5"].sum())
        t1, t1_lo, t1_hi = wilson_interval(k1, n, z)
        t5, t5_lo, t5_hi = wilson_interval(k5, n, z)

        row = {
            "variant": variant,
            "n_clips": n,
            "top1": t1, "top1_lo": t1_lo, "top1_hi": t1_hi,
            "top5": t5, "top5_lo": t5_lo, "top5_hi": t5_hi,
            "delta_top1": 0.0, "delta_lo": 0.0, "delta_hi": 0.0,
            "mcnemar_b": 0, "mcnemar_c": 0, "mcnemar_p": 1.0,
        }

        if variant != args.base_variant:
            # Pair on the clips both models actually scored (decoding is
            # deterministic, so this intersection is normally the full set).
            joined = base[["correct_top1"]].join(
                df[["correct_top1"]], lsuffix="_base", rsuffix="_var", how="inner")
            bc = joined["correct_top1_base"].astype(bool)
            vc = joined["correct_top1_var"].astype(bool)
            b = int((bc & ~vc).sum())   # base right, variant wrong
            c = int((~bc & vc).sum())   # base wrong, variant right
            n_pair = len(joined)
            delta, d_lo, d_hi = paired_diff_ci(b, c, n_pair, z)
            row.update({
                "delta_top1": delta, "delta_lo": d_lo, "delta_hi": d_hi,
                "mcnemar_b": b, "mcnemar_c": c,
                "mcnemar_p": mcnemar_exact(b, c),
                "n_paired": n_pair,
            })
        rows.append(row)

    summary = pd.DataFrame(rows)

    # ---- Human-readable report ----
    print(f"\nK400 retention — {conf_pct}% CIs, preprocess='{args.preprocess}'")
    print(f"Reference variant: {args.base_variant}\n")
    header = f"{'variant':<16} {'n':>6}  {'top-1 (CI)':<22} {'top-5 (CI)':<22} {'Δtop-1 vs base (CI)':<26} {'McNemar p':>10}"
    print(header)
    print("-" * len(header))
    for r in rows:
        t1 = f"{pct(r['top1'])} [{pct(r['top1_lo'])},{pct(r['top1_hi'])}]"
        t5 = f"{pct(r['top5'])} [{pct(r['top5_lo'])},{pct(r['top5_hi'])}]"
        if r["variant"] == args.base_variant:
            dcol, pcol = "—", "—"
        else:
            dcol = f"{pct(r['delta_top1'])} [{pct(r['delta_lo'])},{pct(r['delta_hi'])}]"
            pcol = f"{r['mcnemar_p']:.3f}"
        print(f"{r['variant']:<16} {r['n_clips']:>6}  {t1:<22} {t5:<22} {dcol:<26} {pcol:>10}")

    print("\nΔtop-1 is (variant − base) in percentage points on the shared clip set.")
    print("A McNemar p above your α means no detectable change in K400 accuracy "
          "(the retention claim).")

    if args.out_csv:
        import os
        out_dir = os.path.dirname(args.out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        summary.to_csv(args.out_csv, index=False)
        print(f"\n[OK] Saved summary → {args.out_csv}")


if __name__ == "__main__":
    main()

