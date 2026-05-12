#!/usr/bin/env python
"""Bootstrap 95% CIs for RSA (Spearman ρ²) of best-layer features.

Operates on the saved best-layer feature files in
`data/results/features/best_layer/`, computing each model's RSM as
1 - pairwise correlation distance, then bootstrap-resamples the *observed*
upper-triangle pairs (counts > 0) to get per-model CIs and a paired
pretrained-vs-finetuned difference test.

Default models:
  pretrained: features_vjepa2.1-vitb-dist-384-linear_dense_LayerNorm-5-35.npy
  finetuned:  features_ft_vjepa2.1-vitb-dist_linear_dense_scratch_LayerNorm-2-3.npy

Usage:
  python bootstrap_ci_best_layer.py
  python bootstrap_ci_best_layer.py --n_bootstrap 10000 --seed 42
  python bootstrap_ci_best_layer.py \
      --features path/a.npy:label_a path/b.npy:label_b \
      --diff_pairs label_a:label_b
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_rsa_vjepa import _load_test_human  # noqa: E402


BEST_LAYER_DIR = Path(__file__).resolve().parent.parent / "data/results/features/best_layer"

DEFAULT_FEATURES = [
    (BEST_LAYER_DIR / "features_vjepa2.1-vitb-dist-384-linear_dense_LayerNorm-5-35.npy",
     "vjepa2.1-vitb-dist_pretrained_LN-5-35"),
    (BEST_LAYER_DIR / "features_ft_vjepa2.1-vitb-dist_linear_dense_scratch_LayerNorm-2-3.npy",
     "vjepa2.1-vitb-dist_finetuned_LN-2-3"),
]
DEFAULT_DIFF = "vjepa2.1-vitb-dist_finetuned_LN-2-3:vjepa2.1-vitb-dist_pretrained_LN-5-35"


def load_features(npy_path: Path, test_ids: list) -> np.ndarray:
    """Load (50, D) features and reorder rows to match test_ids if needed."""
    ft = np.load(npy_path)
    meta_path = npy_path.with_suffix("").as_posix() + ".meta.csv"
    if Path(meta_path).exists():
        meta = pd.read_csv(meta_path)
        meta_ids = meta["video_id"].astype(int).tolist()
        if meta_ids != test_ids:
            if sorted(meta_ids) != sorted(test_ids):
                raise SystemExit(f"meta.csv and test_rsm.csv have different ID sets for {npy_path}")
            pos = {v: i for i, v in enumerate(meta_ids)}
            ft = ft[[pos[v] for v in test_ids]]
            print(f"[!] reordered {npy_path.name} rows to test_ids order")
    return ft


def features_to_sim_vec(ft: np.ndarray, mask: np.ndarray, tri: tuple) -> np.ndarray:
    """RSM (1 - correlation distance) → masked upper-triangle vector."""
    rsm = 1 - pairwise_distances(ft, metric="correlation")
    return rsm[tri][mask]


def bootstrap_rho_sq(human_vec, model_vec, n_bootstrap, ci_level, rng):
    n_pairs = len(human_vec)
    rho, _ = spearmanr(human_vec, model_vec)
    point = rho ** 2
    boot = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.choice(n_pairs, size=n_pairs, replace=True)
        r, _ = spearmanr(human_vec[idx], model_vec[idx])
        boot[b] = r ** 2
    alpha = 1 - ci_level
    lo = np.percentile(boot, 100 * alpha / 2)
    hi = np.percentile(boot, 100 * (1 - alpha / 2))
    return {"rho_sq": point, "ci_lower": lo, "ci_upper": hi,
            "se": float(np.std(boot, ddof=1)), "distribution": boot}


def bootstrap_diff(human_vec, vec_a, vec_b, n_bootstrap, ci_level, rng):
    n_pairs = len(human_vec)
    ra, _ = spearmanr(human_vec, vec_a)
    rb, _ = spearmanr(human_vec, vec_b)
    point = ra ** 2 - rb ** 2
    delta = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.choice(n_pairs, size=n_pairs, replace=True)
        r1, _ = spearmanr(human_vec[idx], vec_a[idx])
        r2, _ = spearmanr(human_vec[idx], vec_b[idx])
        delta[b] = r1 ** 2 - r2 ** 2
    alpha = 1 - ci_level
    lo = np.percentile(delta, 100 * alpha / 2)
    hi = np.percentile(delta, 100 * (1 - alpha / 2))
    p_one = np.mean(delta <= 0) if point > 0 else np.mean(delta >= 0)
    p_two = 2 * min(p_one, 1 - p_one)
    return {"delta": point, "ci_lower": lo, "ci_upper": hi, "p_value": p_two}


def parse_features_arg(items):
    out = []
    for s in items:
        if ":" not in s:
            raise SystemExit(f"--features entry must be 'path:label', got {s!r}")
        path, label = s.rsplit(":", 1)
        out.append((Path(path), label))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rsm",
                   default="../data/interim/similarity/sim_judg_test_rsm.csv")
    p.add_argument("--counts",
                   default="../data/interim/similarity/test_df_counts.csv")
    p.add_argument("--features", nargs="*", default=None,
                   help="path:label entries; defaults to the two best-layer files")
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--ci_level", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_csv",
                   default="../data/results/rsa/bootstrap_ci_best_layer.csv")
    p.add_argument("--diff_pairs", nargs="*", default=[DEFAULT_DIFF],
                   help="'labelA:labelB' pairs for paired bootstrap difference test")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    test_ids, human_sim, counts = _load_test_human(args.rsm, args.counts)
    tri = np.triu_indices(50, k=1)
    mask = counts[tri] > 0
    human_vec = human_sim[tri][mask]
    n_obs = int(mask.sum())
    print(f"observed pairs: {n_obs} / {mask.size}")

    feature_specs = parse_features_arg(args.features) if args.features else DEFAULT_FEATURES
    model_vecs = {}
    for path, label in feature_specs:
        if not path.exists():
            raise SystemExit(f"missing feature file: {path}")
        ft = load_features(path, test_ids)
        print(f"  {label}: {path.name}  shape={ft.shape}")
        model_vecs[label] = features_to_sim_vec(ft, mask, tri)
    print()

    # --- Per-model CIs ---
    print(f"{'Model':<55} {'ρ²':>8}  {'95% CI':>22}  {'SE':>8}")
    print("-" * 100)
    results = {}
    for label, vec in model_vecs.items():
        results[label] = bootstrap_rho_sq(
            human_vec, vec, args.n_bootstrap, args.ci_level, rng,
        )
        r = results[label]
        print(f"{label:<55} {r['rho_sq']:>8.4f}  [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]  {r['se']:>8.4f}")

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "rho_sq", "ci_lower", "ci_upper", "se",
                    "n_bootstrap", "n_obs_pairs"])
        for label, r in sorted(results.items(), key=lambda x: -x[1]["rho_sq"]):
            w.writerow([label,
                        f"{r['rho_sq']:.6f}",
                        f"{r['ci_lower']:.6f}",
                        f"{r['ci_upper']:.6f}",
                        f"{r['se']:.6f}",
                        args.n_bootstrap, n_obs])
    print(f"\nwrote {out_path}")

    # --- Paired difference tests ---
    if args.diff_pairs:
        print(f"\n{'='*100}")
        print("PAIRED DIFFERENCE TESTS (ρ²_A - ρ²_B, same resampled indices)")
        print("=" * 100)
        print(f"{'A vs B':<70} {'Δρ²':>8}  {'95% CI':>22}  {'p':>8}")
        print("-" * 110)
        diff_rows = []
        for pair in args.diff_pairs:
            a, b = pair.split(":")
            if a not in model_vecs or b not in model_vecs:
                print(f"  WARNING: skipping {pair}, label not found")
                continue
            d = bootstrap_diff(human_vec, model_vecs[a], model_vecs[b],
                               args.n_bootstrap, args.ci_level, rng)
            sig = "*" if d["p_value"] < 0.05 else ""
            print(f"  {a + ' vs ' + b:<68} {d['delta']:>+8.4f}  "
                  f"[{d['ci_lower']:>+.4f}, {d['ci_upper']:>+.4f}]  "
                  f"{d['p_value']:>8.4f} {sig}")
            diff_rows.append([a, b, f"{d['delta']:.6f}",
                              f"{d['ci_lower']:.6f}", f"{d['ci_upper']:.6f}",
                              f"{d['p_value']:.6f}"])
        if diff_rows:
            diff_path = out_path.with_name(out_path.stem + "_diffs.csv")
            with open(diff_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model_a", "model_b", "delta_rho_sq",
                            "ci_lower", "ci_upper", "p_value"])
                w.writerows(diff_rows)
            print(f"\nwrote {diff_path}")

    # --- LaTeX appendix table ---
    print(f"\n{'='*100}\nLATEX TABLE\n{'='*100}")
    print(r"\begin{table}[h]")
    print(r"  \centering")
    print(rf"  \caption{{Bootstrap 95\% CIs for RSA ($\rho^2$) on the 50-video test "
          rf"set ({args.n_bootstrap} resamples of {n_obs} observed pairs).}}")
    print(r"  \label{tab:bootstrap_ci_best_layer}")
    print(r"  \small")
    print(r"  \begin{tabular}{lccc}")
    print(r"    \toprule")
    print(r"    \textbf{Model} & $\rho^2$ & \textbf{95\% CI} & \textbf{SE} \\")
    print(r"    \midrule")
    for label, r in sorted(results.items(), key=lambda x: -x[1]["rho_sq"]):
        esc = label.replace("_", r"\_")
        print(f"    {esc} & ${r['rho_sq']:.3f}$ & "
              f"$[{r['ci_lower']:.3f},\\; {r['ci_upper']:.3f}]$ & "
              f"${r['se']:.4f}$ \\\\")
    print(r"    \bottomrule")
    print(r"  \end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
