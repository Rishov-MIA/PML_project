"""Paired differences between calibration methods, with 95% Bayesian-bootstrap intervals.

Reads the per-volume file that compare_calibration.py writes and, for each pair of methods, reports the difference
(second minus first) of the pooled ECE and Brier score over all voxels ("all") and over the ROI ("roi"). Both
methods use the same Dirichlet(1, ..., 1) weights over test subjects in every draw (paired bootstrap, 2000 draws), so
the interval reflects test-subject sampling. A negative difference means the second method is better.

python paired_differences.py calibration_results/comparison-4-per-volume.csv calibration_results/comparison-2-per-volume.csv
"""
import os, sys

import numpy as np
import pandas as pd

from calib_common import ECE_BINS

PAIRS = [("uncalibrated", "temperature_scaling"), ("uncalibrated", "ts_per_structure"),
         ("temperature_scaling", "ts_per_structure"), ("uncalibrated", "label_smoothing"),
         ("temperature_scaling", "label_smoothing+ts"), ("uncalibrated", "label_smoothing+ts")]


def pooled(g, prefix, w):
    """Pooled ECE and Brier score of the rows of g under row weights w."""
    n = (w * g[f"{prefix}_n"].values).sum()
    ece = sum(abs((w * g[f"{prefix}_bin{i}_conf"].values).sum() - (w * g[f"{prefix}_bin{i}_acc"].values).sum())
              for i in range(ECE_BINS)) / n
    return np.array([ece, (w * g[f"{prefix}_brier_sum"].values).sum() / n])


def compare(path, draws=2000, seed=1):
    d = pd.read_csv(path).sort_values(["subject", "region"])
    subs = d.subject.unique()
    W = np.random.default_rng(seed).dirichlet(np.ones(len(subs)), size=draws)
    rows = []
    for a, b in PAIRS:
        A, B = d[d.method == a].reset_index(drop=True), d[d.method == b].reset_index(drop=True)
        if len(A) == 0 or len(B) == 0:
            continue
        idx = pd.Categorical(A.subject, categories=subs).codes  # subject of each row
        for prefix in ("all", "roi"):
            ones = np.ones(len(A))
            point = pooled(B, prefix, ones) - pooled(A, prefix, ones)
            boot = np.array([pooled(B, prefix, W[k][idx]) - pooled(A, prefix, W[k][idx]) for k in range(draws)])
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            rows.append({"first": a, "second": b, "voxels": prefix,
                         "d_ece": point[0], "d_ece_lo": lo[0], "d_ece_hi": hi[0],
                         "d_brier": point[1], "d_brier_lo": lo[1], "d_brier_hi": hi[1]})
            print(f"{b:>20s} - {a:<20s} {prefix}: ECE {point[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]  "
                  f"Brier {point[1]:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}]")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print("==", path)
        out = path.replace("-per-volume.csv", "-paired-differences.csv")
        compare(path).round(5).to_csv(out, index=False)
        print(f"Saved to {out}")
