"""Remaining work 3 - Comparison of uncalibrated, temperature-scaled and label-smoothed models.

For each method and structure (test split), with 95% Bayesian-bootstrap intervals over test volumes:
  segmentation table: dice, cross_dice, right_side_conf, wrong_side_conf (see left_right_confusion.py)
  coverage table:     structure-restricted randomized prediction-set coverage at 50/80/90/95%
                      (same estimator as mask_coverage.py, "gt_mask" / randomized)
A method whose checkpoint or temperature file is missing is skipped with a warning.

python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined
"""
import argparse, os

import pandas as pd

from calib_common import (LEVELS, TextEncoder, bayes_boot, ckpt_dir, device, load_model, load_temperature, logits_for_prompts,
                          subjects, volume_record)
from left_right_confusion import summarize as summarize_confusion


def coverage_table(d):
    rows = []
    for (method, region), g in d.groupby(["method", "region"], sort=False):
        for c in LEVELS:
            L = int(c * 100)
            cov, lo, hi = bayes_boot(g[f"cov{L}_sum"], g.vox)
            rows.append({"method": method, "region": region, "nominal_level": L, "coverage": cov,
                         "ci95_lo": lo, "ci95_hi": hi, "gap": cov - c})
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-brain-parts", type=int, default=4)
    ap.add_argument("--data-dir", default="oasis-redefined")
    ap.add_argument("--baseline-ckpt", help="default: checkpoints/checkpoint_{n}/best_model.pth")
    ap.add_argument("--temperature-file", help="default: checkpoints/checkpoint_{n}/temperature.json")
    ap.add_argument("--ls-ckpt", help="default: checkpoints/checkpoint_{n}_ls/best_model.pth")
    args = ap.parse_args(); n = args.num_brain_parts
    base = args.baseline_ckpt or os.path.join(ckpt_dir(n), "best_model.pth")
    tfile = args.temperature_file or os.path.join(ckpt_dir(n), "temperature.json")
    ls = args.ls_ckpt or os.path.join(ckpt_dir(n, "_ls"), "best_model.pth")

    # method -> (checkpoint, temperature); TS reuses the baseline's logits
    methods = {"uncalibrated": (base, 1.0)}
    for name, ck, tf in (("temperature_scaling", base, tfile), ("label_smoothing", ls, None)):
        missing = [f for f in (ck, tf) if f and not os.path.exists(f)]
        if missing:
            print(f"WARNING: skipping {name}, missing {missing}")
        else:
            methods[name] = (ck, load_temperature(tf))
    for name, (ck, T) in methods.items():
        print(f"{name}: {ck}, T = {T:.4f}")

    dev = device(); text = TextEncoder(dev); recs = []
    for ck in dict.fromkeys(ck for ck, _ in methods.values()):  # each checkpoint is run once
        model, attn = load_model(ck, dev)
        for sid, imgs, masks in subjects(args.data_dir, f"test-{n}", n):
            masks = {k: v.to(dev) for k, v in masks.items()}
            logits = logits_for_prompts(model, attn, text, imgs.to(dev), list(masks))
            for name, (mck, T) in methods.items():
                if mck == ck:
                    recs += [{"method": name, **volume_record(sid, p, logits, masks, T)} for p in masks]

    d = pd.DataFrame(recs)
    seg = summarize_confusion(d)
    cov = coverage_table(d)
    os.makedirs("calibration_results", exist_ok=True)
    d.to_csv(f"calibration_results/comparison-{n}-per-volume.csv", index=False)
    seg.to_csv(f"calibration_results/comparison-segmentation-{n}.csv", index=False)
    cov.to_csv(f"calibration_results/comparison-coverage-{n}.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nSegmentation and left-right confusion:")
    print(seg[["method", "region", "volumes", "dice", "cross_dice", "right_side_conf", "wrong_side_conf",
               "wrong_side_conf_lo", "wrong_side_conf_hi"]].to_string(index=False))
    print("\nStructure-restricted randomized coverage:")
    print(cov.pivot_table(index=["region", "nominal_level"], columns="method", values="coverage", sort=False).to_string())
    print(f"\nFull tables in calibration_results/comparison-*-{n}.csv")


if __name__ == "__main__":
    main()
