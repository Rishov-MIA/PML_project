"""Remaining work 3 - Comparison of uncalibrated, temperature-scaled and label-smoothed models.

Methods: uncalibrated, temperature_scaling (one global T), ts_per_structure (one T per structure, from the
"per_structure" entry that temperature_scaling.py writes), label_smoothing, and label_smoothing+ts (the LS model
with its own global T, from checkpoints/checkpoint_{n}_ls/temperature.json).

For each method and structure (test split), with 95% Bayesian-bootstrap intervals over test volumes:
  segmentation table: dice, cross_dice, right_side_conf, wrong_side_conf (see left_right_confusion.py)
  coverage table:     structure-restricted randomized prediction-set coverage at 50/80/90/95%, per structure and
                      pooled over structures ("ALL")
  calibration table:  Brier score and top-label ECE over all voxels and over the ROI (GT | prediction | mirror GT),
                      and the mean expected prediction-set size over the ROI at each level. Unlike the coverage
                      table these also penalise under-confidence (lower is better). ROI ECE is not 0 even for a perfectly
                      calibrated model (the ROI is chosen using labels and predictions): compare it across methods
                      only. Set size is only meaningful together with coverage: smaller is better at equal coverage.
A method whose checkpoint or temperature file is missing is skipped with a warning.

python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined
"""
import argparse, os

import pandas as pd

from calib_common import (ECE_BINS, LEVELS, TextEncoder, bayes_boot, ckpt_dir, device, load_model, load_temperature,
                          logits_for_prompts, subjects, temperature_for, volume_record)
from left_right_confusion import summarize as summarize_confusion


def coverage_table(d):
    """Per structure, plus "ALL": all structures pooled, with each subject's volumes summed so the bootstrap
    resamples subjects."""
    cols = [f"cov{int(c * 100)}_sum" for c in LEVELS] + ["vox"]
    groups = [((m, "ALL"), g.groupby("subject")[cols].sum()) for m, g in d.groupby("method", sort=False)]
    groups += list(d.groupby(["method", "region"], sort=False))
    rows = []
    for (method, region), g in groups:
        for c in LEVELS:
            L = int(c * 100)
            cov, lo, hi = bayes_boot(g[f"cov{L}_sum"], g.vox)
            rows.append({"method": method, "region": region, "nominal_level": L, "coverage": cov,
                         "ci95_lo": lo, "ci95_hi": hi, "gap": cov - c})
    return pd.DataFrame(rows).round(4)


def ece(g, prefix):
    """Pooled top-label ECE: sum over bins of |sum conf - sum correct|, divided by the voxel count."""
    gap = sum(abs(g[f"{prefix}_bin{i}_conf"].sum() - g[f"{prefix}_bin{i}_acc"].sum()) for i in range(ECE_BINS))
    return gap / g[f"{prefix}_n"].sum()


def calibration_table(d):
    rows = []
    groups = [((m, "ALL"), g) for m, g in d.groupby("method", sort=False)]
    groups += list(d.groupby(["method", "region"], sort=False))
    for (method, region), g in groups:
        row = {"method": method, "region": region}
        for pre in ("all", "roi"):
            row[f"{pre}_brier"], row[f"{pre}_brier_lo"], row[f"{pre}_brier_hi"] = bayes_boot(g[f"{pre}_brier_sum"],
                                                                                              g[f"{pre}_n"])
            row[f"{pre}_ece"] = ece(g, pre)
        for c in LEVELS:
            L = int(c * 100)
            row[f"roi_set_size{L}"] = g[f"roi_size{L}_sum"].sum() / g.roi_n.sum()
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-brain-parts", type=int, default=4)
    ap.add_argument("--data-dir", default="oasis-redefined")
    ap.add_argument("--baseline-ckpt", help="default: checkpoints/checkpoint_{n}/best_model.pth")
    ap.add_argument("--temperature-file", help="default: checkpoints/checkpoint_{n}/temperature.json")
    ap.add_argument("--ls-ckpt", help="default: checkpoints/checkpoint_{n}_ls/best_model.pth")
    ap.add_argument("--ls-temperature-file", help="default: checkpoints/checkpoint_{n}_ls/temperature.json")
    ap.add_argument("--out-dir", default="calibration_results", help="where the CSV tables are written")
    args = ap.parse_args(); n = args.num_brain_parts
    base = args.baseline_ckpt or os.path.join(ckpt_dir(n), "best_model.pth")
    tfile = args.temperature_file or os.path.join(ckpt_dir(n), "temperature.json")
    ls = args.ls_ckpt or os.path.join(ckpt_dir(n, "_ls"), "best_model.pth")
    ls_tfile = args.ls_temperature_file or os.path.join(ckpt_dir(n, "_ls"), "temperature.json")

    # method -> (checkpoint, temperature: float or {prompt: T}); TS methods reuse their model's logits
    methods = {"uncalibrated": (base, 1.0)}
    for name, ck, tf, per in (("temperature_scaling", base, tfile, False), ("ts_per_structure", base, tfile, True),
                              ("label_smoothing", ls, None, False), ("label_smoothing+ts", ls, ls_tfile, False)):
        missing = [f for f in (ck, tf) if f and not os.path.exists(f)]
        if missing:
            print(f"WARNING: skipping {name}, missing {missing}")
            continue
        try:
            methods[name] = (ck, load_temperature(tf, per_structure=per))
        except KeyError:
            print(f"WARNING: skipping {name}, {tf} has no per-structure temperatures (rerun temperature_scaling.py)")
    for name, (ck, T) in methods.items():
        Ts = ", ".join(f"{k.replace('segment ', '')} {v:.4f}" for k, v in T.items()) if isinstance(T, dict) else f"{T:.4f}"
        print(f"{name}: {ck}, T = {Ts}")

    dev = device(); text = TextEncoder(dev); recs = []
    for ck in dict.fromkeys(ck for ck, _ in methods.values()):  # each checkpoint is run once
        model, attn = load_model(ck, dev)
        for sid, imgs, masks in subjects(args.data_dir, f"test-{n}", n):
            masks = {k: v.to(dev) for k, v in masks.items()}
            logits = logits_for_prompts(model, attn, text, imgs.to(dev), list(masks))
            for name, (mck, T) in methods.items():
                if mck == ck:
                    recs += [{"method": name, **volume_record(sid, p, logits, masks, temperature_for(T, p))}
                             for p in masks]

    d = pd.DataFrame(recs)
    seg = summarize_confusion(d)
    cov = coverage_table(d)
    cal = calibration_table(d)
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    d.to_csv(f"{out}/comparison-{n}-per-volume.csv", index=False)
    seg.to_csv(f"{out}/comparison-segmentation-{n}.csv", index=False)
    cov.to_csv(f"{out}/comparison-coverage-{n}.csv", index=False)
    cal.to_csv(f"{out}/comparison-calibration-{n}.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nSegmentation and left-right confusion:")
    print(seg[["method", "region", "volumes", "dice", "cross_dice", "right_side_conf", "wrong_side_conf",
               "wrong_side_conf_lo", "wrong_side_conf_hi"]].to_string(index=False))
    print("\nStructure-restricted randomized coverage:")
    print(cov.pivot_table(index=["region", "nominal_level"], columns="method", values="coverage", sort=False).to_string())
    print("\nCalibration (lower Brier/ECE is better; ROI = GT | prediction | mirror GT; "
          "set size: smaller is better only at equal coverage):")
    print(cal[["method", "region", "all_brier", "all_ece", "roi_brier", "roi_brier_lo", "roi_brier_hi", "roi_ece",
               "roi_set_size90", "roi_set_size95"]].to_string(index=False))
    print(f"\nFull tables in {out}/comparison-*-{n}.csv")


if __name__ == "__main__":
    main()
