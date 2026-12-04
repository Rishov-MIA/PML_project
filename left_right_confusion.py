"""Remaining work 1 - Left-right confusion.

Does the model's "Right-Thalamus" prediction land on the Left-Thalamus? For every test volume and prompt t
with mirror structure t_bar, this reports
  dice              Dice(pred for t, GT of t)                      (same side)
  cross_dice        Dice(pred for t, GT of t_bar)                  (close to 0 if left/right are separated)
  right_side_conf   mean p(t) over the voxels of structure t
  wrong_side_conf   mean p(t) over the voxels of structure t_bar   (= WSC(t_bar -> t) in the paper's notation)
with 95% Bayesian-bootstrap intervals over test volumes. The embedding similarity of each mirror pair is
also printed, because similar prompts are the suspected cause of the confusion.

python left_right_confusion.py --num-brain-parts 4 --data-dir oasis-redefined
python left_right_confusion.py --num-brain-parts 2 --data-dir oasis-redefined-2
"""
import argparse, os

import pandas as pd, torch

from calib_common import (TextEncoder, bayes_boot, ckpt_dir, device, load_model, load_temperature, logits_for_prompts,
                          mirror, subjects, volume_record)


def summarize(d):
    rows = []
    for (method, region), g in d.groupby(["method", "region"], sort=True):
        row = {"method": method, "region": region, "mirror": g["mirror"].iloc[0], "volumes": len(g)}
        for name, num, den in (("dice", g.dice, None), ("cross_dice", g.cross_dice, None),
                               ("right_side_conf", g.conf_sum, g.vox), ("wrong_side_conf", g.wrong_conf_sum, g.mirror_vox)):
            row[name], row[f"{name}_lo"], row[f"{name}_hi"] = bayes_boot(num, den)
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-brain-parts", type=int, required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--checkpoint", help="default: checkpoints/checkpoint_{n}/best_model.pth")
    ap.add_argument("--temperature-file", help="optional temperature.json from temperature_scaling.py")
    ap.add_argument("--method", default="uncalibrated", help="label used in the output")
    args = ap.parse_args(); n = args.num_brain_parts
    dev = device()
    model, attn = load_model(args.checkpoint or os.path.join(ckpt_dir(n), "best_model.pth"), dev)
    T = load_temperature(args.temperature_file)
    text = TextEncoder(dev)

    recs, prompts = [], set()
    for sid, imgs, masks in subjects(args.data_dir, f"test-{n}", n):
        masks = {k: v.to(dev) for k, v in masks.items()}
        logits = logits_for_prompts(model, attn, text, imgs.to(dev), list(masks))
        for p in masks:
            if mirror(p) in masks:
                prompts.add(p)
                recs.append({"method": args.method, **volume_record(sid, p, logits, masks, T)})

    d = pd.DataFrame(recs)
    out = summarize(d)
    os.makedirs("calibration_results", exist_ok=True)
    d.to_csv(f"calibration_results/left-right-confusion-{n}-{args.method}-per-volume.csv", index=False)
    out.to_csv(f"calibration_results/left-right-confusion-{n}-{args.method}.csv", index=False)

    print("\nCosine similarity of mirror-prompt embeddings (BioBERT, mean over tokens / [CLS]):")
    for p in sorted(prompts):
        if "Left" in p:
            a, b = text(p)[0], text(mirror(p))[0]
            cos = lambda u, v: torch.nn.functional.cosine_similarity(u, v, dim=0).item()
            print(f"  {p!r} vs {mirror(p)!r}: mean {cos(a.mean(0), b.mean(0)):.4f}, CLS {cos(a[0], b[0]):.4f}")
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
