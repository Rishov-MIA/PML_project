"""Remaining work 2a - Temperature scaling (post-hoc).

Fits one scalar T > 0 that minimises the voxel-wise binary NLL of sigmoid(z / T) on the validation split
(each validation volume under its own prompt, all voxels), plus one T per structure under "per_structure"
(used by compare_calibration.py as "ts_per_structure"). Writes temperature.json next to the checkpoint, which
left_right_confusion.py and compare_calibration.py read with --temperature-file.

python temperature_scaling.py --num-brain-parts 4 --data-dir oasis-redefined
python temperature_scaling.py --num-brain-parts 4 --data-dir oasis-redefined \
    --checkpoint checkpoints/checkpoint_4_lat_sd_base/best_model.pth   # -> checkpoints/checkpoint_4_lat_sd_base/temperature.json
"""
import argparse, json, math, os

import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from calib_common import TextEncoder, ckpt_dir, device, load_model, logits_for_prompts, subjects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-brain-parts", type=int, required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--checkpoint", help="default: checkpoints/checkpoint_{n}/best_model.pth")
    ap.add_argument("--out", help="default: temperature.json next to the checkpoint")
    args = ap.parse_args(); n = args.num_brain_parts
    dev = device()
    ckpt = args.checkpoint or os.path.join(ckpt_dir(n), "best_model.pth")
    model, attn = load_model(ckpt, dev)
    text = TextEncoder(dev)

    # Keep validation logits (float16) and labels on the device; ~0.6 GB for the 4-region val split.
    zs, ys, ps = [], [], []
    for _, imgs, masks in subjects(args.data_dir, "val", n):
        logits = logits_for_prompts(model, attn, text, imgs.to(dev), list(masks))
        for p, m in masks.items():
            zs.append(logits[p].half()); ys.append(m.to(dev)); ps.append(p)
    z, y = torch.cat(zs), torch.cat(ys)
    print(f"Validation voxels: {z.numel():,} ({y.float().mean().item():.4%} foreground)")

    def fit(z, y, name):
        @torch.no_grad()
        def nll(T, chunk=1 << 24):
            tot = 0.0
            for i in range(0, z.numel(), chunk):
                tot += F.binary_cross_entropy_with_logits(z[i:i + chunk].float() / T, y[i:i + chunk].float(),
                                                          reduction="sum").item()
            return tot / z.numel()

        res = minimize_scalar(lambda lt: nll(math.exp(lt)), bounds=(math.log(0.05), math.log(20.0)),
                              method="bounded", options={"xatol": 1e-4})
        if abs(res.x - math.log(0.05)) < 1e-3 or abs(res.x - math.log(20.0)) < 1e-3:
            print(f"WARNING ({name}): optimum is at the search bound; widen the bounds.")
        T = math.exp(res.x)
        return {"temperature": T, "val_nll_before": nll(1.0), "val_nll_after": nll(T), "val_voxels": z.numel()}

    out = {**fit(z, y, "global"), "checkpoint": ckpt}
    del z, y
    # One temperature per structure (prompt), fitted the same way on that structure's validation volumes.
    out["per_structure"] = {}
    for p in sorted(set(ps)):
        idx = [i for i, q in enumerate(ps) if q == p]
        out["per_structure"][p] = fit(torch.cat([zs[i] for i in idx]), torch.cat([ys[i] for i in idx]), p)
    path = args.out or os.path.join(os.path.dirname(ckpt), "temperature.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2)); print(f"Saved to {path}")


if __name__ == "__main__":
    main()
