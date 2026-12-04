"""Prediction-set coverage restricted to the structure mask (background excluded).

Regions:   gt_mask    = voxels whose ground-truth label is the structure
           union_mask = ground-truth structure OR predicted structure (p > 0.5)
Set types: deterministic = smallest set of classes with cumulative probability >= c
           randomized    = same, but the last class added is dropped with probability
                           (cumulative - c) / p_last, so a perfectly calibrated model
                           covers exactly c (expected coverage computed in closed form).
95% credible intervals: Bayesian bootstrap over test volumes.

python mask_coverage.py --num-brain-parts 2 --data-dir oasis-redefined-2
python mask_coverage.py --num-brain-parts 4 --data-dir oasis-redefined
"""
import argparse, os
import numpy as np, pandas as pd, torch
from segmentation_models_pytorch import Unet
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from data_loader import OASISDataset
from test_with_bert_updated import VisualGuidedCrossAttention, reshape_tensor, run_decoder

LEVELS = [0.50, 0.80, 0.90, 0.95]
ap = argparse.ArgumentParser()
ap.add_argument("--num-brain-parts", type=int, required=True)
ap.add_argument("--data-dir", required=True)
args = ap.parse_args(); n = args.num_brain_parts
dev = torch.device("cuda"); name = "dmis-lab/biobert-base-cased-v1.1"
tok = AutoTokenizer.from_pretrained(name); bert = AutoModel.from_pretrained(name).to(dev).eval()
model = Unet("resnet34", encoder_weights=None, in_channels=1, classes=1).to(dev)
attn = VisualGuidedCrossAttention(512, 768, 128).to(dev)
ck = torch.load(f"checkpoints/checkpoint_{n}/best_model.pth", map_location=dev)
model.load_state_dict(ck["model"]); attn.load_state_dict(ck["cross_attn"]); model.eval(); attn.eval()

recs = []
with torch.no_grad():
    for imgs, masks, txts in DataLoader(OASISDataset(args.data_dir, f"test-{n}", n), batch_size=1, shuffle=False):
        imgs, masks = reshape_tensor(imgs.to(dev)), reshape_tensor(masks.to(dev))
        t = tok(list(txts), padding="max_length", truncation=True, max_length=10, return_tensors="pt")
        emb = bert(input_ids=t["input_ids"].to(dev), attention_mask=t["attention_mask"].to(dev)).last_hidden_state
        feats = list(model.encoder(imgs)); feats[-1] = attn(feats[-1], emb.expand(feats[-1].shape[0], -1, -1))
        p = torch.sigmoid(model.segmentation_head(run_decoder(model, feats)).double().flatten())
        y = masks.flatten() > 0.5
        ptop = torch.maximum(p, 1 - p); p2 = (1 - ptop).clamp_min(1e-12); top_ok = (p > 0.5) == y
        for rname, reg in (("gt_mask", y), ("union_mask", y | (p > 0.5))):
            for L in LEVELS:
                single = ptop >= L
                det_cov = ((~single) | top_ok).double()
                det_size = 1.0 + (~single).double()
                # randomized set: expected coverage and expected size
                rnd_cov = torch.where(single, torch.where(top_ok, L / ptop, torch.zeros_like(ptop)),
                                      torch.where(top_ok, torch.ones_like(ptop), 1 - (1 - L) / p2))
                rnd_size = torch.where(single, L / ptop, 2 - (1 - L) / p2)
                recs.append({"region": txts[0].replace("segment ", ""), "mask": rname, "level": int(L * 100), "vox": int(reg.sum()),
                             "det_cov": det_cov[reg].sum().item(), "det_size": det_size[reg].sum().item(),
                             "rnd_cov": rnd_cov[reg].sum().item(), "rnd_size": rnd_size[reg].sum().item()})
d = pd.DataFrame(recs); rng = np.random.default_rng(0); rows = []
for rname in ("gt_mask", "union_mask"):
    for grp in ["ALL"] + sorted(d.region.unique()):
        for L in [int(l * 100) for l in LEVELS]:
            g = d[(d["mask"] == rname) & (d.level == L)]
            if grp != "ALL": g = g[g.region == grp]
            w = rng.dirichlet(np.ones(len(g)), size=4000); den = w @ g.vox.values
            row = {"model": f"{n}-region", "mask": rname, "region": grp, "nominal_level": L, "voxels": int(g.vox.sum())}
            for k in ("det", "rnd"):
                lo, hi = np.percentile((w @ g[f"{k}_cov"].values) / den, [2.5, 97.5])
                kk = "deterministic" if k == "det" else "randomized"
                row.update({f"{kk}_coverage": g[f"{k}_cov"].sum() / g.vox.sum(), f"{kk}_ci95_lo": lo, f"{kk}_ci95_hi": hi,
                            f"{kk}_ci95_width": hi - lo, f"{kk}_avg_set_size": g[f"{k}_size"].sum() / g.vox.sum()})
            rows.append(row)
out = pd.DataFrame(rows).round(4); os.makedirs("calibration_results", exist_ok=True)
out.to_csv(f"calibration_results/mask-coverage-{n}.csv", index=False)
pd.set_option("display.width", 250)
print(out[["model", "mask", "region", "nominal_level", "deterministic_coverage", "deterministic_avg_set_size",
           "randomized_coverage", "randomized_ci95_lo", "randomized_ci95_hi", "randomized_avg_set_size"]].to_string(index=False))
