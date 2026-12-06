"""Shared helpers for the calibration benchmark (left-right confusion, temperature scaling, comparison).

Volumes are grouped by subject so that one subject's image is encoded once and then decoded under
every prompt (the image is identical across the structure files of a subject).
"""
import json, os, re
from collections import defaultdict

import numpy as np, torch
from segmentation_models_pytorch import Unet
from transformers import AutoModel, AutoTokenizer

from data_loader import OASISDataset
from laterality import LateralityConditioning, condition
from test_with_bert_updated import VisualGuidedCrossAttention, reshape_tensor, run_decoder

BERT_NAME = "dmis-lab/biobert-base-cased-v1.1"
SEQ_LEN, TEXT_DIM, FEAT_DIM, PROJ_DIM = 10, 768, 512, 128
LEVELS = [0.50, 0.80, 0.90, 0.95]
ECE_BINS = 10


def ckpt_dir(n, suffix=""):
    """checkpoints/checkpoint_{n}{suffix}, e.g. checkpoints/checkpoint_4 or checkpoints/checkpoint_4_ls."""
    return os.path.join("checkpoints", f"checkpoint_{n}{suffix}")


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def structure(prompt):
    return prompt.replace("segment ", "")


def mirror(prompt):
    """'segment Left-Thalamus' <-> 'segment Right-Thalamus'."""
    if "Left" in prompt:
        return prompt.replace("Left", "Right")
    if "Right" in prompt:
        return prompt.replace("Right", "Left")
    return None


class TextEncoder:
    """Frozen BioBERT; embeddings are cached per prompt."""

    def __init__(self, dev):
        self.dev, self.cache = dev, {}
        self.tok = AutoTokenizer.from_pretrained(BERT_NAME)
        self.bert = AutoModel.from_pretrained(BERT_NAME).to(dev).eval()

    @torch.no_grad()
    def __call__(self, prompt):
        if prompt not in self.cache:
            t = self.tok([prompt], padding="max_length", truncation=True, max_length=SEQ_LEN, return_tensors="pt")
            self.cache[prompt] = self.bert(input_ids=t["input_ids"].to(self.dev),
                                           attention_mask=t["attention_mask"].to(self.dev)).last_hidden_state
        return self.cache[prompt]


def load_model(ckpt_path, dev):
    model = Unet("resnet34", encoder_weights=None, in_channels=1, classes=1).to(dev)
    attn = VisualGuidedCrossAttention(FEAT_DIM, TEXT_DIM, PROJ_DIM).to(dev)
    ck = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict(ck["model"]); attn.load_state_dict(ck["cross_attn"])
    if "laterality" in ck:  # checkpoints trained with --laterality; carried on attn so callers stay unchanged
        attn.laterality = LateralityConditioning(TEXT_DIM, PROJ_DIM).to(dev)
        attn.laterality.load_state_dict(ck["laterality"])
    print(f"Loaded {ckpt_path} (epoch {ck.get('epoch', '?')}{', with laterality' if 'laterality' in ck else ''})")
    return model.eval(), attn.eval()


def load_temperature(path, per_structure=False):
    """Global T (float), or with per_structure=True a {prompt: T} dict (KeyError if the file has none)."""
    if not path:
        return 1.0
    with open(path) as f:
        d = json.load(f)
    if per_structure:
        return {p: float(v["temperature"]) for p, v in d["per_structure"].items()}
    return float(d["temperature"])


def temperature_for(T, prompt):
    """T is a float or a {prompt: T} dict from load_temperature."""
    return float(T[prompt]) if isinstance(T, dict) else float(T)


@torch.no_grad()
def logits_for_prompts(model, attn, text_enc, imgs, prompts):
    """imgs: [D, 1, H, W] slices of one volume. Returns {prompt: flat float64 logits}."""
    feats = list(model.encoder(imgs))
    lat = getattr(attn, "laterality", None)
    out = {}
    for p in prompts:
        f = condition(feats, text_enc(p), p, attn, lat)
        out[p] = model.segmentation_head(run_decoder(model, f)).double().flatten()
    return out


def subjects(data_dir, split, num_brain_parts):
    """Yield (subject_id, imgs [D,1,H,W], {prompt: flat bool mask}) using OASISDataset's crop/normalisation."""
    ds = OASISDataset(data_dir, split, num_brain_parts)
    groups = defaultdict(list)
    for i, f in enumerate(ds.data_files):
        groups[re.match(r"(.+_MR\d+)_", os.path.basename(f)).group(1)].append(i)
    for sid in sorted(groups):
        masks, imgs = {}, None
        for i in groups[sid]:
            img, mask, prompt = ds[i]
            if imgs is None:
                imgs = reshape_tensor(img.unsqueeze(0))
            masks[prompt] = reshape_tensor(mask.unsqueeze(0)).flatten() > 0.5
        yield sid, imgs, masks


def dice(pred, gt, smooth=1e-6):
    """Hard Dice, same definition as dice_coeff_and_loss in the training/test scripts."""
    inter = (pred & gt).sum().item()
    return (2 * inter + smooth) / (pred.sum().item() + gt.sum().item() + smooth)


def expected_randomized_coverage(p, y, c):
    """Closed-form expected coverage of the randomized binary prediction set at level c (per voxel)."""
    ptop = torch.maximum(p, 1 - p)
    p2 = (1 - ptop).clamp_min(1e-12)
    top_ok = (p > 0.5) == y
    single = ptop >= c
    return torch.where(single, torch.where(top_ok, c / ptop, torch.zeros_like(ptop)),
                       torch.where(top_ok, torch.ones_like(ptop), 1 - (1 - c) / p2))


def expected_set_size(p, c):
    """Expected size of the randomized binary prediction set at level c (per voxel), matching
    expected_randomized_coverage: top label kept with prob c/ptop if ptop >= c, else both labels with
    the second one added with prob (c - ptop) / (1 - ptop)."""
    ptop = torch.maximum(p, 1 - p)
    p2 = (1 - ptop).clamp_min(1e-12)
    return torch.where(ptop >= c, c / ptop, 1 + (c - ptop) / p2)


def calibration_sums(p, y, keep, prefix):
    """Sums over the voxels in `keep` for pooled Brier score, top-label ECE (ECE_BINS equal bins on [0.5, 1])
    and expected prediction-set size; summed over volumes and divided by {prefix}_n they give pooled values."""
    p, y = p[keep], y[keep].double()
    ptop = torch.maximum(p, 1 - p)
    correct = ((p > 0.5).double() == y).double()
    rec = {f"{prefix}_n": int(keep.sum()), f"{prefix}_brier_sum": ((p - y) ** 2).sum().item()}
    b = ((ptop - 0.5) * 2 * ECE_BINS).long().clamp(0, ECE_BINS - 1)
    for i in range(ECE_BINS):
        s = b == i
        rec[f"{prefix}_bin{i}_n"] = int(s.sum())
        rec[f"{prefix}_bin{i}_conf"] = ptop[s].sum().item()
        rec[f"{prefix}_bin{i}_acc"] = correct[s].sum().item()
    for c in LEVELS:
        rec[f"{prefix}_size{int(c * 100)}_sum"] = expected_set_size(p, c).sum().item()
    return rec


def volume_record(sid, prompt, logits, masks, temperature=1.0):
    """All per-volume statistics for one (subject, prompt).

    Stores sums and counts so that pooled ratios (coverage, confidence) can be bootstrapped over volumes.
      dice             Dice(pred for prompt, GT of prompt)
      cross_dice       Dice(pred for prompt, GT of the mirror structure)
      conf_sum/vox     sum of p(prompt) over the prompted structure's GT voxels
      wrong_conf_sum   sum of p(prompt) over the mirror structure's GT voxels (wrong-side confidence)
      cov{c}_sum       sum of expected randomized coverage over the prompted structure's GT voxels
      all_* / roi_*    calibration_sums over all voxels / over the ROI = GT | prediction | mirror GT
    """
    z = logits[prompt]
    p = torch.sigmoid(z / temperature)
    pred, gt = z > 0, masks[prompt]
    rec = {"subject": sid, "region": structure(prompt), "temperature": temperature, "vox": int(gt.sum()),
           "pred_vox": int(pred.sum()), "dice": dice(pred, gt), "conf_sum": p[gt].sum().item()}
    m = mirror(prompt)
    roi = gt | pred
    if m in masks:
        mgt = masks[m]
        roi = roi | mgt
        rec.update({"mirror": structure(m), "mirror_vox": int(mgt.sum()), "cross_dice": dice(pred, mgt),
                    "wrong_conf_sum": p[mgt].sum().item()})
    for c in LEVELS:
        rec[f"cov{int(c * 100)}_sum"] = expected_randomized_coverage(p, gt, c)[gt].sum().item()
    rec.update(calibration_sums(p, gt, torch.ones_like(gt), "all"))
    rec.update(calibration_sums(p, gt, roi, "roi"))
    return rec


def bayes_boot(num, den=None, draws=4000, seed=0):
    """Pooled ratio sum(num)/sum(den) with a 95% Bayesian-bootstrap interval over volumes."""
    num = np.asarray(num, float)
    den = np.ones_like(num) if den is None else np.asarray(den, float)
    w = np.random.default_rng(seed).dirichlet(np.ones(len(num)), size=draws)
    lo, hi = np.percentile((w @ num) / (w @ den), [2.5, 97.5])
    return num.sum() / den.sum(), lo, hi
