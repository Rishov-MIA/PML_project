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
from test_with_bert_updated import VisualGuidedCrossAttention, reshape_tensor, run_decoder

BERT_NAME = "dmis-lab/biobert-base-cased-v1.1"
SEQ_LEN, TEXT_DIM, FEAT_DIM, PROJ_DIM = 10, 768, 512, 128
LEVELS = [0.50, 0.80, 0.90, 0.95]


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
    print(f"Loaded {ckpt_path} (epoch {ck.get('epoch', '?')})")
    return model.eval(), attn.eval()


def load_temperature(path):
    if not path:
        return 1.0
    with open(path) as f:
        return float(json.load(f)["temperature"])


@torch.no_grad()
def logits_for_prompts(model, attn, text_enc, imgs, prompts):
    """imgs: [D, 1, H, W] slices of one volume. Returns {prompt: flat float64 logits}."""
    feats = list(model.encoder(imgs))
    out = {}
    for p in prompts:
        f = list(feats)
        f[-1] = attn(feats[-1], text_enc(p).expand(feats[-1].shape[0], -1, -1))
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


def volume_record(sid, prompt, logits, masks, temperature=1.0):
    """All per-volume statistics for one (subject, prompt).

    Stores sums and counts so that pooled ratios (coverage, confidence) can be bootstrapped over volumes.
      dice             Dice(pred for prompt, GT of prompt)
      cross_dice       Dice(pred for prompt, GT of the mirror structure)
      conf_sum/vox     sum of p(prompt) over the prompted structure's GT voxels
      wrong_conf_sum   sum of p(prompt) over the mirror structure's GT voxels (wrong-side confidence)
      cov{c}_sum       sum of expected randomized coverage over the prompted structure's GT voxels
    """
    z = logits[prompt]
    p = torch.sigmoid(z / temperature)
    pred, gt = z > 0, masks[prompt]
    rec = {"subject": sid, "region": structure(prompt), "temperature": temperature, "vox": int(gt.sum()),
           "pred_vox": int(pred.sum()), "dice": dice(pred, gt), "conf_sum": p[gt].sum().item()}
    m = mirror(prompt)
    if m in masks:
        mgt = masks[m]
        rec.update({"mirror": structure(m), "mirror_vox": int(mgt.sum()), "cross_dice": dice(pred, mgt),
                    "wrong_conf_sum": p[mgt].sum().item()})
    for c in LEVELS:
        rec[f"cov{int(c * 100)}_sum"] = expected_randomized_coverage(p, gt, c)[gt].sum().item()
    return rec


def bayes_boot(num, den=None, draws=4000, seed=0):
    """Pooled ratio sum(num)/sum(den) with a 95% Bayesian-bootstrap interval over volumes."""
    num = np.asarray(num, float)
    den = np.ones_like(num) if den is None else np.asarray(den, float)
    w = np.random.default_rng(seed).dirichlet(np.ones(len(num)), size=draws)
    lo, hi = np.percentile((w @ num) / (w @ den), [2.5, 97.5])
    return num.sum() / den.sum(), lo, hi
