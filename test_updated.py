# -*- coding: utf-8 -*-
"""
Standalone inference / test script for the UNet‑ResNet34 + visual‑guided
cross‑attention model trained with *unet_cross_attention_train.py*.

▪ It **loads the latest (or a user‑specified) checkpoint** from the checkpoints
  directory, builds the same architecture, and evaluates on the *test* split.
▪ Metrics: binary BCE and Dice Coefficient (per‑batch and averaged).
▪ Optionally saves a few prediction‑vs‑mask GIFs in `visuals/test/`.

Usage (default paths):
    python unet_cross_attention_test.py               # auto‑loads latest ckpt

Specify a checkpoint explicitly:
    python unet_cross_attention_test.py --ckpt path/to/checkpoint_150.pth

Adjust DATA_DIR, BATCH_SIZE, etc. as needed.
"""
from __future__ import annotations

import argparse
import os
import re
from glob import glob
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import imageio

from transformers import AutoTokenizer, AutoModel

from data_loader import OASISDataset   # ← your dataset class

# ───────────────────────────────  Config  ──────────────────────────────── #
DATA_DIR      = "oasis-redefined"
CHECKPOINT_DIR = "checkpoints-2"
VIS_DIR        = os.path.join("visuals-2", "test")
BATCH_SIZE     = 1
SEQ_LEN        = 10
TEXT_DIM       = 768
ENCODED_DIM    = 512
PROJ_DIM       = 128
MODEL_NAME     = "dmis-lab/biobert-base-cased-v1.1"

# ───────────────────────────────  Helpers  ─────────────────────────────── #

def dice_coeff(pred, target, smooth: float = 1e-6):
    pred_bin = (torch.sigmoid(pred) > 0.5).float()
    inter = (pred_bin * target).sum()
    return (2.*inter + smooth) / (pred_bin.sum() + target.sum() + smooth)


def reshape_tensor(t: torch.Tensor):
    b, d1, d2, d3 = t.shape
    return t.permute(0, 2, 1, 3).reshape(b * d2, 1, d1, d3)


# def save_prediction_vs_mask_gif(imgs, outs, masks, path):
#     imgs = imgs.squeeze(1).cpu().numpy()
#     outs = (torch.sigmoid(outs) > 0.5).float().squeeze(1).cpu().numpy()
#     masks = masks.squeeze(1).cpu().numpy()
#     frames = []
#     for i in range(imgs.shape[0]):
#         fig, ax = plt.subplots(1, 3, figsize=(9, 3))
#         ax[0].imshow(imgs[i], cmap='gray'); ax[0].axis('off'); ax[0].set_title('Image')
#         ax[1].imshow(outs[i]); ax[1].axis('off'); ax[1].set_title('Pred')
#         ax[2].imshow(masks[i]); ax[2].axis('off'); ax[2].set_title('GT')
#         fig.tight_layout(); fig.canvas.draw()
#         h, w = fig.canvas.get_width_height()
#         frame = np.asarray(fig.canvas.buffer_rgba()).reshape(h, w, 4)[..., :3]
#         frames.append(frame); plt.close(fig)
#     imageio.mimsave(path, frames, fps=5)

def save_prediction_vs_mask_gif(images, outputs, masks, path="prediction_vs_mask.gif", vmin=0, vmax=1):
    """
    Creates a GIF showing input image, predicted binary mask, and ground truth mask side by side.

    Args:
        images (torch.Tensor): [T, 1, H, W] input grayscale images
        outputs (torch.Tensor): [T, 1, H, W] predicted logits
        masks (torch.Tensor): [T, 1, H, W] ground truth binary masks
        save_path (str): Path to save the GIF
    """
    # Ensure correct format
    images = images.squeeze(1).detach().cpu().numpy()         # [T, H, W]
    outputs = (torch.sigmoid(outputs) > 0.5).float()
    outputs = outputs.squeeze(1).detach().cpu().numpy()       # [T, H, W]
    masks = masks.squeeze(1).detach().cpu().numpy()           # [T, H, W]

    frames = []
    for t in range(images.shape[0]):
        fig, axs = plt.subplots(1, 3, figsize=(9, 3))

        axs[0].imshow(images[t], cmap='gray')
        axs[0].set_title("Image")
        axs[0].axis('off')

        axs[1].imshow(outputs[t])
        axs[1].set_title("Prediction")
        axs[1].axis('off')

        axs[2].imshow(masks[t])
        axs[2].set_title("Ground Truth")
        axs[2].axis('off')

        fig.tight_layout()
        fig.canvas.draw()
        
        # Fix for the 'tostring_rgb' issue
        # Get the RGBA buffer from the figure canvas and convert to an array
        w, h = fig.canvas.get_width_height()
        
        # Use the correct method based on what's available
        try:
            # Try newer method first
            buf = fig.canvas.buffer_rgba()
            frame = np.asarray(buf).reshape(h, w, 4)
            frame = frame[:, :, :3]  # Drop alpha channel
        except AttributeError:
            try:
                # Try alternative method
                buf = fig.canvas.tostring_argb()
                frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
                # ARGB to RGB: skip alpha channel and reorder
                frame = frame[:, :, 1:4]
            except AttributeError:
                # Fallback
                buf = fig.canvas.renderer.buffer_rgba()
                frame = np.asarray(buf)[:, :, :3]
        
        frames.append(frame)
        plt.close(fig)

    imageio.mimsave(path, frames, fps=5, loop=0)

# ─────────────────────  Cross‑Attention module (same as train) ──────────── #

class VisualGuidedCrossAttention(nn.Module):
    def __init__(self, feat_dim, text_dim, proj_dim):
        super().__init__()
        self.query_proj = nn.Conv2d(feat_dim, proj_dim, 1)
        self.key_proj   = nn.Linear(text_dim, proj_dim)
        self.value_proj = nn.Linear(text_dim, proj_dim)
        self.out_proj   = nn.Conv2d(proj_dim, feat_dim, 1)
        self.scale = proj_dim ** 0.5

    def forward(self, feat, text):
        b, c, h, w = feat.shape
        q = self.query_proj(feat).flatten(2).transpose(1, 2)  # [B,HW,P]
        k = self.key_proj(text)                               # [B,L,P]
        v = self.value_proj(text)                             # [B,L,P]
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / self.scale, dim=-1)
        out = torch.bmm(attn, v).transpose(1, 2).reshape(b, -1, h, w)  # [B,P,H,W]
        return self.out_proj(out)

# ───────────────────────────  Checkpoint utils  ────────────────────────── #

def find_latest_ckpt(dir_: str) -> str | None:
    files = glob(os.path.join(dir_, "checkpoint_*.pth"))
    if not files:
        return None
    epochs = [int(re.search(r"checkpoint_(\d+)\.pth", f).group(1)) for f in files]
    best = files[epochs.index(max(epochs))]
    return best

# ───────────────────────────────  Main  ────────────────────────────────── #

def main(ckpt_path: str | None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Text encoder (frozen)
    tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)
    bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    for p in bert_model.parameters():
        p.requires_grad = False

    @torch.no_grad()
    def embed_text_batch(txts):
        enc = tokenizer(txts, padding="max_length", truncation=True, max_length=SEQ_LEN, return_tensors="pt")
        return bert_model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state

    # Model + attention
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=1, classes=1).to(device)
    cross_attn = VisualGuidedCrossAttention(ENCODED_DIM, TEXT_DIM, PROJ_DIM).to(device)

    # Load checkpoint
    if ckpt_path is None:
        ckpt_path = find_latest_ckpt(CHECKPOINT_DIR)
        if ckpt_path is None:
            raise FileNotFoundError("No checkpoint found in 'checkpoints/'.")
    print(f"▶ Loading checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    cross_attn.load_state_dict(ckpt["cross_attn"])

    model.eval(); cross_attn.eval()
    criterion = nn.BCEWithLogitsLoss()

    # Data
    test_ds = OASISDataset(DATA_DIR, "val")
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    os.makedirs(VIS_DIR, exist_ok=True)

    total_bce = 0.
    total_dice = 0.
    with torch.no_grad():
        for idx, (imgs, masks, texts) in enumerate(tqdm(test_loader)):
            imgs, masks = imgs.to(device), masks.to(device)
            imgs, masks = reshape_tensor(imgs), reshape_tensor(masks)
            txt = embed_text_batch(texts)
            feats = model.encoder(imgs)
            feats[-1] = cross_attn(feats[-1], txt.expand(feats[-1].shape[0], -1, -1))
            logits = model.segmentation_head(model.decoder(feats))

            bce = criterion(logits, masks).item()
            dice = dice_coeff(logits, masks).item()
            total_bce  += bce
            total_dice += dice

            if idx < 2:  # save a couple of examples
                save_prediction_vs_mask_gif(imgs.cpu(), logits.cpu(), masks.cpu(), os.path.join(VIS_DIR, f"sample_{idx}.gif"))

    n = len(test_loader)
    print(f"Test BCE:  {total_bce/n:.4f}\nTest Dice: {total_dice/n:.4f}")

# ────────────────────────────────────────────────────────────────────────── #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint .pth file (default: latest in checkpoints/)")
    args = parser.parse_args()
    main(args.ckpt)
