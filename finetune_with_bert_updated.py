#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UNet‑ResNet34 + visual‑guided cross‑attention
===========================================

This script trains a UNet‑ResNet34 segmentation model whose deepest encoder
features attend to a short BioBERT text prompt via a *single‑head* cross‑
attention block.

Key improvements over the original draft
----------------------------------------
1. **Reproducibility** – fixed seeds and deterministic CuDNN.
2. **Trainable cross‑attention** – its parameters are optimised jointly with
   the decoder.
3. **Robust checkpointing** – model, cross‑attention, optimiser, and epoch
   are all saved / restored.
4. **Validation GIFs** – each epoch writes side‑by‑side *input / prediction /
   mask* GIFs, captioned with the reference text.
5. **PEP‑8 / Black‑style formatting** and clearer docs throughout.

Run with:
    $ python unet_cross_attention_train.py
(adjust paths and hyper‑parameters as needed).
"""
from __future__ import annotations

import os
import random
import re
from glob import glob
from typing import Tuple

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from segmentation_models_pytorch import Unet
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
import sys
from pathlib import Path

# ──────────────────────────────  Local imports  ──────────────────────────── #
from data_loader import OASISDataset  # noqa: E402 – your own dataset class

# ───────────────────────────────  Constants  ─────────────────────────────── #
import argparse          # ← NEW

# ─────────────────────────  Config helper  ───────────────────────── #
def set_brain_part_config(n: int) -> None:
    """Update globals that depend on NUM_OF_BRAIN_PARTS."""
    global NUM_OF_BRAIN_PARTS, CHECKPOINT_DIR, VIS_DIR, LOG_PATH, _log_file
    NUM_OF_BRAIN_PARTS = n
    CHECKPOINT_DIR = f"checkpoints-{NUM_OF_BRAIN_PARTS}"
    VIS_DIR = f"visuals-{NUM_OF_BRAIN_PARTS}/val"
    LOG_PATH = Path(f"log-{NUM_OF_BRAIN_PARTS}.txt")
    _log_file = LOG_PATH.open("w", encoding="utf‑8")


DATA_DIR: str = "oasis-redefined"
# NUM_OF_BRAIN_PARTS = 2
BATCH_SIZE: int = 1
NUM_EPOCHS: int = 100
# CHECKPOINT_DIR: str = f"checkpoints-{NUM_OF_BRAIN_PARTS}"
# VIS_DIR: str = f"visuals-{NUM_OF_BRAIN_PARTS}/val"
SEED: int = 42

MODEL_NAME: str = "dmis-lab/biobert-base-cased-v1.1"
SEQ_LEN: int = 10
TEXT_DIM: int = 768  # BioBERT‑base hidden size
EMBED_DIM: int = TEXT_DIM
ENCODED_DIM: int = 512  # last UNet encoder channel dim (ResNet34 = 512)
PROJ_DIM: int = 128  # projection size inside cross‑attention

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ───────────────────────────────  Utilities  ─────────────────────────────── #



# LOG_PATH = Path(f"log-{NUM_OF_BRAIN_PARTS}.txt")          # automatically creates/overwrites


def log(msg: str, *, end: str = "\n") -> None:
    """Print *and* append to log.txt (flushes immediately)."""
    print(msg, end=end)
    _log_file.write(f"{msg}{end}")
    _log_file.flush()


def set_seed(seed: int = 0) -> None:
    """Make numpy / Python / PyTorch deterministic."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dice_coeff_and_loss(
    pred, target, smooth=1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return *(dice_coeff, dice_loss)* for binary masks."""

    pred = (torch.sigmoid(pred) > 0.5).float()
    # pred = (pred > 0.5).fl
    
    # Make tensors contiguous and flatten them
    pred = pred.contiguous().reshape(-1)
    target = target.contiguous().reshape(-1)
    
    # Calculate intersection and union
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice, 1 - dice  # Return Dice Coefficient and Dice Loss


def reshape_tensor(t: torch.Tensor) -> torch.Tensor:
    """[B, 160, 192, 224] → swap dims 1&2 |→ [B×192, 1, 160, 224]."""

    b, d1, d2, d3 = t.shape
    return t.permute(0, 2, 1, 3).reshape(b * d2, 1, d1, d3)


# ───────────────────────  Visualisation helper  ─────────────────────────── #


def save_prediction_vs_mask_gif(
    images: torch.Tensor,
    logits: torch.Tensor,
    masks: torch.Tensor,
    *,
    save_path: str,
    caption: str = "",
    fps: int = 5,
) -> None:
    """Save a GIF with *Image | Prediction | Ground‑truth* panels.

    The *caption* (typically the reference text) is centred below each frame.
    """

    images = images.squeeze(1).cpu().numpy()  # [T, H, W]
    preds = (torch.sigmoid(logits) > 0.5).float().squeeze(1).cpu().numpy()
    masks = masks.squeeze(1).cpu().numpy()

    frames = []
    for t in range(images.shape[0]):
        fig, axs = plt.subplots(1, 3, figsize=(9, 3))

        axs[0].imshow(images[t], cmap="gray")
        axs[0].set_title("Image")
        axs[0].axis("off")

        axs[1].imshow(preds[t])
        axs[1].set_title("Prediction")
        axs[1].axis("off")

        axs[2].imshow(masks[t])
        axs[2].set_title("Ground truth")
        axs[2].axis("off")

        # caption
        if caption:
            fig.text(0.5, -0.12, caption, ha="center", va="top", fontsize=9)

        fig.tight_layout()
        fig.canvas.draw()

        # caption
        if caption:
            fig.text(0.5, -0.12, caption, ha="center", va="top", fontsize=9, color="black")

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

    imageio.mimsave(save_path, frames, fps=fps, loop=0)
    print(f"GIF saved to {save_path}")


# ──────────────────────  Attention module  ──────────────────────────────── #


class VisualGuidedCrossAttention(nn.Module):
    """Single‑head cross‑attention: visual **queries** × textual **keys/values**."""

    def __init__(self, feat_dim: int, text_dim: int, proj_dim: int) -> None:
        super().__init__()
        self.query_proj = nn.Conv2d(feat_dim, proj_dim, kernel_size=1)
        self.key_proj: nn.Linear = nn.Linear(text_dim, proj_dim)
        self.value_proj: nn.Linear = nn.Linear(text_dim, proj_dim)
        self.out_proj = nn.Conv2d(proj_dim, feat_dim, kernel_size=1)
        self.scale = float(proj_dim**0.5)

    def forward(self, feat: torch.Tensor, text: torch.Tensor) -> torch.Tensor:  # noqa: D401
        b, _, h, w = feat.shape
        queries = self.query_proj(feat).flatten(2).transpose(1, 2)  # [B, HW, P]
        keys = self.key_proj(text)  # [B, L, P]
        vals = self.value_proj(text)  # [B, L, P]

        attn = torch.softmax((queries @ keys.transpose(1, 2)) / self.scale, dim=-1)  # [B, HW, L]
        attended = (attn @ vals).transpose(1, 2).reshape(b, -1, h, w)
        return self.out_proj(attended)


# ───────────────────────────  Main training  ────────────────────────────── #


def main() -> None:  # noqa: C901 – big but clear
    set_seed(SEED)
    os.makedirs(VIS_DIR, exist_ok=True)

    # ‑‑‑ data ‑‑‑
    train_ds = OASISDataset(DATA_DIR, "train", NUM_OF_BRAIN_PARTS)
    val_ds = OASISDataset(DATA_DIR, "val", NUM_OF_BRAIN_PARTS)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ‑‑‑ text encoder (frozen) ‑‑‑
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    bert_model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    for p in bert_model.parameters():  # freeze
        p.requires_grad = False

    @torch.no_grad()
    def embed_text_batch(texts):
        tok = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=SEQ_LEN,
            return_tensors="pt",
        )
        out = bert_model(
            input_ids=tok["input_ids"].to(DEVICE),
            attention_mask=tok["attention_mask"].to(DEVICE),
        )
        return out.last_hidden_state.detach()  # [B, L, 768]

    # ‑‑‑ model & optimiser ‑‑‑
    model = Unet("resnet34", encoder_weights="imagenet", in_channels=1, classes=1).to(DEVICE)
    for p in model.encoder.parameters():
        p.requires_grad = False

    cross_attn = VisualGuidedCrossAttention(ENCODED_DIM, TEXT_DIM, PROJ_DIM).to(DEVICE)

    optimiser = optim.Adam(
        [
            {"params": list(model.decoder.parameters()) + list(model.segmentation_head.parameters()), "lr": 1e-4},
            {"params": cross_attn.parameters(), "lr": 2e-4},
        ]
    )

    criterion = nn.BCEWithLogitsLoss()

    # ‑‑‑ checkpoint helpers ‑‑‑
    def latest_checkpoint() -> Tuple[str | None, int]:
        files = glob(os.path.join(CHECKPOINT_DIR, "checkpoint_*.pth"))
        if not files:
            return None, 0
        epochs = [int(re.search(r"checkpoint_(\d+)\.pth", f).group(1)) for f in files]
        best_ep = max(epochs)
        return os.path.join(CHECKPOINT_DIR, f"checkpoint_{best_ep}.pth"), best_ep

    def save_ckpt(epoch: int) -> None:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "cross_attn": cross_attn.state_dict(),
                "optim": optimiser.state_dict(),
            },
            os.path.join(CHECKPOINT_DIR, f"checkpoint_{epoch}.pth"),
        )

    def load_ckpt(path: str) -> int:
        ckpt = torch.load(path, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        cross_attn.load_state_dict(ckpt["cross_attn"])
        optimiser.load_state_dict(ckpt["optim"])
        return ckpt["epoch"]

    # ‑‑‑ maybe resume ‑‑‑
    ckpt_path, start_epoch = latest_checkpoint()
    if ckpt_path is not None:
        print(f"▶ Resuming from {ckpt_path}")
        start_epoch = load_ckpt(ckpt_path)

    # ════════════════════════  EPOCH LOOP  ════════════════════════════════ #
    for epoch in range(start_epoch + 1, NUM_EPOCHS + 1):
        # ‑‑‑‑‑‑ train ‑‑‑‑‑‑
        model.train()
        cross_attn.train()
        tr_bce = tr_dice_loss = tr_dice = 0.0

        for imgs, masks, ref_txts in tqdm(train_loader, leave=False):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            imgs, masks = reshape_tensor(imgs), reshape_tensor(masks)
            txt_emb = embed_text_batch(ref_txts)

            optimiser.zero_grad()
            feats = model.encoder(imgs)
            feats[-1] = cross_attn(feats[-1], txt_emb.expand(feats[-1].shape[0], -1, -1))
            logits = model.segmentation_head(model.decoder(feats))

            bce = criterion(logits, masks)
            dice_c, dice_l = dice_coeff_and_loss(logits, masks)
            loss = bce + dice_l
            loss.backward()
            optimiser.step()

            tr_bce += bce.item()
            tr_dice_loss += dice_l.item()
            tr_dice += dice_c.item()

        # ‑‑‑‑‑‑ validation ‑‑‑‑‑‑
        model.eval()
        cross_attn.eval()
        val_bce = val_dice = 0.0
        with torch.no_grad():
            for v_idx, (imgs, masks, ref_txts) in enumerate(tqdm(val_loader, leave=False)):
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                imgs, masks = reshape_tensor(imgs), reshape_tensor(masks)
                txt_emb = embed_text_batch(ref_txts)

                feats = model.encoder(imgs)
                feats[-1] = cross_attn(feats[-1], txt_emb.expand(feats[-1].shape[0], -1, -1))
                logits = model.segmentation_head(model.decoder(feats))
                bce = criterion(logits, masks)
                dice_c, _ = dice_coeff_and_loss(logits, masks)

                val_bce += bce.item()
                val_dice += dice_c.item()

                # occasional GIFs
                if v_idx in {0, 1}:
                    save_prediction_vs_mask_gif(
                        imgs.cpu(),
                        logits.cpu(),
                        masks.cpu(),
                        save_path=os.path.join(VIS_DIR, f"epoch{epoch}_sample{v_idx}.gif"),
                        caption=ref_txts[0],  # ← NEW: show the reference text
                    )

        n_tr, n_val = len(train_loader), len(val_loader)
        log(  # <-- now goes to console *and* log.txt
            f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
            f"train BCE {tr_bce / n_tr:.4f}  Dice {tr_dice / n_tr:.4f} | "
            f"val BCE {val_bce / n_val:.4f}  Dice {val_dice / n_val:.4f}"
        )
        # print(
        #     f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
        #     f"train BCE {tr_bce / n_tr:.4f}  Dice {tr_dice / n_tr:.4f} | "
        #     f"val BCE {val_bce / n_val:.4f}  Dice {val_dice / n_val:.4f}"
        # )

        save_ckpt(epoch)

    print("✔ Training complete.")


# ─────────────────────────────  Entry point  ────────────────────────────── #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train UNet‑ResNet34 with visual‑guided cross‑attention"
    )
    parser.add_argument(
        "--num-brain-parts",
        type=int,
        default=2,
        help="How many anatomical parts to segment (affects checkpoint/log paths)",
    )
    args = parser.parse_args()

    set_brain_part_config(args.num_brain_parts)
    main()

# python finetune_with_bert_updated.py --num-brain-parts 4