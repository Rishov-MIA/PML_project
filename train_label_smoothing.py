"""Remaining work 2b - Label smoothing (training-time).

Retrains the baseline of finetune_with_bert_updated.py with one change: the BCE targets are softened to
y_s = (1 - alpha) * y + alpha / 2 during training. Everything else (frozen ImageNet ResNet34 encoder, frozen
BioBERT, Adam, lr, weight decay, seed, Dice term, early stopping on the validation loss) is kept identical, and
validation uses the hard targets so the stopping criterion is the same as the baseline's.
Checkpoints use the baseline's format, in checkpoints/checkpoint_{n}_ls/ by default.

python train_label_smoothing.py --num-brain-parts 4 --data-dir oasis-redefined --alpha 0.1
"""
import argparse, os, re
from glob import glob

import torch
import torch.nn as nn
import torch.optim as optim
from segmentation_models_pytorch import Unet
from torch.utils.data import DataLoader
from tqdm import tqdm

from calib_common import BERT_NAME, FEAT_DIM, TEXT_DIM, TextEncoder, ckpt_dir
from data_loader import OASISDataset
from finetune_with_bert_updated import EarlyStopping, VisualGuidedCrossAttention, dice_coeff_and_loss, set_seed
from test_with_bert_updated import reshape_tensor, run_decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-brain-parts", type=int, default=4)
    ap.add_argument("--data-dir", default="oasis-redefined")
    ap.add_argument("--alpha", type=float, default=0.1, help="label-smoothing strength")
    ap.add_argument("--checkpoint-dir", help="default: checkpoints/checkpoint_{n}_ls")
    ap.add_argument("--num-epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--patience", type=int, default=3, help="same default as finetune_with_bert_updated.py")
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(); n = args.num_brain_parts
    ckpt_dir = args.checkpoint_dir or ckpt_dir(n, "_ls")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_file = open(os.path.join(ckpt_dir, "log.txt"), "a", encoding="utf-8")

    def log(msg):
        print(msg); log_file.write(msg + "\n"); log_file.flush()

    log(f"Label smoothing alpha={args.alpha}, text encoder {BERT_NAME}, checkpoints in {ckpt_dir}")
    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(OASISDataset(args.data_dir, "train", n), batch_size=1, shuffle=True)
    val_loader = DataLoader(OASISDataset(args.data_dir, "val", n), batch_size=1, shuffle=False)
    text = TextEncoder(dev)
    for p in text.bert.parameters():
        p.requires_grad = False

    model = Unet("resnet34", encoder_weights="imagenet", in_channels=1, classes=1).to(dev)
    for p in model.encoder.parameters():
        p.requires_grad = False
    cross_attn = VisualGuidedCrossAttention(FEAT_DIM, TEXT_DIM, args.proj_dim).to(dev)
    optimiser = optim.Adam([
        {"params": list(model.decoder.parameters()) + list(model.segmentation_head.parameters()),
         "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": cross_attn.parameters(), "lr": args.lr, "weight_decay": args.weight_decay},
    ])
    criterion = nn.BCEWithLogitsLoss()

    def forward(imgs, prompt):
        feats = list(model.encoder(imgs))
        feats[-1] = cross_attn(feats[-1], text(prompt).expand(feats[-1].shape[0], -1, -1))
        return model.segmentation_head(run_decoder(model, feats))

    # resume from the latest epoch checkpoint, like the baseline script
    start = 0
    files = glob(os.path.join(ckpt_dir, "checkpoint_*.pth"))
    if files:
        path = max(files, key=lambda f: int(re.search(r"checkpoint_(\d+)\.pth", f).group(1)))
        ck = torch.load(path, map_location=dev)
        model.load_state_dict(ck["model"]); cross_attn.load_state_dict(ck["cross_attn"])
        optimiser.load_state_dict(ck["optim"]); start = ck["epoch"]
        log(f"Resumed from {path}")

    stopper = EarlyStopping(patience=args.patience, verbose=True)
    for epoch in range(start + 1, args.num_epochs + 1):
        model.train(); cross_attn.train()
        tr = {"bce": 0.0, "dice": 0.0}
        for imgs, masks, prompts in tqdm(train_loader, leave=False):
            imgs, masks = reshape_tensor(imgs.to(dev)), reshape_tensor(masks.to(dev))
            logits = forward(imgs, prompts[0])
            bce = criterion(logits, (1 - args.alpha) * masks + args.alpha / 2)  # smoothed targets
            dice_c, dice_l = dice_coeff_and_loss(logits, masks)
            optimiser.zero_grad(); (bce + dice_l).backward(); optimiser.step()
            tr["bce"] += bce.item(); tr["dice"] += dice_c.item()

        model.eval(); cross_attn.eval()
        va = {"bce": 0.0, "dice": 0.0, "dice_loss": 0.0}
        with torch.no_grad():
            for imgs, masks, prompts in tqdm(val_loader, leave=False):
                imgs, masks = reshape_tensor(imgs.to(dev)), reshape_tensor(masks.to(dev))
                logits = forward(imgs, prompts[0])
                dice_c, dice_l = dice_coeff_and_loss(logits, masks)
                va["bce"] += criterion(logits, masks).item(); va["dice"] += dice_c.item(); va["dice_loss"] += dice_l.item()
        nt, nv = len(train_loader), len(val_loader)
        val_loss = (va["bce"] + va["dice_loss"]) / nv
        state = {"epoch": epoch, "model": model.state_dict(), "cross_attn": cross_attn.state_dict(),
                 "optim": optimiser.state_dict(), "val_loss": val_loss, "label_smoothing": args.alpha}
        log(f"Epoch {epoch:3d} | train smoothed-BCE {tr['bce'] / nt:.4f} Dice {tr['dice'] / nt:.4f} | "
            f"val BCE {va['bce'] / nv:.4f} Dice {va['dice'] / nv:.4f} | val total {val_loss:.4f}")
        torch.save(state, os.path.join(ckpt_dir, f"checkpoint_{epoch}.pth"))
        stopper(val_loss, state, epoch, ckpt_dir)  # writes best_model.pth on improvement
        if stopper.early_stop:
            log(f"Early stopping after epoch {epoch}; best epoch {stopper.best_epoch} (val {stopper.val_loss_min:.4f})")
            break
    log("Training complete.")
    log_file.close()


if __name__ == "__main__":
    main()
