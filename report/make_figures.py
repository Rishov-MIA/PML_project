"""Figures for final_report.tex (run from the project root with the genai-env python).

  python report/make_figures.py reliability   # -> report/images/reliability.pdf   (from the comparison CSVs)
  python report/make_figures.py qualitative   # -> report/images/qualitative_thalamus.pdf (corrected 4-region model)
"""
import os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
# categorical slots 1-5 of the reference palette, in fixed order
METHODS = [("uncalibrated", "Uncalibrated", "#257de0"), ("temperature_scaling", "TS", "#f47230"),
           ("ts_per_structure", "TS-ps", "#00b894"), ("label_smoothing", "LS", "#f2a600"),
           ("label_smoothing+ts", "LS + TS", "#ee7fac")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6})


def reliability_curve(df, prefix):
    """Pool per-volume bin sums; returns (confidence, accuracy) of non-empty bins."""
    conf, acc = [], []
    for m in range(10):
        n = df[f"{prefix}_bin{m}_n"].sum()
        if n > 0:
            conf.append(df[f"{prefix}_bin{m}_conf"].sum() / n); acc.append(df[f"{prefix}_bin{m}_acc"].sum() / n)
    return np.array(conf), np.array(acc)


def reliability(prefix="all"):
    panels = [("calibration_results/comparison-4-per-volume.csv", "4-region model"),
              ("calibration_results/comparison-2-per-volume.csv", "2-region model")]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.9), sharey=True)
    for ax, (path, title) in zip(axes, panels):
        d = pd.read_csv(path)
        ax.plot([0.5, 1], [0.5, 1], color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1, label="Perfect calibration")
        for key, name, color in METHODS:
            g = d[d.method == key]
            if len(g):
                c, a = reliability_curve(g, prefix)
                ax.plot(c, a, color=color, lw=1.4, marker="o", ms=3.2, mec="white", mew=0.5, label=name, zorder=2)
        ax.set_xlim(0.5, 1.0); ax.set_ylim(0.4, 1.0); ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("Mean top-label confidence"); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Accuracy")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "reliability.pdf"), bbox_inches="tight")
    print("wrote reliability.pdf")


def qualitative(picks=(0, 32, 64)):
    """Corrected 4-region model, thalamus prompts, on three test subjects (sorted order indices in picks)."""
    sys.path.insert(0, os.getcwd())
    import torch
    from calib_common import TextEncoder, load_model, logits_for_prompts, subjects

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, attn = load_model("checkpoints/checkpoint_4_lat_sd_base/best_model.pth", dev)
    text = TextEncoder(dev)
    rot = lambda a: np.rot90(a, k=1)  # same display orientation as the project's GIF code
    cols = []
    for k, (sid, imgs, masks) in enumerate(subjects("oasis-redefined", "test-4", 4)):
        if k not in picks:
            continue
        prompts = sorted(p for p in masks if "Thalamus" in p)  # Left, Right
        D, H, W = imgs.shape[0], imgs.shape[2], imgs.shape[3]
        gt = {p: masks[p].numpy().reshape(D, H, W) for p in prompts}
        z = int(np.argmax(sum(g.sum((1, 2)) for g in gt.values())))
        lg = logits_for_prompts(model, attn, text, imgs.to(dev), prompts)
        pr = {p: rot(torch.sigmoid(lg[p]).cpu().numpy().reshape(D, H, W)[z]) for p in prompts}
        cols.append((sid, rot(imgs[z, 0].cpu().numpy()), {p: rot(gt[p][z]) for p in prompts}, pr, prompts))

    blue = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#257de0", "#257de0"])
    fig, axes = plt.subplots(2, len(cols), figsize=(5.4, 4.1))
    for c, (sid, img, g, probs, prompts) in enumerate(cols):
        side_color = {prompts[0]: "#f47230", prompts[1]: "#00b894"}  # Left: orange, Right: aqua
        ys, xs = np.nonzero(g[prompts[0]] | g[prompts[1]]); pad = 28
        crop = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
        for r, p in enumerate(prompts):
            ax = axes[r, c]; pr = probs[p][crop]
            ax.imshow(img[crop], cmap="gray", interpolation="nearest")
            rgba = blue(np.zeros_like(pr)); rgba[..., 3] = 0.85 * pr
            ax.imshow(rgba, interpolation="nearest")
            for q in prompts:
                ax.contour(g[q][crop], levels=[0.5], colors=side_color[q], linewidths=1.0,
                           linestyles="solid" if q == p else "dashed")
            dice = 2 * ((pr > 0.5) & g[p][crop]).sum() / max((pr > 0.5).sum() + g[p][crop].sum(), 1)
            ax.text(0.03, 0.04, f"slice Dice {dice:.2f}", transform=ax.transAxes, color="white", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(sid.replace("OASIS_", "").replace("_MR1", ""), fontsize=8.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"prompt: {p.split()[-1]}", fontsize=8, color=INK)
    handles = [plt.Line2D([], [], color="#f47230", lw=1.2, label="Left thalamus (GT)"),
               plt.Line2D([], [], color="#00b894", lw=1.2, label="Right thalamus (GT)"),
               plt.Rectangle((0, 0), 1, 1, color="#257de0", alpha=0.85, label="Predicted probability")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.035, 1, 1), w_pad=0.3, h_pad=0.3)
    fig.savefig(os.path.join(OUT, "qualitative_thalamus.pdf"), bbox_inches="tight", dpi=300)
    print("wrote qualitative_thalamus.pdf", [c[0] for c in cols])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"reliability": reliability, "qualitative": qualitative}[sys.argv[1]]()
