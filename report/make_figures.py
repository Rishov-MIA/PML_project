"""Figures for final_report.tex (run from the project root with the genai-env python).

  python report/make_figures.py reliability   # -> report/images/reliability.pdf   (from the comparison CSVs)
  python report/make_figures.py qualitative   # -> report/images/qualitative_thalamus.pdf (corrected 4-region model)
  python report/make_figures.py frames        # -> report/images/frames_*.pdf (all calibration methods on 3 frames)
  python report/make_figures.py overview      # -> report/images/overview.pdf (method diagram)
  python report/make_figures.py segmentation  # -> report/images/segmentation.pdf (all four structures, 3 slices)
"""
import os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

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


def frames(n, prompt, zoom=False, name=None, subject_index=0, num_frames=3):
    """Slide-style figure: rows are frames of one test volume; columns are the image, the ground truth and the
    foreground probability of every calibration method (white outline: the p = 0.5 mask). zoom=True crops to the
    prompted structure and its mirror (useful for the thalami)."""
    sys.path.insert(0, os.getcwd())
    import torch
    from calib_common import (TextEncoder, ckpt_dir, load_model, load_temperature, logits_for_prompts, mirror,
                              subjects, temperature_for)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = "oasis-redefined" if n == 4 else "oasis-redefined-2"
    sid, imgs, masks = next(s for k, s in enumerate(subjects(data, f"test-{n}", n)) if k == subject_index)
    D, H, W = imgs.shape[0], imgs.shape[2], imgs.shape[3]
    gt = masks[prompt].numpy().reshape(D, H, W)
    mgt = masks[mirror(prompt)].numpy().reshape(D, H, W) if mirror(prompt) in masks else np.zeros_like(gt)
    present = np.nonzero(gt.sum((1, 2)))[0]
    zs = [int(present[int(round(q * (len(present) - 1)))]) for q in np.linspace(0.15, 0.85, num_frames)]

    text = TextEncoder(dev)
    probs = {}
    for tag, methods in (("_lat_sd_base", ["uncalibrated", "temperature_scaling", "ts_per_structure"]),
                         ("_lat_sd_ls", ["label_smoothing", "label_smoothing+ts"])):
        d = ckpt_dir(n, tag)
        model, attn = load_model(os.path.join(d, "best_model.pth"), dev)
        z = logits_for_prompts(model, attn, text, imgs.to(dev), [prompt])[prompt].cpu().numpy().reshape(D, H, W)
        tfile = os.path.join(d, "temperature.json")
        for m in methods:
            T = 1.0 if m in ("uncalibrated", "label_smoothing") else temperature_for(
                load_temperature(tfile, per_structure=(m == "ts_per_structure")), prompt)
            probs[m] = 1 / (1 + np.exp(-z / T))

    rot = lambda a: np.rot90(a, k=1)  # same display orientation as the project's GIF code
    img = np.stack([rot(imgs[k, 0].cpu().numpy()) for k in range(D)])
    if zoom:
        ys, xs = np.nonzero(rot((gt | mgt).any(0))); pad = 24
    else:
        ys, xs = np.nonzero(img.max(0) > img.min() + 0.05 * (img.max() - img.min())); pad = 2
    crop = (slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1))
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#000000", "#0e3d7e", "#257de0", "#84b9f3", "#cce3fd"])  # black -> blue ramp (sequential)
    cols = [("Image", None), ("Ground truth", None)] + [(lbl, key) for key, lbl, _ in METHODS]
    h, w = img[0][crop].shape
    cell = 0.86
    fig, axes = plt.subplots(num_frames, len(cols), figsize=(cell * len(cols) + 0.5, cell * h / w * num_frames + 0.45),
                             squeeze=False)
    for r, zi in enumerate(zs):
        for c, (lbl, key) in enumerate(cols):
            ax = axes[r, c]; ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if key is None and c == 0:
                ax.imshow(img[zi][crop], cmap="gray", interpolation="nearest")
                if zoom:
                    ax.contour(rot(mgt[zi])[crop], levels=[0.5], colors="#f47230", linewidths=0.8, linestyles="dashed")
                ax.contour(rot(gt[zi])[crop], levels=[0.5], colors="#00b894", linewidths=0.8)
            elif key is None:
                ax.imshow(rot(gt[zi]).astype(float)[crop], cmap=ramp, vmin=0, vmax=1, interpolation="nearest")
            else:
                p = rot(probs[key][zi])[crop]
                im = ax.imshow(p, cmap=ramp, vmin=0, vmax=1, interpolation="nearest")
                if (p > 0.5).any():
                    ax.contour(p > 0.5, levels=[0.5], colors="white", linewidths=0.4)
            if r == 0:
                ax.set_title(lbl, fontsize=7.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"Frame {zi}", fontsize=7.5, color=INK)
    fig.suptitle(f"Text prompt: {prompt}  ({n}-region model)", fontsize=8, color=INK, y=0.995)
    fig.subplots_adjust(left=0.04, right=0.9, top=0.9, bottom=0.02, wspace=0.04, hspace=0.04)
    cax = fig.add_axes([0.915, 0.15, 0.012, 0.65])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Foreground probability", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    name = name or f"frames_{n}_{prompt.split()[-1]}"
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight", dpi=300)
    print(f"wrote {name}.pdf ({sid}, frames {zs})")



STRUCTURES = [("segment Left-Cerebral-White-Matter", "Left WM", "#257de0"),
              ("segment Right-Cerebral-White-Matter", "Right WM", "#f47230"),
              ("segment Left-Thalamus", "Left thalamus", "#00b894"),
              ("segment Right-Thalamus", "Right thalamus", "#f2a600")]  # categorical slots 1-4, fixed order


def segmentation(slices=(1, 5, 10), subject_index=0, first_slice=80):
    """Slide-style figure, one panel per prompt: ground truth and prediction of the 4-region model on three axial slices
    of one test volume (thalamus panels zoomed). slices index the 40 slices the data loader keeps (80-119). Calibration does not change the masks."""
    sys.path.insert(0, os.getcwd())
    import torch
    from calib_common import TextEncoder, load_model, logits_for_prompts, subjects

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sid, imgs, masks = next(s for k, s in enumerate(subjects("oasis-redefined", "test-4", 4)) if k == subject_index)
    D, H, W = imgs.shape[0], imgs.shape[2], imgs.shape[3]
    model, attn = load_model("checkpoints/checkpoint_4_lat_sd_base/best_model.pth", dev)
    prompts = [p for p, _, _ in STRUCTURES]
    lg = logits_for_prompts(model, attn, TextEncoder(dev), imgs.to(dev), prompts)
    rot = lambda a: np.rot90(a, k=1, axes=(-2, -1))  # same display orientation as the project's GIF code
    pred = {p: rot((lg[p].cpu().numpy() > 0).reshape(D, H, W)) for p in prompts}
    gt = {p: rot(masks[p].numpy().reshape(D, H, W)) for p in prompts}
    img = rot(imgs[:, 0].cpu().numpy())

    ys, xs = np.nonzero(img.max(0) > img.min() + 0.05 * (img.max() - img.min()))
    brain = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    aspect = (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)
    th = gt["segment Left-Thalamus"].any(0) | gt["segment Right-Thalamus"].any(0)
    ty, tx = [int(v.mean()) for v in np.nonzero(th)]
    half_w = 34; half_h = int(round(half_w * aspect))
    zoom = (slice(ty - half_h, ty + half_h), slice(tx - half_w, tx + half_w))

    cell = 0.78
    fig, axes = plt.subplots(len(slices), 2 * len(STRUCTURES),
                             figsize=(cell * 2 * len(STRUCTURES) + 0.35, cell * aspect * len(slices) + 0.55))
    for k, (p, name, color) in enumerate(STRUCTURES):
        crop = zoom if "Thalamus" in p else brain
        for r, zi in enumerate(slices):
            for j, (lbl, m) in enumerate((("Ground truth", gt), ("Prediction", pred))):
                ax = axes[r, 2 * k + j]
                ax.imshow(img[zi][crop], cmap="gray", interpolation="bilinear")
                sel = m[p][zi][crop]
                rgba = np.zeros(sel.shape + (4,)); rgba[sel, :3] = matplotlib.colors.to_rgb(color); rgba[sel, 3] = 0.8
                ax.imshow(rgba, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(lbl, fontsize=6.5, color=INK2, pad=2)
                if k == 0 and j == 0:
                    ax.set_ylabel(f"Slice {first_slice + zi}", fontsize=7, color=INK)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.86, bottom=0.01, wspace=0.04, hspace=0.04)
    for k, (p, name, color) in enumerate(STRUCTURES):
        l = axes[0, 2 * k].get_position(); rgt = axes[0, 2 * k + 1].get_position()
        x0, x1 = l.x0 + 0.004, rgt.x1 - 0.004
        fig.text((x0 + x1) / 2, 0.955, f"\u201c{p}\u201d", ha="center", va="center", fontsize=5.5, color=INK)
        fig.add_artist(plt.Line2D([x0, x1], [0.925, 0.925], color=color, lw=2.0, transform=fig.transFigure))
    fig.savefig(os.path.join(OUT, "segmentation.pdf"), bbox_inches="tight", dpi=300)
    print(f"wrote segmentation.pdf ({sid}, slices {[first_slice + z for z in slices]})")


# ---------------------------------------------------------------- method diagram
DINK, DINK2 = "#222222", "#666666"
FROZEN = ("#eeeeee", "#8c8c8c")
TRAIN = ("#dce9f8", "#2f6db5")
LAT = ("#fbe4d5", "#cf5a1f")
CAL = ("#dff2ea", "#2a8466")
PANEL = ("#fbfbfb", "#b5b5b5")


def slab(ax, x, yc, w, h, colors, depth=0.8, z=3):
    fill, edge = colors
    y0 = yc - h / 2; dy = depth * 0.6
    ax.add_patch(Polygon([(x + w, y0), (x + w + depth, y0 + dy), (x + w + depth, y0 + h + dy), (x + w, y0 + h)],
                         closed=True, fc=edge, alpha=0.28, ec=edge, lw=0.5, zorder=z - 0.1))
    ax.add_patch(Polygon([(x, y0 + h), (x + depth, y0 + h + dy), (x + w + depth, y0 + h + dy), (x + w, y0 + h)],
                         closed=True, fc=fill, ec=edge, lw=0.5, zorder=z - 0.1))
    ax.add_patch(Rectangle((x, y0), w, h, fc=fill, ec=edge, lw=0.5, zorder=z))
    return x, y0, w, h


def box(ax, x, y, w, h, text, colors, fs=6.5, z=4, r=0.35, lw=0.7):
    fill, edge = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=lw,
                                zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=DINK, zorder=z + 1,
                linespacing=1.25)


def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=PANEL[0], ec=PANEL[1],
                                lw=0.6, ls=(0, (4, 2)), zorder=0))
    ax.text(x + 0.6, y + h - 0.7, title, ha="left", va="top", fontsize=7.2, color=DINK, fontweight="bold", zorder=1)


def arrow(ax, p, q, color=DINK, lw=0.7, z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5.5, color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color=DINK, lw=0.7, z=2):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="butt")


def snow(ax, x, y, fs=6.5):
    ax.text(x, y, "\u2744", fontfamily="DejaVu Sans", fontsize=fs, color="#4f86c6", ha="center", va="center", zorder=7)


def tokens(ax, x, y, n=5, extra=False, s=0.55):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * s, y), s, s, fc=TRAIN[0], ec=TRAIN[1], lw=0.4, zorder=6))
    if extra:
        ax.add_patch(Rectangle((x + n * s, y), s, s, fc=LAT[1], ec=LAT[1], lw=0.4, zorder=6))
    return x + (n + extra) * s


def _draw_overview(data, out):
    img, z, gt = data["img"], data["z"], data["gt"]
    rot = lambda a: np.rot90(a, k=1)
    fig = plt.figure(figsize=(7.2, 3.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 72); ax.set_ylim(0, 35); ax.axis("off")

    # ======================= (a) segmentation network =======================
    panel(ax, 0.2, 10.6, 51.3, 24.2, "(a) Text-conditioned segmentation network")
    yc = 18.9
    for k, s in enumerate([18, 12, 6]):
        x0, y0 = 0.9 + k * 0.8, 14.6 + k * 0.8
        ax.imshow(rot(img[s]), cmap="gray", extent=(x0, x0 + 4.6, y0, y0 + 6.4), zorder=3 + k, interpolation="bilinear")
        ax.add_patch(Rectangle((x0, y0), 4.6, 6.4, fc="none", ec=DINK2, lw=0.4, zorder=3.5 + k))
    ax.text(3.9, 13.9, "slices $x$\n($D{=}40$)", ha="center", va="top", fontsize=6.3)

    enc = [(8.8, 12.0, "1/2"), (11.9, 10.0, "1/4"), (15.0, 8.0, "1/8"), (18.1, 6.0, "1/16"), (21.2, 4.2, "1/32")]
    arrow(ax, (7.7, yc), (8.7, yc))
    E = [slab(ax, x, yc, 0.8, h, FROZEN) for x, h, _ in enc]
    for x, h, s in enc:
        ax.text(x + 0.4, yc - h / 2 - 0.4, s, ha="center", va="top", fontsize=5.6, color=DINK2)
    ax.text(15.0, 11.4, "ResNet-34 encoder  ", ha="center", va="bottom", fontsize=6.4); snow(ax, 18.7, 11.95)

    box(ax, 23.4, yc - 2.5, 6.6, 5.0, "Text-guided\ncross-attention\n(Eq. 1)", TRAIN, fs=6.2)
    arrow(ax, (22.5, yc), (23.3, yc)); arrow(ax, (30.1, yc), (30.9, yc))

    dec = [(31.0, 5.0, "1/16"), (34.1, 7.0, "1/8"), (37.2, 9.0, "1/4"), (40.3, 11.0, "1/2"), (43.4, 12.6, "1/1")]
    D = [slab(ax, x, yc, 0.8, h, TRAIN) for x, h, _ in dec]
    for x, h, s in dec:
        ax.text(x + 0.4, yc - h / 2 - 0.4, s, ha="center", va="top", fontsize=5.6, color=DINK2)
    ax.text(37.6, 11.4, "UNet decoder", ha="center", va="bottom", fontsize=6.4)

    for i, j, ytop in [(0, 3, 31.6), (1, 2, 30.2), (2, 1, 28.4), (3, 0, 26.4)]:
        ex, dx = E[i][0] + 0.4, D[j][0] + 0.4
        ey, dy = E[i][1] + E[i][3] + 0.5, D[j][1] + D[j][3] + 0.5
        lat = i in (2, 3)
        col, lw = (LAT[1], 0.8) if lat else (DINK2, 0.55)
        line(ax, [ex, ex], [ey, ytop], color=col, lw=lw)
        if lat:
            cx, w = (ex + dx) / 2, 11.4
            box(ax, cx - w / 2, ytop - 0.75, w, 1.5,
                f"Coord. cross-attention ({'1/8' if i == 2 else '1/16'}, Eq. 3)", LAT, fs=5.9, r=0.3)
            line(ax, [ex, cx - w / 2], [ytop, ytop], color=col, lw=lw)
            line(ax, [cx + w / 2, dx], [ytop, ytop], color=col, lw=lw)
        else:
            line(ax, [ex, dx], [ytop, ytop], color=col, lw=lw)
        arrow(ax, (dx, ytop), (dx, dy), color=col, lw=lw)

    arrow(ax, (44.6, yc), (45.6, yc))
    box(ax, 45.7, yc - 1.6, 3.4, 3.2, "$1{\\times}1$ conv\nlogits $z$", TRAIN, fs=6.0)
    ax.text(47.4, yc - 2.2, "$\\mathcal{L}_{\\mathrm{BCE}}{+}\\mathcal{L}_{\\mathrm{Dice}}$", ha="center", va="top",
            fontsize=6.0, color=DINK2)

    # ======================= (b) prompt encoding =======================
    panel(ax, 0.2, 0.2, 51.3, 9.8, "(b) Prompt encoding with laterality token")
    ty = 5.4
    box(ax, 0.9, ty - 1.15, 10.4, 2.3, "prompt $t$:\n\u201csegment Right-Thalamus\u201d", ("#ffffff", DINK2), fs=6.0)
    arrow(ax, (11.4, ty), (12.0, ty))
    box(ax, 12.1, ty - 1.0, 5.2, 2.0, "BioBERT   ", FROZEN, fs=6.4); snow(ax, 16.3, ty, fs=5.8)
    arrow(ax, (17.4, ty), (18.9, ty))
    xe = tokens(ax, 19.0, ty - 0.275)
    ax.text((19.0 + xe) / 2, ty + 0.55, "$E_T\\in\\mathbb{R}^{10\\times768}$", ha="center", va="bottom", fontsize=6.0)
    xt = 26.7 - 3.3 / 2 + 0.0
    arrow(ax, (xe + 0.2, ty), (xt - 0.1, ty))
    xe2 = tokens(ax, xt, ty - 0.275, extra=True)
    ax.text(xe2 + 0.5, ty, "$E_T^{+}=[E_T;\\,e_s]$", ha="left", va="center", fontsize=6.2)
    by = 2.0
    line(ax, [5.6, 5.6], [ty - 1.2, by], color=LAT[1], lw=0.8)
    arrow(ax, (5.6, by), (11.5, by), color=LAT[1], lw=0.8)
    box(ax, 11.6, by - 0.75, 6.2, 1.5, "side $s\\in\\{\\varnothing,L,R\\}$", LAT, fs=5.9, r=0.3)
    arrow(ax, (17.4, by), (18.9, by), color=LAT[1], lw=0.8)
    ax.add_patch(Rectangle((19.0, by - 0.275), 0.55, 0.55, fc=LAT[1], ec=LAT[1], lw=0.4, zorder=6))
    ax.text(19.85, by, "learned $e_s$", ha="left", va="center", fontsize=6.0)
    lx = xe2 - 0.275
    line(ax, [23.4, lx], [by, by], color=LAT[1], lw=0.8)
    arrow(ax, (lx, by), (lx, ty - 0.3), color=LAT[1], lw=0.8)
    arrow(ax, (26.7, ty + 0.35), (26.7, yc - 2.55))
    ax.text(27.0, 7.9, "keys/values of every\ncross-attention block", ha="left", va="center", fontsize=5.8,
            color=DINK2, style="italic")

    # notation
    nx, ny, nw, nh = 35.0, 0.75, 16.2, 8.55
    box(ax, nx, ny, nw, nh, "", ("#ffffff", PANEL[1]), r=0.3, lw=0.5)
    ax.text(nx + 0.5, ny + nh - 0.45, "Notation", ha="left", va="top", fontsize=6.2, fontweight="bold", zorder=6)
    cols = [[("$x$", "input slices"), ("$t$", "text prompt"), ("$y$", "ground-truth mask"), ("$z$", "logits"),
             ("$p$", "foreground prob."), ("$\\sigma$", "sigmoid")],
            [("$E_T$", "text embeddings"), ("$s$", "side word"), ("$e_s$", "laterality token"),
             ("$E_T^{+}$", "keys/values"), ("$T, T_t$", "temperatures"), ("$\\alpha$", "smoothing factor")]]
    for c, items_ in enumerate(cols):
        for r_, (sym, desc) in enumerate(items_):
            xx, yy = nx + 0.4 + c * 8.0, ny + nh - 2.05 - r_ * 1.1
            ax.text(xx, yy, sym, ha="left", va="center", fontsize=5.9, zorder=6)
            ax.text(xx + 1.8, yy, desc, ha="left", va="center", fontsize=5.6, color=DINK2, zorder=6)

    # ======================= (c) calibration =======================
    panel(ax, 52.3, 0.2, 19.5, 34.6, "(c) Calibration")
    rows = [("Uncal.", "$p=\\sigma(z)$"), ("TS", "$p=\\sigma(z/T)$"), ("TS-ps", "$p=\\sigma(z/T_t)$"),
            ("LS", "train on $(1{-}\\alpha)y+\\alpha/2$"), ("LS+TS", "$\\sigma(z/T)$ of LS model")]
    bx, by0, bw, bh = 53.0, 21.6, 18.1, 10.6
    box(ax, bx, by0, bw, bh, "", CAL, r=0.4)
    for k, (n_, d_) in enumerate(rows):
        yy = by0 + bh - 1.15 - k * 2.05
        ax.text(bx + 0.6, yy, n_, ha="left", va="center", fontsize=6.3, fontweight="bold", zorder=6)
        ax.text(bx + 4.6, yy, d_, ha="left", va="center", fontsize=6.3, zorder=6)
    ax.text(bx + bw / 2, by0 - 0.35, "$T, T_t$: minimise validation NLL", ha="center", va="top", fontsize=5.8,
            color=DINK2, style="italic")
    line(ax, [49.2, 50.6], [yc, yc], color=CAL[1]); line(ax, [50.6, 50.6], [yc, 26.9], color=CAL[1])
    arrow(ax, (50.6, 26.9), (52.9, 26.9), color=CAL[1])

    p = 1 / (1 + np.exp(-z[12] / 1.1408))
    pr, g, im = rot(p), rot(gt[12]), rot(img[12])
    ys, xs = np.nonzero(g); c0, c1 = int(ys.mean()), int(xs.mean())
    crop = (slice(c0 - 44, c0 + 44), slice(c1 - 48, c1 + 28))
    cxm = bx + bw / 2; wimg = 7.6; himg = wimg * 88 / 76
    ext = (cxm - wimg / 2, cxm + wimg / 2, 9.4, 9.4 + himg)
    arrow(ax, (cxm, by0 - 1.4), (cxm, ext[3] + 0.1), color=CAL[1])
    ax.imshow(im[crop], cmap="gray", extent=ext, zorder=3, interpolation="bilinear", aspect="auto")
    rgba = np.zeros(pr[crop].shape + (4,)); rgba[..., :3] = matplotlib.colors.to_rgb("#2f6db5"); rgba[..., 3] = 0.85 * pr[crop]
    ax.imshow(rgba, extent=ext, zorder=4, interpolation="bilinear", aspect="auto")
    ax.add_patch(Rectangle((ext[0], ext[2]), wimg, himg, fc="none", ec=DINK2, lw=0.4, zorder=5))
    ax.text(cxm, ext[2] - 0.35, "$p$ for $t$ (TS-ps)", ha="center", va="top", fontsize=6.0)

    # legend
    items = [("frozen", FROZEN, True), ("trained", TRAIN, False), ("laterality module (ours)", LAT, False),
             ("calibration", CAL, False)]
    for k, (lbl, col, fr) in enumerate(items):
        x, y = 53.4, 6.2 - k * 1.45
        ax.add_patch(Rectangle((x, y - 0.4), 0.8, 0.8, fc=col[0], ec=col[1], lw=0.6, zorder=5))
        ax.text(x + 1.3, y, lbl, ha="left", va="center", fontsize=6.1)
        if fr:
            snow(ax, x + 4.1, y, fs=5.8)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)



def overview():
    """Method diagram with a real slice and the corrected 4-region model's right-thalamus prediction."""
    sys.path.insert(0, os.getcwd())
    import torch
    from calib_common import TextEncoder, load_model, logits_for_prompts, subjects

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, imgs, masks = next(subjects("oasis-redefined", "test-4", 4))
    model, attn = load_model("checkpoints/checkpoint_4_lat_sd_base/best_model.pth", dev)
    p = "segment Right-Thalamus"
    D, H, W = imgs.shape[0], imgs.shape[2], imgs.shape[3]
    z = logits_for_prompts(model, attn, TextEncoder(dev), imgs.to(dev), [p])[p].cpu().numpy().reshape(D, H, W)
    data = {"img": imgs[:, 0].cpu().numpy(), "z": z, "gt": masks[p].numpy().reshape(D, H, W)}
    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 6.5}):
        _draw_overview(data, os.path.join(OUT, "overview.pdf"))
    print("wrote overview.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "frames":
        frames(4, "segment Right-Thalamus", zoom=True)
        frames(4, "segment Left-Cerebral-White-Matter")
        frames(2, "segment Right-Cerebral-White-Matter")
    else:
        {"reliability": reliability, "qualitative": qualitative, "overview": overview,
         "segmentation": segmentation}[sys.argv[1]]()
