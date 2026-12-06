"""Laterality-aware text conditioning (fix for the left/right confusion).

Two problems made the original model segment the same thalamus for "Left-Thalamus" and "Right-Thalamus":
  1. Frozen BioBERT embeds mirror prompts almost identically (cosine 0.988), so "left" vs "right" is a tiny signal.
  2. Text only enters at the 5x7 bottleneck (stride 32). Both thalami (x ~ 67 and ~ 90 on the 160-pixel axis) fall in
     the same bottleneck cell, so the bottleneck cannot place them on different sides; the skip connections that carry
     the fine spatial detail never see the text.

LateralityConditioning fixes both:
  * a learned laterality token (none / Left / Right, parsed from the prompt) is appended to the BioBERT tokens, and is
    seen by every cross-attention block, including the original bottleneck one;
  * residual cross-attention blocks on the stride-16 and stride-8 encoder features (where the thalami are in different
    cells), whose queries get normalised (x, y) coordinates so "right side" is easy to express. Their output
    projections start at zero, so at initialisation the network is exactly the original architecture.
"""
import torch
from torch import nn

SIDES = {"Left": 1, "Right": 2}  # 0 = no side in the prompt
LEVEL_DIMS = {-2: 256, -3: 128}  # smp resnet34 encoder channels at stride 16 and stride 8


def side_index(prompt):
    for word, i in SIDES.items():
        if word in prompt:
            return i
    return 0


def coord_grid(b, h, w, like):
    ys = torch.linspace(-1, 1, h, device=like.device, dtype=like.dtype)
    xs = torch.linspace(-1, 1, w, device=like.device, dtype=like.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gy, gx]).unsqueeze(0).expand(b, -1, -1, -1)


class CoordCrossAttention(nn.Module):
    """Residual single-head cross-attention; visual queries see their (y, x) position."""

    def __init__(self, feat_dim, text_dim, proj_dim):
        super().__init__()
        self.query_proj = nn.Conv2d(feat_dim + 2, proj_dim, kernel_size=1)
        self.key_proj = nn.Linear(text_dim, proj_dim)
        self.value_proj = nn.Linear(text_dim, proj_dim)
        self.out_proj = nn.Conv2d(proj_dim, feat_dim, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)  # starts as the identity
        self.scale = float(proj_dim ** 0.5)

    def forward(self, feat, text):
        b, _, h, w = feat.shape
        q = self.query_proj(torch.cat([feat, coord_grid(b, h, w, feat)], 1)).flatten(2).transpose(1, 2)  # [B, HW, P]
        k, v = self.key_proj(text), self.value_proj(text)  # [B, L, P]
        attn = torch.softmax(q @ k.transpose(1, 2) / self.scale, dim=-1)
        return feat + self.out_proj((attn @ v).transpose(1, 2).reshape(b, -1, h, w))


class LateralityConditioning(nn.Module):
    def __init__(self, text_dim, proj_dim, level_dims=None):
        super().__init__()
        level_dims = level_dims or LEVEL_DIMS
        self.side = nn.Embedding(len(SIDES) + 1, text_dim)
        nn.init.normal_(self.side.weight, std=0.5)  # roughly the scale of BioBERT hidden states
        self.blocks = nn.ModuleDict({str(lvl): CoordCrossAttention(dim, text_dim, proj_dim)
                                     for lvl, dim in level_dims.items()})

    def tokens(self, text_emb, prompt):
        """[1, L, D] BioBERT tokens -> [1, L+1, D] with the laterality token appended."""
        i = torch.tensor([side_index(prompt)], device=text_emb.device)
        return torch.cat([text_emb, self.side(i).unsqueeze(0).to(text_emb.dtype)], dim=1)

    def forward(self, feats, tokens):
        """Condition the skip features; feats is the encoder's list of feature maps (returns a new list)."""
        feats = list(feats)
        for lvl, block in self.blocks.items():
            f = feats[int(lvl)]
            feats[int(lvl)] = block(f, tokens.expand(f.shape[0], -1, -1))
        return feats


def condition(feats, text_emb, prompt, cross_attn, laterality=None):
    """Shared forward for training and evaluation: optional laterality conditioning, then the bottleneck attention."""
    feats = list(feats)
    if laterality is not None:
        text_emb = laterality.tokens(text_emb, prompt)
        feats = laterality(feats, text_emb)
    feats[-1] = cross_attn(feats[-1], text_emb.expand(feats[-1].shape[0], -1, -1))
    return feats
