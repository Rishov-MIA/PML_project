import torch
from pathlib import Path

# ----------------------------------------------------------------------
# 1) >>>>>  EDIT THESE TWO LINES  <<<<<
CKPT_A = Path("checkpoints/unet_decoder_only_20.pth")
CKPT_B = Path("checkpoints/test.pth")
# ----------------------------------------------------------------------

TOL  = 1e-6      # ignore layers whose max |Δ| ≤ TOL
TOPK = 10        # how many changed layers to print

# ----------------------------------------------------------------------
def load_state_dict(path):
    ckpt = torch.load(path, map_location="cpu")
    return ckpt["model_state_dict"] if (
        isinstance(ckpt, dict) and "model_state_dict" in ckpt
    ) else ckpt

def diff_ckpts(path_a, path_b):
    sd_a, sd_b = load_state_dict(path_a), load_state_dict(path_b)
    keys_a, keys_b = set(sd_a), set(sd_b)

    only_a, only_b = keys_a - keys_b, keys_b - keys_a
    shape_mismatch, val_changed = [], []

    for k in (keys_a & keys_b):
        ta, tb = sd_a[k], sd_b[k]
        if ta.shape != tb.shape:
            shape_mismatch.append((k, ta.shape, tb.shape))
            continue
        if torch.is_floating_point(ta):
            diff   = (ta - tb).abs()
            max_d  = diff.max().item()
            if max_d > TOL:
                val_changed.append({
                    "key"   : k,
                    "maxΔ"  : max_d,
                    "meanΔ": diff.mean().item(),
                    "minA" : ta.min().item(),
                    "maxA" : ta.max().item(),
                    "minB" : tb.min().item(),
                    "maxB" : tb.max().item(),
                })

    val_changed.sort(key=lambda d: d["maxΔ"], reverse=True)

    # -------------------- report --------------------
    print(f"\nComparing:\n  A = {path_a}\n  B = {path_b}\n")
    print(f"Keys only in A : {len(only_a)}")
    print(f"Keys only in B : {len(only_b)}")
    print(f"Shape changed : {len(shape_mismatch)}")
    print(f"Value changed : {len(val_changed)} (tol={TOL})\n")

    if only_a:
        print("— keys only in A —")
        for k in sorted(only_a)[:10]:
            print(" ", k)
        if len(only_a) > 10: print("  ...")

    if only_b:
        print("— keys only in B —")
        for k in sorted(only_b)[:10]:
            print(" ", k)
        if len(only_b) > 10: print("  ...")

    if shape_mismatch:
        print("— shape mismatches —")
        for k, sa, sb in shape_mismatch[:10]:
            print(f" {k:50s}  {sa} -> {sb}")
        if len(shape_mismatch) > 10: print("  ...")

    if val_changed:
        print(f"— top {TOPK} layers by |Δ|max —")
        for row in val_changed[:TOPK]:
            print(f" {row['key']:50s} "
                  f"minA={row['minA']:+.3e}  maxA={row['maxA']:+.3e}  "
                  f"minB={row['minB']:+.3e}  maxB={row['maxB']:+.3e}  "
                  f"maxΔ={row['maxΔ']:.3e}  meanΔ={row['meanΔ']:.3e}")

# ----------------------------------------------------------------------
diff_ckpts(CKPT_A, CKPT_B)