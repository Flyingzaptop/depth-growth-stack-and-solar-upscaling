"""Grow a saved PyTorch state dict in depth.

    python grow_checkpoint.py small.pt grown.pt --method stack --copies 2
    python grow_checkpoint.py small.pt grown.pt --method solar --drop 8
    python grow_checkpoint.py small.pt grown.pt --method solar --target-layers 48
    python grow_checkpoint.py ckpt.pt grown.pt --method stack --key model --prefix transformer.h.

The input is a ``torch.save`` file holding a state dict (or a dict with the state dict under
``--key``). Per-layer tensors must be named ``{prefix}{i}.{name}``. Only tensors are
rewritten; update the layer count in your model config before loading the result.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from depth_growth.ops import apply_plan, check_copies, count_layers, seams, solar_drop_for, solar_plan, stack_plan


def main() -> None:
    """Load, grow, check the copies, save."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--method", choices=("stack", "solar"), required=True)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--drop", type=int, default=None, help="SOLAR: layers dropped at every seam")
    ap.add_argument("--target-layers", type=int, default=None, help="SOLAR: derive --drop from this depth")
    ap.add_argument("--prefix", default="layers.", help="per-layer key prefix, e.g. 'model.layers.'")
    ap.add_argument("--key", default=None, help="state dict lives under this key of the saved dict")
    a = ap.parse_args()

    blob = torch.load(a.src, map_location="cpu", weights_only=True)
    state = blob[a.key] if a.key else blob
    n = count_layers(state, a.prefix)
    if a.method == "stack":
        plan = stack_plan(n, a.copies)
    else:
        if (a.drop is None) == (a.target_layers is None):
            ap.error("solar needs exactly one of --drop or --target-layers")
        drop = a.drop if a.drop is not None else solar_drop_for(n, a.target_layers, a.copies)
        plan = solar_plan(n, drop, a.copies)
    grown = apply_plan(state, plan, a.prefix)
    check_copies(grown, state, plan, a.prefix)
    if a.key:
        blob = dict(blob)
        blob[a.key] = grown
    else:
        blob = grown
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, a.dst)
    print(f"{a.method}: {n} -> {len(plan)} layers; seams at grown positions {seams(plan)}")
    print(f"plan (source layer of each grown layer): {plan}")
    print(f"saved {a.dst}; set the model's layer count to {len(plan)} before loading")


if __name__ == "__main__":
    main()
