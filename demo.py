"""Train a small GPT, grow it in depth (stack or SOLAR), keep training the grown model.

    python demo.py --method stack --layers 4 --copies 2
    python demo.py --method solar --layers 4 --drop 1 --data my_text.txt

Tokens are UTF-8 bytes. Without ``--data`` a small synthetic text is generated in memory.
The script prints validation loss before growth, right after it, and after
``--grow-steps`` further steps; growing restarts the optimizer.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch

from depth_growth.gpt import GPT, GPTConfig
from depth_growth.ops import apply_plan, check_copies, seams, solar_plan, stack_plan


def synthetic_text(n_lines: int = 4000, seed: int = 0) -> str:
    """Lines of a tiny template language (counting and simple sums)."""
    r = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        a, b = r.randint(0, 50), r.randint(0, 50)
        start = r.randint(0, 20)
        lines.append(r.choice([
            f"{a} plus {b} is {a + b}.",
            "count: " + " ".join(str(start + i) for i in range(r.randint(3, 8))),
            f"the {r.choice(['red', 'blue', 'green'])} {r.choice(['box', 'cup', 'key'])} is {r.choice(['here', 'there', 'gone'])}.",
        ]))
    return "\n".join(lines) + "\n"


def get_data(path: Path | None) -> tuple[torch.Tensor, torch.Tensor]:
    """(train, validation) byte tensors; the last 10 % is validation."""
    raw = path.read_bytes() if path else synthetic_text().encode("utf-8")
    data = torch.tensor(list(raw), dtype=torch.long)
    cut = int(0.9 * len(data))
    return data[:cut], data[cut:]


def batch(data: torch.Tensor, size: int, ctx: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows -> (inputs, next-byte targets)."""
    start = torch.randint(0, len(data) - ctx - 1, (size,), generator=gen).tolist()
    rows = torch.stack([data[s : s + ctx + 1] for s in start])
    return rows[:, :-1], rows[:, 1:]


@torch.no_grad()
def evaluate(model: GPT, data: torch.Tensor, args: argparse.Namespace) -> float:
    """Validation loss in bits per byte over fixed batches."""
    model.eval()
    gen = torch.Generator().manual_seed(99)
    loss = sum(float(model.loss(*batch(data, args.batch, args.ctx, gen))) for _ in range(args.eval_batches))
    model.train()
    return loss / args.eval_batches / math.log(2)


def train(model: GPT, data: torch.Tensor, steps: int, args: argparse.Namespace, seed: int) -> None:
    """Plain AdamW with a short warm-up; a fresh optimizer every call."""
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
        loss = model.loss(*batch(data, args.batch, args.ctx, gen))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def main() -> None:
    """Base training, growth, continued training; prints validation bits per byte."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=("stack", "solar"), default="stack")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--drop", type=int, default=1, help="SOLAR: layers dropped at every seam")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300, help="steps before growth")
    ap.add_argument("--grow-steps", type=int, default=150, help="steps after growth")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--eval-batches", type=int, default=10)
    ap.add_argument("--data", type=Path, default=None, help="UTF-8 text file (default: synthetic)")
    ap.add_argument("--save", type=Path, default=None, help="write the grown state dict here")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train_data, val_data = get_data(args.data)
    cfg = GPTConfig(dim=args.dim, n_layers=args.layers, n_heads=args.heads, ctx=args.ctx)
    small = GPT(cfg)
    train(small, train_data, args.steps, args, seed=args.seed)
    before = evaluate(small, val_data, args)

    if args.method == "stack":
        plan = stack_plan(cfg.n_layers, args.copies)
    else:
        plan = solar_plan(cfg.n_layers, args.drop, args.copies)
    state = small.state_dict()
    grown_state = apply_plan(state, plan)
    check_copies(grown_state, state, plan)
    big = GPT(cfg.with_layers(len(plan)))
    big.load_state_dict(grown_state)
    after = evaluate(big, val_data, args)
    train(big, train_data, args.grow_steps, args, seed=args.seed + 1)
    final = evaluate(big, val_data, args)

    print(f"method {args.method}: {cfg.n_layers} -> {len(plan)} layers, plan {plan}, seams at {seams(plan)}")
    rows = [(f"base model, after {args.steps} steps", before), ("grown model, before any step", after),
            (f"grown model, after {args.grow_steps} more steps", final)]
    for label, value in rows:
        print(f"val bits/byte  {label:40s} {value:.4f}")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(big.state_dict(), args.save)


if __name__ == "__main__":
    main()
