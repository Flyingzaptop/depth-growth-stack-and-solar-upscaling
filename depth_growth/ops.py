"""Depth-growth operators on a plain state dict with per-layer keys ``{prefix}{i}.{name}``.

Both operators only re-arrange copies of trained layers; embeddings, final norm and head
are kept as they are. A *plan* lists, for every layer of the grown model, the index of the
source layer it is copied from:

- stacking (Gong et al. 2019; Du et al. 2024): the whole stack ``copies`` times,
  ``[0..L-1, 0..L-1, ...]``;
- SOLAR depth up-scaling (Kim et al. 2023): copies of the stack with ``m`` layers dropped at
  every seam. Two copies: ``[0..L-m-1] + [m..L-1]``, i.e. ``2L - 2m`` layers. With more
  copies, inner copies lose ``m`` layers at both ends.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import torch

StateDict = dict[str, torch.Tensor]
PREFIX = "layers."


def split_layers(state: Mapping[str, torch.Tensor], prefix: str = PREFIX) -> tuple[StateDict, list[StateDict]]:
    """(tensors outside the layer stack, one dict per layer keyed by the name after ``{prefix}{i}.``).

    Raises if layer indices are not ``0..L-1`` or layers do not share one key set and shapes.
    """
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.(.+)$")
    rest: StateDict = {}
    found: dict[int, StateDict] = {}
    for key, value in state.items():
        m = pattern.match(key)
        if m:
            found.setdefault(int(m.group(1)), {})[m.group(2)] = value
        else:
            rest[key] = value
    if not found:
        raise ValueError(f"no keys of the form '{prefix}<i>.<name>'")
    if sorted(found) != list(range(len(found))):
        raise ValueError(f"layer indices are not contiguous from 0: {sorted(found)}")
    layers = [found[i] for i in range(len(found))]
    ref = {k: tuple(v.shape) for k, v in layers[0].items()}
    for i, layer in enumerate(layers[1:], 1):
        if {k: tuple(v.shape) for k, v in layer.items()} != ref:
            raise ValueError(f"layer {i} has different keys or shapes than layer 0")
    return rest, layers


def join_layers(rest: Mapping[str, torch.Tensor], layers: Sequence[Mapping[str, torch.Tensor]], prefix: str = PREFIX) -> StateDict:
    """Inverse of ``split_layers``."""
    out = dict(rest)
    for i, layer in enumerate(layers):
        out.update({f"{prefix}{i}.{k}": v for k, v in layer.items()})
    return out


def count_layers(state: Mapping[str, torch.Tensor], prefix: str = PREFIX) -> int:
    """Number of layers in the stack."""
    return len(split_layers(state, prefix)[1])


def stack_plan(n_layers: int, copies: int = 2) -> list[int]:
    """Source index of every grown layer when the whole stack is repeated ``copies`` times."""
    if n_layers < 1 or copies < 2:
        raise ValueError("need at least one layer and two copies")
    return list(range(n_layers)) * copies


def solar_plan(n_layers: int, drop: int, copies: int = 2) -> list[int]:
    """Source index of every grown layer for SOLAR depth up-scaling.

    The first copy drops its last ``drop`` layers, the last copy its first ``drop`` layers,
    inner copies both; the pieces are concatenated. ``drop = 0`` is plain stacking.
    """
    if n_layers < 1 or copies < 2 or drop < 0:
        raise ValueError("need n_layers >= 1, copies >= 2, drop >= 0")
    if n_layers - drop < 1 or (copies > 2 and n_layers - 2 * drop < 1):
        raise ValueError(f"dropping {drop} layers per seam leaves an empty copy of {n_layers} layers")
    plan: list[int] = []
    for k in range(copies):
        lo = 0 if k == 0 else drop
        hi = n_layers if k == copies - 1 else n_layers - drop
        plan += range(lo, hi)
    return plan


def solar_drop_for(n_layers: int, target_layers: int, copies: int = 2) -> int:
    """``drop`` that turns ``n_layers`` into ``target_layers`` with ``copies`` copies."""
    excess = copies * n_layers - target_layers
    if excess < 0 or excess % (2 * (copies - 1)):
        raise ValueError(f"{target_layers} layers cannot be reached from {copies} x {n_layers} by equal drops")
    drop = excess // (2 * (copies - 1))
    solar_plan(n_layers, drop, copies)  # validates
    return drop


def seams(plan: Sequence[int]) -> list[int]:
    """Grown-layer positions where the source index does not continue from the previous layer."""
    return [j for j in range(1, len(plan)) if plan[j] != plan[j - 1] + 1]


def apply_plan(state: Mapping[str, torch.Tensor], plan: Sequence[int], prefix: str = PREFIX) -> StateDict:
    """Grown state dict: layer ``j`` is a clone of source layer ``plan[j]``; other tensors cloned."""
    rest, layers = split_layers(state, prefix)
    if not plan or min(plan) < 0 or max(plan) >= len(layers):
        raise ValueError(f"plan refers to layers outside 0..{len(layers) - 1}")
    grown = [{k: v.detach().clone() for k, v in layers[i].items()} for i in plan]
    return join_layers({k: v.detach().clone() for k, v in rest.items()}, grown, prefix)


def stack_depth(state: Mapping[str, torch.Tensor], copies: int = 2, prefix: str = PREFIX) -> StateDict:
    """Stacking: the trained stack repeated ``copies`` times."""
    return apply_plan(state, stack_plan(count_layers(state, prefix), copies), prefix)


def solar_upscale(state: Mapping[str, torch.Tensor], drop: int, copies: int = 2, prefix: str = PREFIX) -> StateDict:
    """SOLAR depth up-scaling: ``copies`` copies with ``drop`` layers removed at every seam."""
    return apply_plan(state, solar_plan(count_layers(state, prefix), drop, copies), prefix)


def check_copies(grown: Mapping[str, torch.Tensor], source: Mapping[str, torch.Tensor], plan: Sequence[int], prefix: str = PREFIX) -> None:
    """Raise unless every grown layer equals its source layer and all other tensors are unchanged."""
    g_rest, g_layers = split_layers(grown, prefix)
    s_rest, s_layers = split_layers(source, prefix)
    if len(g_layers) != len(plan):
        raise AssertionError(f"{len(g_layers)} grown layers for a plan of {len(plan)}")
    if g_rest.keys() != s_rest.keys() or any(not torch.equal(g_rest[k], s_rest[k]) for k in g_rest):
        raise AssertionError("tensors outside the layer stack changed")
    for j, i in enumerate(plan):
        for k, v in g_layers[j].items():
            if not torch.equal(v, s_layers[i][k]):
                raise AssertionError(f"grown layer {j}.{k} differs from source layer {i}")
