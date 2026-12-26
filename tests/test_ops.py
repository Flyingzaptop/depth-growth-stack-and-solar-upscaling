"""Checks for the stacking and SOLAR operators. Run ``python tests/test_ops.py`` (or pytest)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from depth_growth.gpt import GPT, GPTConfig  # noqa: E402
from depth_growth.ops import (  # noqa: E402
    apply_plan,
    check_copies,
    count_layers,
    seams,
    solar_drop_for,
    solar_plan,
    solar_upscale,
    split_layers,
    stack_depth,
    stack_plan,
)

CFG = GPTConfig(vocab=64, dim=32, n_layers=4, n_heads=4, ctx=16)


def _model() -> GPT:
    torch.manual_seed(0)
    return GPT(CFG)


def _raises(fn: object, *args: object) -> bool:
    try:
        fn(*args)  # type: ignore[operator]
    except ValueError:
        return True
    return False


def test_plans() -> None:
    assert stack_plan(3, 2) == [0, 1, 2, 0, 1, 2]
    assert stack_plan(2, 3) == [0, 1, 0, 1, 0, 1]
    assert solar_plan(4, 1) == [0, 1, 2, 1, 2, 3]
    assert solar_plan(32, 8) == list(range(24)) + list(range(8, 32))  # the paper's 32 -> 48 case
    assert solar_plan(5, 1, copies=3) == [0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4]
    assert solar_plan(4, 0) == stack_plan(4)
    assert seams(stack_plan(3)) == [3] and seams(solar_plan(4, 1)) == [3]


def test_solar_drop_for() -> None:
    assert solar_drop_for(32, 48) == 8
    assert solar_drop_for(5, 11, copies=3) == 1
    assert _raises(solar_drop_for, 4, 7)  # odd excess
    assert _raises(solar_plan, 4, 4)  # empty copy
    assert _raises(solar_plan, 4, 2, 3)  # empty inner copy


def test_stack_and_solar_copy_layers() -> None:
    state = _model().state_dict()
    for grown, plan in ((stack_depth(state), stack_plan(4)), (solar_upscale(state, 1), solar_plan(4, 1))):
        check_copies(grown, state, plan)
        assert count_layers(grown) == len(plan)
        torch.testing.assert_close(grown["layers.4.qkv.weight"], state[f"layers.{plan[4]}.qkv.weight"])


def test_grown_model_loads_and_trains() -> None:
    small = _model()
    for plan in (stack_plan(4), solar_plan(4, 1)):
        big = GPT(CFG.with_layers(len(plan)))
        big.load_state_dict(apply_plan(small.state_dict(), plan))
        x = torch.randint(0, 64, (2, 16))
        big.loss(x[:, :-1], x[:, 1:]).backward()
        assert all(p.grad is not None for p in big.parameters())


def test_grown_tensors_are_independent() -> None:
    state = _model().state_dict()
    grown = stack_depth(state)
    grown["layers.0.fc.weight"].add_(1.0)
    assert not torch.equal(grown["layers.0.fc.weight"], grown["layers.4.fc.weight"])
    assert not torch.equal(grown["layers.0.fc.weight"], state["layers.0.fc.weight"])


def test_other_prefix_and_validation() -> None:
    state = {f"model.h.{i}.w": torch.full((2,), float(i)) for i in range(3)} | {"emb": torch.zeros(3)}
    grown = solar_upscale(state, 1, prefix="model.h.")
    assert [float(grown[f"model.h.{j}.w"][0]) for j in range(4)] == [0.0, 1.0, 1.0, 2.0]
    _, layers = split_layers(grown, "model.h.")
    assert len(layers) == 4
    assert _raises(split_layers, {"layers.0.w": torch.zeros(1), "layers.2.w": torch.zeros(1)})
    assert _raises(split_layers, {"layers.0.w": torch.zeros(1), "layers.1.w": torch.zeros(2)})


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
