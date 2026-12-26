# Depth growth of a trained transformer: stacking and SOLAR depth up-scaling

Two ways to turn a trained `L`-layer transformer into a deeper one by copying its own
layers, so the deeper model starts from trained weights instead of a random
initialisation and then continues pretraining:

- **stacking**: put a copy of the whole layer stack on top of itself;
- **SOLAR depth up-scaling**: take two (or more) copies, drop `m` layers at every seam,
  concatenate.

The operators work on a plain PyTorch state dict whose per-layer tensors are named
`{prefix}{i}.{name}` (default prefix `layers.`), so they apply to most decoder-only
models. A minimal GPT is included for the demo and tests.

## How the operators work

Write the trained model as embedding `E`, layers `f_0 ... f_{L-1}`, head `H`. A *plan* lists,
for every layer of the grown model, which trained layer it is copied from. Embedding,
final norm and head are kept unchanged.

### Stacking

```
plan  = [0, 1, ..., L-1, 0, 1, ..., L-1]            (copies = 2)
model = H . f_{L-1} ... f_0 . f_{L-1} ... f_0 . E
```

The idea goes back to progressive stacking for BERT (Gong et al. 2019), where a model
trained with `L` layers is doubled to `2L` and training continues; Du et al. (2024)
studied the same depth-wise stacking operator for LLM pretraining. With `copies = k` the
stack is repeated `k` times.

### SOLAR depth up-scaling

```
plan = [0, ..., L-m-1] + [m, ..., L-1]               (2L - 2m layers)
```

The first copy loses its last `m` layers and the second copy its first `m` layers. In the
SOLAR paper (Kim et al. 2023) a 32-layer base with `m = 8` gives a 48-layer model, which is
then pretrained further. Dropping layers on both sides of the seam is meant to reduce the
mismatch between the representation the last kept layer of the first copy produces and the
one the first kept layer of the second copy expects. With `copies = k > 2`, inner copies
drop `m` layers at both ends: `k L - 2 m (k - 1)` layers. `m = 0` is plain stacking.
`solar_drop_for(L, target)` finds the `m` that reaches a target depth.

### What growth does not do

Neither operator keeps the model's function: the grown network computes a different map
than the trained one (the same layers are applied twice), so the loss right after growth is
generally not the loss before it, and continued training has to repair the seams. The
included `check_copies` only verifies the structure of the result (every grown layer is an
exact copy of its source layer, nothing else changed); it is not a function-preserving
check. Things you may want to handle in your own training code after growth:

- the layer count in the model config;
- the optimizer: the demo starts a fresh optimizer and learning-rate warm-up;
- depth-dependent details, such as residual-scaling initialisations or per-layer
  learning-rate rules that depend on the layer index.

## Code layout

```
depth_growth/ops.py   split / join a state dict by layer, plans, stack_depth, solar_upscale,
                      solar_drop_for, seams, check_copies
depth_growth/gpt.py   minimal GPT (pre-norm, learned positions, tied head) with `layers.{i}.` keys
demo.py               train a small GPT on bytes, grow it, train on; prints validation loss
grow_checkpoint.py    grow a saved state dict from the command line
tests/test_ops.py     plans, copies, loading into the deeper model, other key prefixes
```

## Requirements

Python 3.10+, `torch >= 2.0`.

```bash
pip install -r requirements.txt
```

## Run on your own data or checkpoint

Demo on a UTF-8 text file (without `--data` it generates a small synthetic text):

```bash
python demo.py --method stack --layers 4 --copies 2 --data my_text.txt
python demo.py --method solar --layers 6 --drop 2 --data my_text.txt --save runs/solar.pt
```

It trains the base model for `--steps`, grows it, and trains the grown model for
`--grow-steps`, printing validation bits per byte at the three points.

Grow an existing checkpoint (a `torch.save` file of a state dict):

```bash
python grow_checkpoint.py base.pt grown.pt --method stack
python grow_checkpoint.py base.pt grown.pt --method solar --drop 8
python grow_checkpoint.py base.pt grown.pt --method solar --target-layers 48
# a checkpoint dict with the weights under "model" and layers named "model.layers.{i}."
python grow_checkpoint.py ckpt.pt grown.pt --method stack --key model --prefix model.layers.
```

From Python:

```python
from depth_growth import solar_upscale, stack_depth

grown = solar_upscale(model.state_dict(), drop=8)          # or stack_depth(state, copies=2)
bigger = MyModel(config_with_more_layers)
bigger.load_state_dict(grown)
```

Tests:

```bash
python tests/test_ops.py
```

## References

- Linyuan Gong, Di He, Zhuohan Li, Tao Qin, Liwei Wang, Tieyan Liu. *Efficient Training of
  BERT by Progressively Stacking.* ICML 2019.
- Wenyu Du et al. *Stacking Your Transformers: A Closer Look at Model Growth for Efficient
  LLM Pre-Training.* 2024.
- Dahyun Kim et al. *SOLAR 10.7B: Scaling Large Language Models with Simple yet Effective
  Depth Up-Scaling.* 2023.
