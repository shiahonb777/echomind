"""Shared benchmark utilities used by honest_bench.py.

Two pieces extracted from the previous ``bench.py`` / ``m3_bench.py``:

  - ``_measure_flops_via_counter``: dispatch-level FLOPs counting via
    PyTorch's built-in FlopCounterMode. Counts forward, backward, and a
    small overhead estimate per training step.
  - ``slice_dataset``: take a contiguous prefix of a PackedDataset for
    fast iteration. Used by honest_bench's ``--frac`` flag.

Per the project's evaluation honesty contract: any analytic counter that
walks ``nn.Module`` subtrees misses ``einsum`` / ``F.linear`` / ``fft`` /
``scaled_dot_product_attention``. We use ``FlopCounterMode`` which counts
at the dispatch level and so is correct regardless of how the model is
structured.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from echomind.data import PackedDataset


def _measure_flops_via_counter(
    model: torch.nn.Module,
    forward_fn,
    idx: torch.Tensor,
    target: torch.Tensor,
    measure_backward: bool = True,
) -> Dict[str, int]:
    """Run forward (and optional backward) under FlopCounterMode.

    Two passes:
      1. Forward-only under no_grad (for fwd FLOPs alone).
      2. Forward+backward (combined fwd + bwd FLOPs).
    Backward FLOPs are recovered as the difference.

    Returns a dict with keys
        forward_total, backward, fwd_plus_bwd, dequant, overhead,
        total_per_step
    """
    model.zero_grad(set_to_none=True)

    fwd_counter = FlopCounterMode(display=False, depth=None)
    with fwd_counter, torch.no_grad():
        forward_fn(idx)
    fwd_total = int(fwd_counter.get_total_flops())

    if not measure_backward:
        return {
            "forward_total": fwd_total, "backward": 0, "dequant": 0,
            "overhead": 0, "total_per_step": fwd_total,
        }

    combined_counter = FlopCounterMode(display=False, depth=None)
    with combined_counter:
        out = forward_fn(idx)
        if out.dim() <= 1:
            # forward_fn may already return a scalar loss (sampled softmax)
            loss = out
        else:
            loss = F.cross_entropy(
                out.reshape(-1, out.size(-1)), target.reshape(-1)
            )
        loss.backward()
    fwd_plus_bwd = int(combined_counter.get_total_flops())
    bwd_only = max(0, fwd_plus_bwd - fwd_total)
    overhead = int(0.05 * fwd_plus_bwd)
    return {
        "forward_total": fwd_total,
        "backward": bwd_only,
        "fwd_plus_bwd": fwd_plus_bwd,
        "dequant": 0,
        "overhead": overhead,
        "total_per_step": fwd_plus_bwd + overhead,
    }


def slice_dataset(ds: PackedDataset, frac: float) -> PackedDataset:
    """Return a PackedDataset using only the first ``frac`` of the tokens.

    Always returns at least a one-window prefix.
    """
    n = max(ds.window + 1, int(len(ds.tokens) * frac))
    return PackedDataset(ds.tokens[:n].copy(), ds.seq_len)
