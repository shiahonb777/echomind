"""Induction-head diagnostic on real text.

The classic induction-head pattern (Olsson et al. 2022): given a sequence
that contains "[A] [B] ... [A]", the model should predict "[B]" as the
continuation of the second "[A]". Whether this circuit forms in a model is
the single best predictor of in-context learning ability — and unlike MQAR,
it can be measured directly on natural text.

What we measure:
    For each evaluation window (T tokens of WikiText-2 / your corpus), find
    every position i where:
        - token at i has appeared earlier as some token at j < i, and
        - the token at j+1 is well-defined (i.e. j+1 < i)
    For the LAST such occurrence of each token (matching Olsson's
    "induction position" definition), the *induction prediction* at i is
    the token at j+1. We score the model's argmax at position i against
    that induction prediction:

        induction_top1   = argmax(logits[:, i, :]) == token[j+1]   (boolean)
        induction_logp   = log p(token[j+1] | context_<=i)

The two numbers tell different stories:
  - top1: does the model output the induction-pattern continuation as
    its single most likely token?
  - logp: how much probability mass does it put on the induction
    continuation, regardless of where it sits in the ranking?

Both are evaluated on the SAME windows used for honest_bpb so the comparison
is fair across architectures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import PackedDataset


@dataclass
class InductionResult:
    induction_top1: float       # argmax accuracy at induction positions
    induction_logp: float       # mean log p (nats) of induction targets
    n_induction_positions: int  # how many positions were scored
    n_windows: int              # how many evaluation windows
    coverage: float             # fraction of all positions that were scored


def _find_induction_positions(seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Find induction positions in one sequence.

    Returns (idx, target) where, for each scored position i in idx,
    target is the token that would complete the induction pattern
    [A] [B] ... [A] -> [B].

    We use the MOST RECENT prior occurrence (last match) per Olsson 2022.
    A position i contributes if and only if:
        - some j < i exists with seq[j] == seq[i]
        - j+1 < i (so that seq[j+1] is in the prefix, not seq[i] itself)

    This is the strict definition; positions where the only prior
    occurrence is at j = i-1 are NOT scored (the model would just need
    to copy the immediate previous token, which is a unigram cue, not
    induction).
    """
    last_seen = {}
    idx_list = []
    target_list = []
    n = len(seq)
    if n == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    last_seen[int(seq[0])] = 0
    for i in range(1, n):
        tok = int(seq[i])
        if tok in last_seen:
            j = last_seen[tok]
            if j + 1 < i:
                idx_list.append(i)
                target_list.append(int(seq[j + 1]))
        last_seen[tok] = i
    return (np.asarray(idx_list, dtype=np.int64),
            np.asarray(target_list, dtype=np.int64))


def _logits_from(model, idx: torch.Tensor) -> torch.Tensor:
    if type(model).__name__ == "EchoMind":
        out = model(idx, layer_local=False, return_layer_logits=False,
                    return_final_logits=True)
        return out.final_logits
    out = model(idx)
    if hasattr(out, "final_logits"):
        return out.final_logits
    return out


@torch.no_grad()
def induction_score(
    model,
    dataset: PackedDataset,
    batch_size: int,
    device,
    max_windows: Optional[int] = None,
) -> InductionResult:
    """Score induction-head behavior on a PackedDataset.

    Iterates the dataset's sequential_batches() so the windows are exactly
    those used by ``echomind.eval.evaluate``. Scoring is done at the
    induction positions found per-window (so we never look across window
    boundaries — same restriction the model has).

    ``max_windows`` caps total windows scored (None = all). Useful when the
    test set is large; the metric is well-defined for any finite number of
    windows because each window's induction positions are independent.
    """
    was_training = model.training
    model.eval()

    total_correct = 0
    total_positions = 0
    total_logp = 0.0
    n_windows = 0
    total_token_positions = 0

    for batch in dataset.sequential_batches(batch_size):
        if max_windows is not None and n_windows >= max_windows:
            break
        b = batch.to(device)
        # batch: (B, T+1); model takes (B, T), targets are batch[:, 1:]
        idx = b[:, :-1]
        # Compute logits ONCE per window
        logits = _logits_from(model, idx)             # (B, T, V)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        seqs = b.cpu().numpy()

        for bi in range(seqs.shape[0]):
            if max_windows is not None and n_windows >= max_windows:
                break
            seq = seqs[bi]                             # (T+1,)
            n_windows += 1
            total_token_positions += seq.shape[0] - 1  # positions in target frame
            # induction positions in the FULL window (length T+1)
            ind_pos, ind_tgt = _find_induction_positions(seq)
            if ind_pos.size == 0:
                continue
            # We want logits at position i-1 in the input (which predicts
            # token i). induction position i in the (T+1)-length seq
            # corresponds to row (i-1) in logits[bi] = log_probs[bi, i-1, :].
            input_rows = ind_pos - 1
            valid = input_rows >= 0
            input_rows = input_rows[valid]
            ind_tgt = ind_tgt[valid]
            if input_rows.size == 0:
                continue
            row_idx = torch.from_numpy(input_rows).to(device)
            tgt_idx = torch.from_numpy(ind_tgt).to(device)
            slice_logp = log_probs[bi, row_idx]                    # (k, V)
            slice_logits = logits[bi, row_idx]                     # (k, V)
            pred = slice_logits.argmax(dim=-1)
            total_correct += int((pred == tgt_idx).sum().item())
            total_logp += float(slice_logp.gather(1, tgt_idx.unsqueeze(1)).sum().item())
            total_positions += int(input_rows.size)

    if was_training:
        model.train()
    if total_positions == 0:
        return InductionResult(0.0, float("-inf"), 0, n_windows, 0.0)
    return InductionResult(
        induction_top1=total_correct / total_positions,
        induction_logp=total_logp / total_positions,
        n_induction_positions=total_positions,
        n_windows=n_windows,
        coverage=total_positions / max(total_token_positions, 1),
    )
