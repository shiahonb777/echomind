"""Multi-Query Associative Recall (MQAR) — diagnostic for in-context lookup.

Reference: Zoology (Arora et al. 2023, "Zoology: Measuring and Improving Recall
in Efficient Language Models"). MQAR is the cleanest test we have for whether
a token-mixing operator can do in-context key→value lookup, which is exactly
the capability that data-independent convolutions (FNet, Hyena base, S4)
struggle with and that attention solves trivially.

Sequence layout (no separator tokens — keep V exactly = vocab_size):

    [ k1 v1 k2 v2 ... kN vN | q1 a1 q2 a2 ... qQ aQ ]
       <----- prefix ------>   <------ queries ----->

  - keys  : N distinct integers sampled from [0, V)
  - values: N integers sampled from [0, V) (may repeat)
  - each q_j is a key randomly drawn from {k1..kN}; the correct a_j is the
    matching v_i.
  - total length T = 2*N + 2*Q

LM loss / accuracy is scored ONLY at the answer positions (2N, 2N+2, ...
in the shifted-target frame).

We expose two consumer-friendly objects:
  - MQARDataset   :  callable that yields (idx, target) where target is -100
                     everywhere except at the answer positions
  - mqar_accuracy :  argmax accuracy on answer positions
  - mqar_loss     :  CE on answer positions (only)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MQARConfig:
    vocab_size: int = 8192
    num_kv_pairs: int = 8
    num_queries: int = 8
    # Total sequence length is derived: T = 2*(N+Q).

    # When True, keys are sampled from the LOWER half of the vocab and
    # values from the UPPER half. This aligns the MQAR distribution with
    # the chain-of-lookup data in icl_eval._build_indirect_batch, so
    # models trained on chain tasks transfer cleanly to standard MQAR.
    # Default False keeps backward compatibility (random vocab for both).
    split_namespace: bool = False

    @property
    def seq_len(self) -> int:
        return 2 * (self.num_kv_pairs + self.num_queries)


class MQARDataset:
    """Generator of MQAR examples.

    Stateless w.r.t. samples — every call to `sample_batch` synthesizes fresh
    examples using the provided RNG. There is no train/test split because the
    distribution is closed-form; we just hold out a fixed RNG seed for the
    eval set.
    """

    def __init__(self, cfg: MQARConfig):
        if cfg.num_kv_pairs < 1:
            raise ValueError("num_kv_pairs must be >= 1")
        if cfg.num_queries < 1:
            raise ValueError("num_queries must be >= 1")
        if cfg.vocab_size < cfg.num_kv_pairs:
            raise ValueError("vocab_size must be >= num_kv_pairs (keys are unique)")
        self.cfg = cfg

    @property
    def seq_len(self) -> int:
        return self.cfg.seq_len

    def _build_one(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        if c.split_namespace:
            half = c.vocab_size // 2
            if half < c.num_kv_pairs:
                raise ValueError(
                    f"vocab_size={c.vocab_size} too small for "
                    f"num_kv_pairs={c.num_kv_pairs} with split_namespace; "
                    f"need vocab_size >= 2 * num_kv_pairs"
                )
            keys = rng.choice(half, size=c.num_kv_pairs, replace=False)
            values = rng.integers(half, c.vocab_size, size=c.num_kv_pairs)
        else:
            keys = rng.choice(c.vocab_size, size=c.num_kv_pairs, replace=False)
            values = rng.integers(0, c.vocab_size, size=c.num_kv_pairs)

        prefix = np.empty(2 * c.num_kv_pairs, dtype=np.int64)
        prefix[0::2] = keys
        prefix[1::2] = values

        q_idx = rng.integers(0, c.num_kv_pairs, size=c.num_queries)
        q_keys = keys[q_idx]
        q_vals = values[q_idx]

        queries = np.empty(2 * c.num_queries, dtype=np.int64)
        queries[0::2] = q_keys
        queries[1::2] = q_vals

        seq = np.concatenate([prefix, queries])  # (T,)
        return seq, q_idx  # we don't actually need q_idx beyond construction

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (idx, target):

          idx    : (B, T-1) int64  — model input
          target : (B, T-1) int64  — -100 except at answer positions

        Convention follows the rest of the codebase: training reads
        ``batch[:, :-1]`` / ``batch[:, 1:]`` from a length-T window.
        """
        c = self.cfg
        T = c.seq_len
        seqs = np.empty((batch_size, T), dtype=np.int64)
        for b in range(batch_size):
            seqs[b], _ = self._build_one(rng)

        idx = torch.from_numpy(seqs[:, :-1].copy())
        target = torch.full((batch_size, T - 1), -100, dtype=torch.int64)

        # Answer-value positions in the full length-T sequence are at
        # 2N+1, 2N+3, ..., 2N+2Q-1. In the (T-1)-length target frame
        # (= seq[1:]), these map to indices 2N, 2N+2, ..., 2N+2Q-2.
        offset = 2 * c.num_kv_pairs
        ans_positions = np.arange(c.num_queries) * 2 + offset
        target[:, ans_positions] = torch.from_numpy(seqs[:, ans_positions + 1])
        return idx, target


def _logits_from(model, idx: torch.Tensor):
    """Run model(idx) and return logits (B, T, V), supporting both
    EchoMind (returns EchoOutput) and TransformerBaseline (returns logits)."""
    out = model(idx) if not _is_echomind(model) else model(
        idx, layer_local=False, return_layer_logits=False, return_final_logits=True
    )
    if hasattr(out, "final_logits"):
        return out.final_logits
    return out


def _is_echomind(model) -> bool:
    return type(model).__name__ == "EchoMind"


@torch.no_grad()
def mqar_accuracy(model, dataset: MQARDataset, batch_size: int, n_batches: int,
                  device, rng: Optional[np.random.Generator] = None) -> float:
    """Argmax accuracy on answer positions only."""
    if rng is None:
        rng = np.random.default_rng(0)
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    for _ in range(n_batches):
        idx, target = dataset.sample_batch(batch_size, rng)
        idx = idx.to(device)
        target = target.to(device)
        logits = _logits_from(model, idx)
        pred = logits.argmax(dim=-1)
        mask = target != -100
        correct += int(((pred == target) & mask).sum().item())
        total += int(mask.sum().item())
    if was_training:
        model.train()
    return correct / max(total, 1)


def mqar_loss(model, idx: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CE loss on answer positions only.

    idx, target : already on device. target uses -100 to mark non-scored
    positions. Returns scalar (averaged over scored tokens).
    """
    logits = _logits_from(model, idx)
    B, T, V = logits.shape
    return F.cross_entropy(
        logits.reshape(-1, V), target.reshape(-1),
        ignore_index=-100, reduction="mean",
    )
