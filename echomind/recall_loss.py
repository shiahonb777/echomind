"""Recall-pressure auxiliary loss.

The empirical finding from the previous round: hybrid (FFT + 1 attn at top)
has the *capacity* for in-context recall (it solves MQAR 100% from
scratch), but WikiText-2 perplexity gradient does not pressure that
capacity to materialize as a working recall circuit. After 600+ steps of
WikiText-2 training, the attn layer learns local statistics, NOT
key->value lookup. Zero-shot MQAR transfer drops to 0%.

This module fixes that by injecting a small synthetic-recall signal during
WikiText-2 training. Every step we also compute a CE loss on a fresh
batch of MQAR-style sequences using the model's REAL vocab and embeddings;
the gradient flows through the same parameters as the LM loss, forcing the
recall circuit to form alongside the LM circuit.

This is the smallest possible recall-pressure intervention:
    - no data preprocessing (synthetic batches are generated on the fly)
    - shares vocab/embeddings with the LM (no extra parameters)
    - one extra forward+backward per step on a small auxiliary batch
    - controllable weight (default 0.05; recall is auxiliary, not primary)

If our hypothesis is right, models trained with recall_pressure_weight > 0
will:
    1. retain or improve WikiText-2 bpb
    2. show a non-trivial induction_top1 score on WikiText-2 (the attn
       layer is now wired to do recall, not just local mixing)
    3. transfer zero-shot to MQAR with high accuracy

If our hypothesis is wrong, recall pressure will hurt WikiText-2 bpb
without delivering ICL gains, and that's also a real result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .mqar import MQARConfig, MQARDataset


@dataclass
class RecallPressureConfig:
    """Configuration for the recall-pressure auxiliary loss."""

    # Weight applied to the auxiliary loss before adding to the main LM
    # loss. Small (default 0.05): the goal is to bias the optimization
    # toward circuits that ALSO do recall, not to dominate.
    weight: float = 0.05

    # Number of synthetic recall sequences in each step. Keep small to
    # keep wall-clock overhead under ~10%.
    batch_size: int = 4

    # MQAR difficulty: number of (key, value) pairs and how many queries.
    # Must satisfy: 2*(num_kv_pairs + num_queries) <= main seq_len.
    num_kv_pairs: int = 8
    num_queries: int = 8

    # If True, vary num_kv_pairs across [2, num_kv_pairs] each step. This
    # exposes the model to a curriculum of recall difficulties and is
    # closer to what a natural-text "induction head" needs to handle.
    randomize_difficulty: bool = True

    # When True, the DIRECT (non-indirect) MQAR samples used for recall
    # pressure draw keys from the lower vocab half and values from the
    # upper half — same distribution as the chain task in icl_eval.
    # This makes direct + chain training cover the same data family,
    # allowing one fused training run to cover both eval distributions.
    split_namespace: bool = False

    # Random seed offset; seeded by (cfg.seed + step + offset) so different
    # training seeds get different recall data.
    seed_offset: int = 17_000

    # Optional: also include chain-of-lookup tasks in the synthetic batch.
    # When > 0, we mix in ``indirect_frac`` fraction of indirect (chain
    # length = ``indirect_chain_len``) recall examples. This forces the
    # model to learn multi-hop in-context lookup, not just direct match.
    indirect_frac: float = 0.0           # 0 disables
    indirect_chain_len: int = 2
    # When non-empty, indirect batches sample chain_len uniformly from
    # this list each time (overrides ``indirect_chain_len``). Lets a
    # single training run cover chain_len in {1, 2, 3, ...} simultaneously,
    # which empirically gives a stronger multi-hop circuit than training
    # on a single chain depth.
    indirect_chain_lens: tuple = ()
    # Number of keys used for the indirect / chain-of-lookup task.
    # With chain_len=2 and only 3 keys, chance accuracy is 1/3=33% and
    # the search space is very small — useful for sample-efficiency
    # studies. Default keeps it equal to num_kv_pairs for backward
    # compatibility; set explicitly to a small value to make the
    # task tractable at small training budgets.
    indirect_num_kv_pairs: int = 0       # 0 = use num_kv_pairs
    indirect_num_queries: int = 0        # 0 = use num_queries

    # Schedule: don't start mixing indirect tasks until step >=
    # ``indirect_start_step``. Lets the model build a working direct
    # recall circuit first, then introduces composition. Empirically
    # important: a model that hasn't learned direct lookup yet cannot
    # learn chain-of-lookup, and forcing both at once destroys both.
    indirect_start_step: int = 0

    # Difficulty curriculum starts at ``num_kv_pairs_min`` and grows up
    # to num_kv_pairs as training proceeds. When None, defaults to 2 and
    # randomize_difficulty=True samples uniformly across [min, max] each
    # step. Setting min=max disables the curriculum.
    num_kv_pairs_min: int = 2

    def derive_seq_len(self) -> int:
        return 2 * (self.num_kv_pairs + self.num_queries)


class RecallPressureLoss:
    """Stateful auxiliary loss object.

    Holds an RNG so synthetic batches are reproducible across runs at the
    same (config.seed, step) pair. Re-uses ``MQARDataset`` for the
    sequence construction.
    """

    def __init__(self, cfg: RecallPressureConfig, vocab_size: int,
                 max_seq_len: int, base_seed: int = 0):
        if cfg.derive_seq_len() > max_seq_len:
            raise ValueError(
                f"recall pressure seq_len ({cfg.derive_seq_len()}) "
                f"exceeds model max_seq_len ({max_seq_len}); reduce "
                f"num_kv_pairs / num_queries"
            )
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.base_seed = base_seed
        self._rng = np.random.default_rng(base_seed + cfg.seed_offset)

    def _build_dataset(self, step: int) -> MQARDataset:
        if self.cfg.randomize_difficulty and self.cfg.num_kv_pairs > self.cfg.num_kv_pairs_min:
            lo = max(2, self.cfg.num_kv_pairs_min)
            hi = self.cfg.num_kv_pairs
            kv = lo + (step % max(hi - lo + 1, 1))
            q = max(1, min(self.cfg.num_queries, kv))
        else:
            kv = self.cfg.num_kv_pairs
            q = self.cfg.num_queries
        return MQARDataset(MQARConfig(
            vocab_size=self.vocab_size,
            num_kv_pairs=kv,
            num_queries=q,
            split_namespace=self.cfg.split_namespace,
        ))

    def step(self, model, step: int, device) -> Tuple[torch.Tensor, dict]:
        """Compute the auxiliary recall loss for one optimizer step.

        Returns:
          loss: scalar tensor on ``device``, REQUIRES_GRAD; caller adds it
                to its main loss with whatever weight is desired (the
                cfg.weight is NOT applied here so the caller stays in
                charge of weighting).
          info: dict with diagnostics (acc, num_positions, kv_used, q_used)
        """
        # Decide direct vs indirect for this step. With indirect_frac=0
        # we always take the direct path. With indirect_start_step > 0
        # the indirect path is gated until the model has had time to
        # learn direct lookup first.
        active_indirect_frac = self.cfg.indirect_frac if step >= self.cfg.indirect_start_step else 0.0
        use_indirect = (active_indirect_frac > 0.0
                        and self._rng.random() < active_indirect_frac)
        if use_indirect:
            from .icl_eval import _build_indirect_batch
            # Pick chain length: either fixed or uniformly from a set.
            if self.cfg.indirect_chain_lens:
                chain_len = int(self._rng.choice(self.cfg.indirect_chain_lens))
            else:
                chain_len = self.cfg.indirect_chain_len
            # Allow caller to use a SMALLER kv count for indirect than for
            # direct: chain-of-lookup is harder than direct match, and a
            # small kv (e.g. 3) keeps chance-accuracy high enough that
            # gradient signal isn't drowned in noise.
            kv = (self.cfg.indirect_num_kv_pairs
                  if self.cfg.indirect_num_kv_pairs > 0
                  else self.cfg.num_kv_pairs)
            kv = max(chain_len + 2, kv)
            q = (self.cfg.indirect_num_queries
                 if self.cfg.indirect_num_queries > 0
                 else self.cfg.num_queries)
            seqs, ans_pos = _build_indirect_batch(
                self.cfg.batch_size, kv, q,
                chain_len, self.vocab_size, self._rng,
            )
            T = seqs.shape[1]
            target = np.full_like(seqs, fill_value=-100)
            target[:, ans_pos] = seqs[:, ans_pos + 1] if False else 0  # placeholder
            # Build standard (idx, target) pair where target[:, t] is the
            # next token at full-position (t+1).
            target = np.full((self.cfg.batch_size, T - 1), -100, dtype=np.int64)
            ans_in_target = ans_pos - 1
            ans_in_target = ans_in_target[(ans_in_target >= 0)]
            for col in ans_in_target:
                target[:, col] = seqs[:, col + 1]
            idx = torch.from_numpy(seqs[:, :-1].copy())
            target = torch.from_numpy(target)
            kv_used = kv
            q_used = q
            chain_used = chain_len
        else:
            ds = self._build_dataset(step)
            idx, target = ds.sample_batch(self.cfg.batch_size, self._rng)
            kv_used = ds.cfg.num_kv_pairs
            q_used = ds.cfg.num_queries
            chain_used = 0  # direct, no chain

        idx = idx.to(device)
        target = target.to(device)

        # Force full final logits regardless of training-mode flags.
        out = model(idx, layer_local=False, return_layer_logits=False,
                    return_final_logits=True)
        logits = out.final_logits
        B, T, V = logits.shape
        loss = F.cross_entropy(
            logits.reshape(-1, V), target.reshape(-1),
            ignore_index=-100, reduction="mean",
        )

        with torch.no_grad():
            mask = target != -100
            if mask.any():
                pred = logits.argmax(dim=-1)
                acc = float(((pred == target) & mask).sum().item()
                            / max(int(mask.sum().item()), 1))
            else:
                acc = 0.0

        return loss, {
            "recall_loss": float(loss.detach().item()),
            "recall_acc": acc,
            "recall_kv": kv_used,
            "recall_q": q_used,
            "recall_indirect": int(use_indirect),
            "recall_chain": chain_used,
        }
