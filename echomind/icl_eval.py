"""In-context learning (ICL) evaluation suite.

The previous round established that perplexity is a poor instrument for
measuring whether a model has acquired in-context capabilities at our
scale. WikiText-2 perplexity improves when token-frequency / local-n-gram
statistics are learned; in-context recall barely contributes.

This module provides a small zero-shot ICL battery designed to be
ARCHITECTURE-DISCRIMINATING at small scale. Every task is solved
*deterministically* by an in-context lookup, so a model with a working
recall circuit should score near 100% and one without should score near
chance, regardless of perplexity.

Tasks:
  copy        : "[a b c d ... | a b c d ..." — model must continue the
                second copy. Tests pure copying (the simplest induction
                pattern).
  kv_lookup   : equivalent to MQAR but using the model's REAL vocabulary
                so we can run it zero-shot on a model trained on natural
                text.
  multi_query : multi-query KV lookup — same prefix has many distractor
                pairs and several queries. Tests recall robustness.
  shuffled_kv : keys and values are sampled adversarially to be
                token-frequency-decorrelated. Catches models that "cheat"
                by predicting frequent tokens after frequent keys.

Each task returns:
  task_acc   : argmax accuracy on the scored positions
  task_logp  : mean log-probability of the correct token

We use the model's actual vocab so a model trained on WikiText-2 can be
evaluated without retraining; the only requirement is vocab_size >= a
small minimum.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _logits_from(model, idx: torch.Tensor) -> torch.Tensor:
    if type(model).__name__ == "EchoMind":
        out = model(idx, layer_local=False, return_layer_logits=False,
                    return_final_logits=True)
        return out.final_logits
    out = model(idx)
    if hasattr(out, "final_logits"):
        return out.final_logits
    return out


# ---------------------------------------------------------------------------
# Task: copy
# ---------------------------------------------------------------------------

def _build_copy_batch(batch_size: int, copy_len: int, vocab_size: int,
                      sep_token: int, rng: np.random.Generator
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Build "[a b c ... sep a b c ..." sequences.

    Sequence layout (length = 2*copy_len + 1):
        [t1 t2 ... t_L SEP t1 t2 ... t_L]

    The scored positions are the second copy: indices [L+1 .. 2L].
    The induction prediction at i (in the (T-1)-length target frame
    after shifting) is t_{i - (L+1)} for i in [L .. 2L-1].
    """
    L = copy_len
    n = 2 * L + 1
    seqs = np.empty((batch_size, n), dtype=np.int64)
    for b in range(batch_size):
        a = rng.integers(0, vocab_size, size=L)
        # avoid sep collision so the model can use it as a real cue
        a = np.where(a == sep_token, (a + 1) % vocab_size, a)
        seqs[b, :L] = a
        seqs[b, L] = sep_token
        seqs[b, L + 1:] = a
    return seqs, np.array([L, 2 * L], dtype=np.int64)  # scored slice [L, 2L)


# ---------------------------------------------------------------------------
# Task: kv_lookup (MQAR-shape, real vocab)
# ---------------------------------------------------------------------------

def _build_kv_batch(batch_size: int, num_pairs: int, num_queries: int,
                    vocab_size: int, rng: np.random.Generator,
                    shuffle_decorrelate: bool = False,
                    split_namespace: bool = False
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """[k1 v1 k2 v2 ... | q1 a1 q2 a2 ...]

    If ``shuffle_decorrelate``, values are drawn from the rare end of the
    vocab (top half rare ids) so that the LM prior fights the recall
    signal. This rules out "predict frequent tokens after frequent keys"
    cheats.

    If ``split_namespace``, keys are drawn from the lower half and values
    from the upper half — matches the chain-of-lookup task distribution
    in ``_build_indirect_batch``. This lets a model trained on the
    chain task transfer to direct MQAR without a distribution gap.
    """
    N, Q = num_pairs, num_queries
    T = 2 * (N + Q)
    seqs = np.empty((batch_size, T), dtype=np.int64)
    # Answer positions (in the full T-length sequence): 2N+1, 2N+3, ..., T-1
    answer_positions_full = np.arange(Q) * 2 + (2 * N + 1)
    half = vocab_size // 2
    for b in range(batch_size):
        if split_namespace:
            keys = rng.choice(half, size=N, replace=False)
            values = rng.integers(half, vocab_size, size=N)
        elif shuffle_decorrelate:
            keys = rng.choice(vocab_size, size=N, replace=False)
            rare_lo = vocab_size // 2
            values = rng.integers(rare_lo, vocab_size, size=N)
        else:
            keys = rng.choice(vocab_size, size=N, replace=False)
            values = rng.integers(0, vocab_size, size=N)
        prefix = np.empty(2 * N, dtype=np.int64)
        prefix[0::2] = keys
        prefix[1::2] = values
        q_idx = rng.integers(0, N, size=Q)
        q_keys = keys[q_idx]
        q_vals = values[q_idx]
        queries = np.empty(2 * Q, dtype=np.int64)
        queries[0::2] = q_keys
        queries[1::2] = q_vals
        seqs[b, :2 * N] = prefix
        seqs[b, 2 * N:] = queries
    return seqs, answer_positions_full


# ---------------------------------------------------------------------------
# Task: indirect / chain-of-lookup
# ---------------------------------------------------------------------------

def _build_indirect_batch(batch_size: int, num_pairs: int, num_queries: int,
                          chain_len: int, vocab_size: int,
                          rng: np.random.Generator
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Chain-of-lookup recall (V2: explicit chain semantics).

    Sequence layout:
        [k1 v1 k2 v2 ... kN vN | q1 a1 q2 a2 ...]

    Vocab is partitioned into LOWER half (key namespace) and UPPER half
    (terminal value namespace). Keys are unique tokens from the lower
    half; terminal values are tokens from the upper half. Each (k, v)
    entry in the prefix is either:

      - a LINKER: v is itself one of the keys in the prefix. Used to
        forward the chain one hop.
      - a TERMINAL: v is a token from the upper half. Used to resolve
        the chain.

    Resolution semantics:
      Walking the chain from a query key q_i means: repeatedly look up
      kv_map[current]. After EXACTLY ``chain_len`` lookups we land on a
      terminal value, which is the answer.

      For chain_len = 1: every entry is a terminal. q_i is some key,
        kv_map[q_i] is the terminal answer.
      For chain_len = 2: q_i is a key whose value is another key (linker
        hop), and that key is a terminal entry.
      For chain_len = h: q_i sits at the head of a chain of h-1 linker
        hops followed by exactly one terminal hop.

    This makes chain-of-lookup well-posed:
      - chance accuracy = 2 / vocab_size (terminal half), so non-trivial
        accuracy IS evidence of in-context lookup, not guessing within a
        small key set.
      - chain_len strictly distinguishes 1-hop vs 2-hop circuits.
      - the prefix is fully self-contained (no information leaks).
    """
    if chain_len < 1:
        raise ValueError("chain_len must be >= 1")
    half = vocab_size // 2
    if half < num_pairs + 1:
        raise ValueError(
            f"vocab_size={vocab_size} too small for num_pairs={num_pairs}; "
            f"need >= 2 * (num_pairs + 1)"
        )
    N, Q = num_pairs, num_queries
    if N < chain_len:
        # Need at least chain_len keys to host one full chain.
        raise ValueError(f"num_pairs={N} must be >= chain_len={chain_len}")
    T = 2 * (N + Q)
    seqs = np.empty((batch_size, T), dtype=np.int64)
    answer_positions_full = np.arange(Q) * 2 + (2 * N + 1)

    for b in range(batch_size):
        keys = rng.choice(half, size=N, replace=False)
        # Plan: for each of Q queries, allocate a linker chain of length
        # chain_len-1, ending at a terminal entry.  The query token is
        # the chain's head; the answer is the terminal's value.
        #
        # Use a simple disjoint-chain construction so two queries don't
        # collide on the same intermediate position. If queries exceed
        # what disjoint chains fit, multiple queries can share a chain.
        rng.shuffle(keys)  # randomize key order within prefix
        # values[i] will be filled below
        values = np.empty(N, dtype=np.int64)
        # is_terminal[i] = True if entry i carries a terminal value;
        # we precompute the chain layout greedily.
        is_terminal = np.zeros(N, dtype=bool)
        # next_idx[i] points to the linker target index in keys when
        # entry i is a linker; -1 otherwise.
        next_idx = np.full(N, -1, dtype=np.int64)

        # Available indices to host new chains:
        avail = list(range(N))
        rng.shuffle(avail)

        q_chain_starts = []   # for each query, the start INDEX in keys
        for q in range(Q):
            if len(avail) >= chain_len:
                # Allocate a fresh disjoint chain.
                chain_idx = [avail.pop() for _ in range(chain_len)]
            else:
                # Not enough room: reuse an existing chain by sampling
                # any index that has a chain rooted at it.  In practice
                # this lets multiple queries share a chain head.
                if not q_chain_starts:
                    # First query failed for some odd parameter — skip.
                    chain_idx = list(range(min(chain_len, N)))
                else:
                    chain_idx = None  # signal "reuse"
            if chain_idx is not None:
                # Wire up linker hops.
                for h in range(chain_len - 1):
                    next_idx[chain_idx[h]] = chain_idx[h + 1]
                    values[chain_idx[h]] = keys[chain_idx[h + 1]]
                # The last position is a terminal.
                terminal_pos = chain_idx[-1]
                is_terminal[terminal_pos] = True
                values[terminal_pos] = int(rng.integers(half, vocab_size))
                q_chain_starts.append(chain_idx[0])
            else:
                # Reuse: pick a random already-built chain and have this
                # query share its head.  The answer is whatever that
                # chain resolves to.
                head = int(rng.choice(q_chain_starts))
                q_chain_starts.append(head)

        # Fill remaining un-used positions with isolated terminal pairs
        # (key->fresh terminal value). These act as distractor entries.
        for p in range(N):
            if not is_terminal[p] and next_idx[p] == -1:
                is_terminal[p] = True
                values[p] = int(rng.integers(half, vocab_size))

        # Build prefix and queries.
        prefix = np.empty(2 * N, dtype=np.int64)
        prefix[0::2] = keys
        prefix[1::2] = values
        q_starts = np.array(q_chain_starts, dtype=np.int64)
        q_keys = keys[q_starts]
        # Resolve each query by walking the chain.
        q_answers = np.empty(Q, dtype=np.int64)
        for q in range(Q):
            cur = int(q_starts[q])
            for _ in range(chain_len - 1):
                cur = int(next_idx[cur])
            q_answers[q] = int(values[cur])
        queries = np.empty(2 * Q, dtype=np.int64)
        queries[0::2] = q_keys
        queries[1::2] = q_answers

        seqs[b, :2 * N] = prefix
        seqs[b, 2 * N:] = queries

    return seqs, answer_positions_full


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_positions(model, seqs_full: np.ndarray, scored_full_positions: np.ndarray,
                     device) -> Tuple[float, float, int]:
    """Run model on (B, T-1) and score the positions implied by
    ``scored_full_positions`` (positions in the full T-length frame).

    The model takes idx = seqs[:, :-1]; its logits at row r predict
    seqs[:, r+1]. So full-position p corresponds to logits row (p-1).

    Returns (acc, mean_logp, n_scored).
    """
    seqs = torch.from_numpy(seqs_full).to(device)
    idx = seqs[:, :-1]
    logits = _logits_from(model, idx)               # (B, T-1, V)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    rows = torch.from_numpy(scored_full_positions - 1).to(device)
    rows = rows[(rows >= 0) & (rows < idx.size(1))]
    if rows.numel() == 0:
        return 0.0, float("-inf"), 0
    target = seqs[:, rows + 1]                      # (B, k)
    pick_logits = logits[:, rows, :]                # (B, k, V)
    pick_logp = log_probs[:, rows, :]
    pred = pick_logits.argmax(dim=-1)
    acc = float((pred == target).float().mean().item())
    logp = float(
        pick_logp.gather(2, target.unsqueeze(-1)).squeeze(-1).mean().item()
    )
    return acc, logp, int(rows.numel() * seqs.size(0))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class ICLResult:
    copy_acc: float = 0.0
    copy_logp: float = 0.0
    copy_n: int = 0
    kv_acc: float = 0.0
    kv_logp: float = 0.0
    kv_n: int = 0
    multi_query_acc: float = 0.0
    multi_query_logp: float = 0.0
    multi_query_n: int = 0
    shuffled_kv_acc: float = 0.0
    shuffled_kv_logp: float = 0.0
    shuffled_kv_n: int = 0
    # Per-difficulty sweep results (one entry per (pairs, queries) tuple).
    # Empty when ICLConfig.kv_sweep is empty.
    kv_sweep: list = field(default_factory=list)
    # Indirect / chain-of-lookup result (0 when disabled).
    indirect_acc: float = 0.0
    indirect_logp: float = 0.0
    indirect_n: int = 0


@dataclass
class ICLConfig:
    """Knobs for the ICL battery. Defaults are chosen so each task fits
    inside the model's max_seq_len at our typical T=1024 setting."""
    n_batches: int = 8
    batch_size: int = 8
    seed: int = 1234

    copy_len: int = 16              # -> seq_len 33
    copy_sep_token: int = 1         # token id used as the SEP marker

    kv_pairs: int = 8               # -> seq_len 32
    kv_queries: int = 8

    multi_query_pairs: int = 16     # -> seq_len 64
    multi_query_queries: int = 16

    shuffled_kv_pairs: int = 8      # -> seq_len 32
    shuffled_kv_queries: int = 8

    # Optional difficulty sweep for KV recall:
    # if non-empty, we run an extra ``kv_sweep`` pass at each (pairs, queries)
    # tuple in this list and report per-difficulty accuracy. Tests
    # generalization: train with low kv, evaluate at high kv.
    kv_sweep: tuple = ()             # e.g. ((4, 4), (8, 8), (16, 16), (32, 32))

    # Optional indirect-reference task: tests "chain-of-lookup" — given
    # [k1, v1, k2, v2, ..., q -> a], the answer at q involves resolving a
    # CHAIN of references. We implement the simplest form: each value is
    # itself a token that maps via a separate map to a final answer.
    # Disabled by default (n=0).
    indirect_pairs: int = 0          # 0 disables; otherwise number of base pairs
    indirect_queries: int = 4
    indirect_chain_len: int = 2      # chain-of-lookup depth

    # When True, the standard kv / multi_query tasks also use split-
    # namespace (keys lower half, values upper half) — same distribution
    # family as the chain-of-lookup task. Lets a chain-trained model be
    # evaluated zero-shot on direct MQAR without distribution mismatch.
    # Affects: kv, multi_query. Does NOT affect shuffled_kv (already
    # explicitly upper-half values) or copy.
    kv_split_namespace: bool = False


@torch.no_grad()
def evaluate_icl(model, vocab_size: int, max_seq_len: int,
                 device, cfg: Optional[ICLConfig] = None) -> ICLResult:
    """Run the full ICL battery zero-shot.

    Caller is responsible for the model being eval()-mode if that matters
    (we do toggle it for safety).
    """
    cfg = cfg or ICLConfig()
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(cfg.seed)

    res = ICLResult()

    # --- copy -------------------------------------------------------------
    seq_len_copy = 2 * cfg.copy_len + 1
    if seq_len_copy <= max_seq_len:
        accs, logps, ns = [], [], 0
        for _ in range(cfg.n_batches):
            seqs, span = _build_copy_batch(cfg.batch_size, cfg.copy_len,
                                           vocab_size, cfg.copy_sep_token, rng)
            scored = np.arange(span[0], span[1])
            acc, logp, n = _score_positions(model, seqs, scored, device)
            if n > 0:
                accs.append(acc); logps.append(logp); ns += n
        if accs:
            res.copy_acc = float(np.mean(accs))
            res.copy_logp = float(np.mean(logps))
            res.copy_n = ns

    # --- kv_lookup --------------------------------------------------------
    seq_len_kv = 2 * (cfg.kv_pairs + cfg.kv_queries)
    if seq_len_kv <= max_seq_len:
        accs, logps, ns = [], [], 0
        for _ in range(cfg.n_batches):
            seqs, ans = _build_kv_batch(cfg.batch_size, cfg.kv_pairs,
                                        cfg.kv_queries, vocab_size, rng,
                                        split_namespace=cfg.kv_split_namespace)
            acc, logp, n = _score_positions(model, seqs, ans, device)
            if n > 0:
                accs.append(acc); logps.append(logp); ns += n
        if accs:
            res.kv_acc = float(np.mean(accs))
            res.kv_logp = float(np.mean(logps))
            res.kv_n = ns

    # --- multi_query ------------------------------------------------------
    seq_len_mq = 2 * (cfg.multi_query_pairs + cfg.multi_query_queries)
    if seq_len_mq <= max_seq_len:
        accs, logps, ns = [], [], 0
        for _ in range(cfg.n_batches):
            seqs, ans = _build_kv_batch(cfg.batch_size, cfg.multi_query_pairs,
                                        cfg.multi_query_queries, vocab_size, rng,
                                        split_namespace=cfg.kv_split_namespace)
            acc, logp, n = _score_positions(model, seqs, ans, device)
            if n > 0:
                accs.append(acc); logps.append(logp); ns += n
        if accs:
            res.multi_query_acc = float(np.mean(accs))
            res.multi_query_logp = float(np.mean(logps))
            res.multi_query_n = ns

    # --- shuffled_kv ------------------------------------------------------
    seq_len_skv = 2 * (cfg.shuffled_kv_pairs + cfg.shuffled_kv_queries)
    if seq_len_skv <= max_seq_len:
        accs, logps, ns = [], [], 0
        for _ in range(cfg.n_batches):
            seqs, ans = _build_kv_batch(cfg.batch_size, cfg.shuffled_kv_pairs,
                                        cfg.shuffled_kv_queries, vocab_size,
                                        rng, shuffle_decorrelate=True)
            acc, logp, n = _score_positions(model, seqs, ans, device)
            if n > 0:
                accs.append(acc); logps.append(logp); ns += n
        if accs:
            res.shuffled_kv_acc = float(np.mean(accs))
            res.shuffled_kv_logp = float(np.mean(logps))
            res.shuffled_kv_n = ns

    # --- kv_sweep --------------------------------------------------------
    # Per-difficulty pass: tests generalization (train at low kv, eval at
    # high kv). Each (pairs, queries) tuple gets its own measurement.
    for (pairs, queries) in cfg.kv_sweep:
        seq_len_sw = 2 * (pairs + queries)
        if seq_len_sw > max_seq_len:
            res.kv_sweep.append({
                "pairs": int(pairs), "queries": int(queries),
                "acc": float("nan"), "logp": float("nan"), "n": 0,
                "skipped_reason": "seq_len exceeds model max_seq_len",
            })
            continue
        accs, logps, ns = [], [], 0
        for _ in range(cfg.n_batches):
            seqs, ans = _build_kv_batch(cfg.batch_size, int(pairs),
                                        int(queries), vocab_size, rng,
                                        split_namespace=cfg.kv_split_namespace)
            acc, logp, n = _score_positions(model, seqs, ans, device)
            if n > 0:
                accs.append(acc); logps.append(logp); ns += n
        res.kv_sweep.append({
            "pairs": int(pairs), "queries": int(queries),
            "acc": float(np.mean(accs)) if accs else 0.0,
            "logp": float(np.mean(logps)) if accs else float("-inf"),
            "n": int(ns),
        })

    # --- indirect / chain-of-lookup --------------------------------------
    if cfg.indirect_pairs > 0:
        seq_len_ind = 2 * (cfg.indirect_pairs + cfg.indirect_queries)
        if seq_len_ind <= max_seq_len:
            accs, logps, ns = [], [], 0
            for _ in range(cfg.n_batches):
                seqs, ans = _build_indirect_batch(
                    cfg.batch_size, cfg.indirect_pairs, cfg.indirect_queries,
                    cfg.indirect_chain_len, vocab_size, rng,
                )
                acc, logp, n = _score_positions(model, seqs, ans, device)
                if n > 0:
                    accs.append(acc); logps.append(logp); ns += n
            if accs:
                res.indirect_acc = float(np.mean(accs))
                res.indirect_logp = float(np.mean(logps))
                res.indirect_n = ns

    if was_training:
        model.train()
    return res
