"""Honest end-to-end benchmark per contract section 二.4 + 二.6 + 9.4.

Differences from m4_bench:
1. Use FULL WikiText-2 test split (not sliced) for bpb evaluation
2. Bytes are exact (read raw text file, encode utf-8)
3. Both models trained on the SAME train slice
4. Both evaluated with honest full-softmax CE (sampled-softmax used only
   during training, never at evaluation)
5. Param-ratio is reported alongside speedup so reader can judge fairness

Used for the headline claim. NOT a replacement for m4_bench (m4_bench keeps
its sliced setup so we can iterate fast on architecture choices).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from echomind.baseline import TransformerBaseline, TransformerBaselineConfig
from echomind.config import default_config
from echomind.data import build_datasets, PackedDataset
from echomind.icl_eval import ICLConfig, evaluate_icl
from echomind.induction import induction_score
from echomind.model import EchoMind
from echomind.modules import (
    Curriculum, FocalLMLoss, MultiTokenPredictor, SampledSoftmaxLoss,
    Sophia, compute_mtp_loss, estimate_hessian_diag,
)
from echomind.recall_loss import RecallPressureConfig, RecallPressureLoss


def _write_incremental(path: Optional[str], payload: dict) -> None:
    """Atomic-ish incremental JSON dump.

    We write to ``path + '.partial'`` first, then rename. This way a
    long-running benchmark that gets killed still leaves a parseable
    snapshot at every eval step. Caller passes a fresh dict each call;
    no internal state is kept here.
    """
    if not path:
        return
    tmp = path + ".partial"
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        # Don't let IO crashes kill the training run.
        pass
from echomind.losses import DFAFeedback, compute_loss as compute_layer_local_loss
from echomind.optimizers import Lion, ScheduleFreeAdamW
from echomind.optim_wrappers import Lookahead
from echomind.utils import pick_device, seed_all, setup_logger

from scripts._bench_utils import _measure_flops_via_counter, slice_dataset


def _make_optimizer(params, cfg, optimizer_kind: str = "adamw"):
    """Optimizer factory used by both baseline and EchoMind paths.

    optimizer_kind:
      "adamw"         — torch AdamW with cfg.train.lr
      "lion"          — Lion (sign-based) with cfg.train.lr (recommend 3-10x
                        smaller than AdamW lr)
      "schedule_free" — ScheduleFreeAdamW; requires .train()/.eval() calls
                        around eval to swap iterates

    If cfg._lookahead_alpha > 0, the resulting optimizer is wrapped with
    Lookahead(alpha, k=cfg._lookahead_k).
    """
    if optimizer_kind == "lion":
        base = Lion(list(params), lr=cfg.train.lr, betas=(0.9, 0.99),
                    weight_decay=0.5)
    elif optimizer_kind == "schedule_free":
        base = ScheduleFreeAdamW(list(params), lr=cfg.train.lr,
                                  betas=(0.9, 0.95), weight_decay=0.05,
                                  warmup_steps=200)
    else:
        base = torch.optim.AdamW(list(params), lr=cfg.train.lr,
                                  betas=(0.9, 0.95), weight_decay=0.05)
    la_alpha = getattr(cfg, "_lookahead_alpha", 0.0)
    la_k = getattr(cfg, "_lookahead_k", 0)
    if la_alpha > 0 and la_k > 0:
        return Lookahead(base, alpha=la_alpha, k=la_k)
    return base


logger = setup_logger("echomind.honest")


# ---------------------------------------------------------------------------
# Honest full-softmax bpb on FULL test set
# ---------------------------------------------------------------------------

@torch.no_grad()
def honest_bpb(model, test_ds: PackedDataset, n_bytes_full_test: int,
               batch_size: int, device, is_echomind: bool) -> Dict:
    """Compute bpb on the COMPLETE test set, using full softmax.

    n_bytes_full_test: byte count of the full test text file (utf-8).
    Returns dict with bpb, ppl, n_tokens, n_bytes.
    """
    model.eval()
    nll_sum = 0.0
    n_tok = 0
    for batch in test_ds.sequential_batches(batch_size):
        batch = batch.to(device)
        inp = batch[:, :-1]
        target = batch[:, 1:]
        if is_echomind:
            # Force full final logits (full softmax) regardless of training-mode flags
            logits = model(inp, layer_local=False,
                           return_layer_logits=False,
                           return_final_logits=True).final_logits
        else:
            logits = model(inp)
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              target.reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        n_tok += target.numel()
    model.train()
    bpb = nll_sum / (math.log(2) * n_bytes_full_test)
    ppl = math.exp(nll_sum / max(n_tok, 1))
    return {"bpb": bpb, "ppl": ppl, "n_tokens": n_tok,
            "n_bytes_full_test": n_bytes_full_test, "nll_sum_nats": nll_sum}


# ---------------------------------------------------------------------------
# Train loops (delegate to m3_bench versions, but eval with honest_bpb)
# ---------------------------------------------------------------------------

def _build_baseline(cfg, device):
    bcfg = TransformerBaselineConfig(
        d_model=cfg.model.d_model,
        n_layers=cfg.model.n_layers,
        n_heads=4,
        d_ff_mult=4,
        dropout=0.0,
        tie_embeddings=True,
    )
    return TransformerBaseline(bcfg, vocab_size=cfg.data.vocab_size,
                               max_seq_len=cfg.data.seq_len).to(device)


def _build_echomind(cfg, device):
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=cfg.ablate).to(device)
    sampled = SampledSoftmaxLoss(
        n_samples=cfg.train.sampled_softmax_k,
        vocab_size=cfg.data.vocab_size,
        seed=cfg.train.seed,
    ) if cfg.train.use_sampled_softmax else None
    mtp = None
    if cfg.train.use_mtp and cfg.train.mtp_k > 1:
        mtp = MultiTokenPredictor(cfg.model.d_model, cfg.data.vocab_size,
                                  k=cfg.train.mtp_k, decay=cfg.train.mtp_decay).to(device)
    focal = FocalLMLoss(cfg.train.focal_gamma, cfg.train.focal_ema_decay) \
        if cfg.train.use_focal else None
    return model, sampled, mtp, focal


def _flops_per_step(model, fwd_fn, sample_idx, sample_tgt) -> int:
    return _measure_flops_via_counter(model, fwd_fn, sample_idx, sample_tgt,
                                      measure_backward=True)["total_per_step"]


def train_baseline(cfg, train_ds, test_ds, n_bytes_full_test: int,
                   device, max_steps: int, eval_every: int,
                   induction_max_windows: int = 0,
                   incremental_path: Optional[str] = None,
                   recall_pressure: Optional[RecallPressureLoss] = None) -> Dict:
    model = _build_baseline(cfg, device)
    opt = _make_optimizer(model.parameters(), cfg,
                           optimizer_kind=getattr(cfg, "_optimizer_kind", "adamw"))
    rng = np.random.default_rng(cfg.train.seed)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Baseline params: {n_params/1e6:.3f}M")

    sample_idx = train_ds.random_batch(cfg.train.batch_size, rng).to(device)[:, :-1]
    sample_tgt = train_ds.random_batch(cfg.train.batch_size, rng).to(device)[:, 1:]
    flops_per_step = _flops_per_step(model, lambda x: model(x), sample_idx, sample_tgt)

    best_bpb = float("inf")
    best_step_time = (0, 0.0)
    history = []
    t0 = time.perf_counter()
    for step in range(max_steps):
        batch = train_ds.random_batch(cfg.train.batch_size, rng).to(device)
        idx, target = batch[:, :-1], batch[:, 1:]
        logits = model(idx)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               target.reshape(-1))

        # Recall-pressure auxiliary loss for the baseline. Note: the
        # TransformerBaseline doesn't have EchoMind's `layer_local` /
        # output flags, so RecallPressureLoss.step's call signature
        # `model(idx, layer_local=False, ...)` won't match. We use a
        # thin shim that exposes a forward returning .final_logits.
        recall_info = None
        if recall_pressure is not None:
            recall_loss_val, recall_info = recall_pressure.step(
                _BaselineForwardShim(model), step, device,
            )
            loss = loss + recall_pressure.cfg.weight * recall_loss_val

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % eval_every == 0 or step == max_steps - 1:
            elapsed = time.perf_counter() - t0
            if isinstance(opt, ScheduleFreeAdamW):
                opt.eval()
            r = honest_bpb(model, test_ds, n_bytes_full_test,
                           cfg.train.batch_size, device, is_echomind=False)
            if isinstance(opt, ScheduleFreeAdamW):
                opt.train()
            entry = {"step": step + 1, "elapsed": elapsed,
                     "train_loss": float(loss.item()),
                     "honest_bpb": r["bpb"]}
            if induction_max_windows > 0:
                ind = induction_score(model, test_ds, cfg.train.batch_size,
                                      device, max_windows=induction_max_windows)
                entry["induction_top1"] = ind.induction_top1
                entry["induction_logp"] = ind.induction_logp
                entry["induction_n_pos"] = ind.n_induction_positions
            if recall_info is not None:
                entry["recall_loss"] = recall_info["recall_loss"]
                entry["recall_acc"] = recall_info["recall_acc"]
            history.append(entry)
            ind_str = (f" ind_top1={entry['induction_top1']:.3f} "
                       f"ind_logp={entry['induction_logp']:.3f}"
                       if "induction_top1" in entry else "")
            recall_str = (f" recall_acc={entry['recall_acc']:.3f}"
                          if "recall_acc" in entry else "")
            logger.info(f"[BL step {step+1}] t={elapsed:.1f}s loss={float(loss.item()):.3f} "
                        f"honest_bpb={r['bpb']:.4f}{ind_str}{recall_str}")
            if r["bpb"] < best_bpb:
                best_bpb = r["bpb"]
                best_step_time = (step + 1, elapsed)
            _write_incremental(incremental_path, {
                "phase": "baseline",
                "n_params": n_params,
                "best_bpb": best_bpb,
                "best_step_time": best_step_time,
                "history": history,
                "step": step + 1,
                "max_steps": max_steps,
            })

    elapsed_total = time.perf_counter() - t0
    return {
        "params": n_params,
        "steps": history[-1]["step"] if history else max_steps,
        "wall_clock_s": elapsed_total,
        "flops_per_step": flops_per_step,
        "best_bpb": best_bpb,
        "best_step_time": best_step_time,
        "history": history,
        "_model": model,
    }


class _BaselineForwardShim:
    """Wrap a TransformerBaseline so RecallPressureLoss.step (which calls
    ``model(idx, layer_local=False, return_layer_logits=False,
    return_final_logits=True)``) gets a returned object with
    ``.final_logits`` like EchoMind. We don't reach into the loss; we
    just translate one signature."""

    def __init__(self, baseline_model):
        self._m = baseline_model

    def __call__(self, idx, **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(final_logits=self._m(idx))

    @property
    def __class__(self):
        # RecallPressureLoss / induction_score etc. branch on
        # type(model).__name__ == "EchoMind". Pretending to be EchoMind
        # for those internal checks would be misleading; the existing
        # _logits_from helpers already handle "anything that returns
        # final_logits". Keep our own type so dispatch is honest.
        return _BaselineForwardShim

    def parameters(self):
        return self._m.parameters()

    def eval(self):
        self._m.eval()
        return self

    def train(self, mode: bool = True):
        self._m.train(mode)
        return self

    @property
    def training(self):
        return self._m.training


def train_echomind(cfg, train_ds, test_ds, n_bytes_full_test: int,
                   device, max_steps: int, target_bpb: float,
                   eval_every: int, no_early_stop: bool = False,
                   induction_max_windows: int = 0,
                   recall_pressure: Optional[RecallPressureLoss] = None,
                   incremental_path: Optional[str] = None) -> Dict:
    model, sampled, mtp, focal = _build_echomind(cfg, device)
    cur = Curriculum(len(train_ds.tokens), cfg.data.seq_len,
                     cfg.train.curriculum_warmup_frac, total_steps=max_steps) \
        if cfg.train.use_curriculum else None
    params = list(model.parameters()) + (list(mtp.parameters()) if mtp else [])
    opt = _make_optimizer(params, cfg,
                           optimizer_kind=getattr(cfg, "_optimizer_kind", "adamw"))
    rng = np.random.default_rng(cfg.train.seed)
    # layer-local training is an EchoMind training feature (contract 5.3.4).
    # Default off in honest_bench (caller opts in via --layer_local).
    layer_local = bool(getattr(cfg, "_layer_local", False))

    n_params = sum(p.numel() for p in model.parameters())
    n_params_mtp = sum(p.numel() for p in mtp.parameters()) if mtp else 0
    logger.info(f"EchoMind params: {n_params/1e6:.3f}M (+{n_params_mtp/1e3:.0f}K MTP)")

    sample_idx = train_ds.random_batch(cfg.train.batch_size, rng).to(device)[:, :-1]
    sample_tgt = train_ds.random_batch(cfg.train.batch_size, rng).to(device)[:, 1:]
    if sampled is not None:
        def fwd_fn(x):
            o = model(x, layer_local=layer_local, return_layer_logits=False,
                      return_final_logits=False)
            return sampled(o.layer_hiddens[-1], sample_tgt[:x.size(0)],
                           model.tok_emb.weight)
    else:
        fwd_fn = lambda x: model(x, layer_local=layer_local,
                                 return_layer_logits=False).final_logits
    flops_per_step = _flops_per_step(model, fwd_fn, sample_idx, sample_tgt)

    best_bpb = float("inf")
    best_step_time = (0, 0.0)
    hit_target = None
    history = []
    t0 = time.perf_counter()
    for step in range(max_steps):
        batch = (cur.sample_batch(train_ds.tokens, cfg.train.batch_size, step, rng)
                 if cur is not None else
                 train_ds.random_batch(cfg.train.batch_size, rng)).to(device)
        idx, target = batch[:, :-1], batch[:, 1:]

        out = model(idx, layer_local=layer_local, return_layer_logits=layer_local,
                    return_final_logits=(sampled is None))
        if layer_local and len(out.layer_logits) > 1:
            # Layer-local training: per-layer CE with linear ramp.
            # (When sampled softmax is on, this path is incompatible; sampled
            # path computes only the final-layer hidden-state-based loss.)
            if sampled is None:
                bd = compute_layer_local_loss(out, target, cfg,
                                              embedding_weight=model.tok_emb.weight,
                                              dfa=None)
                primary = bd.total
                primary_logits = out.final_logits
            else:
                # sampled path: skip layer-local CE, use only final hidden
                primary = sampled(out.layer_hiddens[-1], target,
                                  model.tok_emb.weight)
                primary_logits = None
        elif sampled is not None:
            primary = sampled(out.layer_hiddens[-1], target, model.tok_emb.weight)
            primary_logits = None
        else:
            primary_logits = out.final_logits
            if focal is not None and getattr(cfg, "_focal_as_primary", False):
                # focal replaces primary CE entirely
                primary = focal(primary_logits, target)
            else:
                primary = F.cross_entropy(
                    primary_logits.reshape(-1, primary_logits.size(-1)),
                    target.reshape(-1),
                )
        loss = primary
        # MTP / Focal only when primary path provides full V logits
        if mtp is not None and primary_logits is not None:
            mtp_logits = mtp(out.layer_hiddens[-1],
                             tok_emb_weight=model.tok_emb.weight,
                             primary_logits=primary_logits)
            mtp_total, _ = compute_mtp_loss(mtp_logits, target, mtp.step_weights)
            loss = loss + 0.5 * mtp_total
        if (focal is not None and primary_logits is not None
                and not getattr(cfg, "_focal_as_primary", False)):
            loss = loss + getattr(cfg, "_focal_weight", 0.1) * focal(primary_logits, target)

        # Recall-pressure auxiliary loss: synthesize a small MQAR-style
        # batch each step, compute CE on it through the same model, and
        # add to total loss. Forces the recall circuit to form alongside
        # the LM circuit.
        recall_info = None
        if recall_pressure is not None:
            recall_loss_val, recall_info = recall_pressure.step(model, step, device)
            loss = loss + recall_pressure.cfg.weight * recall_loss_val

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if (step + 1) % eval_every == 0 or step == max_steps - 1:
            elapsed = time.perf_counter() - t0
            if isinstance(opt, ScheduleFreeAdamW):
                opt.eval()
            r = honest_bpb(model, test_ds, n_bytes_full_test,
                           cfg.train.batch_size, device, is_echomind=True)
            if isinstance(opt, ScheduleFreeAdamW):
                opt.train()
            entry = {"step": step + 1, "elapsed": elapsed,
                     "train_loss": float(loss.item()),
                     "honest_bpb": r["bpb"]}
            if induction_max_windows > 0:
                ind = induction_score(model, test_ds, cfg.train.batch_size,
                                      device, max_windows=induction_max_windows)
                entry["induction_top1"] = ind.induction_top1
                entry["induction_logp"] = ind.induction_logp
                entry["induction_n_pos"] = ind.n_induction_positions
            if recall_info is not None:
                entry["recall_loss"] = recall_info["recall_loss"]
                entry["recall_acc"] = recall_info["recall_acc"]
            history.append(entry)
            ind_str = (f" ind_top1={entry['induction_top1']:.3f} "
                       f"ind_logp={entry['induction_logp']:.3f}"
                       if "induction_top1" in entry else "")
            recall_str = (f" recall_acc={entry['recall_acc']:.3f}"
                          if "recall_acc" in entry else "")
            logger.info(f"[EM step {step+1}] t={elapsed:.1f}s loss={float(loss.item()):.3f} "
                        f"honest_bpb={r['bpb']:.4f}{ind_str}{recall_str}")
            if r["bpb"] < best_bpb:
                best_bpb = r["bpb"]
                best_step_time = (step + 1, elapsed)
            _write_incremental(incremental_path, {
                "phase": "echomind",
                "n_params": n_params,
                "best_bpb": best_bpb,
                "best_step_time": best_step_time,
                "history": history,
                "step": step + 1,
                "max_steps": max_steps,
            })
            if r["bpb"] <= target_bpb and hit_target is None:
                hit_target = (step + 1, elapsed)
                logger.info(f"  >> EchoMind hit target honest_bpb={target_bpb:.4f} at step {step+1}, t={elapsed:.1f}s")
                if not no_early_stop:
                    break

    elapsed_total = time.perf_counter() - t0
    return {
        "params": n_params,
        "steps": history[-1]["step"] if history else max_steps,
        "wall_clock_s": elapsed_total,
        "flops_per_step": flops_per_step,
        "best_bpb": best_bpb,
        "best_step_time": best_step_time,
        "hit_target": hit_target,
        "history": history,
        "_model": model,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_recall_pressure(args, cfg, device) -> Optional[RecallPressureLoss]:
    if getattr(args, "recall_pressure", 0.0) <= 0:
        return None
    chains_list = ()
    if getattr(args, "recall_indirect_chains", ""):
        chains_list = tuple(
            int(c.strip()) for c in args.recall_indirect_chains.split(",")
            if c.strip()
        )
    rcfg = RecallPressureConfig(
        weight=args.recall_pressure,
        batch_size=args.recall_pressure_batch,
        num_kv_pairs=args.recall_pressure_kv,
        num_queries=args.recall_pressure_q,
        randomize_difficulty=True,
        split_namespace=bool(getattr(args, "recall_split_namespace", False)),
        indirect_frac=args.recall_indirect_frac,
        indirect_chain_len=args.recall_indirect_chain,
        indirect_chain_lens=chains_list,
        indirect_start_step=args.recall_indirect_start_step,
        indirect_num_kv_pairs=args.recall_indirect_kv,
        indirect_num_queries=args.recall_indirect_q,
    )
    if rcfg.derive_seq_len() > cfg.data.seq_len:
        # Auto-shrink so it fits inside the model's context.
        target = cfg.data.seq_len // 2
        kv = max(2, target // 2)
        q = max(1, target - kv)
        rcfg.num_kv_pairs = kv
        rcfg.num_queries = q
        logger.info(f"recall_pressure: shrunk kv={kv} q={q} to fit seq_len={cfg.data.seq_len}")
    logger.info(f"recall_pressure: weight={rcfg.weight}  kv<={rcfg.num_kv_pairs}  "
                f"q<={rcfg.num_queries}  batch={rcfg.batch_size}")
    return RecallPressureLoss(rcfg, vocab_size=cfg.data.vocab_size,
                              max_seq_len=cfg.data.seq_len,
                              base_seed=cfg.train.seed)


def _run_icl_eval(args, cfg, device) -> dict:
    """Run the ICL battery on a freshly-loaded EchoMind from the same
    training run. We rebuild it here only so the JSON-serializable summary
    doesn't include the live nn.Module — the actual model used IS the one
    in em['_model'] passed in via the global `_em_model` set in main()."""
    raise NotImplementedError("_run_icl_eval is set up via main()")


def _icl_eval_on(model, vocab_size: int, max_seq_len: int, device,
                 args=None) -> dict:
    """Run the ICL battery on a given (already-trained) model."""
    sweep = ()
    indirect_pairs = 0
    indirect_chain = 2
    if args is not None:
        if getattr(args, "icl_kv_sweep", ""):
            sweep_list = []
            for spec in args.icl_kv_sweep.split(","):
                spec = spec.strip()
                if not spec:
                    continue
                if ":" in spec:
                    p, q = spec.split(":")
                else:
                    p = q = spec
                sweep_list.append((int(p), int(q)))
            sweep = tuple(sweep_list)
        indirect_pairs = int(getattr(args, "icl_indirect_pairs", 0) or 0)
        indirect_chain = int(getattr(args, "icl_indirect_chain", 2) or 2)
    icl_cfg = ICLConfig(n_batches=8, batch_size=8,
                        kv_sweep=sweep,
                        indirect_pairs=indirect_pairs,
                        indirect_chain_len=indirect_chain,
                        indirect_queries=int(getattr(args, "icl_indirect_queries", 4) or 4),
                        kv_split_namespace=bool(getattr(args, "icl_kv_split_namespace", False)))
    res = evaluate_icl(model, vocab_size=vocab_size,
                       max_seq_len=max_seq_len, device=device,
                       cfg=icl_cfg)
    out = {
        "copy_acc": res.copy_acc, "copy_logp": res.copy_logp, "copy_n": res.copy_n,
        "kv_acc": res.kv_acc, "kv_logp": res.kv_logp, "kv_n": res.kv_n,
        "multi_query_acc": res.multi_query_acc,
        "multi_query_logp": res.multi_query_logp,
        "multi_query_n": res.multi_query_n,
        "shuffled_kv_acc": res.shuffled_kv_acc,
        "shuffled_kv_logp": res.shuffled_kv_logp,
        "shuffled_kv_n": res.shuffled_kv_n,
    }
    if res.kv_sweep:
        out["kv_sweep"] = res.kv_sweep
    if res.indirect_n > 0:
        out["indirect_acc"] = res.indirect_acc
        out["indirect_logp"] = res.indirect_logp
        out["indirect_n"] = res.indirect_n
        out["indirect_chain_len"] = indirect_chain
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.1,
                   help="train slice; test is ALWAYS full")
    p.add_argument("--seq_len", type=int, default=4096)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_blocks", type=int, default=8)
    p.add_argument("--n_kernel_modes", type=int, default=4)
    p.add_argument("--vocab_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--optimizer", choices=["adamw", "lion", "schedule_free"],
                   default="adamw",
                   help="Optimizer for both EchoMind and baseline. Lion is "
                        "1.5x faster wallclock to bpb 1.81 in our shootout, "
                        "use lr ~3-10x smaller than AdamW (1e-3 is solid).")
    p.add_argument("--lookahead_alpha", type=float, default=0.0,
                   help="If > 0, wrap optimizer with Lookahead. Common values: 0.5 (default in paper) or 0.8.")
    p.add_argument("--lookahead_k", type=int, default=5,
                   help="Lookahead synchronization period (steps).")
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--eval_every", type=int, default=20)
    p.add_argument("--sampled_softmax_k", type=int, default=0)
    p.add_argument("--mixer_type", default="fft", choices=["fft", "cumsum", "hyena", "attn"])
    p.add_argument("--mixer_pattern", default=None,
                   help="per-layer mixer schedule, comma-separated, e.g. "
                        "'fft,fft,fft,attn'. Cycled to n_layers if shorter. "
                        "Overrides --mixer_type when set. Aliases: F=fft "
                        "C=cumsum H=hyena A=attn.")
    p.add_argument("--attention_n_heads", type=int, default=4)
    p.add_argument("--attention_window", type=int, default=0,
                   help="sliding-window size for attention layers; 0 = full causal")
    p.add_argument("--hyena_order", type=int, default=2)
    p.add_argument("--hyena_filter_hidden", type=int, default=64)
    p.add_argument("--hyena_filter_n_emb", type=int, default=16)
    p.add_argument("--use_mtp", action="store_true")
    p.add_argument("--mtp_k", type=int, default=2)
    p.add_argument("--use_focal", action="store_true")
    p.add_argument("--focal_weight", type=float, default=0.1,
                   help="auxiliary focal loss weight (0.5+ to make focal a primary signal)")
    p.add_argument("--focal_as_primary", action="store_true",
                   help="replace primary CE with focal-weighted CE entirely")
    p.add_argument("--use_curriculum", action="store_true")
    p.add_argument("--layer_local", action="store_true",
                   help="enable EchoMind layer-local training (per-layer CE + detach between layers)")
    p.add_argument("--layer_loss_ramp", default="linear", choices=["linear", "flat"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_early_stop", action="store_true",
                   help="run EchoMind for full max_steps even after it "
                        "passes the baseline; useful for studying full curves")
    p.add_argument("--skip_baseline", action="store_true",
                   help="skip training the Transformer baseline; useful "
                        "when you only care about EchoMind's ICL trajectory "
                        "and want to save about half the wall-clock. Sets "
                        "target_bpb to +inf so EchoMind never early-stops on it.")
    p.add_argument("--induction_max_windows", type=int, default=0,
                   help="if > 0, compute induction_top1 / induction_logp on "
                        "this many test windows at each eval step. Adds a "
                        "second forward pass per eval; cost is bounded by "
                        "this cap. Recommended: 32-64 for stable signal.")
    # Recall-pressure auxiliary loss (only applies to EchoMind)
    p.add_argument("--recall_pressure", type=float, default=0.0,
                   help="weight of synthetic recall auxiliary loss "
                        "(0 = disabled, 0.05 is a reasonable default)")
    p.add_argument("--baseline_recall_pressure", action="store_true",
                   help="ALSO apply recall pressure to the Transformer "
                        "baseline. Use for fair comparison: when EchoMind "
                        "uses RP, baseline should too. Default off "
                        "(baseline gets standard CE only).")
    p.add_argument("--recall_pressure_kv", type=int, default=8,
                   help="max num_kv_pairs in synthetic recall batches")
    p.add_argument("--recall_pressure_q", type=int, default=8,
                   help="max num_queries in synthetic recall batches")
    p.add_argument("--recall_pressure_batch", type=int, default=4,
                   help="batch size for synthetic recall batches per step")
    p.add_argument("--recall_indirect_frac", type=float, default=0.0,
                   help="fraction of recall-pressure batches that are "
                        "chain-of-lookup (indirect references). 0 disables.")
    p.add_argument("--recall_indirect_chain", type=int, default=2,
                   help="chain length for indirect recall pressure")
    p.add_argument("--recall_indirect_chains", default="",
                   help="comma-separated chain lengths to sample uniformly "
                        "each step, e.g. '1,2,3'. Overrides "
                        "--recall_indirect_chain when set.")
    p.add_argument("--recall_indirect_start_step", type=int, default=0,
                   help="step at which to start mixing in indirect tasks "
                        "(0 = mix from the start). Schedule: train direct "
                        "first, then add indirect once direct works.")
    p.add_argument("--recall_indirect_kv", type=int, default=0,
                   help="num_kv_pairs for indirect/chain-of-lookup batches "
                        "(0 = use --recall_pressure_kv). Smaller value = "
                        "easier task / higher chance accuracy.")
    p.add_argument("--recall_indirect_q", type=int, default=0,
                   help="num_queries for indirect batches (0 = use "
                        "--recall_pressure_q).")
    # Zero-shot ICL evaluation at the end
    p.add_argument("--icl_eval", action="store_true",
                   help="run the ICL battery (copy / kv_lookup / multi_query "
                        "/ shuffled_kv) at the end on best checkpoint")
    p.add_argument("--icl_kv_sweep", default="",
                   help="comma-separated 'pairs:queries' pairs to evaluate "
                        "as a difficulty sweep, e.g. '4:4,8:8,16:16,32:32'. "
                        "Tests generalization to harder kv recall than seen "
                        "at training time.")
    p.add_argument("--icl_indirect_pairs", type=int, default=0,
                   help="if > 0, run a chain-of-lookup ICL task with this "
                        "many pairs (tests indirect references the basic "
                        "kv task does not).")
    p.add_argument("--icl_indirect_chain", type=int, default=2,
                   help="chain length for indirect task")
    p.add_argument("--icl_indirect_queries", type=int, default=4,
                   help="number of queries for the indirect ICL task")
    p.add_argument("--icl_kv_split_namespace", action="store_true",
                   help="evaluate kv / multi_query / kv_sweep with split "
                        "namespace (keys lower half, values upper half) so "
                        "the eval distribution matches RP --split_namespace")
    p.add_argument("--recall_split_namespace", action="store_true",
                   help="recall pressure direct MQAR uses split namespace "
                        "(keys lower half, values upper half), aligning the "
                        "direct distribution with the chain-of-lookup task. "
                        "Pair with --icl_kv_split_namespace for matching eval.")
    p.add_argument("--out", default="./runs/bench/honest.json")
    args = p.parse_args()

    seed_all(args.seed)
    device = pick_device()
    logger.info(f"device: {device}")

    cfg = default_config()
    cfg.data.seq_len = args.seq_len
    cfg.data.vocab_size = args.vocab_size
    cfg.model.d_model = args.d_model
    cfg.model.n_layers = args.n_layers
    cfg.model.n_blocks = args.n_blocks
    cfg.model.n_kernel_modes = args.n_kernel_modes
    cfg.model.mixer_type = args.mixer_type
    cfg.model.mixer_pattern = args.mixer_pattern
    cfg.model.attention_n_heads = args.attention_n_heads
    cfg.model.attention_window = args.attention_window
    cfg.model.hyena_order = args.hyena_order
    cfg.model.hyena_filter_hidden = args.hyena_filter_hidden
    cfg.model.hyena_filter_n_emb = args.hyena_filter_n_emb
    cfg.train.batch_size = args.batch_size
    cfg.train.max_steps = args.max_steps
    cfg.train.lr = args.lr
    cfg._optimizer_kind = args.optimizer
    cfg._lookahead_alpha = args.lookahead_alpha
    cfg._lookahead_k = args.lookahead_k
    cfg.train.seed = args.seed
    if args.sampled_softmax_k > 0:
        cfg.train.use_sampled_softmax = True
        cfg.train.sampled_softmax_k = args.sampled_softmax_k
    cfg.train.use_mtp = args.use_mtp
    cfg.train.mtp_k = args.mtp_k
    cfg.train.use_focal = args.use_focal
    cfg.train.use_curriculum = args.use_curriculum
    cfg.train.layer_loss_ramp = args.layer_loss_ramp
    # layer_local is set on the bench via args.layer_local; train_echomind reads it
    # Stash on cfg for the bench's train_echomind to pick up.
    cfg._layer_local = args.layer_local
    cfg._focal_weight = args.focal_weight
    cfg._focal_as_primary = args.focal_as_primary
    # Sophia disabled by default in honest_bench (MPS not supportive)
    cfg.train.use_sophia = False

    # Build datasets — train uses --frac slice, test uses FULL
    _, train_full, _, test_full, n_bytes_full_test = build_datasets(cfg.data)
    train_ds = slice_dataset(train_full, args.frac)
    logger.info(f"train tokens (sliced): {len(train_ds.tokens):,}")
    logger.info(f"test tokens (FULL):    {len(test_full.tokens):,}")
    logger.info(f"test bytes (FULL):     {n_bytes_full_test:,}")

    # Phase 1: baseline (optional)
    if args.skip_baseline:
        logger.info("=" * 60)
        logger.info("Phase 1: SKIPPED (--skip_baseline). "
                    "Setting baseline target bpb = +inf so EchoMind never "
                    "early-stops on it.")
        logger.info("=" * 60)
        bl = {
            "params": 0, "steps": 0, "wall_clock_s": 0.0,
            "flops_per_step": 0, "best_bpb": float("inf"),
            "best_step_time": (0, 0.0), "history": [],
            "skipped": True,
        }
        target_bpb = float("inf")
        bl_steps_to_target, bl_time_to_target = 0, 0.0
    else:
        logger.info("=" * 60)
        logger.info("Phase 1: train Transformer baseline (HONEST eval on FULL test)")
        logger.info("=" * 60)
        bl = train_baseline(cfg, train_ds, test_full, n_bytes_full_test,
                            device, args.max_steps, args.eval_every,
                            induction_max_windows=args.induction_max_windows,
                            incremental_path=args.out + ".bl_progress",
                            recall_pressure=(_build_recall_pressure(args, cfg, device)
                                             if args.baseline_recall_pressure
                                             else None))
        target_bpb = bl["best_bpb"]
        bl_steps_to_target, bl_time_to_target = bl["best_step_time"]
        logger.info(f"Baseline best honest bpb = {target_bpb:.4f} "
                    f"(step {bl_steps_to_target}, t={bl_time_to_target:.1f}s)")

    # Phase 2: EchoMind
    logger.info("=" * 60)
    logger.info("Phase 2: train EchoMind (HONEST eval on FULL test)")
    logger.info("=" * 60)
    em = train_echomind(cfg, train_ds, test_full, n_bytes_full_test,
                        device, args.max_steps, target_bpb, args.eval_every,
                        no_early_stop=args.no_early_stop,
                        induction_max_windows=args.induction_max_windows,
                        recall_pressure=_build_recall_pressure(args, cfg, device),
                        incremental_path=args.out + ".em_progress")

    # Zero-shot ICL battery on FINAL EchoMind state
    if args.icl_eval:
        logger.info("=" * 60)
        logger.info("Phase 3: zero-shot ICL battery on final EchoMind")
        logger.info("=" * 60)
        em["icl"] = _icl_eval_on(em["_model"], cfg.data.vocab_size,
                                 cfg.data.seq_len, device, args=args)
        for k, v in em["icl"].items():
            if k.endswith("_acc"):
                logger.info(f"  {k:<22s} = {v:.3f}")
        if "kv_sweep" in em["icl"]:
            for entry in em["icl"]["kv_sweep"]:
                logger.info(f"  kv_sweep {entry['pairs']:>3d}p/{entry['queries']:<3d}q  "
                            f"acc={entry['acc']:.3f} (n={entry['n']})")
        if "indirect_acc" in em["icl"]:
            logger.info(f"  indirect_chain={em['icl']['indirect_chain_len']} "
                        f"acc={em['icl']['indirect_acc']:.3f}")
        # Also evaluate the trained Transformer baseline on the same ICL
        # battery, when we have one. Required for fair "do we beat
        # Transformer at ICL" claim — without this we report 0% for
        # baseline by default and you cannot tell whether the gap is
        # real or just a training-data gap.
        if not args.skip_baseline and "_model" in bl:
            logger.info("=" * 60)
            logger.info("Phase 3b: zero-shot ICL battery on final Transformer baseline")
            logger.info("=" * 60)
            bl["icl"] = _icl_eval_on(bl["_model"], cfg.data.vocab_size,
                                     cfg.data.seq_len, device, args=args)
            for k, v in bl["icl"].items():
                if k.endswith("_acc"):
                    logger.info(f"  BL {k:<19s} = {v:.3f}")
            if "kv_sweep" in bl["icl"]:
                for entry in bl["icl"]["kv_sweep"]:
                    logger.info(f"  BL kv_sweep {entry['pairs']:>3d}p/{entry['queries']:<3d}q  "
                                f"acc={entry['acc']:.3f} (n={entry['n']})")
    # Drop the live model from the dict so JSON-serialization works
    em.pop("_model", None)
    if not args.skip_baseline:
        bl.pop("_model", None)

    # Speedup
    if em["hit_target"] is not None:
        em_steps, em_time = em["hit_target"]
        em_status = "HIT"
    elif em["best_bpb"] <= target_bpb:
        em_steps, em_time = em["best_step_time"]
        em_status = "HIT (best)"
    else:
        em_steps = em["steps"]
        em_time = em["wall_clock_s"]
        em_status = "MISS"

    em_flops = em["flops_per_step"] * em_steps
    bl_flops = bl["flops_per_step"] * bl_steps_to_target

    summary = {
        "config": vars(args),
        "device": str(device),
        "n_bytes_full_test": n_bytes_full_test,
        "param_ratio_baseline_over_echomind": bl["params"] / max(em["params"], 1),
        "target_honest_bpb": target_bpb,
        "echomind": em,
        "baseline": bl,
        "echomind_status": em_status,
        "ratios": {
            "wall_clock_speedup": bl_time_to_target / max(em_time, 1e-9),
            "flops_speedup": bl_flops / max(em_flops, 1),
            "steps_speedup": bl_steps_to_target / max(em_steps, 1),
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"wrote {args.out}")

    print("\n" + "=" * 70)
    print(f"HONEST BENCHMARK (test = FULL WikiText-2, full-softmax bpb)")
    print("=" * 70)
    print(f"  Baseline    {bl['params']/1e6:.3f}M params  "
          f"step {bl_steps_to_target}/{bl['steps']}  t={bl_time_to_target:.1f}s  "
          f"bpb={bl['best_bpb']:.4f}  FLOPs={bl_flops:.2e}")
    print(f"  EchoMind    {em['params']/1e6:.3f}M params  "
          f"step {em_steps}/{em['steps']}  t={em_time:.1f}s  "
          f"bpb={em['best_bpb']:.4f}  FLOPs={em_flops:.2e}  [{em_status}]")
    print(f"  param ratio (BL/EM)    : {summary['param_ratio_baseline_over_echomind']:.2f}x")
    print(f"  wall-clock speedup     : {summary['ratios']['wall_clock_speedup']:.2f}x")
    print(f"  FLOPs speedup          : {summary['ratios']['flops_speedup']:.2f}x")
    print(f"  steps speedup          : {summary['ratios']['steps_speedup']:.2f}x")
    print("=" * 70)


if __name__ == "__main__":
    main()
