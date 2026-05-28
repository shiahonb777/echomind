"""M2 verification: every ablate flag runs end-to-end for a few steps.

Per contract section 六 M2 + 5.3 modules:
  Required ablations: no_fft, no_structured, no_local, no_dfa, with_dfa,
                      no_mtp, no_sophia, no_focal, no_curriculum, all_off,
                      None (full stack)

For each, we synthesize a tiny dataset and run 5 training steps,
asserting (a) it doesn't crash and (b) loss is finite.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np
import torch

from echomind.config import default_config
from echomind.data import PackedDataset
from echomind.losses import DFAFeedback, compute_loss
from echomind.model import EchoMind
from echomind.modules import (
    Curriculum,
    FocalLMLoss,
    MultiTokenPredictor,
    Sophia,
    compute_mtp_loss,
)
from echomind.utils import pick_device, seed_all


def _toy_cfg(ablate=None):
    cfg = default_config(ablate=ablate)
    cfg.data.vocab_size = 64
    cfg.data.seq_len = 32
    cfg.model.d_model = 32
    cfg.model.n_layers = 2
    cfg.model.n_blocks = 4
    cfg.model.ffn_expansion = 2
    cfg.model.n_kernel_modes = 2
    cfg.model.dropout = 0.0
    cfg.train.batch_size = 4
    cfg.train.mtp_k = 2
    return cfg


def run_ablation(ablate):
    seed_all(0)
    cfg = _toy_cfg(ablate=ablate)
    device = pick_device()

    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=cfg.ablate).to(device)
    n_tokens = cfg.data.seq_len * 100
    tokens = np.random.randint(0, cfg.data.vocab_size, size=n_tokens, dtype=np.int32)
    ds = PackedDataset(tokens, seq_len=cfg.data.seq_len)
    rng = np.random.default_rng(0)

    mtp = None
    if cfg.train.use_mtp and cfg.train.mtp_k > 1:
        mtp = MultiTokenPredictor(cfg.model.d_model, cfg.data.vocab_size,
                                  k=cfg.train.mtp_k, decay=cfg.train.mtp_decay).to(device)

    focal = FocalLMLoss(cfg.train.focal_gamma, cfg.train.focal_ema_decay) \
        if cfg.train.use_focal else None

    cur = Curriculum(len(tokens), cfg.data.seq_len,
                     cfg.train.curriculum_warmup_frac, total_steps=20) \
        if cfg.train.use_curriculum else None

    dfa = None
    if cfg.train.use_dfa:
        dfa = DFAFeedback(cfg.model.n_layers, cfg.model.d_model, device, seed=1)

    params = list(model.parameters()) + (list(mtp.parameters()) if mtp else [])
    if cfg.train.use_sophia:
        opt = Sophia(params, lr=1e-3, rho=cfg.train.sophia_rho)
    else:
        opt = torch.optim.AdamW(params, lr=1e-3)

    layer_local = (cfg.ablate != "no_local")
    losses = []
    for step in range(5):
        batch = (cur.sample_batch(tokens, cfg.train.batch_size, step, rng)
                 if cur else ds.random_batch(cfg.train.batch_size, rng)).to(device)
        idx = batch[:, :-1]
        target = batch[:, 1:]

        out = model(idx, layer_local=layer_local)
        bd = compute_loss(out, target, cfg, embedding_weight=model.tok_emb.weight, dfa=dfa)
        loss = bd.total
        if mtp is not None:
            mtp_logits = mtp(out.layer_hiddens[-1],
                             tok_emb_weight=model.tok_emb.weight,
                             primary_logits=out.final_logits)
            mtp_total, _ = compute_mtp_loss(mtp_logits, target, mtp.step_weights)
            loss = loss + 0.5 * mtp_total
        if focal is not None:
            loss = loss + 0.1 * focal(out.final_logits, target)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.item()))

    assert all(np.isfinite(l) for l in losses), f"non-finite loss: {losses}"
    return losses


def main():
    ablations = [
        None,
        "no_fft", "no_structured", "no_local",
        "no_dfa", "with_dfa",
        "no_mtp", "no_sophia", "no_focal", "no_curriculum",
        "all_off",
    ]
    print("\n" + "=" * 64)
    print(f"M2 ablation smoke test on device={pick_device()}")
    print("=" * 64)
    fail = []
    for ab in ablations:
        try:
            losses = run_ablation(ab)
            tag = ab if ab is not None else "FULL"
            print(f"  [PASS] ablate={tag:<14}  losses={[f'{l:.3f}' for l in losses]}")
        except Exception as e:
            tag = ab if ab is not None else "FULL"
            print(f"  [FAIL] ablate={tag:<14}  {type(e).__name__}: {e}")
            fail.append(tag)
    print("=" * 64)
    if fail:
        print(f"FAILED: {fail}")
        sys.exit(1)
    print("ALL ABLATIONS PASS")


if __name__ == "__main__":
    main()
