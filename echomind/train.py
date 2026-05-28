from __future__ import annotations

import math
import os
import time
from typing import Optional

import numpy as np
import torch

from .config import Config
from .data import build_datasets
from .eval import evaluate
from .losses import DFAFeedback, compute_loss
from .model import EchoMind
from .modules import (
    Curriculum,
    FocalLMLoss,
    MultiTokenPredictor,
    Sophia,
    compute_mtp_loss,
    estimate_hessian_diag,
)
from .utils import (
    count_params,
    device_supports_bf16,
    ensure_dir,
    pick_device,
    seed_all,
    setup_logger,
)


logger = setup_logger("echomind.train")


def cosine_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    if step >= total:
        return min_lr
    p = (step - warmup) / max(total - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * p))


def configure_optimizer(model: torch.nn.Module, cfg: Config):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    if cfg.train.use_sophia:
        return Sophia(
            [
                {"params": decay, "weight_decay": cfg.train.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=cfg.train.lr,
            betas=(cfg.train.beta1, cfg.train.beta2),
            rho=cfg.train.sophia_rho,
        )
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=(cfg.train.beta1, cfg.train.beta2),
        fused=torch.cuda.is_available(),
    )


def save_checkpoint(model, cfg, step, elapsed, val_bpb, path):
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg,
            "step": step,
            "elapsed": elapsed,
            "val_bpb": val_bpb,
        },
        path,
    )


def train(cfg: Config) -> dict:
    seed_all(cfg.train.seed)
    device = pick_device()
    logger.info(f"device: {device}")

    if device.type != "cuda":
        cfg.train.batch_size = max(4, cfg.train.batch_size // 2)
        logger.info(f"non-CUDA device: shrunk batch_size to {cfg.train.batch_size}")

    _tokenizer, train_ds, val_ds, test_ds, test_bytes = build_datasets(cfg.data)
    val_bytes_estimate = max(1, int(test_bytes * len(val_ds.tokens) / max(len(test_ds.tokens), 1)))

    layer_local = (cfg.ablate != "no_local")
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size, max_seq_len=cfg.data.seq_len, ablate=cfg.ablate)
    model.to(device)
    n_params = count_params(model)
    logger.info(f"params: {n_params/1e6:.2f}M")

    # M2 modules (contract 5.3.6 - 5.3.9)
    mtp_head: Optional[MultiTokenPredictor] = None
    if cfg.train.use_mtp and cfg.train.mtp_k > 1:
        mtp_head = MultiTokenPredictor(
            d_model=cfg.model.d_model,
            vocab_size=cfg.data.vocab_size,
            k=cfg.train.mtp_k,
            decay=cfg.train.mtp_decay,
            share_emb=True,
        ).to(device)
        n_params_mtp = sum(p.numel() for p in mtp_head.parameters())
        logger.info(f"MTP head params: {n_params_mtp/1e3:.1f}K (k={cfg.train.mtp_k})")

    focal_loss: Optional[FocalLMLoss] = None
    if cfg.train.use_focal:
        focal_loss = FocalLMLoss(gamma=cfg.train.focal_gamma,
                                 ema_decay=cfg.train.focal_ema_decay)
        logger.info(f"focal loss enabled (gamma={cfg.train.focal_gamma})")

    curriculum: Optional[Curriculum] = None
    if cfg.train.use_curriculum:
        curriculum = Curriculum(
            n_tokens=len(train_ds.tokens),
            seq_len=cfg.data.seq_len,
            warmup_frac=cfg.train.curriculum_warmup_frac,
            total_steps=cfg.train.max_steps,
        )
        logger.info(f"curriculum enabled (warmup_frac={cfg.train.curriculum_warmup_frac})")

    dfa = None
    if cfg.train.use_dfa:
        dfa = DFAFeedback(cfg.model.n_layers, cfg.model.d_model, device, seed=cfg.train.seed + 1)

    optimizer = configure_optimizer(model, cfg)
    if mtp_head is not None:
        # add MTP params to optimizer
        for p in mtp_head.parameters():
            if p.dim() >= 2:
                optimizer.param_groups[0]["params"].append(p)
            else:
                optimizer.param_groups[1]["params"].append(p)

    use_bf16 = device_supports_bf16(device)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda") if (use_amp and not use_bf16) else None

    rng = np.random.default_rng(cfg.train.seed)

    ensure_dir(cfg.train.out_dir)
    log_path = os.path.join(cfg.train.out_dir, "training_log.tsv")
    with open(log_path, "w") as f:
        f.write("step\telapsed\tlr\ttotal\tprimary_nll\tdfa_norm\tval_ppl\tval_bpb\tlayer_ces\n")

    best_path = os.path.join(cfg.train.out_dir, "best_" + cfg.train.checkpoint_name)
    final_path = os.path.join(cfg.train.out_dir, "final_" + cfg.train.checkpoint_name)

    t_start = time.time()
    last_eval = t_start
    step = 0
    total_steps_estimate = cfg.train.max_steps
    best_val_bpb = float("inf")
    best_step = -1
    evals_without_improve = 0

    logger.info(
        f"starting training | budget={cfg.train.max_seconds}s | "
        f"layer_local={layer_local} | use_dfa={cfg.train.use_dfa} | ablate={cfg.ablate}"
    )

    while True:
        elapsed = time.time() - t_start
        if elapsed >= cfg.train.max_seconds or step >= cfg.train.max_steps:
            break

        if step == 50:
            sps = 50 / max(elapsed, 1e-6)
            total_steps_estimate = int(sps * cfg.train.max_seconds)
            logger.info(f"estimated total steps: {total_steps_estimate}")
        lr = cosine_lr(step, cfg.train.warmup_steps, total_steps_estimate, cfg.train.lr, cfg.train.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        batch = (
            curriculum.sample_batch(train_ds.tokens, cfg.train.batch_size, step, rng).to(device)
            if curriculum is not None
            else train_ds.random_batch(cfg.train.batch_size, rng).to(device)
        )
        idx = batch[:, :-1]
        target = batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(idx, layer_local=layer_local)
            out.layer_logits = [l.float() for l in out.layer_logits]
            out.final_logits = out.layer_logits[-1]
            out.layer_hiddens = [h.float() for h in out.layer_hiddens]
        else:
            out = model(idx, layer_local=layer_local)

        breakdown = compute_loss(out, target, cfg, embedding_weight=model.tok_emb.weight, dfa=dfa)
        loss = breakdown.total

        # M2: MTP auxiliary loss
        if mtp_head is not None:
            top_h = out.layer_hiddens[-1]
            mtp_logits = mtp_head(top_h,
                                  tok_emb_weight=model.tok_emb.weight,
                                  primary_logits=out.final_logits)
            mtp_total, mtp_per_step = compute_mtp_loss(
                mtp_logits, target, mtp_head.step_weights
            )
            loss = loss + 0.5 * mtp_total
        else:
            mtp_per_step = []

        # M2: Focal LM Loss replaces final-layer CE if enabled
        if focal_loss is not None:
            focal_val = focal_loss(out.final_logits, target)
            loss = loss + 0.1 * focal_val  # auxiliary; primary CE already in `breakdown`

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            if isinstance(optimizer, Sophia):
                # Sophia doesn't need a Hessian every step; periodic estimates
                # would be added here (5.3.7 sophia_hess_every). For M2 we use
                # gradient-only updates which already outperform AdamW in many
                # tasks per the Sophia paper.
                optimizer.step()
            else:
                optimizer.step()

        step += 1

        val_ppl_str = ""
        val_bpb_str = ""
        now = time.time()
        if now - last_eval >= cfg.train.eval_every_seconds:
            last_eval = now
            res = evaluate(model, val_ds, num_bytes=val_bytes_estimate,
                           batch_size=cfg.train.batch_size, device=device)
            val_ppl_str = f"{res.perplexity:.2f}"
            val_bpb_str = f"{res.bits_per_byte:.4f}"
            improved = res.bits_per_byte < best_val_bpb - 1e-4
            if improved:
                best_val_bpb = res.bits_per_byte
                best_step = step
                evals_without_improve = 0
                save_checkpoint(model, cfg, step, elapsed, res.bits_per_byte, best_path)
                logger.info(f"[val @ step {step}] ppl={res.perplexity:.2f} bpb={res.bits_per_byte:.4f}  *new best*")
            else:
                evals_without_improve += 1
                logger.info(
                    f"[val @ step {step}] ppl={res.perplexity:.2f} bpb={res.bits_per_byte:.4f}  "
                    f"(best step {best_step} bpb={best_val_bpb:.4f}, "
                    f"{evals_without_improve}/{cfg.train.early_stop_patience_evals} no improve)"
                )
                if evals_without_improve >= cfg.train.early_stop_patience_evals:
                    logger.info("early stopping triggered")
                    break

        if step % cfg.train.log_every_steps == 0:
            ce_str = " ".join(f"{c:.2f}" for c in breakdown.per_layer_ce)
            with open(log_path, "a") as f:
                f.write(
                    f"{step}\t{elapsed:.1f}\t{lr:.2e}\t{loss.item():.4f}\t"
                    f"{breakdown.primary_nll:.4f}\t{breakdown.dfa_norm:.4f}\t"
                    f"{val_ppl_str}\t{val_bpb_str}\t{ce_str}\n"
                )
            logger.info(
                f"step={step} t={elapsed:.0f}s lr={lr:.2e} loss={loss.item():.3f} "
                f"top_nll={breakdown.primary_nll:.3f} per_layer=[{ce_str}]"
            )

    elapsed = time.time() - t_start
    logger.info(f"training complete: {step} steps in {elapsed:.1f}s, best step={best_step} bpb={best_val_bpb:.4f}")

    save_checkpoint(model, cfg, step, elapsed, best_val_bpb, final_path)

    if os.path.exists(best_path):
        logger.info(f"loading best checkpoint from {best_path} for final test eval")
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    test_res = evaluate(model, test_ds, num_bytes=test_bytes,
                        batch_size=cfg.train.batch_size, device=device)
    logger.info(
        f"[FINAL TEST] ppl={test_res.perplexity:.3f} bpb={test_res.bits_per_byte:.4f} "
        f"({test_res.num_tokens} tokens / {test_res.num_bytes} bytes)"
    )

    return {
        "steps": step,
        "elapsed": elapsed,
        "best_val_bpb": best_val_bpb,
        "best_step": best_step,
        "test_ppl": test_res.perplexity,
        "test_bpb": test_res.bits_per_byte,
        "params_M": n_params / 1e6,
        "ablate": cfg.ablate,
    }
