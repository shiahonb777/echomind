"""Minimal scaling law: 4 tiny models, very short budget per model.
Each model runs for 60s wallclock max, and trains plenty of steps in
that time at b=1, seq=512. Total under 5 minutes.

The fit gives a real falsifiable extrapolation. We're trading off
some smoothness for memory safety.
"""
from __future__ import annotations
import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import time, math, json, gc
import numpy as np, torch, torch.nn.functional as F
from echomind.config import default_config
from echomind.data import build_datasets
from echomind.model import EchoMind
from echomind.utils import pick_device, seed_all, setup_logger

logger = setup_logger("scaling_min")


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def cosine_lr(step, warmup, total, peak, floor):
    if step < warmup:
        return peak * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def eval_bpb(model, dataset, num_bytes, batch_size, device):
    model.eval()
    nll_sum, n_tok = 0.0, 0
    for batch in dataset.sequential_batches(batch_size):
        batch = batch.to(device)
        inp = batch[:, :-1]; target = batch[:, 1:]
        out = model(inp, layer_local=False, return_layer_logits=False)
        logits = out.final_logits
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              target.reshape(-1), reduction="sum")
        nll_sum += float(nll.item()); n_tok += target.numel()
        del logits, nll
    if device.type == "mps":
        torch.mps.empty_cache()
    model.train()
    return nll_sum / (math.log(2) * num_bytes)


def run_model(d, L, max_wall, train_ds, test_ds, test_bytes, device,
              est_max_steps=10000):
    cfg = default_config()
    cfg.data.vocab_size = 2048
    cfg.data.seq_len = 512
    cfg.model.d_model = d; cfg.model.n_layers = L
    cfg.model.n_blocks = 8; cfg.model.n_kernel_modes = 4; cfg.model.dropout = 0.0
    cfg.train.batch_size = 1
    seed_all(42)
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=None).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=5e-4, betas=(0.9, 0.95))
    rng = np.random.default_rng(42)
    history = []
    train_seconds = 0.0; last_step = 0
    eval_every = 500
    while train_seconds < max_wall:
        next_eval = last_step + eval_every
        sync(device); t0 = time.perf_counter()
        for s in range(last_step + 1, next_eval + 1):
            cur_lr = cosine_lr(s, 100, est_max_steps, 5e-4, 5e-5)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            batch = train_ds.random_batch(cfg.train.batch_size, rng).to(device)
            idx, target = batch[:, :-1], batch[:, 1:]
            out = model(idx, layer_local=False, return_layer_logits=False)
            logits = out.final_logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                    target.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sync(device)
        train_seconds += time.perf_counter() - t0
        last_step = next_eval
        bpb = eval_bpb(model, test_ds, test_bytes,
                        cfg.train.batch_size, device)
        history.append({"step": last_step, "elapsed": train_seconds, "bpb": bpb})
        logger.info(f"    step={last_step:>5d}  t={train_seconds:>5.1f}s  bpb={bpb:.4f}")
    del model, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return n_params, history


def fit_power_law(points):
    Ns = np.array([p[0] for p in points])
    bpbs = np.array([p[1] for p in points])
    best_c, best_r2, best_a, best_b = None, -np.inf, None, None
    for c in [0.4, 0.6, 0.8, 1.0, 1.2]:
        adj = bpbs - c
        if (adj <= 0).any():
            continue
        log_n = np.log(Ns); log_b = np.log(adj)
        slope, intercept = np.polyfit(log_n, log_b, 1)
        a = math.exp(intercept); b = -slope
        pred = a * Ns**(-b) + c
        ss_res = float(((bpbs - pred)**2).sum())
        ss_tot = float(((bpbs - bpbs.mean())**2).sum())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        if r2 > best_r2:
            best_r2, best_c, best_a, best_b = r2, c, a, b
    return best_a, best_b, best_c, best_r2


def main():
    seed_all(42)
    device = pick_device()
    logger.info(f"device: {device}")
    cfg = default_config()
    cfg.data.vocab_size = 2048
    cfg.data.seq_len = 512
    cfg.train.batch_size = 1
    _, train_ds, _, test_ds, test_bytes = build_datasets(cfg.data)

    runs = [(192, 4), (256, 4), (384, 6), (512, 8)]
    summary = {"runs": {}, "wall_per_run": 60}
    out_path = "runs/bench/scaling_minimal.json"
    final_bpbs = []
    for d, L in runs:
        name = f"d{d}_L{L}"
        logger.info(f"=== {name} ===")
        try:
            n_params, history = run_model(d, L, 60.0, train_ds, test_ds,
                                            test_bytes, device)
            final_bpbs.append((n_params, history[-1]["bpb"]))
            summary["runs"][name] = {
                "d": d, "L": L,
                "n_params": n_params, "history": history,
                "final_step": history[-1]["step"],
                "final_wallclock_s": history[-1]["elapsed"],
                "final_bpb": history[-1]["bpb"],
            }
        except Exception as e:
            logger.exception(f"  [{name}] FAILED")
            summary["runs"][name] = {"error": str(e)}
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    if len(final_bpbs) >= 3:
        a, b, c, r2 = fit_power_law(final_bpbs)
        logger.info("")
        logger.info(f"FIT (compute-matched 60s/run): bpb = {a:.3f}*N^(-{b:.3f}) + {c:.3f}")
        logger.info(f"  R² = {r2:.4f}")
        for n_, bp in final_bpbs:
            pred = a * n_**(-b) + c
            logger.info(f"    {n_/1e6:>5.2f}M -> meas {bp:.4f}  pred {pred:.4f}  err={bp-pred:+.4f}")
        for tgt in [7.5e6, 14.55e6, 30e6, 100e6]:
            pred = a * tgt**(-b) + c
            logger.info(f"  extrapolate {tgt/1e6:>5.1f}M -> {pred:.4f}")
        summary["fit"] = {"a": a, "b": b, "c": c, "r2": r2}
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
