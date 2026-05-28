"""Proper scaling-law experiment, low-memory edition.

Method (Kaplan 2020 / Hoffmann 2022 style):
  - 6 model sizes spanning ~20× in params (0.4M → 7.6M)
  - Each trained to compute-floor (loss plateau under fixed total tokens)
  - Fit: L(N) = E + A · N^(-α)
  - External anchors: R12 (7.65M, 1.811 bpb full recipe),
                     Phase5 (14.55M, 1.632 bpb partial training)
  - Extrapolate to 30M / 100M / 1B

Memory budget per run: b=1, seq=512, vocab=2048.
   params 0.4M-7.6M + adam state (2× params) + activations (~B·T·D·L)
   ≈ 60-200 MB per run

Total wall: 6 models × ~60-180s each = 12-18 minutes.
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

logger = setup_logger("scaling_proper")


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


def run_model(d, L, n_blocks, train_ds, test_ds, test_bytes, device,
              max_steps=8000, plateau_window=4, plateau_delta=0.005,
              eval_every=500):
    """Train until plateau (no improvement > plateau_delta over plateau_window
    consecutive evals), max_steps cap, or wall cap."""
    cfg = default_config()
    cfg.data.vocab_size = 2048
    cfg.data.seq_len = 512
    cfg.model.d_model = d
    cfg.model.n_layers = L
    cfg.model.n_blocks = n_blocks
    cfg.model.n_kernel_modes = 4
    cfg.model.dropout = 0.0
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
    train_seconds = 0.0
    last_step = 0
    plateau_count = 0
    best_bpb = float("inf")
    while last_step < max_steps:
        next_eval = min(last_step + eval_every, max_steps)
        sync(device); t0 = time.perf_counter()
        for s in range(last_step + 1, next_eval + 1):
            cur_lr = cosine_lr(s, 100, max_steps, 5e-4, 5e-5)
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

        improved = bpb < best_bpb - plateau_delta
        if improved:
            best_bpb = bpb
            plateau_count = 0
        else:
            plateau_count += 1

        logger.info(f"    step={last_step:>5d}  t={train_seconds:>5.1f}s  "
                    f"bpb={bpb:.4f}  best={best_bpb:.4f}  plat={plateau_count}/{plateau_window}")

        if plateau_count >= plateau_window:
            logger.info(f"    plateau reached after {last_step} steps")
            break

    del model, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return n_params, history, best_bpb


def fit_chinchilla(points):
    """Fit L(N) = E + A·N^(-α) by sweeping E and least-squares in log-log."""
    Ns = np.array([p[0] for p in points], dtype=np.float64)
    Ls = np.array([p[1] for p in points], dtype=np.float64)
    best = None
    # Sweep E with finer granularity
    for E_pct in np.linspace(0, 0.99, 50):
        E_max = Ls.min() - 1e-3
        E = E_pct * E_max
        adj = Ls - E
        if (adj <= 0).any():
            continue
        log_n = np.log(Ns)
        log_a = np.log(adj)
        slope, intercept = np.polyfit(log_n, log_a, 1)
        A = math.exp(intercept)
        alpha = -slope
        pred = A * Ns**(-alpha) + E
        ss_res = float(((Ls - pred)**2).sum())
        ss_tot = float(((Ls - Ls.mean())**2).sum())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        if best is None or r2 > best[3]:
            best = (A, alpha, E, r2)
    return best


def main():
    seed_all(42)
    device = pick_device()
    logger.info(f"device: {device}")

    cfg = default_config()
    cfg.data.vocab_size = 2048
    cfg.data.seq_len = 512
    cfg.train.batch_size = 1
    _, train_ds, _, test_ds, test_bytes = build_datasets(cfg.data)

    # 6 sizes from 0.4M to 7.6M. d/L chosen so params spread roughly geometrically.
    runs = [
        ("S0", 128, 4, 4),   # ~0.4M
        ("S1", 192, 4, 8),   # ~0.9M
        ("S2", 256, 4, 8),   # ~1.2M
        ("S3", 384, 6, 8),   # ~2.5M
        ("S4", 512, 6, 8),   # ~3.6M
        ("S5", 512, 8, 8),   # ~4.5M
    ]

    summary = {"runs": {}, "method": "compute-floor (loss plateau)"}
    out_path = "runs/bench/scaling_proper.json"
    points = []  # (N, best_bpb)

    for name, d, L, B in runs:
        logger.info(f"=== {name}: d={d} L={L} B={B} ===")
        try:
            n_params, history, best_bpb = run_model(
                d, L, B, train_ds, test_ds, test_bytes, device)
            points.append((n_params, best_bpb))
            summary["runs"][name] = {
                "d": d, "L": L, "n_blocks": B,
                "n_params": n_params,
                "history": history,
                "final_step": history[-1]["step"],
                "final_wallclock_s": history[-1]["elapsed"],
                "best_bpb": best_bpb,
            }
            logger.info(f"  -> N={n_params/1e6:.3f}M, best_bpb={best_bpb:.4f}")
        except Exception as e:
            logger.exception(f"  [{name}] FAILED")
            summary["runs"][name] = {"error": str(e)}
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    # Add anchor points from prior runs
    anchors = [
        ("R12_full_recipe", 7.65e6, 1.811),
        ("Phase5_partial",  14.55e6, 1.632),
    ]
    points_with_anchors = points + [(a[1], a[2]) for a in anchors]
    summary["anchor_points"] = [{"name": a[0], "N": a[1], "bpb": a[2]} for a in anchors]

    if len(points) >= 3:
        # Fit small-model only (clean compute-floor)
        A, alpha, E, r2 = fit_chinchilla(points)
        logger.info("")
        logger.info("=" * 70)
        logger.info("FIT (small models only, plain CE compute-floor):")
        logger.info(f"  L(N) = {A:.3f}·N^(-{alpha:.3f}) + {E:.3f}")
        logger.info(f"  R² = {r2:.4f}")
        for n_, bp in points:
            pred = A * n_**(-alpha) + E
            logger.info(f"    {n_/1e6:>5.2f}M -> meas {bp:.4f}  pred {pred:.4f}  err={bp-pred:+.4f}")
        logger.info(f"  Predictions on full-recipe anchors:")
        for name, n_, bp in anchors:
            pred = A * n_**(-alpha) + E
            logger.info(f"    {name} N={n_/1e6:.2f}M  measured {bp:.4f}  pred {pred:.4f}  err={bp-pred:+.4f}")
        logger.info(f"  Extrapolations:")
        for tgt in [30e6, 100e6, 1e9]:
            pred = A * tgt**(-alpha) + E
            logger.info(f"    {tgt/1e6:>6.0f}M -> bpb {pred:.4f}")
        summary["fit_small_only"] = {
            "A": float(A), "alpha": float(alpha), "E": float(E), "r2": float(r2),
            "predictions": {f"{int(n/1e6)}M": float(A * n**(-alpha) + E)
                            for n in [30e6, 100e6, 1e9]}
        }

        # Combined fit including anchors (different recipe but same model class)
        A2, alpha2, E2, r2_2 = fit_chinchilla(points_with_anchors)
        logger.info("")
        logger.info("FIT (with full-recipe anchors): NOT CLEAN — different training")
        logger.info(f"  L(N) = {A2:.3f}·N^(-{alpha2:.3f}) + {E2:.3f}")
        logger.info(f"  R² = {r2_2:.4f}")
        for n_, bp in points_with_anchors:
            pred = A2 * n_**(-alpha2) + E2
            logger.info(f"    {n_/1e6:>6.2f}M -> meas {bp:.4f}  pred {pred:.4f}  err={bp-pred:+.4f}")
        logger.info(f"  Extrapolations:")
        for tgt in [30e6, 100e6, 1e9]:
            pred = A2 * tgt**(-alpha2) + E2
            logger.info(f"    {tgt/1e6:>6.0f}M -> bpb {pred:.4f}")
        summary["fit_with_anchors"] = {
            "A": float(A2), "alpha": float(alpha2), "E": float(E2), "r2": float(r2_2),
            "predictions": {f"{int(n/1e6)}M": float(A2 * n**(-alpha2) + E2)
                            for n in [30e6, 100e6, 1e9]},
            "warning": "Anchors use full RP+MTP+focal recipe; small-model points use plain CE. The lower bpb at large N comes from richer recipe AND larger model. Treat extrapolation as suggestive, not rigorous."
        }

        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
