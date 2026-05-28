"""Same scaling experiment but with the FULL R12 recipe applied at every
size: MTP + Focal + Curriculum + Recall Pressure with split namespace.

This gives a clean apples-to-apples small-models scaling law for the
recipe we actually ship. Then extrapolate to 30M, 100M, 1B.

Also includes existing R12 (7.65M, 1.811) and Phase5 (14.55M, 1.632)
anchors.
"""
from __future__ import annotations
import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import time, math, json, gc
import numpy as np, torch, torch.nn.functional as F
from echomind.config import default_config
from echomind.data import build_datasets
from echomind.model import EchoMind
from echomind.modules import (
    Curriculum, FocalLMLoss, MultiTokenPredictor, compute_mtp_loss,
)
from echomind.recall_loss import RecallPressureConfig, RecallPressureLoss
from echomind.utils import pick_device, seed_all, setup_logger

logger = setup_logger("scaling_full")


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
              max_steps=4000, plateau_window=4, plateau_delta=0.005,
              eval_every=400):
    cfg = default_config()
    cfg.data.vocab_size = 2048
    cfg.data.seq_len = 512  # smaller seq for memory
    cfg.model.d_model = d
    cfg.model.n_layers = L
    cfg.model.n_blocks = n_blocks
    cfg.model.n_kernel_modes = 4
    cfg.model.dropout = 0.0
    # mixer pattern: last 2 layers attn (R12 style), rest fft
    if L >= 4:
        m = ["fft"] * (L - 2) + ["attn", "attn"]
    else:
        m = ["fft"] * (L - 1) + ["attn"]
    cfg.model.mixer_pattern = ",".join(m)
    cfg.model.attention_n_heads = 8 if d % 8 == 0 else 4
    cfg.train.batch_size = 1
    seed_all(42)
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=None).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    mtp = MultiTokenPredictor(d, cfg.data.vocab_size, k=2, decay=0.5).to(device)
    focal = FocalLMLoss(1.5, 0.99)

    rp_cfg = RecallPressureConfig(
        weight=0.3,
        num_kv_pairs=8, num_queries=4,
        split_namespace=True,
        batch_size=2,  # reduced from 8 for memory headroom
        indirect_frac=0.5,
        indirect_chain_lens=(1, 2, 3),
        indirect_num_kv_pairs=8, indirect_num_queries=4,
    )
    rp = RecallPressureLoss(rp_cfg, vocab_size=cfg.data.vocab_size,
                             max_seq_len=cfg.data.seq_len)

    cur = Curriculum(len(train_ds.tokens), cfg.data.seq_len,
                      0.2, total_steps=max_steps)

    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=5e-4, betas=(0.9, 0.95),
                             weight_decay=0.05)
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
            batch = cur.sample_batch(train_ds.tokens, cfg.train.batch_size, s, rng).to(device)
            idx, target = batch[:, :-1], batch[:, 1:]
            out = model(idx, layer_local=False)
            logits = out.final_logits
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                  target.reshape(-1))
            loss = ce
            mtp_logits = mtp(out.layer_hiddens[-1],
                              tok_emb_weight=model.tok_emb.weight,
                              primary_logits=logits)
            mtp_total, _ = compute_mtp_loss(mtp_logits, target, mtp.step_weights)
            loss = loss + 0.5 * mtp_total
            loss = loss + 0.1 * focal(logits, target)
            rp_loss, _ = rp.step(model, s, device)
            loss = loss + rp_cfg.weight * rp_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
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
        logger.info(f"    step={last_step:>4d} t={train_seconds:>5.1f}s bpb={bpb:.4f} best={best_bpb:.4f} plat={plateau_count}/{plateau_window}")
        if plateau_count >= plateau_window:
            logger.info(f"    plateau"); break

    del model, opt, mtp
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return n_params, history, best_bpb


def fit_chinchilla(points):
    Ns = np.array([p[0] for p in points], dtype=np.float64)
    Ls = np.array([p[1] for p in points], dtype=np.float64)
    best = None
    for E_pct in np.linspace(0, 0.99, 50):
        E_max = Ls.min() - 1e-3
        E = E_pct * E_max
        adj = Ls - E
        if (adj <= 0).any():
            continue
        log_n = np.log(Ns); log_a = np.log(adj)
        slope, intercept = np.polyfit(log_n, log_a, 1)
        A = math.exp(intercept); alpha = -slope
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
    cfg = default_config()
    cfg.data.vocab_size = 2048
    cfg.data.seq_len = 512
    cfg.train.batch_size = 1
    _, train_ds, _, test_ds, test_bytes = build_datasets(cfg.data)

    runs = [
        ("F0", 128, 4, 4),
        ("F1", 192, 4, 8),
        ("F2", 256, 4, 8),
        ("F3", 384, 6, 8),
    ]

    summary = {"runs": {}}
    out_path = "runs/bench/scaling_full_recipe.json"
    points = []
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
        except Exception as e:
            logger.exception(f"  [{name}] FAILED")
            summary["runs"][name] = {"error": str(e)}
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    # Anchors
    anchors = [
        ("R12_full_recipe", 7.65e6, 1.811),
        ("Phase5_partial",  14.55e6, 1.632),
    ]
    summary["anchor_points"] = [{"name": a[0], "N": a[1], "bpb": a[2]} for a in anchors]
    full_points = points + [(a[1], a[2]) for a in anchors]

    if len(full_points) >= 4:
        A, alpha, E, r2 = fit_chinchilla(full_points)
        logger.info("")
        logger.info("FULL-RECIPE SCALING LAW (clean: small models trained with same recipe; anchors are real R12+Phase5):")
        logger.info(f"  L(N) = {A:.3f}·N^(-{alpha:.3f}) + {E:.3f}    R²={r2:.4f}")
        for n_, bp in full_points:
            pred = A * n_**(-alpha) + E
            logger.info(f"    N={n_/1e6:>6.2f}M  meas {bp:.4f}  pred {pred:.4f}  err={bp-pred:+.4f}")
        logger.info("  Extrapolations:")
        for tgt in [10e6, 30e6, 50e6, 100e6, 300e6, 1e9]:
            pred = A * tgt**(-alpha) + E
            logger.info(f"    {tgt/1e6:>7.0f}M -> bpb {pred:.4f}")
        summary["fit_full_recipe"] = {
            "A": float(A), "alpha": float(alpha), "E": float(E), "r2": float(r2),
            "predictions": {f"{int(n/1e6)}M": float(A * n**(-alpha) + E)
                            for n in [10e6, 30e6, 50e6, 100e6, 300e6, 1e9]}
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
