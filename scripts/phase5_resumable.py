"""Phase 5 resumable: train d=640 vocab=8k EchoMind with full RP/MTP/focal,
saving checkpoint every 400 steps so we can resume after OS kill.

Run repeatedly until step_target reached:
    python -m scripts.phase5_resumable

Each invocation: load latest checkpoint, train for ~30 minutes, save.

Stop conditions:
  - step >= TARGET_STEPS (default 16000)
  - bpb <= TARGET_BPB (default 1.5)
  - this run's wallclock >= MAX_WALL_PER_RUN (default 1500s)
"""
from __future__ import annotations
import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time, math, json, sys
import numpy as np, torch, torch.nn.functional as F
from echomind.config import default_config
from echomind.data import build_datasets
from echomind.model import EchoMind
from echomind.modules import (
    Curriculum, FocalLMLoss, MultiTokenPredictor, compute_mtp_loss,
)
from echomind.recall_loss import RecallPressureConfig, RecallPressureLoss
from echomind.utils import pick_device, seed_all, setup_logger

logger = setup_logger("phase5r")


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


def main():
    seed_all(42)
    device = pick_device()
    logger.info(f"device: {device}")

    cfg = default_config()
    cfg.data.vocab_size = 8192
    cfg.data.seq_len = 1024
    cfg.data.tokenizer_path = "./data_cache/tokenizer_8192.json"
    cfg.model.d_model = 640
    cfg.model.n_layers = 8
    cfg.model.n_blocks = 8
    cfg.model.n_kernel_modes = 4
    cfg.model.dropout = 0.0
    cfg.model.mixer_pattern = "fft,fft,fft,fft,fft,fft,attn,attn"
    cfg.model.attention_n_heads = 8
    cfg.train.batch_size = 2

    _, train_ds, _, test_ds, test_bytes = build_datasets(cfg.data)

    seed_all(42)
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=None).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"params: {n_params:,} ({n_params/1e6:.2f}M)")

    mtp = MultiTokenPredictor(cfg.model.d_model, cfg.data.vocab_size,
                               k=2, decay=0.5).to(device)
    focal = FocalLMLoss(1.5, 0.99)

    rp_cfg = RecallPressureConfig(
        weight=0.3,
        num_kv_pairs=8, num_queries=4,
        split_namespace=True,
        batch_size=8,
        indirect_frac=0.5,
        indirect_chain_lens=(1, 2, 3),
        indirect_num_kv_pairs=8, indirect_num_queries=4,
    )
    rp = RecallPressureLoss(rp_cfg, vocab_size=cfg.data.vocab_size,
                             max_seq_len=cfg.data.seq_len)

    cur = Curriculum(len(train_ds.tokens), cfg.data.seq_len,
                      0.2, total_steps=16000)

    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=5e-4, betas=(0.9, 0.95),
                             weight_decay=0.05)

    TOTAL_STEPS = 16000
    MAX_WALL_PER_RUN = 900.0
    EVAL_EVERY = 800
    SAVE_EVERY = 800
    TARGET_BPB = 1.5

    ckpt_path = "runs/bench/phase5r.ckpt"
    progress_path = "runs/bench/phase5r_progress.json"

    history = []
    last_step = 0
    train_seconds = 0.0
    if os.path.exists(ckpt_path):
        # Load checkpoint to CPU first (avoid double-allocation on MPS),
        # then move state into model that's already on device.
        # We DROP optimizer state on resume to halve memory pressure
        # at load time. Adam's running stats reset; cosine schedule
        # continues from last_step so lr is correct.
        ck = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        mtp.load_state_dict(ck["mtp"])
        focal.load_state_dict(ck["focal"])
        last_step = ck["step"]
        train_seconds = ck["train_seconds"]
        history = ck["history"]
        del ck
        if device.type == "mps":
            torch.mps.empty_cache()
        logger.info(f"resumed from step {last_step}, total {train_seconds:.1f}s prior")
        logger.info("(optimizer state dropped — Adam momentum resets; cosine schedule continues)")

    rng = np.random.default_rng(42 + last_step)
    rp._rng = np.random.default_rng(42 + 17000 + last_step)

    run_start_t = time.perf_counter()
    next_save = last_step + SAVE_EVERY

    while last_step < TOTAL_STEPS:
        next_eval = min(last_step + EVAL_EVERY, TOTAL_STEPS)
        sync(device); t0 = time.perf_counter()
        for s in range(last_step + 1, next_eval + 1):
            cur_lr = cosine_lr(s, 200, TOTAL_STEPS, 5e-4, 5e-5)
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
        logger.info(f"step={last_step:>5d}  total_t={train_seconds:>7.1f}s  bpb={bpb:.4f}")

        # save checkpoint (drop opt state to halve size; lose Adam momentum
        # on next resume but cosine schedule + weights survive)
        torch.save({
            "model": model.state_dict(),
            "mtp": mtp.state_dict(),
            "focal": focal.state_dict(),
            "step": last_step,
            "train_seconds": train_seconds,
            "history": history,
        }, ckpt_path)
        with open(progress_path, "w") as f:
            json.dump({
                "n_params": n_params,
                "config": {
                    "d_model": 640, "n_layers": 8, "n_blocks": 8,
                    "vocab_size": 8192, "seq_len": 1024, "batch_size": 2,
                    "lr_peak": 5e-4, "warmup": 200, "total_steps": TOTAL_STEPS,
                },
                "history": history,
                "final_step": last_step,
                "final_wallclock_s": train_seconds,
                "final_bpb": bpb,
            }, f, indent=2)

        if bpb <= TARGET_BPB:
            logger.info(f"REACHED bpb {TARGET_BPB}!"); return
        if (time.perf_counter() - run_start_t) > MAX_WALL_PER_RUN:
            logger.info(f"per-run wall cap; saved at step {last_step}, total_t={train_seconds:.1f}s")
            return

    logger.info(f"COMPLETE. total {train_seconds:.1f}s for {last_step} steps")


if __name__ == "__main__":
    main()
