"""Command-line interface.

After `pip install -e .`, `echomind <subcommand>` works as a console_script.
Subcommands:
  prepare-data   Download/prepare WikiText-2 + train BPE tokenizer
  train          Train an EchoMind model (resume-aware)
  eval           Evaluate honest bpb on full WikiText-2 test
  chat           Interactive text continuation from a checkpoint
  bench          Run the M3/M4/honest benchmarks (delegates to scripts)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Subcommand: prepare-data
# ---------------------------------------------------------------------------

def cmd_prepare_data(args: argparse.Namespace) -> int:
    from .config import default_config
    from .data import build_datasets

    cfg = default_config()
    cfg.data.cache_dir = args.cache_dir
    cfg.data.tokenizer_path = os.path.join(args.cache_dir, "tokenizer.json")
    cfg.data.vocab_size = args.vocab_size
    _, train_ds, val_ds, test_ds, test_bytes = build_datasets(cfg.data)
    print(f"train tokens : {len(train_ds.tokens):,}")
    print(f"val tokens   : {len(val_ds.tokens):,}")
    print(f"test tokens  : {len(test_ds.tokens):,}")
    print(f"test bytes   : {test_bytes:,}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: train
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> int:
    from .checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
    from .config import default_config
    from .data import build_datasets
    from .eval import evaluate
    from .model import EchoMind
    from .utils import (count_params, ensure_dir, pick_device, seed_all,
                        setup_logger)

    logger = setup_logger("echomind.train")
    seed_all(args.seed)
    device = pick_device()
    logger.info(f"device: {device}")

    cfg = default_config(ablate=args.ablate)
    cfg.data.cache_dir = args.cache_dir
    cfg.data.tokenizer_path = os.path.join(args.cache_dir, "tokenizer.json")
    cfg.data.vocab_size = args.vocab_size
    cfg.data.seq_len = args.seq_len
    cfg.model.d_model = args.d_model
    cfg.model.n_layers = args.n_layers
    cfg.model.n_blocks = args.n_blocks
    cfg.model.n_kernel_modes = args.n_kernel_modes
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.train.max_steps = args.max_steps
    cfg.train.max_seconds = args.max_seconds
    cfg.train.seed = args.seed
    cfg.train.out_dir = args.out_dir
    cfg.train.use_mtp = not args.no_mtp
    cfg.train.use_focal = not args.no_focal
    cfg.train.use_curriculum = not args.no_curriculum
    cfg.train.use_sophia = args.use_sophia

    # Build data
    _tokenizer, train_ds, val_ds, test_ds, test_bytes = build_datasets(cfg.data)

    # Build model
    layer_local = (cfg.ablate != "no_local")
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=cfg.ablate).to(device)
    n_params = count_params(model)
    logger.info(f"params: {n_params/1e6:.2f}M")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  betas=(cfg.train.beta1, cfg.train.beta2),
                                  weight_decay=cfg.train.weight_decay)

    # Resume?
    start_step = 0
    elapsed_offset = 0.0
    best_val_bpb = float("inf")
    if args.resume:
        if not os.path.isfile(args.resume):
            logger.error(f"resume checkpoint not found: {args.resume}")
            return 2
        logger.info(f"resuming from {args.resume}")
        ckpt = load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "rng_state" in ckpt:
            restore_rng_state(ckpt["rng_state"])
        start_step = ckpt.get("step", 0)
        elapsed_offset = ckpt.get("elapsed", 0.0)
        best_val_bpb = ckpt.get("val_bpb", float("inf"))
        logger.info(f"resumed at step={start_step} elapsed={elapsed_offset:.1f}s "
                    f"val_bpb={best_val_bpb:.4f}")

    ensure_dir(cfg.train.out_dir)
    log_path = os.path.join(cfg.train.out_dir, "training_log.tsv")
    if start_step == 0:
        with open(log_path, "w") as f:
            f.write("step\telapsed\tlr\ttotal\tval_bpb\n")

    rng = np.random.default_rng(cfg.train.seed + start_step)
    t_start = time.time() - elapsed_offset
    last_eval = time.time()
    step = start_step

    logger.info(f"training | budget={cfg.train.max_seconds}s | "
                f"max_steps={cfg.train.max_steps} | layer_local={layer_local}")

    while True:
        elapsed = time.time() - t_start
        if elapsed >= cfg.train.max_seconds or step >= cfg.train.max_steps:
            break

        batch = train_ds.random_batch(cfg.train.batch_size, rng).to(device)
        idx = batch[:, :-1]
        target = batch[:, 1:]
        out = model(idx, layer_local=layer_local, return_layer_logits=False)
        logits = out.final_logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               target.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        step += 1

        now = time.time()
        if now - last_eval >= cfg.train.eval_every_seconds:
            last_eval = now
            res = evaluate(model, val_ds, num_bytes=max(1, len(val_ds.tokens) * 3),
                           batch_size=cfg.train.batch_size, device=device)
            improved = res.bits_per_byte < best_val_bpb - 1e-4
            if improved:
                best_val_bpb = res.bits_per_byte
                save_checkpoint(
                    path=os.path.join(cfg.train.out_dir, "best.pt"),
                    model=model, cfg=cfg, step=step, elapsed=elapsed,
                    val_bpb=best_val_bpb, optimizer=optimizer,
                )
                logger.info(f"[step {step}] t={elapsed:.0f}s loss={loss.item():.3f} "
                            f"val_bpb={res.bits_per_byte:.4f}  *new best*")
            else:
                logger.info(f"[step {step}] t={elapsed:.0f}s loss={loss.item():.3f} "
                            f"val_bpb={res.bits_per_byte:.4f}")
            with open(log_path, "a") as f:
                f.write(f"{step}\t{elapsed:.1f}\t{cfg.train.lr:.2e}\t"
                        f"{loss.item():.4f}\t{res.bits_per_byte:.4f}\n")

    # Final
    elapsed = time.time() - t_start
    save_checkpoint(
        path=os.path.join(cfg.train.out_dir, "final.pt"),
        model=model, cfg=cfg, step=step, elapsed=elapsed,
        val_bpb=best_val_bpb, optimizer=optimizer,
    )
    logger.info(f"done: {step} steps, {elapsed:.1f}s, best_val_bpb={best_val_bpb:.4f}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: eval
# ---------------------------------------------------------------------------

def cmd_eval(args: argparse.Namespace) -> int:
    from .checkpoint import load_checkpoint
    from .data import build_datasets
    from .eval import evaluate
    from .model import EchoMind
    from .utils import pick_device, setup_logger

    logger = setup_logger("echomind.eval")
    device = pick_device()
    logger.info(f"device: {device}")

    ckpt = load_checkpoint(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=cfg.ablate)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    _, _, _, test_ds, test_bytes = build_datasets(cfg.data)
    res = evaluate(model, test_ds, num_bytes=test_bytes,
                   batch_size=cfg.train.batch_size, device=device)

    print(f"params           : {sum(p.numel() for p in model.parameters()):,}")
    print(f"test tokens      : {res.num_tokens:,}")
    print(f"test bytes       : {res.num_bytes:,}")
    print(f"perplexity       : {res.perplexity:.3f}")
    print(f"bits-per-byte    : {res.bits_per_byte:.4f}")
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump({
                "n_params": sum(p.numel() for p in model.parameters()),
                "n_tokens": res.num_tokens,
                "n_bytes": res.num_bytes,
                "perplexity": res.perplexity,
                "bpb": res.bits_per_byte,
            }, f, indent=2)
    return 0


# ---------------------------------------------------------------------------
# Subcommand: chat
# ---------------------------------------------------------------------------

def cmd_chat(args: argparse.Namespace) -> int:
    from .generate import load_model_for_generation, sample

    print("EchoMind interactive (English continuation, Ctrl+D to quit)")
    model, tokenizer, cfg, device = load_model_for_generation(args.ckpt)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {n_params/1e6:.2f}M params on {device}")

    params = {"temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
              "top_k": args.top_k, "top_p": args.top_p}
    while True:
        try:
            prompt = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if prompt in ("/quit", "/exit"):
            return 0
        completion = sample(model, tokenizer, prompt, device=device, **params)
        print(prompt + completion)


# ---------------------------------------------------------------------------
# Subcommand: bench (just delegates)
# ---------------------------------------------------------------------------

def cmd_bench(args: argparse.Namespace) -> int:
    """Delegate to ``scripts/honest_bench.py`` — the canonical benchmark."""
    import subprocess
    cmd = [sys.executable, "-m", "scripts.honest_bench"] + args.passthrough
    return subprocess.call(cmd)


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="echomind",
        description="Sample-efficient language model training framework",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # prepare-data
    pp = sub.add_parser("prepare-data", help="Download and tokenize WikiText-2")
    pp.add_argument("--cache_dir", default="./data_cache")
    pp.add_argument("--vocab_size", type=int, default=2048)
    pp.set_defaults(func=cmd_prepare_data)

    # train
    pt = sub.add_parser("train", help="Train EchoMind")
    pt.add_argument("--cache_dir", default="./data_cache")
    pt.add_argument("--out_dir", default="./runs/echomind")
    pt.add_argument("--vocab_size", type=int, default=2048)
    pt.add_argument("--seq_len", type=int, default=1024)
    pt.add_argument("--d_model", type=int, default=384)
    pt.add_argument("--n_layers", type=int, default=4)
    pt.add_argument("--n_blocks", type=int, default=8)
    pt.add_argument("--n_kernel_modes", type=int, default=4)
    pt.add_argument("--batch_size", type=int, default=4)
    pt.add_argument("--lr", type=float, default=1.5e-3)
    pt.add_argument("--max_steps", type=int, default=600)
    pt.add_argument("--max_seconds", type=int, default=600)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--ablate", default=None)
    pt.add_argument("--no_mtp", action="store_true")
    pt.add_argument("--no_focal", action="store_true")
    pt.add_argument("--no_curriculum", action="store_true")
    pt.add_argument("--use_sophia", action="store_true")
    pt.add_argument("--resume", default=None,
                    help="Path to checkpoint to resume from")
    pt.set_defaults(func=cmd_train)

    # eval
    pe = sub.add_parser("eval", help="Evaluate honest bpb on full test set")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--json_out", default=None)
    pe.set_defaults(func=cmd_eval)

    # chat
    pc = sub.add_parser("chat", help="Interactive continuation from a checkpoint")
    pc.add_argument("--ckpt", required=True)
    pc.add_argument("--temperature", type=float, default=0.9)
    pc.add_argument("--max_new_tokens", type=int, default=100)
    pc.add_argument("--top_k", type=int, default=40)
    pc.add_argument("--top_p", type=float, default=0.95)
    pc.set_defaults(func=cmd_chat)

    # bench (delegates to scripts/honest_bench.py)
    pb = sub.add_parser("bench", help="Run the honest benchmark "
                                       "(delegates to scripts/honest_bench.py)")
    pb.add_argument("passthrough", nargs=argparse.REMAINDER,
                    help="Extra args forwarded to honest_bench.py "
                         "(see `python -m scripts.honest_bench --help`)")
    pb.set_defaults(func=cmd_bench)

    return p


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
