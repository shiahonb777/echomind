from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F

from .config import Config
from .data import train_or_load_tokenizer, load_wikitext_splits
from .model import EchoMind
from .utils import pick_device


@torch.no_grad()
def sample(
    model: EchoMind,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.9,
    top_k: int = 40,
    top_p: float = 0.95,
    device: Optional[torch.device] = None,
) -> str:
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    enc = tokenizer.encode(prompt)
    ids = torch.tensor([enc.ids], dtype=torch.long, device=device)

    seq_len = model.max_seq_len
    generated = []

    for _ in range(max_new_tokens):
        ctx = ids[:, -seq_len:]
        out = model(ctx, layer_local=False)
        logits = out.final_logits[:, -1, :]

        if temperature <= 0:
            next_id = int(logits.argmax(dim=-1).item())
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                cumprobs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                mask = cumprobs > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits[mask] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter_(-1, sorted_idx, sorted_logits)
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        generated.append(next_id)
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)

    return tokenizer.decode(generated)


def load_model_for_generation(ckpt_path: str):
    """Load a checkpoint (any schema) and return (model, tokenizer, cfg, device)."""
    from .checkpoint import load_checkpoint as _load
    device = pick_device()
    ckpt = _load(ckpt_path, map_location=device)
    cfg: Config = ckpt["config"]
    model = EchoMind(cfg.model, vocab_size=cfg.data.vocab_size,
                     max_seq_len=cfg.data.seq_len, ablate=cfg.ablate)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    train_text, _, _ = load_wikitext_splits(cfg.data)
    tokenizer = train_or_load_tokenizer(cfg.data, train_text)
    return model, tokenizer, cfg, device
