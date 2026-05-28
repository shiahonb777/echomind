from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .data import PackedDataset
from .model import EchoMind


@dataclass
class EvalResult:
    nll_sum_nats: float
    num_tokens: int
    num_bytes: int
    perplexity: float
    bits_per_byte: float


@torch.no_grad()
def evaluate(
    model: EchoMind,
    dataset: PackedDataset,
    num_bytes: int,
    batch_size: int,
    device: torch.device,
) -> EvalResult:
    was_training = model.training
    model.eval()
    nll_sum = 0.0
    n_tok = 0
    for batch in dataset.sequential_batches(batch_size):
        batch = batch.to(device)
        inp = batch[:, :-1]
        target = batch[:, 1:]
        out = model(inp, layer_local=False)
        logits = out.final_logits
        nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1),
            reduction="sum",
        )
        nll_sum += float(nll.item())
        n_tok += target.numel()
    if was_training:
        model.train()
    ppl = math.exp(nll_sum / max(n_tok, 1))
    bpb = nll_sum / (math.log(2) * num_bytes)
    return EvalResult(
        nll_sum_nats=nll_sum,
        num_tokens=n_tok,
        num_bytes=num_bytes,
        perplexity=ppl,
        bits_per_byte=bpb,
    )


@torch.no_grad()
def evaluate_hf_lm(
    model,
    tokenizer,
    text: str,
    seq_len: int,
    device: torch.device,
    stride: Optional[int] = None,
) -> EvalResult:
    model.eval().to(device)
    if stride is None:
        stride = seq_len // 2

    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    n = input_ids.size(1)
    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0
    for begin in range(0, n, stride):
        end = min(begin + seq_len, n)
        trg_len = end - prev_end
        ids = input_ids[:, begin:end]
        target = ids.clone()
        target[:, : -trg_len] = -100
        outputs = model(ids, labels=target)
        valid = (target != -100).sum().item()
        nll_sum += float(outputs.loss.item()) * valid
        n_tokens += valid
        prev_end = end
        if end == n:
            break
    num_bytes = len(text.encode("utf-8"))
    ppl = math.exp(nll_sum / max(n_tokens, 1))
    bpb = nll_sum / (math.log(2) * num_bytes)
    return EvalResult(
        nll_sum_nats=nll_sum,
        num_tokens=n_tokens,
        num_bytes=num_bytes,
        perplexity=ppl,
        bits_per_byte=bpb,
    )
