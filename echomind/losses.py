from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

from .config import Config
from .model import EchoOutput


def layer_weights(n_layers: int, ramp: str) -> List[float]:
    if ramp == "flat":
        return [1.0] * n_layers
    if ramp == "linear":
        return [(i + 1) / n_layers for i in range(n_layers)]
    raise ValueError(f"unknown ramp: {ramp}")


class DFAFeedback:
    def __init__(self, n_layers: int, d_model: int, device, seed: int = 0):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale = 1.0 / (d_model ** 0.5)
        self.projections: List[torch.Tensor] = []
        for _ in range(n_layers - 1):
            B = torch.randn(d_model, d_model, generator=gen) * scale
            self.projections.append(B.to(device))

    def to(self, device) -> "DFAFeedback":
        self.projections = [p.to(device) for p in self.projections]
        return self


@dataclass
class LossBreakdown:
    total: torch.Tensor
    per_layer_ce: List[float]
    dfa_norm: float
    primary_nll: float


def compute_loss(
    out: EchoOutput,
    target: torch.Tensor,
    cfg: Config,
    embedding_weight: torch.Tensor,
    dfa: Optional[DFAFeedback] = None,
) -> LossBreakdown:
    n_layers = len(out.layer_logits)
    ramps = layer_weights(n_layers, cfg.train.layer_loss_ramp)

    per_layer_ce: List[float] = []
    total = torch.tensor(0.0, device=target.device)
    for ell, logits in enumerate(out.layer_logits):
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
        total = total + ramps[ell] * ce
        per_layer_ce.append(float(ce.detach().item()))

    dfa_norm_avg = 0.0
    if cfg.train.use_dfa and dfa is not None and cfg.train.dfa_weight > 0.0:
        with torch.no_grad():
            top_logits = out.final_logits
            probs = F.softmax(top_logits, dim=-1)
            one_hot = F.one_hot(target, num_classes=top_logits.size(-1)).to(probs.dtype)
            top_err_vocab = probs - one_hot
            top_err_hidden = top_err_vocab @ embedding_weight

        n_tokens = target.numel()
        dfa_w = cfg.train.dfa_weight / n_tokens

        for ell in range(n_layers - 1):
            with torch.no_grad():
                pg = (top_err_hidden @ dfa.projections[ell]) * dfa_w
            dfa_norm_avg += float(pg.norm().item())
            h = out.layer_hiddens[ell]
            h.register_hook(lambda g, _pg=pg: g + _pg)
        dfa_norm_avg /= max(n_layers - 1, 1)

    primary_nll = per_layer_ce[-1]
    return LossBreakdown(
        total=total,
        per_layer_ce=per_layer_ce,
        dfa_norm=dfa_norm_avg,
        primary_nll=primary_nll,
    )
