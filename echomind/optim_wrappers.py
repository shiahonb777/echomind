"""Optimizer wrappers: Lookahead and EMA.

Lookahead (Zhang et al. 2019, "Lookahead Optimizer"):
  Wrap any base optimizer. Maintain "slow" weights θ_slow.
  After every k base steps, pull θ_slow toward fast θ:
      θ_slow := θ_slow + α (θ_fast - θ_slow)
      θ_fast := θ_slow
  Reported 1.1-1.2x wallclock acceleration on language modeling.

EMA shadow (used at eval time):
  Maintain θ_shadow = decay * θ_shadow + (1 - decay) * θ_fast
  Common decay ∈ [0.999, 0.9999]. Used only for eval, doesn't change
  training trajectory but improves bpb at any given step (1-3% in
  papers like https://arxiv.org/abs/2107.06304). Combined with
  Lookahead these are complementary: Lookahead changes the trajectory,
  EMA evaluates a smoother snapshot.
"""
from __future__ import annotations
from typing import Iterable

import torch


class Lookahead(torch.optim.Optimizer):
    """Lookahead wrapper. Holds slow params for each fast param."""

    def __init__(self, base_optimizer: torch.optim.Optimizer,
                 alpha: float = 0.5, k: int = 5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0,1], got {alpha}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.base = base_optimizer
        self.alpha = alpha
        self.k = k
        self.step_count = 0
        # init slow weights from current fast params
        self.slow_state = {}
        for group in self.base.param_groups:
            for p in group["params"]:
                self.slow_state[id(p)] = p.data.clone()

    @property
    def param_groups(self):
        return self.base.param_groups

    @property
    def state(self):
        return self.base.state

    def zero_grad(self, set_to_none=True):
        self.base.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.base.step(closure)
        self.step_count += 1
        if self.step_count % self.k == 0:
            for group in self.base.param_groups:
                for p in group["params"]:
                    slow = self.slow_state[id(p)]
                    slow.add_(p.data - slow, alpha=self.alpha)
                    p.data.copy_(slow)
        return loss

    def state_dict(self):
        return {
            "base": self.base.state_dict(),
            "alpha": self.alpha,
            "k": self.k,
            "step_count": self.step_count,
            # slow_state by index in param_groups
            "slow_keys": list(self.slow_state.keys()),
            "slow_values": [t.detach().cpu() for t in self.slow_state.values()],
        }

    def load_state_dict(self, sd):
        self.base.load_state_dict(sd["base"])
        self.alpha = sd["alpha"]
        self.k = sd["k"]
        self.step_count = sd["step_count"]
        # slow_state restored by id when keys exist; otherwise re-init
        for key, val in zip(sd["slow_keys"], sd["slow_values"]):
            if key in self.slow_state:
                self.slow_state[key].copy_(val.to(self.slow_state[key].device))


class EMAShadow:
    """Maintain an EMA of model weights. Use for eval only.

    Usage:
        ema = EMAShadow(model, decay=0.999)
        ...
        for step in training:
            optimizer.step()
            ema.update()
        ...
        # At eval time:
        ema.swap_in(model)
        eval(model)
        ema.swap_out(model)
    """
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay in (0,1), got {decay}")
        self.decay = decay
        self.shadow = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.data.detach().clone()
        self.backup = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            self.shadow[n].mul_(d).add_(p.data, alpha=1 - d)

    @torch.no_grad()
    def swap_in(self, model: torch.nn.Module):
        """Replace model params with EMA shadow. Stash originals."""
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            self.backup[n] = p.data.clone()
            p.data.copy_(self.shadow[n])

    @torch.no_grad()
    def swap_out(self, model: torch.nn.Module):
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            p.data.copy_(self.backup[n])
        self.backup.clear()
