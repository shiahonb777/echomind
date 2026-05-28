"""Optimizers beyond AdamW/Sophia.

  - Lion (Google Brain 2023, "Symbolic Discovery of Optimization Algorithms")
  - Schedule-Free AdamW (Defazio 2024, "The Road Less Scheduled")

These are added to the framework as alternatives, not replacements.
Use cases:
  - Lion: 1.5-2x wallclock vs AdamW on language modeling per the paper
  - Schedule-Free: removes the LR schedule, often saves 1-2 hyperparameters
    of tuning, comparable or better wallclock to cosine-tuned AdamW
"""
from __future__ import annotations

from typing import Tuple

import torch


class Lion(torch.optim.Optimizer):
    """Lion (EvolutiOn-discovered optimizer).

    Update:
        c_t = β1 * m_{t-1} + (1-β1) * g_t
        θ_t = θ_{t-1} - lr * (sign(c_t) + wd * θ)
        m_t = β2 * m_{t-1} + (1-β2) * g_t

    Persistent RAM: 1x params (single momentum buffer).
    Empirically gentler with small lr than AdamW (paper recommends 3-10x
    smaller).
    """

    def __init__(self, params, lr: float = 1e-4,
                 betas: Tuple[float, float] = (0.9, 0.99),
                 weight_decay: float = 0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["mom"] = torch.zeros_like(p)
                m = state["mom"]
                # update direction = sign(beta1*m + (1-beta1)*g)
                c = m.mul(beta1).add(g, alpha=1 - beta1).sign_()
                if group["weight_decay"] > 0:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(c, alpha=-group["lr"])
                # update momentum (uses fresh g, beta2)
                m.mul_(beta2).add_(g, alpha=1 - beta2)
        return loss


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-Free AdamW (Defazio 2024).

    Maintains TWO parameter sets internally:
      z_t : the "fast" iterate updated by AdamW step on grad of y_t
      x_t : the "averaged" iterate (used for inference / eval)
      y_t : the gradient-eval point: y_t = (1-β) z_t + β x_t

    No LR schedule needed; LR stays constant.

    Algorithm per the paper:
        y_t       = (1 - β) z_t + β x_t        (interpolation, used for grad)
        z_{t+1}   = z_t - lr * AdamW_update(g_t, ...)
        c_{t+1}   = lr^2 / sum(prev lr^2)    (weight for x average)
        x_{t+1}   = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}

    For training we use y_t as the "live params"; for eval we swap to x_t.

    NOTE: the conventional Pytorch optimizer interface assumes the params we
    update IN PLACE are the same as the ones used for forward. So we keep
    p as "y_t" (the gradient point) live, and store z, x, lr_squared_sum
    in state. After each step we recompute y from updated z and x.
    """

    def __init__(self, params, lr: float = 2e-3,
                 betas: Tuple[float, float] = (0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.0,
                 warmup_steps: int = 0,
                 r: float = 0.0,
                 weight_lr_power: float = 2.0):
        # r and weight_lr_power match the official torch implementation
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay,
                        warmup_steps=warmup_steps,
                        r=r, weight_lr_power=weight_lr_power,
                        train_mode=True, weight_sum=0.0,
                        lr_max=-1.0, scheduled_lr=0.0,
                        k=0)
        super().__init__(params, defaults)

    @torch.no_grad()
    def eval(self):
        """Swap params from y to x (for eval only)."""
        for group in self.param_groups:
            if not group["train_mode"]:
                continue
            beta1, _ = group["betas"]
            for p in group["params"]:
                state = self.state[p]
                if "z" not in state:
                    continue
                # p currently holds y. We need x.
                # y = (1 - β) z + β x  ->  x = (y - (1 - β) z) / β
                p.data.copy_(state["x"])
            group["train_mode"] = False

    @torch.no_grad()
    def train(self):
        """Swap back from x to y."""
        for group in self.param_groups:
            if group["train_mode"]:
                continue
            beta1, _ = group["betas"]
            for p in group["params"]:
                state = self.state[p]
                if "z" not in state:
                    continue
                # set p back to y = (1-β) z + β x
                p.data.copy_(state["z"]).mul_(1 - beta1).add_(state["x"],
                                                                alpha=beta1)
            group["train_mode"] = True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            lr = group["lr"]
            warmup = group["warmup_steps"]
            r = group["r"]
            wlp = group["weight_lr_power"]
            k = group["k"]
            sched = lr * min(1.0, (k + 1) / max(1, warmup))
            group["scheduled_lr"] = sched
            group["lr_max"] = max(group["lr_max"], sched)

            weight = (k + 1) ** r * group["lr_max"] ** wlp
            group["weight_sum"] += weight
            ckp1 = weight / group["weight_sum"] if group["weight_sum"] > 0 else 0

            adaptive_y_coef = 1 - beta1 * (1 - ckp1)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["z"] = p.data.clone()
                    state["x"] = p.data.clone()
                    state["v"] = torch.zeros_like(p)

                z, x, v = state["z"], state["x"], state["v"]
                # AdamW second moment
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                denom = v.sqrt().add_(eps)
                # weight decay (decoupled)
                if wd > 0:
                    z.add_(z, alpha=-sched * wd)
                # z update
                z.addcdiv_(g, denom, value=-sched)
                # x average
                x.mul_(1 - ckp1).add_(z, alpha=ckp1)
                # set p back to y
                p.data.copy_(z).mul_(1 - beta1).add_(x, alpha=beta1)
            group["k"] = k + 1
        return loss
