"""Checkpoint save / load with resume support.

Format: a single .pt file containing:
  - model_state: nn.Module state_dict
  - optimizer_state: optional, for resume
  - rng_state: random seeds for exact resume
  - config: full Config snapshot
  - step: training step at save time
  - elapsed: wall-clock seconds at save time
  - val_bpb: best validation bpb at save time
  - schema_version: format version (currently "1")

Loading is resilient to missing optional fields so older checkpoints
keep working.
"""
from __future__ import annotations

import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch

from .config import Config


SCHEMA_VERSION = "1"


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    cfg: Config,
    step: int,
    elapsed: float,
    val_bpb: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    save_rng: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a training checkpoint.

    Args:
      path: destination .pt file
      model: torch.nn.Module to save
      cfg: full Config (will be deep-copied; not mutated)
      step: current training step
      elapsed: wall-clock seconds since training start
      val_bpb: best validation bpb seen so far
      optimizer: if provided, optimizer state is saved (enables resume)
      save_rng: if True, snapshot Python/Numpy/Torch RNG state for resume
      extra: any additional payload to embed (e.g. tokenizer-path)
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_state": model.state_dict(),
        "config": cfg,
        "step": int(step),
        "elapsed": float(elapsed),
        "val_bpb": float(val_bpb),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if save_rng:
        payload["rng_state"] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "torch_cuda": (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_available() else None),
        }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    map_location: Optional[Any] = None,
    weights_only: bool = False,
) -> Dict[str, Any]:
    """Load a checkpoint payload.

    Returns the raw dict; caller is responsible for routing model_state
    / optimizer_state / rng_state into the right places.

    weights_only=False is required because we save the Config dataclass.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=weights_only)
    schema = payload.get("schema_version")
    if schema is None:
        # legacy checkpoints (pre-cli) had only model_state + config
        payload = dict(payload)
        payload.setdefault("schema_version", "0")
        payload.setdefault("step", 0)
        payload.setdefault("elapsed", 0.0)
        payload.setdefault("val_bpb", float("inf"))
    return payload


def restore_rng_state(rng_state: Dict[str, Any]) -> None:
    """Restore Python/Numpy/Torch RNG to a saved state."""
    if rng_state is None:
        return
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch" in rng_state:
        torch.set_rng_state(rng_state["torch"].cpu()
                            if hasattr(rng_state["torch"], "cpu")
                            else rng_state["torch"])
    if rng_state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
