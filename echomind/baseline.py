"""In-tree max Transformer baseline.

Defined per contract section 二.2 + 决议 1 (方案 Y):
- Pre-norm RMSNorm
- Multi-head attention via torch.nn.functional.scaled_dot_product_attention
  (auto-selects Flash / mem-efficient kernel on supported hardware)
- SwiGLU FFN
- Tied input/output embeddings
- Causal mask
- bf16 friendly (caller decides autocast)

This is the "ceiling" Transformer the framework competes against.
No deliberate handicap; any cherry-pick here violates contract 二.4 / 二.6.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerBaselineConfig:
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff_mult: int = 4  # SwiGLU effective expansion is mult * 2/3
    dropout: float = 0.0
    tie_embeddings: bool = True


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class _SDPABlock(nn.Module):
    """Pre-norm self-attention using torch SDPA (Flash on CUDA where available)."""

    def __init__(self, cfg: TransformerBaselineConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.norm = _RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # SDPA picks Flash / mem-efficient / math kernel automatically
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().reshape(B, T, D)
        return x + self.drop(self.proj(y))


class _SwiGLUFFN(nn.Module):
    """Pre-norm SwiGLU FFN, parameter-matched to standard d_ff = 4*d_model.

    SwiGLU has 3 matrices instead of 2; we shrink hidden size by 2/3 so total
    parameter count matches a plain 2-matrix FFN at d_ff=4*d_model.
    """

    def __init__(self, cfg: TransformerBaselineConfig):
        super().__init__()
        self.norm = _RMSNorm(cfg.d_model)
        d_hidden = int(cfg.d_model * cfg.d_ff_mult * 2 / 3)
        # round to multiple of 8 for alignment
        d_hidden = max(8, (d_hidden + 7) // 8 * 8)
        self.w_gate = nn.Linear(cfg.d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.w_gate(h)) * self.w_up(h)
        return x + self.drop(self.w_down(h))


class _Block(nn.Module):
    def __init__(self, cfg: TransformerBaselineConfig):
        super().__init__()
        self.attn = _SDPABlock(cfg)
        self.ffn = _SwiGLUFFN(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.attn(x))


class TransformerBaseline(nn.Module):
    """The Transformer EchoMind is benchmarked against."""

    def __init__(self, cfg: TransformerBaselineConfig, vocab_size: int, max_seq_len: int):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([_Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = _RMSNorm(cfg.d_model)
        if cfg.tie_embeddings:
            self.head = None
        else:
            self.head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        if self.head is None:
            return F.linear(x, self.tok_emb.weight)
        return self.head(x)

    @torch.no_grad()
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
