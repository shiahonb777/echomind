from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class CausalFFTMixer(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int, n_modes: int = 4):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.n_modes = n_modes

        decay_rates = torch.linspace(0.5, 0.99, n_modes)
        positions = torch.arange(max_seq_len).float()
        kernels = torch.stack([decay_rates[m] ** positions for m in range(n_modes)], dim=0)
        kernels = kernels / kernels.sum(dim=1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("base_kernels", kernels)

        self.mode_mix = nn.Parameter(torch.randn(n_modes, d_model) * 0.5 / math.sqrt(n_modes))
        self.kernel_residual = nn.Parameter(torch.zeros(max_seq_len, d_model))
        self.out_scale = nn.Parameter(torch.ones(d_model))

        self._kf_cache: Optional[torch.Tensor] = None
        self._kf_cache_T: int = -1

    def _build_kernel(self, T: int) -> torch.Tensor:
        # base: (n_modes, T); mode_mix: (n_modes, D); want: (T, D)
        # = base.T @ mode_mix
        base = self.base_kernels[:, :T]  # (n_modes, T)
        kernel = base.transpose(0, 1) @ self.mode_mix  # (T, n_modes) @ (n_modes, D) = (T, D)
        kernel = kernel + 0.1 * self.kernel_residual[:T]
        return kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        n = 2 * T
        # Kernel FFT cache: only valid during eval (params frozen).
        if (not self.training) and self._kf_cache_T == T and self._kf_cache is not None:
            Kf = self._kf_cache
        else:
            kernel = self._build_kernel(T)
            Kf = torch.fft.rfft(kernel, n=n, dim=0)
            if not self.training:
                self._kf_cache = Kf.detach()
                self._kf_cache_T = T
        Xf = torch.fft.rfft(x, n=n, dim=1)
        Yf = Xf * Kf.unsqueeze(0)
        y = torch.fft.irfft(Yf, n=n, dim=1)[:, :T, :]
        return y * self.out_scale

    def train(self, mode: bool = True):
        # Invalidate cache whenever we (re)enter training mode
        self._kf_cache = None
        self._kf_cache_T = -1
        return super().train(mode)


class CausalCumsumMixer(nn.Module):
    """O5 alternative to CausalFFTMixer: multi-scale cumulative sum mixer.

    Per the MPS benchmark in scripts/honest_bench M3-O5 prep:
      4x cumsum:   1.38 ms
      FFT path:    4.33 ms
    => potential 3x wall-clock speedup on MPS.

    Math difference vs CausalFFTMixer:
      FFT mixer:   y[t] = sum_k alpha^(t-k) * x[k]   (exponential decay)
      Cumsum mixer: multi-scale weighted cumulative averages

    Construction:
      cs = cumsum(x, dim=1)
      per-position coeff = sum_s scale_mix[s] * norm[s, t]
      out = cs * coeff
    """

    def __init__(self, d_model: int, max_seq_len: int, n_scales: int = 4):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.n_scales = n_scales
        self.scale_mix = nn.Parameter(
            torch.randn(n_scales, d_model) * 0.5 / math.sqrt(n_scales))
        self.decay = nn.Parameter(
            torch.linspace(0.5, 0.99, n_scales).log().neg().log())
        self.out_scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        alpha = torch.sigmoid(self.decay)        # (n_scales,)
        positions = torch.arange(1, T + 1, device=x.device, dtype=x.dtype)
        norm = (1.0 / (positions[None, :] * (1 - alpha[:, None]).clamp_min(0.05) + 1.0))
        cs = torch.cumsum(x, dim=1)
        coeff = self.scale_mix.unsqueeze(1) * norm.unsqueeze(2)
        per_t_coeff = coeff.sum(dim=0)
        out = cs * per_t_coeff.unsqueeze(0)
        return out * self.out_scale


class IdentityMixer(nn.Module):
    def forward(self, x):
        return x


class CausalAttentionMixer(nn.Module):
    """Causal multi-head self-attention.

    Used as a *layer-level* mixer inside EchoLayer so we can build hybrid
    architectures (e.g. mostly-FFT-with-occasional-attention) without forking
    the rest of the layer. Implementation uses
    ``torch.nn.functional.scaled_dot_product_attention`` so it inherits the
    Flash / mem-efficient kernel selection where available.

    Output is post-projected to ``d_model``; the residual / norm wrapping is
    handled by EchoLayer just like the other mixers.

    Sliding-window mode: when ``window > 0``, queries can only attend to the
    last ``window`` keys (plus themselves). This is the local-attention
    receptive field used in Mistral / Longformer / Griffin. It preserves the
    in-context recall ability that pure-conv mixers lack while bounding the
    receptive field to a constant. Note: in this PyTorch implementation the
    sliding mask is enforced via an additive attention bias, so the QK
    matmul is still O(T²) — the asymptotic O(T·W) cost would require a
    block-sparse kernel (FlexAttention / FlashAttention v3). We document
    this honestly; the architectural test (does sliding-window suffice for
    recall?) is independent of the kernel optimization.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0,
                 window: int = 0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if window < 0:
            raise ValueError(f"window must be >= 0 (0 = full causal), got {window}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout_p = float(dropout)
        # Cached additive mask for sliding-window mode. Allocated lazily and
        # invalidated when sequence length changes. Shape: (1, 1, T, T).
        self._cached_mask: Optional[torch.Tensor] = None
        self._cached_T: int = -1

    def _sliding_mask(self, T: int, device, dtype) -> torch.Tensor:
        if self._cached_mask is not None and self._cached_T == T \
                and self._cached_mask.device == device:
            return self._cached_mask.to(dtype=dtype)
        idx = torch.arange(T, device=device)
        # allow j in [i - window + 1, i]; -inf elsewhere.
        within = (idx.unsqueeze(0) <= idx.unsqueeze(1)) & \
                 (idx.unsqueeze(0) > idx.unsqueeze(1) - self.window)
        mask = torch.zeros((T, T), device=device, dtype=dtype)
        mask.masked_fill_(~within, float("-inf"))
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
        # Cache as float32 to keep precision; cast on retrieval.
        self._cached_mask = mask.float()
        self._cached_T = T
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.window > 0 and self.window < T:
            attn_mask = self._sliding_mask(T, x.device, q.dtype)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        y = y.transpose(1, 2).contiguous().reshape(B, T, D)
        return self.proj(y)


class _SineEmb(nn.Module):
    """Tiny sinusoidal positional encoding used to feed the Hyena filter MLP.

    Returns features (T, n_emb*2) that the implicit-filter MLP turns into a
    long convolution kernel of length T. We learn nothing here; the kernel
    becomes data-dependent through later modulation, not through the
    positional encoding.
    """

    def __init__(self, n_emb: int, max_len: int):
        super().__init__()
        self.n_emb = n_emb
        self.max_len = max_len
        # Positions normalized to [0, 1] then expanded with multiple frequencies.
        positions = torch.arange(max_len, dtype=torch.float32) / max(max_len - 1, 1)
        freqs = torch.exp(torch.linspace(0.0, math.log(max_len + 1.0), n_emb))
        ang = positions.unsqueeze(1) * freqs.unsqueeze(0) * math.pi
        feats = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # (T, 2*n_emb)
        self.register_buffer("feats", feats, persistent=False)

    def forward(self, T: int) -> torch.Tensor:
        if T > self.feats.shape[0]:
            raise ValueError(f"sequence too long: {T} > max_len {self.feats.shape[0]}")
        return self.feats[:T]


class HyenaMixer(nn.Module):
    """Order-N Hyena (Poli et al. 2023), data-dependent long convolution.

    Compared to ``CausalFFTMixer`` (data-INDEPENDENT exponential mixture
    kernel), Hyena makes the effective per-position mixing depend on the
    *input* via element-wise gates. This is the minimum architectural change
    needed to do in-context associative recall — see Zoology (Arora 2023).

    Sketch (order=2, the default):
        x  -> linear -> (v, x1, x2)
        h  -> implicit filter f(t) parameterized by an MLP over sinusoidal
              positional features
        y  := x2 * conv1d(f, x1 * v)         (data-dependent twice)
        y  -> output projection

    Cost: O(T log T) FFT per order. With order=2, per-layer cost is ~2x
    a single FFT; still asymptotically below attention's O(T^2).

    Honesty notes:
      - We compute the filter from a LayerNorm + GELU MLP; this matches the
        spirit of the original implicit-filter recipe but is intentionally
        small (filter_hidden defaults to 64) to stay competitive on params.
      - Output is *not* L1-normalized (keeps gradient flow simple); the
        residual scaling parameter handles magnitude drift.
    """

    def __init__(self, d_model: int, max_seq_len: int, *,
                 order: int = 2, filter_hidden: int = 64, n_emb: int = 16,
                 dropout: float = 0.0):
        super().__init__()
        if order < 1:
            raise ValueError(f"hyena order must be >= 1, got {order}")
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.order = order

        # Input projection produces (order + 1) streams of width d_model.
        self.in_proj = nn.Linear(d_model, (order + 1) * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Implicit filter: positional features -> per-channel kernel value.
        self.pos_emb = _SineEmb(n_emb=n_emb, max_len=max_seq_len)
        self.filter_mlp = nn.Sequential(
            nn.Linear(2 * n_emb, filter_hidden),
            nn.GELU(),
            nn.Linear(filter_hidden, d_model),
        )

        # Per-channel exponential decay window applied multiplicatively to
        # the implicit filter; keeps long-range tail bounded and stabilises
        # training without hard-coding any specific kernel shape.
        self.decay = nn.Parameter(torch.linspace(0.5, 0.99, d_model).log().neg().log())
        self.out_scale = nn.Parameter(torch.ones(d_model))
        self.dropout = nn.Dropout(dropout)

    def _build_filter(self, T: int, device, dtype) -> torch.Tensor:
        feats = self.pos_emb(T).to(device=device, dtype=dtype)         # (T, 2*n_emb)
        kernel = self.filter_mlp(feats)                                # (T, D)
        # Multiplicative window: alpha^t per channel, alpha in (0,1).
        alpha = torch.sigmoid(self.decay).to(device=device, dtype=dtype)  # (D,)
        positions = torch.arange(T, device=device, dtype=dtype)
        window = alpha.unsqueeze(0) ** positions.unsqueeze(1)           # (T, D)
        return kernel * window

    @staticmethod
    def _causal_fft_conv(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), k: (T, D) -> y: (B, T, D)
        T = x.shape[1]
        n = 2 * T
        Xf = torch.fft.rfft(x, n=n, dim=1)
        Kf = torch.fft.rfft(k, n=n, dim=0).unsqueeze(0)
        y = torch.fft.irfft(Xf * Kf, n=n, dim=1)[:, :T, :]
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        proj = self.in_proj(x)                              # (B, T, (order+1)*D)
        streams = proj.split(D, dim=-1)                     # tuple of (order+1)
        v = streams[0]
        gates = streams[1:]                                 # length == order

        kernel = self._build_filter(T, x.device, x.dtype)   # (T, D)

        # Recursive Hyena: y0 = v; y_i = gate_i * conv(kernel, y_{i-1})
        y = v
        for g in gates:
            y = g * self._causal_fft_conv(y, kernel)
        y = y * self.out_scale
        return self.dropout(self.out_proj(y))


def build_mixer(kind: str, cfg: "ModelConfig", max_seq_len: int) -> nn.Module:
    """Construct a mixer module by name. Used by EchoLayer."""
    kind = kind.lower()
    if kind in ("identity", "none"):
        return IdentityMixer()
    if kind == "fft":
        return CausalFFTMixer(cfg.d_model, max_seq_len, cfg.n_kernel_modes)
    if kind == "cumsum":
        return CausalCumsumMixer(cfg.d_model, max_seq_len, cfg.n_kernel_modes)
    if kind == "hyena":
        return HyenaMixer(
            cfg.d_model, max_seq_len,
            order=cfg.hyena_order,
            filter_hidden=cfg.hyena_filter_hidden,
            n_emb=cfg.hyena_filter_n_emb,
            dropout=cfg.dropout,
        )
    if kind == "attn":
        return CausalAttentionMixer(
            cfg.d_model, cfg.attention_n_heads,
            dropout=cfg.dropout,
            window=getattr(cfg, "attention_window", 0),
        )
    raise ValueError(f"unknown mixer kind: {kind}")


_MIXER_ALIASES = {"f": "fft", "c": "cumsum", "h": "hyena", "a": "attn", "i": "identity"}


def parse_mixer_pattern(pattern: Optional[str], n_layers: int, default: str) -> List[str]:
    """Resolve cfg.mixer_pattern into a per-layer list of mixer kinds.

    None -> [default] * n_layers
    "fft,attn" with n_layers=4 -> ["fft","attn","fft","attn"]
    "F,A,F,F"                 -> ["fft","attn","fft","fft"]
    """
    if pattern is None or not pattern.strip():
        return [default] * n_layers
    parts = [p.strip().lower() for p in pattern.split(",") if p.strip()]
    parts = [_MIXER_ALIASES.get(p, p) for p in parts]
    if not parts:
        return [default] * n_layers
    out = [parts[i % len(parts)] for i in range(n_layers)]
    return out


class StructuredFFN(nn.Module):
    def __init__(self, d_model: int, n_blocks: int, expansion: int = 2, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_blocks == 0
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.block_size = d_model // n_blocks
        self.expansion = expansion
        self.expanded_block = self.block_size * expansion
        self.expanded_d = self.expanded_block * n_blocks

        self.W1 = nn.Parameter(torch.empty(n_blocks, self.block_size, self.expanded_block))
        self.b1 = nn.Parameter(torch.zeros(n_blocks, self.expanded_block))
        self.W2 = nn.Parameter(torch.empty(n_blocks, self.expanded_block, self.block_size))
        self.b2 = nn.Parameter(torch.zeros(n_blocks, self.block_size))

        perm = torch.randperm(self.expanded_d)
        self.register_buffer("perm", perm, persistent=True)

        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.n_blocks):
            nn.init.kaiming_uniform_(self.W1[i], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.W2[i], a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading_shape = x.shape[:-1]
        # (N, B, S) where N = product(leading_shape)
        x = x.reshape(-1, self.n_blocks, self.block_size)
        # bmm path: (B, N, S) @ (B, S, E) -> (B, N, E)
        # On MPS this hits the fused BLAS path; einsum dispatches to a slower
        # general-purpose reduction. Saves ~10-20% wall-clock per layer.
        x_b = x.transpose(0, 1).contiguous()         # (B, N, S)
        h_b = torch.bmm(x_b, self.W1)                # (B, N, E)
        h = h_b.transpose(0, 1).contiguous() + self.b1  # (N, B, E)
        h = F.silu(h)
        h_flat = h.reshape(-1, self.expanded_d)[:, self.perm]
        h = h_flat.reshape(-1, self.n_blocks, self.expanded_block)
        h_b2 = h.transpose(0, 1).contiguous()        # (B, N, E)
        out_b = torch.bmm(h_b2, self.W2)             # (B, N, S)
        out = out_b.transpose(0, 1).contiguous() + self.b2
        out = out.reshape(*leading_shape, self.d_model)
        return self.dropout(out)


class DenseFFN(nn.Module):
    def __init__(self, d_model: int, expansion: int, dropout: float):
        super().__init__()
        d_ff = d_model * expansion
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x))))


class BlockDiagonalGate(nn.Module):
    def __init__(self, d_model: int, n_blocks: int):
        super().__init__()
        assert d_model % n_blocks == 0
        self.n_blocks = n_blocks
        self.block_size = d_model // n_blocks
        self.W = nn.Parameter(torch.zeros(n_blocks, self.block_size, self.block_size))
        self.b = nn.Parameter(torch.zeros(n_blocks, self.block_size))
        for i in range(n_blocks):
            nn.init.kaiming_uniform_(self.W[i], a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading_shape = x.shape[:-1]
        x = x.reshape(-1, self.n_blocks, self.block_size)
        x_b = x.transpose(0, 1).contiguous()    # (B, N, S)
        gate_b = torch.bmm(x_b, self.W)         # (B, N, S)
        gate = torch.sigmoid(gate_b.transpose(0, 1).contiguous() + self.b)
        out = (x * gate).reshape(*leading_shape, self.n_blocks * self.block_size)
        return out


class EchoLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, max_seq_len: int,
                 ablate: Optional[str] = None,
                 mixer_kind: Optional[str] = None):
        """Single EchoMind layer.

        ``mixer_kind`` overrides ``cfg.mixer_type`` when provided; this lets
        EchoMind build heterogeneous stacks (e.g. mostly fft with one attn
        layer for recall) per ``cfg.mixer_pattern``.
        """
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        if ablate == "no_fft":
            self.mixer = IdentityMixer()
            self.mixer_kind = "identity"
        else:
            kind = mixer_kind if mixer_kind is not None else getattr(cfg, "mixer_type", "fft")
            self.mixer = build_mixer(kind, cfg, max_seq_len)
            self.mixer_kind = kind
        if ablate == "no_gate":
            self.gate = nn.Identity()
        else:
            self.gate = BlockDiagonalGate(cfg.d_model, cfg.n_blocks)
        self.norm2 = RMSNorm(cfg.d_model)
        if ablate == "no_structured":
            self.ffn = DenseFFN(cfg.d_model, cfg.ffn_expansion, cfg.dropout)
        else:
            self.ffn = StructuredFFN(cfg.d_model, cfg.n_blocks, cfg.ffn_expansion, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = x + self.dropout(self.gate(self.mixer(self.norm1(x))))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


@dataclass
class EchoOutput:
    layer_logits: List[torch.Tensor]
    layer_hiddens: List[torch.Tensor]
    final_logits: Optional[torch.Tensor]


class EchoMind(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int, max_seq_len: int, ablate: Optional[str] = None):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.ablate = ablate

        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.mixer_kinds = parse_mixer_pattern(
            getattr(cfg, "mixer_pattern", None), cfg.n_layers,
            getattr(cfg, "mixer_type", "fft"),
        )
        self.layers = nn.ModuleList([
            EchoLayer(cfg, max_seq_len, ablate=ablate, mixer_kind=self.mixer_kinds[i])
            for i in range(cfg.n_layers)
        ])
        self.layer_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(cfg.n_layers)])

        # Optional low-rank factorized output head: D -> d_factor -> V.
        # Saves FLOPs when d_factor << min(D, V). Disabled by default
        # (factor_dim=None or 0). When enabled with tied embeddings, the V-side
        # projection is tied to a transpose of an auxiliary V x d_factor matrix
        # (NOT to tok_emb.weight).
        self.factor_dim: Optional[int] = getattr(cfg, "head_factor_dim", None) or None
        if self.factor_dim and not cfg.tie_embeddings:
            # Untied + factorized: per-layer heads with bottleneck
            self.layer_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(cfg.d_model, self.factor_dim, bias=False),
                    nn.Linear(self.factor_dim, vocab_size, bias=False),
                ) for _ in range(cfg.n_layers)
            ])
            self.factor_proj = None
        elif self.factor_dim:
            # Tied + factorized: shared D->d_factor projection, then a learned
            # d_factor->V matrix (NOT tied to tok_emb).
            self.factor_proj = nn.Linear(cfg.d_model, self.factor_dim, bias=False)
            self.factor_to_vocab = nn.Linear(self.factor_dim, vocab_size, bias=False)
            self.layer_heads = None
        elif not cfg.tie_embeddings:
            # Untied non-factorized
            self.layer_heads = nn.ModuleList([
                nn.Linear(cfg.d_model, vocab_size, bias=False) for _ in range(cfg.n_layers)
            ])
            self.factor_proj = None
        else:
            # Tied, non-factorized (default)
            self.layer_heads = None
            self.factor_proj = None

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _layer_logits(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        h = self.layer_norms[layer_idx](h)
        if self.factor_proj is not None:
            # tied + factorized: D -> d_factor -> V
            return self.factor_to_vocab(self.factor_proj(h))
        if self.layer_heads is None:
            # tied, no factor: standard tied head
            return F.linear(h, self.tok_emb.weight)
        # untied path (factorized or not, layer_heads handles it)
        return self.layer_heads[layer_idx](h)

    def forward(self, idx: torch.Tensor, layer_local: bool = True,
                return_layer_logits: bool = True,
                return_final_logits: bool = True) -> EchoOutput:
        B, T = idx.shape
        x = self.tok_emb(idx)
        x = self.drop(x)

        layer_logits: List[torch.Tensor] = []
        layer_hiddens: List[torch.Tensor] = []

        n = len(self.layers)
        for ell, layer in enumerate(self.layers):
            x = layer(x)
            is_last = (ell == n - 1)
            # Compute per-layer logits only when needed.
            # Skip final-layer logits when caller will compute its own
            # (e.g. sampled-softmax path, which doesn't materialize V dim).
            need_this_layer = return_layer_logits or (is_last and return_final_logits)
            if need_this_layer:
                layer_logits.append(self._layer_logits(x, ell))
            layer_hiddens.append(x)
            if layer_local and not is_last:
                x = x.detach()

        return EchoOutput(
            layer_logits=layer_logits,
            layer_hiddens=layer_hiddens,
            final_logits=layer_logits[-1] if layer_logits else None,
        )
