from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataConfig:
    dataset_name: str = "wikitext"
    dataset_subset: str = "wikitext-2-raw-v1"
    cache_dir: str = "./data_cache"
    tokenizer_path: str = "./data_cache/tokenizer.json"
    vocab_size: int = 8192
    seq_len: int = 256


@dataclass
class ModelConfig:
    d_model: int = 384
    n_layers: int = 6
    n_blocks: int = 8
    ffn_expansion: int = 2
    n_kernel_modes: int = 4
    dropout: float = 0.1
    tie_embeddings: bool = True
    head_factor_dim: Optional[int] = None
    # Default mixer kind when `mixer_pattern` is None.
    # Choices: "fft" | "cumsum" | "hyena" | "attn"
    mixer_type: str = "fft"

    # Per-layer mixer schedule. None means: use mixer_type uniformly.
    # Format: comma-separated kinds, e.g. "fft,fft,attn,fft" for n_layers=4.
    # Aliases are accepted: F=fft, C=cumsum, H=hyena, A=attn.
    # If the parsed list is shorter than n_layers, it is cycled (so
    # "fft,attn" with n_layers=4 -> [fft, attn, fft, attn]).
    mixer_pattern: Optional[str] = None

    # Number of heads for any layers configured to use attention.
    attention_n_heads: int = 4
    # Sliding-window size for attention layers. 0 = full causal attention.
    # Positive values restrict each query to the last `window` keys (Mistral
    # / Longformer / Griffin style). Caps recall receptive field at a
    # constant; pairs naturally with FFT mixer for global context.
    attention_window: int = 0
    # Order of the Hyena recursion used for "hyena" layers.
    hyena_order: int = 2
    # Implicit-filter MLP hidden width for Hyena.
    hyena_filter_hidden: int = 64
    # Number of sinusoidal positional features fed to the Hyena filter MLP.
    hyena_filter_n_emb: int = 16


@dataclass
class TrainConfig:
    max_seconds: int = 600
    max_steps: int = 200_000
    batch_size: int = 16
    grad_accum_steps: int = 1
    lr: float = 2e-3
    min_lr: float = 5e-5
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 200
    layer_loss_ramp: str = "linear"
    use_dfa: bool = False
    dfa_weight: float = 0.05
    eval_every_seconds: int = 30
    log_every_steps: int = 50
    early_stop_patience_evals: int = 4
    seed: int = 42
    out_dir: str = "./runs/echomind"
    checkpoint_name: str = "model.pt"

    # M2 modules (contract 5.3.6 - 5.3.9)
    use_mtp: bool = True
    mtp_k: int = 4              # predict t+1 ... t+k
    mtp_decay: float = 0.5      # weight = mtp_decay**(i-1) for i-th future token
    use_sophia: bool = True
    sophia_rho: float = 0.04    # Hessian clip threshold
    sophia_hess_every: int = 10 # estimate Hessian every N steps
    use_focal: bool = True
    focal_gamma: float = 1.5
    focal_ema_decay: float = 0.99
    use_curriculum: bool = True
    curriculum_warmup_frac: float = 0.2  # first 20% of steps: easy first

    # M4 round-4 (O20)
    use_sampled_softmax: bool = False
    sampled_softmax_k: int = 63  # uniform negatives per token


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ablate: Optional[str] = None

    def apply_ablation(self):
        if self.ablate is None:
            return self
        valid = {
            "no_fft", "no_structured", "no_local", "no_gate",
            "no_dfa", "with_dfa",
            "no_mtp", "no_sophia", "no_focal", "no_curriculum",
            "all_off",  # disable every M2 module (closest to plain Transformer)
        }
        if self.ablate not in valid:
            raise ValueError(f"unknown ablation: {self.ablate}")
        if self.ablate == "no_dfa":
            self.train.use_dfa = False
        elif self.ablate == "with_dfa":
            self.train.use_dfa = True
        elif self.ablate == "no_mtp":
            self.train.use_mtp = False
        elif self.ablate == "no_sophia":
            self.train.use_sophia = False
        elif self.ablate == "no_focal":
            self.train.use_focal = False
        elif self.ablate == "no_curriculum":
            self.train.use_curriculum = False
        elif self.ablate == "all_off":
            self.train.use_dfa = False
            self.train.use_mtp = False
            self.train.use_sophia = False
            self.train.use_focal = False
            self.train.use_curriculum = False
        return self


def default_config(ablate=None):
    cfg = Config(ablate=ablate)
    return cfg.apply_ablation()
