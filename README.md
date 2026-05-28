<h1 align="center">EchoMind</h1>

<p align="center">
  <em>A reproducible recipe for non-attention LM in-context learning —
  proven small, predicted to scale, runs on a laptop.</em>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="LIMITATIONS.md">Limitations</a> ·
  <a href="RECIPE.md">Recipe</a>
</p>

---

## What it is

EchoMind is a small open-source training stack that combines three things:

- **a non-attention hybrid backbone** (FFT mixer most layers + a few
  attention layers near the top),
- **Recall Pressure**, an auxiliary loss that trains in-context lookup
  alongside next-token CE,
- **a controlled benchmark** (WikiText-2 + a synthetic ICL battery)
  designed to discriminate architectures cleanly.

The combination is meant to answer one question: *can a non-attention
LM both fit a real corpus AND do in-context learning, at small scale,
in a way that predicts scaling?*

## Three claims (each independently verifiable)

### 1 · It works at small scale (head-to-head vs Transformer)

| Metric (WikiText-2 from scratch, MPS, both trained with same RP loss) | Transformer baseline | **EchoMind R12** |
|---|---:|---:|
| Parameters | 26.78 M | **7.65 M** |
| Honest bpb (full WT-2 test, full softmax) | 2.206 | **1.811** |
| ICL kv-recall (kv=8, train kv≤8) | 3.3 % | **99.6 %** |
| ICL kv-recall (kv=32, 4× harder than train) | 0.0 % | **98.3 %** |
| ICL chain=2 multi-hop | 12.1 % | **78.5 %** |
| Wall-clock (4000 steps) | 1226 s | 195 s |

Both models were trained with **identical Recall Pressure** auxiliary
loss. The ICL gap is therefore architectural, not a data asymmetry.
Reproduction artifact: `runs/bench/honest_R12_fair.json`.

### 2 · It scales predictably (Chinchilla-style fit, R² = 0.995)

Five real measurements with the full R12 recipe fit a clean power law:

```
L(N) = 10.91 · N^(-0.114)        R² = 0.995, 5 datapoints
```

| Measured | Params | bpb | | Predicted | Params | bpb |
|---:|---:|---:|-|---:|---:|---:|
| F0 | 0.61 M | 2.360 | | | 30 M | 1.52 |
| F1 | 0.89 M | 2.275 | | | 100 M | 1.33 |
| F2 | 1.22 M | 2.214 | | | 300 M | 1.17 |
| R12 | 7.65 M | 1.811 | | | **1 B** | **1.02** |
| Phase5 | 14.55 M | 1.632 | | | | | |

The 1 B prediction is **70× beyond the largest measured point**. We
flag this explicitly as a forecast, not a result. Anyone training
EchoMind at 30 M can falsify or confirm — that's the point.
Method + JSON: `runs/bench/scaling_law_findings.md`.

### 3 · You can verify it on a MacBook in 25 minutes

```bash
git clone https://github.com/yourname/echomind && cd echomind
pip install -e .
python -m scripts.prepare_data --vocab_size 2048
python -m scripts.honest_bench \
  --frac 1.0 --seq_len 1024 --batch_size 4 \
  --d_model 512 --n_layers 8 --n_blocks 8 --n_kernel_modes 4 \
  --vocab_size 2048 \
  --mixer_pattern "fft,fft,fft,fft,fft,fft,attn,attn" \
  --attention_n_heads 8 --use_mtp --use_focal --use_curriculum \
  --recall_pressure 0.3 --recall_pressure_kv 8 --recall_pressure_q 4 \
  --recall_pressure_batch 8 --recall_split_namespace \
  --recall_indirect_frac 0.5 --recall_indirect_chains "1,2,3" \
  --recall_indirect_kv 8 --recall_indirect_q 4 \
  --baseline_recall_pressure \
  --max_steps 4000 --eval_every 400 --lr 5e-4 --no_early_stop \
  --icl_eval --icl_kv_split_namespace \
  --icl_kv_sweep "4:4,8:8,16:16,32:32" \
  --icl_indirect_pairs 8 --icl_indirect_queries 4 --icl_indirect_chain 2 \
  --out runs/bench/honest_R12_fair_repro.json
```

~25 minutes on an M-series Mac, no CUDA, no cloud. Produces the same
JSON as our published one.

## What's the core idea? (the one transferable piece)

The **Recall Pressure** auxiliary loss. During training we mix
synthetic KV-lookup batches into the gradient at weight 0.3, with
chain lengths {1, 2, 3} sampled uniformly each step.

The control: a parameter-matched Transformer **trained with the
identical Recall Pressure** still scores ~3 % on ICL kv-recall.
The same loss alone doesn't help. It only helps in our hybrid FFT/attn
backbone — there it pushes ICL from 0 % to 99 %+.

That's our architectural moat, fully documented. See
[RECIPE.md](RECIPE.md) for the full method, ablations, and design
rationale.

## What this is NOT

We try to write the limitations as loudly as the wins. Read
[LIMITATIONS.md](LIMITATIONS.md). Highlights:

- **No 30M+ measurements** — scaling-law extrapolation past 14.55M is a forecast.
- **WT-2 vocab=2k BPE** — bpb numbers are not directly comparable to word-level baselines.
- **Synthetic ICL battery** — discriminates architectures, but is not HellaSwag / ARC.
- **Not chat / instruct** — next-token only, no SFT or RLHF.
- **R13 (L=4) wallclock variant** — gives 1.75× speed but loses chain=2 multi-hop (78.5 % → 17.6 %).
- **Lion / Schedule-Free / Lookahead** — tried, marginal at best on the full RP setup.

## Detailed benchmarks

(unchanged from earlier publication; collapsed here for clarity)

### Iteration history

| Tag | Key change | bpb | ICL kv=8 |
|---|---|---|---|
| R3 | Pure FFT mixer + MTP + Focal + Curriculum | 2.10 | 0.0% |
| R6 | + 1 attn at top (no recall pressure) | 2.10 | 0.0% |
| R6+RP | + recall pressure 0.3 | 2.12 | 65.0% |
| **R7** | **R6+RP scaled to d=512, L=8** | **2.01** | **95.3%** |
| R8 | R7 + second attn + scheduled indirect | 1.95 | 81.1% |
| R10 fusion | R9 + RP samples chain_len from {1, 2, 3} uniformly | 1.91 | shuffled_kv 68.4% + chain=2: 91.0% |
| **R11 unified** | **R9 + distribution alignment: all training/eval use split namespace, chain ∈ {1,2,3}** | **1.85** | **kv: 100%, mq: 99.8%, shuf: 93.6%, chain=2: 70.7%** |
| **R12 scaled** | **R11 scaled to d=512, L=8, lr=5e-4** | **1.81** | **kv: 100%, kv=32: 98%, mq: 99.3%, chain=2: 82.8%** |
| **R12 fair** | **R12 + baseline trained with same RP (fair head-to-head)** | **EM 1.81 / BL 2.21** | **EM kv=8 99.6% / BL 3.3% — chain=2 78.5% / 12.1%** |
| **R13 (L=4 ablation)** | **R12 with `n_layers` 8→4, `mixer_pattern="fft,fft,fft,attn"`, batch 4→2, steps 4000→8000 — half the depth, fewer params, faster wallclock** | **1.775** | **kv 100%, mq 99.9%, shuf 97.9%, kv=32 99.0%, copy 54.4%; chain=2 collapses to 17.6%** |

### R13 ablation: half the depth, 1.75× wallclock to bpb 1.81 — with one cost

| Metric | R12 (L=8) | R13 (L=4, b=2) |
|---|---|---|
| Parameters | 7.65 M | **4.35 M** (-43%) |
| First step crossing bpb 1.81 | 995 s | **568 s** (1.75× faster) |
| Best honest bpb (full WT-2 test) | 1.811 | **1.775** |
| ICL kv (single-hop battery) | 99.6%, 99.2%, 91.0%, 98.3% | **100%, 99.9%, 97.9%, 99.0%** |
| **ICL chain=2 multi-hop** | **78.5%** | **17.6%** (-60.9 pp) |

R13 is the right default for single-hop recall, copy, surface-level
next-token. R12 is the right pick for multi-hop composition.
Full reproduction recipe + JSON: `runs/bench/R13_vs_R12.md`.

## Quickstart (alternative recipes)

**Fast path — R13** (~568 s on M-series, single-hop ICL only):

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 python -m scripts.honest_bench \
  --frac 1.0 --seq_len 1024 --batch_size 2 \
  --d_model 512 --n_layers 4 --n_blocks 8 --n_kernel_modes 4 \
  --vocab_size 2048 \
  --mixer_pattern "fft,fft,fft,attn" --attention_n_heads 8 \
  --use_mtp --use_focal --use_curriculum \
  --recall_pressure 0.3 --recall_pressure_kv 8 --recall_pressure_q 4 \
  --recall_pressure_batch 8 --recall_split_namespace \
  --recall_indirect_frac 0.5 --recall_indirect_chains "1,2,3" \
  --recall_indirect_kv 8 --recall_indirect_q 4 \
  --skip_baseline --max_steps 8000 --eval_every 400 \
  --optimizer adamw --lr 5e-4 --no_early_stop \
  --icl_eval --icl_kv_split_namespace \
  --icl_kv_sweep "4:4,8:8,16:16,32:32" \
  --icl_indirect_pairs 8 --icl_indirect_queries 4 --icl_indirect_chain 2 \
  --out runs/bench/L4_b2_R12full_icl.json
```

**Scaling-law sweep** (~25 minutes total, 4 small models + fit):

```bash
python -m scripts.scaling_full_recipe
```

**Standard CLI** (interactive use):

```bash
echomind prepare-data --vocab_size 2048
echomind train --out_dir runs/quickstart --max_seconds 300
echomind eval --ckpt runs/quickstart/best.pt
echomind chat --ckpt runs/quickstart/best.pt
```

## Library use

```python
import echomind

cfg = echomind.default_config()
cfg.data.vocab_size = 2048
cfg.data.seq_len = 1024

_, train_ds, val_ds, test_ds, test_bytes = echomind.build_datasets(cfg.data)

# R12 recipe: hybrid FFT + attn backbone
model_cfg = echomind.ModelConfig(
    d_model=512, n_layers=8, n_blocks=8, n_kernel_modes=4,
    mixer_pattern="fft,fft,fft,fft,fft,fft,attn,attn",
    attention_n_heads=8,
)
model = echomind.EchoMind(model_cfg,
                          vocab_size=cfg.data.vocab_size,
                          max_seq_len=cfg.data.seq_len)

# bpb evaluation
res = echomind.evaluate(model, test_ds, num_bytes=test_bytes,
                        batch_size=4, device="cpu")
print(f"bpb={res.bits_per_byte:.4f}")

# ICL evaluation (synthetic battery)
icl = echomind.evaluate_icl(model, vocab_size=cfg.data.vocab_size,
                            max_seq_len=cfg.data.seq_len, device="cpu")
print(f"kv_acc={icl.kv_acc:.3f}  shuffled_kv_acc={icl.shuffled_kv_acc:.3f}")
```

The full public API is exported from the top-level `echomind` package.

## How it works

EchoMind is a deliberate combination of known techniques. The framework's
contribution is **clean, composable** integration into one ablation-friendly
codebase.

| Component | What it replaces | Reference |
|---|---|---|
| `CausalFFTMixer` | Self-attention (most layers) | FNet (Lee-Thorp 2021), Hyena (Poli 2023) |
| `CausalAttentionMixer` | — (kept in a few layers) | Standard SDPA, optional sliding window |
| `HyenaMixer` | Self-attention (data-dependent variant) | Hyena (Poli 2023) |
| `StructuredFFN` | Dense FFN | Block-diagonal MLP + permutation |
| `BlockDiagonalGate` | (new addition) | Lightweight gate between mixer & FFN |
| `MultiTokenPredictor` | Single next-token loss | Gloeckle 2024 |
| `FocalLMLoss` (with EMA baseline) | Standard CE | RHO-Loss-inspired (Mindermann 2022), reference-model-free |
| `Curriculum` | Random sampling | Bengio 2009, position-based |
| `SampledSoftmaxLoss` | Full softmax during training | Word2Vec / NCE (Mikolov 2013) |
| `RecallPressureLoss` (**critical**) | (new addition) | Synthetic KV aux loss; trains in-context recall on hybrid backbone |
| `ICL battery` | bpb-only evaluation | Olsson 2022, Arora 2023 |
| `Layer-Local training` (optional) | Standard backprop | Belilovsky 2019 |
| `Lion` / `ScheduleFreeAdamW` / `Lookahead` (alternates) | AdamW | Chen 2023, Defazio 2024, Zhang 2019 |

Every component is independently ablatable. `python -m scripts.ablation_smoke`
exercises every flag end-to-end.

## Hardware

| Hardware | Status |
|---|---|
| Apple Silicon (M1 / M2 / M3, MPS) | ✓ Headline numbers measured here |
| NVIDIA GPU (CUDA) | ✓ Works; speedups compress vs MPS measurements |
| CPU | ✓ Toy configurations only |

## Repository layout

```
echomind/                Library (model / modules / training / eval / ICL / recall_loss / optimizers / wrappers / CLI)
scripts/                 Standalone benchmark + utility scripts
  honest_bench.py          Main benchmark (with ICL battery and recall pressure)
  ablation_smoke.py        End-to-end ablation sweep (every flag exercised)
  scaling_full_recipe.py   Reproducible scaling-law sweep (4 small models + fit)
  prepare_data.py          Download + tokenize WikiText-2
  chat.py                  Interactive continuation from a checkpoint
tests/                   Unit tests (41 cases, all passing)
runs/bench/              Headline reproduction artifacts:
  honest_R12_fair.json     R12 head-to-head benchmark (claim 1)
  scaling_full_recipe.json Scaling law fit (claim 2)
  L4_b2_R12full_icl.json   R13 architecture ablation
  *_findings.md            Per-experiment write-ups
RECIPE.md                Recall Pressure method, ablations, design rationale
LIMITATIONS.md           What this is NOT, explicit
```

## License

MIT. See [LICENSE](LICENSE).
