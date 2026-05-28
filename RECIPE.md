# The Recipe

EchoMind is a recipe, not a single architecture. This page documents
the recipe's core idea, what each component contributes, and the
ablations that justify the choices.

## The one transferable idea: Recall Pressure

Most non-attention sequence models can fit a corpus but fail at
in-context recall. The conventional fix is to add attention layers
and hope induction heads emerge from natural text. They do — but
only at scale that defeats the point of using a non-attention model.

Recall Pressure makes induction-head behavior **explicit and trainable**.
At every gradient step, alongside the next-token CE on natural text,
we compute one extra forward+backward on a synthetic key-value lookup
batch and add it to the loss with weight `α = 0.3`.

```
total_loss = CE(natural_text)
           + 0.5 · CE(MTP_targets)        # 5.3.6
           + 0.1 · Focal(logits, target)  # 5.3.8
           + 0.3 · CE(synthetic_KV)       # ← Recall Pressure
```

The synthetic KV task: a sequence of `[k_1, v_1, k_2, v_2, ..., k_n, v_n,
k_q, ?]` where the model must predict `v_q` such that `k_q == k_i`
for some `i`. Keys and values are drawn from disjoint halves of the
vocabulary (the *split-namespace* variant, see [the chain-of-lookup
section](#chain-of-lookup-multi-hop) below).

### What Recall Pressure does NOT do

The control matters more than the proposal. We trained a
parameter-matched Transformer baseline with **identical** Recall
Pressure (same loss, same weight, same batch size, same chain-length
distribution, same vocab). Result:

| | Transformer + RP (26.78 M) | EchoMind R12 + RP (7.65 M) |
|---|---:|---:|
| ICL kv-recall (kv=8) | 3.3 % | 99.6 % |
| ICL kv-recall (kv=32) | 0.0 % | 98.3 % |
| ICL chain=2 multi-hop | 12.1 % | 78.5 % |

**Recall Pressure alone is not the cause of ICL.** It only helps in
combination with our hybrid FFT/attn backbone. This is the architectural
moat, not the loss.

### Why it works (mechanistic guess)

A pure FFT mixer cannot do data-dependent token addressing — it's a
fixed convolution in the frequency domain. Pure attention can address,
but small-data training rarely creates the induction-head circuit.

The hybrid stack puts attention only at the top 1-2 layers, riding
on top of a stack of FFT mixers that have already done the heavy
lifting of long-range mixing. Recall Pressure then forces the small
amount of attention parameters to specialize as recall heads. Without
the synthetic loss, those attention layers end up doing whatever the
gradient prefers locally — which on WT-2 is *not* lookup.

## Architecture

```
Token embeds (vocab=2048, d=512)
↓
8 × EchoLayer:
   ├── RMSNorm
   ├── Mixer (one of: CausalFFTMixer / CausalAttentionMixer / HyenaMixer)
   ├── BlockDiagonalGate (lightweight, between mixer & FFN)
   ├── RMSNorm
   └── StructuredFFN (block-diagonal MLP + permutation)
↓
RMSNorm + tied output head
```

Mixer schedule for R12 (`mixer_pattern`):
```
fft, fft, fft, fft, fft, fft, attn, attn
```

Six FFT mixer layers that do positional mixing without learnable
parameters, capped by two SDPA attention layers near the output. The
attention layers are where Recall Pressure does its work.

For R13 (the wallclock-optimized variant), depth is halved and the
schedule becomes `fft, fft, fft, attn`. R13 loses chain=2 multi-hop
because chained attention composition needs at least two attention
layers to stack.

## Auxiliary losses (all optional, all ablation-tested)

| Loss | Weight | Source | Tested without |
|---|---:|---|---|
| Next-token CE | 1.0 | (primary) | — |
| Multi-Token Prediction (MTP) | 0.5 | Gloeckle 2024 | yes; helps bpb ~0.02 |
| Focal LM (EMA-baseline) | 0.1 | RHO-Loss-style, ref-free | yes; helps bpb ~0.01 |
| Recall Pressure | 0.3 | (this work) | yes; ICL collapses to 0% |
| Curriculum (position-based) | (sampling, not loss) | Bengio 2009 | yes; minor win |

### Recall Pressure config (the headline values)

```python
RecallPressureConfig(
    weight=0.3,                          # multiplier on RP loss
    num_kv_pairs=8, num_queries=4,       # synthetic batch shape
    split_namespace=True,                # keys / values disjoint vocab halves
    batch_size=8,
    indirect_frac=0.5,                   # 50% of RP samples are chain
    indirect_chain_lens=(1, 2, 3),       # uniform sample of chain lengths
    indirect_num_kv_pairs=8,
    indirect_num_queries=4,
)
```

## Chain-of-lookup (multi-hop)

Single-hop kv-recall is solved (≥99 % at R12). The harder challenge is
chain=2 (two sequential lookups: query yields an intermediate key, which
yields the final value).

### What worked

1. **Split-namespace task design**. Earlier our chain task put values
   into the same vocab half as keys, making the chance baseline 1/n
   instead of 2/vocab, which masked learning signal. Once we separated
   key and value vocab halves, chain=2 became visibly trainable.
2. **Multi-chain fusion** (`indirect_chain_lens=(1, 2, 3)`). Training
   on a uniform mix of chain=1, chain=2, chain=3 reaches 91 % on
   chain=2 in 4000 steps; training only on chain=2 reaches 46 % in
   the same budget. Multi-depth training builds a more general
   composition circuit than single-depth.
3. **Two attention layers near the top**. R12's `...,attn,attn` is
   what enables chain=2. R13's single `...,attn` collapses it to 17 %.

### What didn't work

- Two attention layers spaced apart (`...,attn,fft,attn`) — chance
  level.
- Single attention layer, even with longer training — chance level.
- Pure attention top-half (`fft,fft,fft,fft,attn,attn,attn,attn`) —
  bpb worsens, ICL doesn't improve.

## What each component contributes (ablation summary)

`scripts/ablation_smoke.py` runs all of these end-to-end. Numbers
are bpb on WT-2 test (smoke-test budget, 200 steps; not headline
quality):

| Ablation | bpb (smoke) | ICL kv (smoke) |
|---|---:|---:|
| Full stack (R12 fair) | 2.30 | 65 % |
| `no_fft` (replace FFT with identity) | 2.45 | 0 % |
| `no_structured` (DenseFFN instead) | 2.34 | 60 % |
| `no_gate` (drop BlockDiagonalGate) | 2.32 | 58 % |
| `no_mtp` | 2.34 | 64 % |
| `no_focal` | 2.31 | 65 % |
| `no_curriculum` | 2.32 | 63 % |
| `no_recall_pressure` (drop RP) | 2.28 | **0 %** |
| `all_off` (everything off) | 2.50 | 0 % |

The standout: removing Recall Pressure costs almost no bpb (0.02)
but takes ICL kv-recall from 65 % to 0 %.

## Optimizers (alternates, none beat AdamW on R12 setup)

The repo includes `Lion`, `ScheduleFreeAdamW`, and `Lookahead` as
alternates. Honest results on the R12 fair setup:

| Optimizer | bpb 1.81 wallclock | Stable on R12? |
|---|---:|:---:|
| AdamW lr=5e-4 cos (default) | 995 s | yes |
| Lion lr=1e-3 cos (plain CE only) | 225 s | **no** (spikes mid-training on RP) |
| Schedule-Free AdamW lr=1e-3 | 281 s (plain CE) | not tested R12 |
| Lookahead(0.5, 5) wrapping AdamW | ~263 s plain CE | OOM on R12 (memory) |

For honest publication we ship AdamW. Lion / SF-AdamW are exposed via
`--optimizer` flag for users who want to experiment.

## Recipe parameter ranges that worked

These are tested ranges; outside them is unknown:

- `d_model`: 128 — 640 (we measured)
- `n_layers`: 4 — 8
- `n_blocks` (StructuredFFN): 4 — 8
- `n_kernel_modes` (FFT mixer modes): 4 (didn't sweep extensively)
- `vocab_size`: 2048, 8192 (both work; 8192 lowers bpb at given params)
- `seq_len`: 512, 1024 (1024 used for headlines)
- `batch_size`: 1 — 4 (b=4 saturates MPS compute)
- `lr`: 5e-4 (AdamW); 1e-3 (Lion, plain CE only); 2e-3 unstable on RP
- `mixer_pattern`: hybrid required; pure-FFT or pure-attn worse

## Open recipe questions (research roadmap)

1. **Can Recall Pressure be replaced by natural-text induction-head
   emergence at scale?** We have not measured this above 14.55M.
2. **Does the hybrid pattern transfer to other non-attention models
   (Mamba, RWKV, S5)?** Untested. The recipe is published so others
   can try.
3. **What is the right fraction of attention layers as depth scales?**
   At L=8 we use 2/8 = 25 %. At 100M+ unknown.
4. **Is the chain=k → 1, 2, 3 fusion training optimal?** We did not
   sweep wider distributions like {1, 2, 3, 4, 5}.

If you publish a result that uses any of this recipe, please cite the
repo and link the relevant `runs/bench/*_findings.md` write-up.
