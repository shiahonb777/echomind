# EchoMind benchmark results

This directory holds the canonical reproduction artifact for EchoMind's
headline numbers.

## What's in here

- **`honest_R12_fair.json`** — head-to-head against a Transformer baseline
  on WikiText-2, with both models trained under the same recall-pressure
  auxiliary loss. Produced by `scripts/honest_bench.py`.

## How it was generated

```bash
python -m scripts.honest_bench \
  --frac 1.0 --seq_len 1024 --batch_size 4 \
  --d_model 512 --n_layers 8 --n_blocks 8 --n_kernel_modes 4 \
  --vocab_size 2048 \
  --mixer_pattern "fft,fft,fft,fft,fft,fft,attn,attn" \
  --attention_n_heads 8 --use_mtp --use_focal --use_curriculum \
  --recall_pressure 0.3 --recall_pressure_kv 8 --recall_pressure_q 4 \
  --recall_pressure_batch 8 \
  --recall_split_namespace \
  --recall_indirect_frac 0.5 --recall_indirect_chains "1,2,3" \
  --recall_indirect_kv 8 --recall_indirect_q 4 \
  --baseline_recall_pressure \
  --max_steps 4000 --eval_every 400 --lr 5e-4 \
  --no_early_stop --icl_eval --icl_kv_split_namespace \
  --icl_kv_sweep "4:4,8:8,16:16,32:32" \
  --icl_indirect_pairs 8 --icl_indirect_queries 4 --icl_indirect_chain 2 \
  --out runs/bench/honest_R12_fair.json
```

Hardware: Apple Silicon (MPS), ~25 minutes per phase, ~50 minutes total
since baseline and EchoMind train sequentially.

## Headline numbers

| | Transformer baseline + RP | **EchoMind R12 + RP** |
|---|---|---|
| Parameters | 26.78 M | **7.65 M** |
| Wall-clock to baseline-best bpb | 1226 s | **195 s** |
| Honest bpb (WikiText-2 test) | 2.206 | **1.811** |
| ICL kv-recall (kv=8) | 3.3% | **99.6%** |
| ICL kv-recall (kv=32, 4× harder than training) | 0.0% | **98.3%** |
| ICL chain=2 (multi-hop) | 12.1% | **78.5%** |
| Wall-clock speedup | 1× | **6.3×** |
| FLOPs speedup | 1× | **19.2×** |

The full set of numbers is in `honest_R12_fair.json`.
