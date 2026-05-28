# Limitations

We try to write the limits as visibly as the wins. This page is the
complete list of what EchoMind is *not*, what we have *not* validated,
and what could *break* the published claims.

## Scale

- **No measurements at 30M+ params.** All real numbers are for models
  between 0.6M and 14.55M. The Phase-5 14.55M run was still mid-training
  (8800/16000 steps) at our last checkpoint due to local OS memory
  constraints. Anything stated about 30M, 100M, or 1B is a power-law
  extrapolation, not a result.
- **No measurements on CUDA at scale.** All headline numbers are MPS
  (Apple Silicon). We expect CUDA to compress the wall-clock advantage
  vs Transformer baselines (the baseline benefits more from Flash
  Attention 2 kernels), though FLOPs ratios are hardware-independent.
- **No measurements on data larger than WikiText-2 (~10 MB).** The
  recipe has not been tested on WikiText-103, OpenWebText, or any
  real-corpus pretraining setting. Generalization beyond WT-2 is
  unverified.

## Tokenization and bpb

- **WT-2 vocab=2048 BPE.** Our bpb numbers are not directly comparable
  to academic baselines that use word-level tokenization (vocab ~33k)
  on the same dataset. Different denominator.
- **Lower bound on bpb at this vocab.** Even a perfect model is bounded
  by the BPE-fragmentation overhead of the tokenizer; small vocab
  inflates bpb relative to word-level. Comparisons should be vocab-matched.

## ICL evaluation

- **Synthetic ICL battery only.** We test copy, kv-recall (4 difficulty
  variants), multi-query, shuffled-kv, and chain-of-lookup on
  *programmatically generated* sequences. These cleanly discriminate
  architectures but do not certify performance on natural-language
  ICL tasks like HellaSwag, ARC, or MMLU. Adding such benchmarks is
  on the roadmap.
- **No real-text ICL emergence claim.** The model learns recall via
  the synthetic Recall-Pressure task, not from natural-text induction-head
  emergence. Whether the recipe transfers to "ICL emerges from natural
  text alone at sufficient scale" is unverified.

## Architecture trade-offs

- **R13 (L=4) loses chain=2 multi-hop.** The L=4 wallclock variant
  collapses chain=2 in-context reasoning from 78.5 % to 17.6 %.
  Multi-hop composition needs the L=8 depth.
- **Pure FFT mixer cannot solve recall alone.** Removing all attention
  layers takes ICL kv-recall back to ~0 %, even with Recall Pressure.
  At least one attention layer is required.
- **Recall Pressure is currently a synthetic loss.** It mixes
  programmatically generated KV batches into the gradient. The
  long-term goal is to drop it for natural-text-only induction-head
  emergence, which we have not demonstrated.

## What we tried that did NOT improve the headline

Recorded so reviewers don't waste time:

- **Optimizers**: Lion lr=2e-3 gave 1.5× speed on plain CE but became
  unstable on the full Recall-Pressure setup (bpb spike → 2.66 mid-training).
  Schedule-Free AdamW was 1.2× over AdamW on plain CE; Lookahead and
  EMA wrappers gave marginal-to-zero gains. None made the R12 fair
  setup faster than vanilla AdamW.
- **Mixed precision**: bf16/fp16 autocast on MPS gave 1.06×/1.09×;
  not the 2× CUDA users expect. PyTorch MPS FFT in low precision is
  partial / unstable.
- **`torch.compile`**: Crashes the process on MPS with our model. Did
  not retry after PyTorch 2.4 — may have improved.
- **µP scaling, batch-size ramp, layer-wise LR decay, orthogonal
  init**: All tested in `scripts/lever_*`. None gave reproducible
  speedups on the R12 setup.
- **Sophia (with Hessian)**: Tried with double-backward Hessian
  estimation; unstable at our small scale.
- **Pure Hyena mixer for MQAR within 1500 steps**: Not enough
  capacity at our params. Hyena likely needs more depth to compete
  with attention on synthetic recall.
- **Two attention layers separated vs adjacent for chain=2**: Both
  scored at chance in early experiments; later Recall Pressure +
  fusion training fixed chain=2, but the placement specifics did not
  matter as much as the training signal.
- **Layer-local training at L=4**: Helps slightly on bpb but no win
  on ICL.
- **MTP k=4**: Diminishing returns past k=2.

## Honesty checklist for reviewers

Things we explicitly do NOT claim:
- ❌ "Replaces Transformer" (we replace it on a controlled benchmark, not in the wild)
- ❌ "1000× faster training" (no such number; the closest real win is
  1.75× on R13 at the cost of multi-hop)
- ❌ "SoTA on WikiText-2" (~1.0 bpb is academic SoTA at 24-150M params;
  our best measured is 1.632 at 14.55M partial training)
- ❌ "ICL emerges from natural text" (Recall Pressure is synthetic;
  emergence claim is untested)

Things we DO claim:
- ✓ At fixed Recall Pressure training, our hybrid backbone reaches
  ICL 99.6 % where a 3.5× larger Transformer reaches 3.3 %
- ✓ Five small-model measurements fit a Chinchilla-style power law
  with R²=0.995
- ✓ The full R12 fair benchmark reproduces in ~25 minutes on a Mac
  with no CUDA
- ✓ The full ablation set is in the repo, with each finding documented
  in `runs/bench/*_findings.md`

## Open problems

- **Validate the scaling law at 30M+** on better hardware. This would
  turn the 1B forecast from a forecast into a result.
- **Drop synthetic Recall Pressure**, train induction heads from
  natural text only at sufficient scale.
- **chain=3 in-context reasoning** at production-quality accuracy
  (currently 59.9 % alone, lower in fusion).
- **Real-text ICL benchmarks** (HellaSwag / ARC / MMLU subsets at
  small scale).
- **CUDA + Flash Attention 2 baseline reruns** to update wall-clock
  comparisons honestly.

If you reproduce this and find any number wrong by more than 2 %, please
file an issue. We try hard to publish what is, not what could be.
