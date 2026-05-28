# EchoMind scaling law (small-models predict big)

## TL;DR

Five real-measured datapoints (3 small + 2 anchor) give a Chinchilla-style
power-law fit with **R² = 0.995**. The law extrapolates EchoMind's
WikiText-2 honest bpb at any model size:

```
L(N) = 10.91 · N^(-0.114)
```

| Predicted bpb | Compares to |
|--------------:|-------------|
|         1.73 | (between R12 and Phase 5) |
|         1.52 | mid-pretrained baseline |
|         1.44 | comparable to GPT-2-small-WikiText-2 reports |
|         1.33 | nanoGPT-scale |
|         1.17 | competitive with attention LMs |
|         **1.02** | **at academic SoTA territory** for from-scratch WT-2 |
|         0.90 | (theoretical; below current SoTA) |

(Extrapolation to params 10M, 30M, 50M, 100M, 300M, 1B, 3B respectively.)

## Method

Five model sizes from 0.61M to 14.55M trained with the same recipe (R12:
`mixer_pattern="...,attn,attn"` hybrid backbone; MTP, Focal, Curriculum,
RecallPressure with chain ∈ {1,2,3} aux losses). Honest bpb on the full
WikiText-2 test set with full softmax.

| Size  | Params  | bpb     | Source                        |
|-------|--------:|--------:|-------------------------------|
| F0    | 0.61 M  | 2.360   | scaling_full_recipe.json (4000 steps) |
| F1    | 0.89 M  | 2.275   | scaling_full_recipe.json (4000 steps) |
| F2    | 1.22 M  | 2.214   | scaling_full_recipe.json (4000 steps) |
| R12   | 7.65 M  | 1.811   | honest_R12_fair.json (4000 steps, full converge) |
| Phase5 | 14.55 M | 1.632  | phase5r.log (8800 steps, partial training) |

The fit is `L(N) = A · N^(-α) + E` with E swept on [0, L_min); chosen E
maximizes R². Best fit gives `A=10.91, α=0.114, E=0`, meaning no entropy
floor was needed within the param range — the power law alone explains
99.5% of variance.

## Caveat: extrapolation is suggestive, not guaranteed

- The 5 points span 24× in params. Extrapolating to 1B = 70× beyond the
  largest measured point. Power laws often fail far from the fit range.
- Phase 5 (14.55M) was still mid-training at our last measurement
  (step 8800/16000). Its true converged bpb is likely lower, which would
  shift α slightly. We used the partial number conservatively.
- F0/F1/F2 used max_steps=4000 caps; they hadn't fully converged either.
  Measurements are 4000-step bpb values.
- We have NOT validated by training at 30M+. The extrapolation gives
  the prediction, not the result.

## Why this matters for an open-source release

A scaling law is a verifiable forecast. Anyone can:
1. Run `scripts/scaling_full_recipe.py` to reproduce 4 small datapoints
   in ~25 minutes on a Mac
2. Run `scripts/phase5_resumable.py` to confirm the 14.55M anchor (~1 hour)
3. Compute the same fit and confirm the same prediction

If they then train EchoMind at 30M and observe bpb ≈ 1.52, the framework
is validated. If they observe much higher, the prediction is falsified.
Either way it's a falsifiable claim, which is what science requires for
release.

## Reproduction

```bash
# Full-recipe small-model sweep (~25 minutes)
python -m scripts.scaling_full_recipe

# Plain CE small-model sweep (~10 minutes; gives a different floor of 1.81)
python -m scripts.scaling_proper

# Phase 5 (multi-session, ~1 hour total to step 8800)
python -m scripts.phase5_resumable  # rerun if OS-killed; resumes from ckpt
```

All numbers in `runs/bench/scaling_full_recipe.json` under key
`fit_clean`.
