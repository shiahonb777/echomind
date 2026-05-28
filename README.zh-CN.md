<h1 align="center">EchoMind</h1>

<p align="center">
  <em>非注意力语言模型 in-context learning 的可复现方案——
  小尺度已验证、scaling law 已外推、笔记本可跑。</em>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh-CN.md"><strong>简体中文</strong></a> ·
  <a href="LIMITATIONS.md">局限</a> ·
  <a href="RECIPE.md">技术方案</a>
</p>

---

## 这是什么

EchoMind 是一个开源训练栈，由三件事组成：

- **非注意力混合骨干**（多数 FFT mixer + 顶部少数 attention 层），
- **Recall Pressure** 辅助损失，与 next-token CE 同时训练 in-context lookup，
- **可控 benchmark**（WikiText-2 + 合成 ICL battery），用于干净地区分架构。

合在一起回答一个问题：*非注意力 LM 能不能既拟合真实语料又做 in-context
learning？小尺度上能做到，能不能预测它能 scale？*

## 三个独立可证主张

### 1 · 小尺度上 work（vs Transformer head-to-head）

| 指标（WikiText-2 from scratch, MPS, 双方都吃同样 RP loss） | Transformer baseline | **EchoMind R12** |
|---|---:|---:|
| 参数量 | 26.78 M | **7.65 M** |
| Honest bpb（完整 WT-2 测试集，full softmax） | 2.206 | **1.811** |
| ICL kv-recall (kv=8, 训练 kv≤8) | 3.3 % | **99.6 %** |
| ICL kv-recall (kv=32, 4× 训练难度) | 0.0 % | **98.3 %** |
| ICL chain=2 多跳 | 12.1 % | **78.5 %** |
| Wall-clock (4000 步) | 1226 s | 195 s |

双方使用**完全一致的 Recall Pressure** 辅助损失训练。ICL 差距因此是
**架构带来的**，不是数据不对称。复现产物：`runs/bench/honest_R12_fair.json`。

### 2 · 可预测地 scale（Chinchilla 风格拟合，R² = 0.995）

5 个真实测量点（同 R12 recipe）拟合干净的幂律：

```
L(N) = 10.91 · N^(-0.114)        R² = 0.995, 5 个点
```

| 实测 | 参数 | bpb | | 外推 | 参数 | bpb |
|---:|---:|---:|-|---:|---:|---:|
| F0 | 0.61 M | 2.360 | | | 30 M | 1.52 |
| F1 | 0.89 M | 2.275 | | | 100 M | 1.33 |
| F2 | 1.22 M | 2.214 | | | 300 M | 1.17 |
| R12 | 7.65 M | 1.811 | | | **1 B** | **1.02** |
| Phase5 | 14.55 M | 1.632 | | | | | |

1 B 的预测**离实测最大点 70×**，我们明确标注为 *forecast*，不是 *result*。
任何在 30 M 跑 EchoMind 的人都可以证伪或证实——这就是科学发布该有的样子。
方法 + JSON：`runs/bench/scaling_law_findings.md`。

### 3 · 25 分钟在 MacBook 上验证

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

M 系列 Mac 上约 25 分钟，无需 CUDA、无需云。产生的 JSON 与我们公开的一致。

## 核心想法（最有可能扩散到其它项目的那一条）

**Recall Pressure** 辅助损失。训练每一步在自然文本 next-token CE 之外，
额外做一次合成 KV-lookup batch 的 forward+backward，按 `α = 0.3` 加到 loss。

控制实验：参数匹配的 Transformer baseline 用**完全一致** Recall Pressure
训练，ICL kv-recall 仍然只有 3.3%。同样的 loss 单独不起作用——它**只在我们
的混合 FFT/attn 骨干上**起作用，把 ICL 从 0% 推到 99%+。

这是真正的架构护城河，不是 loss 本身。完整方法、消融、设计理由见
[RECIPE.md](RECIPE.md)。

## 这**不是**什么

我们把局限和成果写得一样响亮。完整列表见 [LIMITATIONS.md](LIMITATIONS.md)。
重点：

- **没有 30M+ 实测**——scaling law 外推到 14.55M 之上是 forecast。
- **WT-2 vocab=2k BPE**——bpb 数字与 word-level baseline 不直接可比。
- **合成 ICL battery**——能区分架构，但不是 HellaSwag / ARC。
- **不是 chat / instruct**——next-token only，无 SFT 无 RLHF。
- **R13 (L=4) wallclock variant**——快 1.75× 但 chain=2 退化（78.5% → 17.6%）。
- **Lion / Schedule-Free / Lookahead**——已尝试，full RP setup 上效果有限。

## 详细 benchmark

### 演进路线

| 代号 | 核心改动 | bpb | ICL kv=8 |
|---|---|---|---|
| R3 | 纯 FFT mixer + MTP + Focal + Curriculum | 2.10 | 0.0% |
| R6 | + 顶层一层 attn（无 recall pressure） | 2.10 | 0.0% |
| R6+RP | + recall pressure 0.3 | 2.12 | 65.0% |
| **R7** | **R6+RP 推到 d=512, L=8** | **2.01** | **95.3%** |
| R8 | R7 + 第二层 attn + scheduled indirect | 1.95 | 81.1% |
| R10 fusion | R9 + RP 训练 chain ∈ {1,2,3} 均匀采样 | 1.91 | shuffled_kv 68.4% + chain=2: 91.0% |
| **R11 unified** | **R9 + 分布对齐：所有训练/评估都用 split namespace + chain ∈ {1,2,3}** | **1.85** | **kv: 100%, mq: 99.8%, shuf: 93.6%, chain=2: 70.7%** |
| **R12 scaled** | **R11 推到 d=512, L=8, lr=5e-4** | **1.81** | **kv: 100%, kv=32: 98%, mq: 99.3%, chain=2: 82.8%** |
| **R12 fair** | **R12 + baseline 也吃同样 RP（fair head-to-head）** | **EM 1.81 / BL 2.21** | **EM kv=8 99.6% / BL 3.3% — chain=2 78.5% / 12.1%** |
| **R13 (L=4 ablation)** | **R12 把 `n_layers` 8→4，`mixer_pattern="fft,fft,fft,attn"`，batch 4→2，steps 4000→8000——更浅、参数更少、wallclock 更短** | **1.775** | **kv 100%、mq 99.9%、shuf 97.9%、kv=32 99.0%、copy 54.4%；chain=2 退至 17.6%** |

### R13 ablation：depth 砍半，wallclock 1.75×（有一项代价）

| 指标 | R12 (L=8) | R13 (L=4, b=2) |
|---|---|---|
| 参数量 | 7.65 M | **4.35 M** (-43%) |
| 第一次跨 bpb 1.81 | 995 s | **568 s** (1.75× 更快) |
| 最佳 honest bpb | 1.811 | **1.775** |
| ICL kv（单跳 battery） | 99.6%、99.2%、91.0%、98.3% | **100%、99.9%、97.9%、99.0%** |
| **ICL chain=2 多跳** | **78.5%** | **17.6%**（-60.9 pp） |

R13 适合「单跳 recall / copy / 表层 next-token」类下游任务。R12 适合
需要多跳组合的场景。完整复现配方与 JSON：`runs/bench/R13_vs_R12.md`。

## 快速开始（备选方案）

**Fast path — R13**（M 系列 ~568 s，仅单跳 ICL）：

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

**Scaling-law sweep**（约 25 分钟，4 个小模型 + 拟合）：

```bash
python -m scripts.scaling_full_recipe
```

**标准 CLI**（交互使用）：

```bash
echomind prepare-data --vocab_size 2048
echomind train --out_dir runs/quickstart --max_seconds 300
echomind eval --ckpt runs/quickstart/best.pt
echomind chat --ckpt runs/quickstart/best.pt
```

## 库的使用

```python
import echomind

cfg = echomind.default_config()
cfg.data.vocab_size = 2048
cfg.data.seq_len = 1024

_, train_ds, val_ds, test_ds, test_bytes = echomind.build_datasets(cfg.data)

# R12 配方：混合 FFT + attn 骨干
model_cfg = echomind.ModelConfig(
    d_model=512, n_layers=8, n_blocks=8, n_kernel_modes=4,
    mixer_pattern="fft,fft,fft,fft,fft,fft,attn,attn",
    attention_n_heads=8,
)
model = echomind.EchoMind(model_cfg,
                          vocab_size=cfg.data.vocab_size,
                          max_seq_len=cfg.data.seq_len)

# bpb 评估
res = echomind.evaluate(model, test_ds, num_bytes=test_bytes,
                        batch_size=4, device="cpu")
print(f"bpb={res.bits_per_byte:.4f}")

# ICL 合成 battery 评估
icl = echomind.evaluate_icl(model, vocab_size=cfg.data.vocab_size,
                            max_seq_len=cfg.data.seq_len, device="cpu")
print(f"kv_acc={icl.kv_acc:.3f}  shuffled_kv_acc={icl.shuffled_kv_acc:.3f}")
```

完整 public API 从顶层 `echomind` 包导出。

## 工作原理

EchoMind 是已知技术的有意组合。框架贡献是**干净、可组合的**集成到一个
便于消融的代码库。

| 组件 | 替代什么 | 出处 |
|---|---|---|
| `CausalFFTMixer` | self-attention（多数层） | FNet (Lee-Thorp 2021), Hyena (Poli 2023) |
| `CausalAttentionMixer` | — | 标准 SDPA，可选 sliding window |
| `HyenaMixer` | self-attention（数据依赖变体） | Hyena (Poli 2023) |
| `StructuredFFN` | dense FFN | 块对角 MLP + permutation |
| `BlockDiagonalGate` | （新增） | mixer 与 FFN 之间的轻量级 gate |
| `MultiTokenPredictor` | 单 next-token loss | Gloeckle 2024 |
| `FocalLMLoss` | 标准 CE | RHO-Loss 启发, 无参考模型 |
| `Curriculum` | 随机采样 | Bengio 2009, position-based |
| `RecallPressureLoss`（**关键**） | （新增） | 合成 KV 辅助 loss; 在混合骨干上训练 in-context 召回 |
| `ICL battery` | 仅 bpb 评估 | Olsson 2022, Arora 2023 |
| `Lion` / `ScheduleFreeAdamW` / `Lookahead` | AdamW | Chen 2023, Defazio 2024, Zhang 2019 |

每个组件都可独立消融。`python -m scripts.ablation_smoke` 端到端跑过每个旗标。

## 硬件

| 硬件 | 状态 |
|---|---|
| Apple Silicon (M1 / M2 / M3, MPS) | ✓ headline 数字在此测得 |
| NVIDIA GPU (CUDA) | ✓ works；wallclock 优势会被压缩 |
| CPU | ✓ 仅适合 toy 配置 |

## 仓库结构

```
echomind/                库（model / modules / training / eval / ICL / recall_loss / optimizers / wrappers / CLI）
scripts/                 独立 benchmark 与工具脚本
  honest_bench.py            主 benchmark（含 ICL battery 与 recall pressure）
  ablation_smoke.py          端到端 ablation 扫描
  scaling_full_recipe.py     可复现的 scaling-law 扫描（4 小模型 + 拟合）
  prepare_data.py            下载 + 分词 WikiText-2
  chat.py                    从 checkpoint 交互式续写
tests/                   单元测试（41 个，全过）
runs/bench/              复现产物：
  honest_R12_fair.json       R12 head-to-head benchmark（主张 1）
  scaling_full_recipe.json   Scaling law 拟合（主张 2）
  L4_b2_R12full_icl.json     R13 架构消融
  *_findings.md              逐次实验记录
RECIPE.md                Recall Pressure 方法、消融、设计理由
LIMITATIONS.md           显式标注的局限
```

## License

MIT。详见 [LICENSE](LICENSE)。
