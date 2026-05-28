import numpy as np
import torch
import torch.nn.functional as F

from echomind.config import default_config
from echomind.data import PackedDataset
from echomind.losses import DFAFeedback, compute_loss, layer_weights
from echomind.model import (
    BlockDiagonalGate,
    CausalFFTMixer,
    EchoMind,
    StructuredFFN,
)
from echomind.utils import pick_device


def small_cfg():
    cfg = default_config()
    cfg.data.vocab_size = 64
    cfg.data.seq_len = 32
    cfg.model.d_model = 64
    cfg.model.n_layers = 4
    cfg.model.n_blocks = 4
    cfg.model.ffn_expansion = 2
    cfg.model.n_kernel_modes = 3
    cfg.model.dropout = 0.0
    cfg.train.batch_size = 4
    return cfg


def test_fft_mixer_shapes():
    m = CausalFFTMixer(d_model=32, max_seq_len=16, n_modes=3)
    x = torch.randn(2, 16, 32)
    assert m(x).shape == x.shape


def test_fft_mixer_is_causal():
    torch.manual_seed(0)
    m = CausalFFTMixer(d_model=16, max_seq_len=12, n_modes=3).eval()
    x = torch.randn(1, 12, 16)
    y_a = m(x)
    x_mut = x.clone()
    x_mut[0, 11] += 1.0
    y_b = m(x_mut)
    assert (y_a[0, :11] - y_b[0, :11]).abs().max().item() < 1e-5
    assert (y_a[0, 11] - y_b[0, 11]).abs().max().item() > 1e-5


def test_block_diagonal_gate_shape():
    g = BlockDiagonalGate(d_model=32, n_blocks=4)
    x = torch.randn(2, 5, 32)
    assert g(x).shape == x.shape


def test_structured_ffn():
    f = StructuredFFN(d_model=32, n_blocks=4, expansion=2)
    x = torch.randn(3, 5, 32, requires_grad=True)
    y = f(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0


def test_full_model_shapes():
    cfg = small_cfg()
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    out = m(idx, layer_local=True)
    assert len(out.layer_logits) == cfg.model.n_layers
    for log in out.layer_logits:
        assert log.shape == (cfg.train.batch_size, cfg.data.seq_len, cfg.data.vocab_size)


def test_layer_local_blocks_cross_layer_gradient():
    torch.manual_seed(0)
    cfg = small_cfg()
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    target = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    out = m(idx, layer_local=True)
    top_logits = out.layer_logits[-1]
    loss = F.cross_entropy(top_logits.reshape(-1, top_logits.size(-1)), target.reshape(-1))
    m.zero_grad(set_to_none=True)
    loss.backward()
    for p in m.layers[0].parameters():
        assert p.grad is None or p.grad.abs().sum().item() == 0.0
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in m.layers[-1].parameters()
    )
    assert has_grad


def test_layer_local_disabled_backprop_through_all_layers():
    torch.manual_seed(0)
    cfg = small_cfg()
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    target = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    out = m(idx, layer_local=False)
    loss = F.cross_entropy(
        out.layer_logits[-1].reshape(-1, out.layer_logits[-1].size(-1)),
        target.reshape(-1),
    )
    m.zero_grad(set_to_none=True)
    loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in m.layers[0].parameters()
    )
    assert has_grad


def test_loss_decreases_on_overfit():
    torch.manual_seed(0)
    cfg = small_cfg()
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    target = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    nlls = []
    for _ in range(40):
        out = m(idx, layer_local=True)
        bd = compute_loss(out, target, cfg, m.tok_emb.weight, None)
        opt.zero_grad()
        bd.total.backward()
        opt.step()
        nlls.append(bd.primary_nll)
    assert nlls[-1] < 0.7 * nlls[0]


def test_dfa_does_not_diverge():
    torch.manual_seed(0)
    cfg = small_cfg()
    cfg.train.use_dfa = True
    cfg.train.dfa_weight = 0.5
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    dfa = DFAFeedback(cfg.model.n_layers, cfg.model.d_model, torch.device("cpu"), seed=0)
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    target = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    nlls = []
    for step in range(60):
        out = m(idx, layer_local=True)
        bd = compute_loss(out, target, cfg, m.tok_emb.weight, dfa)
        opt.zero_grad()
        bd.total.backward()
        opt.step()
        nlls.append(bd.primary_nll)
        assert bd.total.item() < 100.0
    assert nlls[-1] < 0.8 * nlls[0]


def test_ablate_no_fft():
    cfg = small_cfg()
    cfg.ablate = "no_fft"
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len, ablate="no_fft")
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    out = m(idx, layer_local=True)
    assert out.final_logits.shape == (cfg.train.batch_size, cfg.data.seq_len, cfg.data.vocab_size)


def test_ablate_no_structured():
    cfg = small_cfg()
    cfg.ablate = "no_structured"
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len, ablate="no_structured")
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    out = m(idx, layer_local=True)
    assert out.final_logits.shape == (cfg.train.batch_size, cfg.data.seq_len, cfg.data.vocab_size)


def test_layer_weights_ramp():
    assert layer_weights(4, "linear") == [0.25, 0.5, 0.75, 1.0]
    assert layer_weights(3, "flat") == [1.0, 1.0, 1.0]


def test_random_batch_token_ids_within_vocab():
    vocab = 1000
    tokens = np.random.RandomState(0).randint(0, vocab, size=20_000, dtype=np.int32)
    ds = PackedDataset(tokens, seq_len=64)
    rng = np.random.default_rng(42)
    for _ in range(20):
        b = ds.random_batch(8, rng)
        assert b.dtype == torch.int64
        assert b.min().item() >= 0 and b.max().item() < vocab


def test_random_batch_survives_to_device():
    device = pick_device()
    vocab = 8192
    tokens = np.random.RandomState(0).randint(0, vocab, size=200_000, dtype=np.int32)
    ds = PackedDataset(tokens, seq_len=128)
    rng = np.random.default_rng(0)
    held = []
    for _ in range(5):
        held.append(ds.random_batch(8, rng).to(device))
    for b in held:
        assert 0 <= int(b.min().item()) and int(b.max().item()) < vocab


def test_full_model_top_logit_does_not_depend_on_future():
    torch.manual_seed(0)
    cfg = small_cfg()
    cfg.model.dropout = 0.0
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len).eval()
    T = cfg.data.seq_len
    x = torch.randint(0, cfg.data.vocab_size, (1, T))
    with torch.no_grad():
        y_a = m(x, layer_local=False).final_logits
    x_mut = x.clone()
    x_mut[0, T - 1] = (x[0, T - 1] + 1) % cfg.data.vocab_size
    with torch.no_grad():
        y_b = m(x_mut, layer_local=False).final_logits
    diff_pre = (y_a[0, : T - 1] - y_b[0, : T - 1]).abs().max().item()
    diff_last = (y_a[0, T - 1] - y_b[0, T - 1]).abs().max().item()
    assert diff_pre < 1e-4
    assert diff_last > 1e-5


# ---------------------------------------------------------------------------
# New mixers (Hyena + attention) and per-layer mixer pattern
# ---------------------------------------------------------------------------

from echomind.model import (
    CausalAttentionMixer,
    HyenaMixer,
    parse_mixer_pattern,
)
from echomind.mqar import MQARConfig, MQARDataset, mqar_accuracy, mqar_loss


def test_hyena_mixer_shape_and_grad():
    m = HyenaMixer(d_model=32, max_seq_len=24, order=2, filter_hidden=16, n_emb=8)
    x = torch.randn(2, 24, 32, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0


def test_hyena_mixer_is_causal():
    torch.manual_seed(0)
    m = HyenaMixer(d_model=16, max_seq_len=12, order=2,
                   filter_hidden=16, n_emb=4, dropout=0.0).eval()
    x = torch.randn(1, 12, 16)
    y_a = m(x)
    x_mut = x.clone()
    x_mut[0, 11] += 1.0
    y_b = m(x_mut)
    assert (y_a[0, :11] - y_b[0, :11]).abs().max().item() < 1e-4
    assert (y_a[0, 11] - y_b[0, 11]).abs().max().item() > 1e-5


def test_attention_mixer_shape_and_causal():
    torch.manual_seed(0)
    m = CausalAttentionMixer(d_model=32, n_heads=4, dropout=0.0).eval()
    x = torch.randn(1, 12, 32)
    y_a = m(x)
    assert y_a.shape == x.shape
    x_mut = x.clone()
    x_mut[0, 11] += 1.0
    y_b = m(x_mut)
    assert (y_a[0, :11] - y_b[0, :11]).abs().max().item() < 1e-5
    assert (y_a[0, 11] - y_b[0, 11]).abs().max().item() > 1e-5


def test_parse_mixer_pattern():
    assert parse_mixer_pattern(None, 4, "fft") == ["fft"] * 4
    assert parse_mixer_pattern("", 4, "fft") == ["fft"] * 4
    assert parse_mixer_pattern("fft,attn", 4, "fft") == ["fft", "attn", "fft", "attn"]
    assert parse_mixer_pattern("F,A,F,F", 4, "fft") == ["fft", "attn", "fft", "fft"]


def test_hybrid_model_forward_and_grad():
    cfg = small_cfg()
    cfg.model.mixer_pattern = "fft,attn"  # alternating
    cfg.model.attention_n_heads = 4
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    assert m.mixer_kinds == ["fft", "attn", "fft", "attn"]
    idx = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    target = torch.randint(0, cfg.data.vocab_size, (cfg.train.batch_size, cfg.data.seq_len))
    out = m(idx, layer_local=False)
    loss = F.cross_entropy(
        out.final_logits.reshape(-1, cfg.data.vocab_size), target.reshape(-1)
    )
    m.zero_grad(set_to_none=True)
    loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in m.layers[1].mixer.parameters()  # attention layer
    )
    assert has_grad


def test_hybrid_model_top_logit_does_not_depend_on_future():
    """End-to-end causality with attention layers in the stack."""
    torch.manual_seed(0)
    cfg = small_cfg()
    cfg.model.dropout = 0.0
    cfg.model.mixer_pattern = "fft,attn,fft,attn"
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len).eval()
    T = cfg.data.seq_len
    x = torch.randint(0, cfg.data.vocab_size, (1, T))
    with torch.no_grad():
        y_a = m(x, layer_local=False).final_logits
    x_mut = x.clone()
    x_mut[0, T - 1] = (x[0, T - 1] + 1) % cfg.data.vocab_size
    with torch.no_grad():
        y_b = m(x_mut, layer_local=False).final_logits
    diff_pre = (y_a[0, : T - 1] - y_b[0, : T - 1]).abs().max().item()
    diff_last = (y_a[0, T - 1] - y_b[0, T - 1]).abs().max().item()
    assert diff_pre < 1e-4
    assert diff_last > 1e-5


# ---------------------------------------------------------------------------
# MQAR diagnostic
# ---------------------------------------------------------------------------

def test_mqar_dataset_shapes_and_targets():
    cfg = MQARConfig(vocab_size=64, num_kv_pairs=4, num_queries=4)
    ds = MQARDataset(cfg)
    rng = np.random.default_rng(0)
    idx, tgt = ds.sample_batch(8, rng)
    T_minus_1 = cfg.seq_len - 1
    assert idx.shape == (8, T_minus_1)
    assert tgt.shape == (8, T_minus_1)
    # exactly num_queries scored positions per row
    assert (tgt != -100).sum().item() == 8 * cfg.num_queries
    # scored values are valid token ids
    scored = tgt[tgt != -100]
    assert int(scored.min().item()) >= 0
    assert int(scored.max().item()) < cfg.vocab_size


def test_mqar_attention_solves_it():
    """Sanity: a tiny TransformerBaseline can solve a TRIVIAL MQAR
    (1 kv pair, 1 query — just associative copy). This only confirms our
    plumbing (sample_batch / mqar_loss / mqar_accuracy) is wired right.
    The actual recall comparison vs FFT/Hyena lives in scripts/mqar_bench.py
    where we can afford a real training budget."""
    from echomind.baseline import TransformerBaseline, TransformerBaselineConfig

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cfg = MQARConfig(vocab_size=32, num_kv_pairs=2, num_queries=2)
    ds = MQARDataset(cfg)
    bcfg = TransformerBaselineConfig(d_model=64, n_layers=2, n_heads=4,
                                     d_ff_mult=2, dropout=0.0)
    model = TransformerBaseline(bcfg, vocab_size=cfg.vocab_size,
                                max_seq_len=cfg.seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(800):
        idx, tgt = ds.sample_batch(32, rng)
        loss = mqar_loss(model, idx, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    acc = mqar_accuracy(model, ds, batch_size=32, n_batches=4,
                        device=torch.device("cpu"),
                        rng=np.random.default_rng(123))
    assert acc > 0.5, f"Transformer should clear trivial MQAR; got acc={acc:.3f}"


def test_attention_mixer_sliding_window_causality():
    """Sliding-window mode: position t only depends on positions
    [t - window + 1, t]. Mutating positions outside that range must NOT
    change the output at t."""
    torch.manual_seed(0)
    T = 16
    W = 4
    m = CausalAttentionMixer(d_model=16, n_heads=4, window=W, dropout=0.0).eval()
    x = torch.randn(1, T, 16)
    y_a = m(x)
    # mutate position 5; window=4 means positions 5,6,7,8 see it (j > i-W and j<=i).
    # Position 9 has window [6,7,8,9] -> 5 is OUT of window; output at 9 must be unchanged.
    x_mut = x.clone()
    x_mut[0, 5] += 1.0
    y_b = m(x_mut)
    diff_within = (y_a[0, 5:9] - y_b[0, 5:9]).abs().max().item()
    diff_outside = (y_a[0, 9:] - y_b[0, 9:]).abs().max().item()
    diff_before = (y_a[0, :5] - y_b[0, :5]).abs().max().item()
    assert diff_before < 1e-5, f"window violated past->present: {diff_before}"
    assert diff_within > 1e-5, f"window too narrow inside: {diff_within}"
    assert diff_outside < 1e-5, f"window leaked beyond {W} steps: {diff_outside}"


def test_attention_mixer_window_zero_equals_full_causal():
    """window=0 must be exactly equivalent to standard causal attention."""
    torch.manual_seed(0)
    T = 12
    m_full = CausalAttentionMixer(d_model=16, n_heads=4, window=0, dropout=0.0).eval()
    m_win = CausalAttentionMixer(d_model=16, n_heads=4, window=T, dropout=0.0).eval()
    # copy weights so the two paths only differ in masking
    m_win.qkv.weight.data.copy_(m_full.qkv.weight.data)
    m_win.proj.weight.data.copy_(m_full.proj.weight.data)
    x = torch.randn(2, T, 16)
    y_full = m_full(x)
    y_win = m_win(x)
    assert (y_full - y_win).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# Induction-head diagnostic
# ---------------------------------------------------------------------------

from echomind.induction import _find_induction_positions, induction_score


def test_find_induction_positions_basic():
    # Sequence: A B C A B X      indices: 0 1 2 3 4 5
    # Induction position is i=4: token A appeared at j=0; target = seq[j+1] = B
    # Position i=3 should NOT score: A only seen at j=0, j+1=1 < i=3 OK -> WAIT
    #   yes it does: A at i=3, prior occurrence j=0, j+1=1<3 -> include, target=B
    # Position i=5: token X never seen before -> skip
    seq = np.array([10, 20, 30, 10, 20, 99])
    idx, tgt = _find_induction_positions(seq)
    # i=3: target = seq[1] = 20
    # i=4: token 20 first at j=1, j+1=2<4 -> include, target=seq[2]=30
    # NB: i=4's PRIOR occurrence is j=1 (most recent); 20 only ever at j=1.
    assert list(idx) == [3, 4]
    assert list(tgt) == [20, 30]


def test_find_induction_positions_uses_most_recent():
    # If a token recurs multiple times, we use the MOST RECENT prior j.
    seq = np.array([5, 0, 5, 1, 5, 9])
    idx, tgt = _find_induction_positions(seq)
    # i=2: 5 prev at j=0, j+1=1<2 -> include, target=seq[1]=0
    # i=4: 5 prev at j=2 (most recent), j+1=3<4 -> include, target=seq[3]=1
    # i=5: 9 unseen -> skip
    assert list(idx) == [2, 4]
    assert list(tgt) == [0, 1]


def test_find_induction_positions_skips_immediate_repeats():
    # i where the only prior occurrence is at j=i-1 should be skipped
    # because j+1 == i means we'd predict the token itself.
    seq = np.array([7, 7, 7])
    idx, tgt = _find_induction_positions(seq)
    # i=1: 7 prev at j=0, j+1=1 NOT < 1 -> skip
    # i=2: 7 prev at j=1 (most recent), j+1=2 NOT < 2 -> skip
    assert list(idx) == []


def test_induction_score_smoke():
    """End-to-end smoke: compute induction_score on a tiny model + dataset.
    The number itself doesn't matter; we only check it runs and returns
    a sane shape/range."""
    cfg = small_cfg()
    cfg.model.dropout = 0.0
    m = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len).eval()
    rng = np.random.RandomState(0)
    tokens = rng.randint(0, cfg.data.vocab_size, size=20_000, dtype=np.int32)
    ds = PackedDataset(tokens, seq_len=cfg.data.seq_len)
    res = induction_score(m, ds, batch_size=4, device=torch.device("cpu"),
                          max_windows=8)
    assert 0.0 <= res.induction_top1 <= 1.0
    assert res.induction_logp <= 0.0  # log probs are non-positive
    assert res.n_induction_positions > 0


# ---------------------------------------------------------------------------
# Recall-pressure auxiliary loss + ICL battery
# ---------------------------------------------------------------------------

from echomind.recall_loss import RecallPressureConfig, RecallPressureLoss
from echomind.icl_eval import (ICLConfig, evaluate_icl,
                               _build_copy_batch, _build_kv_batch)


def test_recall_pressure_loss_runs_and_propagates_grad():
    """Auxiliary loss must (a) compute a finite scalar, (b) flow gradient
    back to model parameters."""
    torch.manual_seed(0)
    cfg = small_cfg()
    model = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    rcfg = RecallPressureConfig(weight=0.1, batch_size=2,
                                num_kv_pairs=2, num_queries=2,
                                randomize_difficulty=False)
    loss_fn = RecallPressureLoss(rcfg, vocab_size=cfg.data.vocab_size,
                                 max_seq_len=cfg.data.seq_len)
    loss, info = loss_fn.step(model, step=0, device=torch.device("cpu"))
    assert torch.isfinite(loss)
    assert info["recall_loss"] >= 0
    assert 0.0 <= info["recall_acc"] <= 1.0
    model.zero_grad(set_to_none=True)
    loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.tok_emb.parameters()
    )
    assert has_grad


def test_recall_pressure_difficulty_curriculum():
    """When randomize_difficulty=True, kv count varies with step."""
    cfg = small_cfg()
    rcfg = RecallPressureConfig(weight=0.1, batch_size=1,
                                num_kv_pairs=4, num_queries=2,
                                randomize_difficulty=True)
    loss_fn = RecallPressureLoss(rcfg, vocab_size=cfg.data.vocab_size,
                                 max_seq_len=cfg.data.seq_len)
    kvs = set()
    model = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    for step in range(8):
        _, info = loss_fn.step(model, step=step, device=torch.device("cpu"))
        kvs.add(info["recall_kv"])
    # we should hit at least 2 distinct difficulties
    assert len(kvs) >= 2


def test_build_copy_batch_layout():
    rng = np.random.default_rng(0)
    seqs, span = _build_copy_batch(batch_size=2, copy_len=5,
                                   vocab_size=64, sep_token=1, rng=rng)
    L = 5
    assert seqs.shape == (2, 2 * L + 1)
    assert (seqs[:, L] == 1).all()  # SEP at middle
    assert (seqs[:, :L] == seqs[:, L + 1:]).all()  # second copy == first
    # SEP token must not appear inside the copy spans
    assert (seqs[:, :L] != 1).all()
    assert tuple(span) == (L, 2 * L)


def test_build_kv_batch_layout():
    rng = np.random.default_rng(0)
    seqs, ans = _build_kv_batch(batch_size=4, num_pairs=4, num_queries=4,
                                vocab_size=64, rng=rng)
    T = 2 * (4 + 4)
    assert seqs.shape == (4, T)
    assert ans.tolist() == [9, 11, 13, 15]
    # answers in seqs must equal value of the matching key in prefix
    for b in range(4):
        keys = seqs[b, 0:8:2]
        values = seqs[b, 1:8:2]
        for q_pos in range(8, T, 2):
            qk = seqs[b, q_pos]
            qv = seqs[b, q_pos + 1]
            # qk must match one of the keys; qv must equal the matching value
            matches = np.where(keys == qk)[0]
            assert matches.size == 1
            assert qv == values[matches[0]]


def test_evaluate_icl_runs_on_small_model():
    """Smoke test: evaluate_icl runs on a tiny EchoMind and returns
    in-range numbers for every task."""
    torch.manual_seed(0)
    cfg = small_cfg()
    cfg.data.vocab_size = 64
    cfg.data.seq_len = 80   # enough for kv_pairs=8 multi_query layout (64)
    model = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len).eval()
    icl_cfg = ICLConfig(n_batches=2, batch_size=4,
                        copy_len=8,            # seq_len 17
                        kv_pairs=4, kv_queries=4,           # seq_len 16
                        multi_query_pairs=8, multi_query_queries=8,  # seq_len 32
                        shuffled_kv_pairs=4, shuffled_kv_queries=4)  # seq_len 16
    res = evaluate_icl(model, vocab_size=cfg.data.vocab_size,
                       max_seq_len=cfg.data.seq_len,
                       device=torch.device("cpu"), cfg=icl_cfg)
    for tag in ["copy", "kv", "multi_query", "shuffled_kv"]:
        acc = getattr(res, tag + "_acc")
        n = getattr(res, tag + "_n")
        assert n > 0, f"{tag} returned no scored positions"
        assert 0.0 <= acc <= 1.0


def test_indirect_batch_chain_resolution():
    """Indirect chain-of-lookup V2: values may be keys (linkers) or
    upper-half tokens (terminals). Walking chain_len hops from any
    query key must land on the answer token, and the answer must come
    from the upper-half value namespace."""
    from echomind.icl_eval import _build_indirect_batch
    rng = np.random.default_rng(0)
    N, Q = 6, 3
    vocab = 64
    half = vocab // 2
    seqs, ans_pos = _build_indirect_batch(batch_size=4, num_pairs=N,
                                          num_queries=Q, chain_len=2,
                                          vocab_size=vocab, rng=rng)
    T = 2 * (N + Q)
    assert seqs.shape == (4, T)
    for b in range(4):
        keys = seqs[b, 0:2*N:2]
        values = seqs[b, 1:2*N:2]
        # All keys must be unique and from lower half
        assert len(set(keys.tolist())) == N
        assert (keys < half).all()
        # Build the kv map and verify the chain for every query
        kv_map = {int(k): int(v) for k, v in zip(keys, values)}
        for q_pos in range(2*N, T, 2):
            qk = int(seqs[b, q_pos])
            qa = int(seqs[b, q_pos + 1])
            # answer must be in upper half (value namespace)
            assert qa >= half, f"answer {qa} should be a terminal value (>= {half})"
            # walk chain_len hops; final hop must dereference a terminal
            cur = qk
            for hop in range(2):
                cur = kv_map[cur]
            assert cur == qa, f"chain failed at b={b} qk={qk}: walked to {cur}, expected {qa}"


def test_indirect_batch_chain1_is_direct_lookup():
    """chain=1 should be exactly direct MQAR with separated namespaces."""
    from echomind.icl_eval import _build_indirect_batch
    rng = np.random.default_rng(0)
    N, Q = 4, 4
    vocab = 64
    half = vocab // 2
    seqs, ans_pos = _build_indirect_batch(batch_size=2, num_pairs=N,
                                          num_queries=Q, chain_len=1,
                                          vocab_size=vocab, rng=rng)
    for b in range(2):
        keys = seqs[b, 0:2*N:2]
        values = seqs[b, 1:2*N:2]
        # All values upper-half (terminals only at chain=1)
        assert (values >= half).all()
        kv_map = {int(k): int(v) for k, v in zip(keys, values)}
        for q_pos in range(2*N, 2*N + 2*Q, 2):
            qk = int(seqs[b, q_pos])
            qa = int(seqs[b, q_pos + 1])
            assert kv_map[qk] == qa


def test_kv_sweep_runs_in_evaluate_icl():
    cfg = small_cfg()
    cfg.data.vocab_size = 128
    cfg.data.seq_len = 80
    model = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len).eval()
    # sweep[2] = (16, 16) -> seq_len 64, fits inside 80
    icl_cfg = ICLConfig(n_batches=1, batch_size=2, copy_len=4,
                        kv_pairs=4, kv_queries=4,
                        multi_query_pairs=4, multi_query_queries=4,
                        shuffled_kv_pairs=4, shuffled_kv_queries=4,
                        kv_sweep=((4, 4), (8, 8), (16, 16)),
                        indirect_pairs=4, indirect_queries=2,
                        indirect_chain_len=2)
    res = evaluate_icl(model, vocab_size=cfg.data.vocab_size,
                       max_seq_len=cfg.data.seq_len,
                       device=torch.device("cpu"), cfg=icl_cfg)
    assert len(res.kv_sweep) == 3
    assert res.kv_sweep[-1]["n"] > 0
    # Indirect ran
    assert res.indirect_n > 0


def test_recall_pressure_chain_lens_sampling():
    """When indirect_chain_lens is non-empty, each step samples a chain
    length from that set. Over several steps we should see at least 2
    distinct chain lengths used."""
    cfg = small_cfg()
    cfg.data.vocab_size = 256
    cfg.data.seq_len = 80
    rcfg = RecallPressureConfig(
        weight=0.1, batch_size=2,
        num_kv_pairs=4, num_queries=2,
        randomize_difficulty=False,
        indirect_frac=1.0,
        indirect_chain_lens=(1, 2, 3),
        indirect_num_kv_pairs=4,
        indirect_num_queries=2,
    )
    loss_fn = RecallPressureLoss(rcfg, vocab_size=cfg.data.vocab_size,
                                 max_seq_len=cfg.data.seq_len)
    model = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    seen = set()
    for step in range(12):
        _, info = loss_fn.step(model, step=step, device=torch.device("cpu"))
        if info["recall_indirect"]:
            seen.add(info["recall_chain"])
    assert len(seen) >= 2
    assert seen.issubset({1, 2, 3})


def test_mqar_split_namespace():
    """split_namespace draws keys from lower half, values from upper half."""
    cfg = MQARConfig(vocab_size=64, num_kv_pairs=4, num_queries=4,
                     split_namespace=True)
    ds = MQARDataset(cfg)
    rng = np.random.default_rng(0)
    idx, tgt = ds.sample_batch(8, rng)
    full = idx.cpu().numpy()  # idx is (B, T-1) here
    # Reconstruct one full sequence by appending the last target value
    # ... easier: directly inspect prefix in idx
    half = 32
    for b in range(8):
        prefix_keys = full[b, 0:8:2]
        prefix_values = full[b, 1:8:2]
        assert (prefix_keys < half).all(), f"keys not in lower half: {prefix_keys}"
        assert (prefix_values >= half).all(), f"values not in upper half: {prefix_values}"


def test_build_kv_batch_split_namespace():
    """_build_kv_batch with split_namespace=True respects the partition."""
    from echomind.icl_eval import _build_kv_batch
    rng = np.random.default_rng(0)
    seqs, ans = _build_kv_batch(batch_size=4, num_pairs=4, num_queries=4,
                                vocab_size=64, rng=rng,
                                split_namespace=True)
    half = 32
    for b in range(4):
        keys = seqs[b, 0:8:2]
        values = seqs[b, 1:8:2]
        assert (keys < half).all()
        assert (values >= half).all()
        # Answers must be values (same upper-half partition)
        assert (seqs[b, ans] >= half).all()


def test_recall_pressure_split_namespace_direct_path():
    """When RP is set to split_namespace, the direct-path MQAR samples
    have keys < half and values >= half."""
    cfg = small_cfg()
    cfg.data.vocab_size = 64
    cfg.data.seq_len = 32
    rcfg = RecallPressureConfig(
        weight=0.1, batch_size=4,
        num_kv_pairs=4, num_queries=4,
        randomize_difficulty=False,
        split_namespace=True,
        indirect_frac=0.0,  # force direct path
    )
    loss_fn = RecallPressureLoss(rcfg, vocab_size=cfg.data.vocab_size,
                                 max_seq_len=cfg.data.seq_len)
    model = EchoMind(cfg.model, cfg.data.vocab_size, cfg.data.seq_len)
    # Step once and inspect the sequence the data path generated by
    # asking the underlying dataset directly.
    ds = loss_fn._build_dataset(step=0)
    rng = np.random.default_rng(0)
    idx, tgt = ds.sample_batch(2, rng)
    half = 32
    full = idx.cpu().numpy()
    for b in range(2):
        prefix_keys = full[b, 0:8:2]
        prefix_values = full[b, 1:8:2]
        assert (prefix_keys < half).all()
        assert (prefix_values >= half).all()
