from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np
import torch

from .config import DataConfig
from .utils import ensure_dir, setup_logger

logger = setup_logger("echomind.data")


def load_wikitext_splits(cfg: DataConfig) -> Tuple[str, str, str]:
    ensure_dir(cfg.cache_dir)
    cache_files = {
        "train": os.path.join(cfg.cache_dir, "train.txt"),
        "validation": os.path.join(cfg.cache_dir, "val.txt"),
        "test": os.path.join(cfg.cache_dir, "test.txt"),
    }
    if all(os.path.exists(p) for p in cache_files.values()):
        logger.info("loading WikiText-2 from local cache")
        return tuple(open(p, "r", encoding="utf-8").read() for p in cache_files.values())

    logger.info("downloading WikiText-2 via HuggingFace datasets")
    from datasets import load_dataset
    ds = load_dataset(cfg.dataset_name, cfg.dataset_subset, cache_dir=cfg.cache_dir)
    out = []
    for split, path in cache_files.items():
        text = "\n".join(s for s in ds[split]["text"] if s.strip())
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        out.append(text)
    return tuple(out)


def train_or_load_tokenizer(cfg: DataConfig, train_text: str):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    # Auto-derive a per-vocab path so multiple vocab sizes can coexist.
    base_path = cfg.tokenizer_path
    if base_path.endswith(".json") and f"_{cfg.vocab_size}.json" not in base_path:
        base_path = base_path.replace(".json", f"_{cfg.vocab_size}.json")

    if os.path.exists(base_path):
        logger.info(f"loading tokenizer from {base_path}")
        return Tokenizer.from_file(base_path)

    logger.info(f"training BPE-{cfg.vocab_size} tokenizer")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([train_text], trainer=trainer)
    ensure_dir(os.path.dirname(base_path))
    tok.save(base_path)
    return tok


def encode_to_ids(tokenizer, text: str) -> np.ndarray:
    enc = tokenizer.encode(text)
    return np.asarray(enc.ids, dtype=np.int32)


@dataclass
class PackedDataset:
    tokens: np.ndarray
    seq_len: int

    def __post_init__(self):
        assert self.tokens.ndim == 1
        self.window = self.seq_len + 1
        if len(self.tokens) <= self.window:
            raise ValueError(f"corpus too small: {len(self.tokens)} tokens, need > {self.window}")

    def random_batch(self, batch_size: int, rng: np.random.Generator) -> torch.Tensor:
        max_start = len(self.tokens) - self.window
        starts = rng.integers(0, max_start, size=batch_size)
        out = np.empty((batch_size, self.window), dtype=np.int64)
        for i, s in enumerate(starts):
            out[i] = self.tokens[s : s + self.window]
        return torch.from_numpy(out)

    def sequential_batches(self, batch_size: int) -> Iterator[torch.Tensor]:
        n = len(self.tokens)
        step = self.seq_len
        starts: List[int] = list(range(0, n - self.seq_len - 1, step))
        for i in range(0, len(starts), batch_size):
            chunk = starts[i : i + batch_size]
            arr = np.empty((len(chunk), self.seq_len + 1), dtype=np.int64)
            for j, s in enumerate(chunk):
                arr[j] = self.tokens[s : s + self.seq_len + 1]
            yield torch.from_numpy(arr)


def build_datasets(cfg: DataConfig):
    train_text, val_text, test_text = load_wikitext_splits(cfg)
    tokenizer = train_or_load_tokenizer(cfg, train_text)
    train_ids = encode_to_ids(tokenizer, train_text)
    val_ids = encode_to_ids(tokenizer, val_text)
    test_ids = encode_to_ids(tokenizer, test_text)
    logger.info(
        f"tokens: train={len(train_ids):,} val={len(val_ids):,} test={len(test_ids):,}"
    )
    return (
        tokenizer,
        PackedDataset(train_ids, cfg.seq_len),
        PackedDataset(val_ids, cfg.seq_len),
        PackedDataset(test_ids, cfg.seq_len),
        len(test_text.encode("utf-8")),
    )
