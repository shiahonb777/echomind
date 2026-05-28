import argparse

from echomind.config import default_config
from echomind.data import build_datasets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="./data_cache")
    args = p.parse_args()

    cfg = default_config()
    cfg.data.cache_dir = args.cache_dir
    cfg.data.tokenizer_path = f"{args.cache_dir}/tokenizer.json"
    _, train_ds, val_ds, test_ds, test_bytes = build_datasets(cfg.data)
    print(f"train tokens : {len(train_ds.tokens):,}")
    print(f"val tokens   : {len(val_ds.tokens):,}")
    print(f"test tokens  : {len(test_ds.tokens):,}")
    print(f"test bytes   : {test_bytes:,}")


if __name__ == "__main__":
    main()
