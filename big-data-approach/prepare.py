"""Split the Open Pool into train/val/test by prompt, so no prompt appears in two splits."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
RAW = DATA / "raw" / "open-pool" / "ntl_open_pool.parquet"
OUT = DATA / "pool.parquet"
COLUMNS = ["id", "text", "model", "lab", "prompt_canon", "source_dataset", "n_words"]


def split_of(prompt: str) -> str:
    """Deterministic 80/10/10 split from a hash of the prompt id."""
    bucket = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 10
    return "train" if bucket < 8 else "val" if bucket == 8 else "test"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(RAW), help="The Open Pool parquet file from Kaggle")
    parser.add_argument("--out", default=str(OUT), help="Where to write the split")
    args = parser.parse_args()
    frame = pd.read_parquet(args.raw, columns=COLUMNS)
    frame["split"] = frame["prompt_canon"].map(split_of)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    print(frame.groupby("split").size().to_string())
    print(frame.groupby(["split", "model"]).size().unstack(0).to_string())


if __name__ == "__main__":
    main()
