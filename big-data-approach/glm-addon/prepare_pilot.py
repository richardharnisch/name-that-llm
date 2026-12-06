"""Pick the pilot passages and write them in the input format of the GLM scorer.

Selection: the val sample of a base-model run (its predictions file), passages whose GLM mass
m = p(glm-5.3) + p(glm-5.3-flash) is at least --tau, then a random --n of those (seed fixed).
The val sample is used so the test sample stays untouched for the main results.

Writes to --out-dir:
- passages.parquet: id, text, label, prompt group, n_words, the base model's 18 probabilities
- passages.bin: the scorer input (prefix + passage per record, see scorer/glm_score.cpp)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GLM = ["glm-5.3", "glm-5.3-flash"]
# Score each passage as the answer to a request like the one that produced it.
PREFIX = ("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about {n_words} words, "
          "with no title or headings.<|assistant|><think></think>")


def write_records(path, ids, prefixes, passages):
    """Record = '<id>\\t<prefix bytes>\\t<passage bytes>\\n' + prefix + passage (UTF-8)."""
    with open(path, "wb") as f:
        for i, pre, text in zip(ids, prefixes, passages):
            pre_b, text_b = pre.encode(), text.encode()
            f.write(f"{i}\t{len(pre_b)}\t{len(text_b)}\n".encode() + pre_b + text_b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True, help="pool.parquet from ../prepare.py")
    parser.add_argument("--predictions", required=True, help="predictions .npz of a qwen3-lora run")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    pred = np.load(args.predictions, allow_pickle=True)
    labels = [str(x) for x in pred["labels"]]
    proba = pd.DataFrame(pred["val_proba"], columns=[f"p_{x}" for x in labels])
    proba["id"] = pred["val_id"]
    mass = proba[[f"p_{g}" for g in GLM]].sum(axis=1)
    candidates = proba[mass >= args.tau]
    print(f"val sample: {len(proba)} passages, {len(candidates)} with GLM mass >= {args.tau}")
    chosen = candidates.sample(min(args.n, len(candidates)), random_state=args.seed)

    pool = pd.read_parquet(args.pool, columns=["id", "text", "model", "prompt_canon"])
    frame = chosen.merge(pool, on="id", how="left", validate="one_to_one")
    if frame["text"].isna().any():
        raise SystemExit("Some predicted ids are not in the pool file; wrong --pool?")
    frame = frame.rename(columns={"model": "label"})
    # Passages without a canonical prompt id get their own group.
    frame["group"] = frame["prompt_canon"].where(frame["prompt_canon"].fillna("") != "", "id:" + frame["id"].astype(str))
    frame["n_words"] = frame["text"].str.split().str.len()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=["prompt_canon"]).to_parquet(out / "passages.parquet", index=False)
    write_records(out / "passages.bin", frame["id"].astype(str), [PREFIX.format(n_words=n) for n in frame["n_words"]],
                  frame["text"])
    print(f"wrote {len(frame)} passages to {out}")
    print("labels:", frame["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
