"""Score a saved checkpoint of a training run on the val and test samples, while the run continues.

Reads <run-dir>/checkpoint-best.pt (or checkpoint-last.pt) written by train.py and writes
results/<run-name>-interim-step<step>.json. It does not change the run: the training job keeps
choosing its checkpoints by val accuracy only. Use the same --model and LoRA settings as the run.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from train import (HERE, POOL, build_model, load_tokenizer, load_trainable_state, make_autocast,
                   predict_proba, scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--pool", default=str(POOL))
    parser.add_argument("--results-dir", default=str(HERE / "results"))
    parser.add_argument("--eval-size", type=int, default=5000)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # train.py replaces checkpoint files atomically, so reading during training is safe.
    path = Path(args.run_dir) / f"checkpoint-{args.checkpoint}.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    step = state["row"]["step"] if "row" in state else state["step"]
    print(f"{path}: step {step}", state.get("row", ""), flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = make_autocast(device)
    frame = pd.read_parquet(args.pool)
    labels_names = sorted(frame["model"].unique())
    lookup = {name: i for i, name in enumerate(labels_names)}
    tokenizer = load_tokenizer(args.model)
    model = build_model(args.model, len(labels_names), tokenizer.pad_token_id, device,
                        args.lora_r, args.lora_alpha, 0.0, grad_checkpointing=False)
    load_trainable_state(model, state["trainable"])

    result = {"model": args.model, "run_name": args.run_name, "checkpoint": args.checkpoint, "step": step,
              "checkpoint_row": state.get("row")}
    for s in ("val", "test"):  # the same samples as in train.py
        part = frame[frame["split"] == s]
        part = part.sample(min(args.eval_size, len(part)), random_state=args.seed)
        ids = tokenizer(part["text"].tolist(), truncation=True, max_length=args.max_length)["input_ids"]
        labels = part["model"].map(lookup).to_numpy()
        proba = predict_proba(model, ids, labels, SimpleNamespace(eval_batch_size=args.eval_batch_size),
                              tokenizer, device, autocast)
        result.update({f"{s}_{k}": v for k, v in scores(labels, proba, len(labels_names)).items()})
    print(result, flush=True)
    out = Path(args.results_dir) / f"{args.run_name}-interim-step{step}.json"
    json.dump(result, open(out, "w"), indent=2)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
