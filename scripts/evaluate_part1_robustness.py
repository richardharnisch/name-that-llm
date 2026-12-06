"""Score the Part 1 BPE classifier on the same passages and folds as Qwen."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from ntl_llm.data import load_folds, read_set, rows_for_fold
from ntl_llm.labels import LABELS
from ntl_llm.metrics import save_run

from name_that_llm.encodings import encode_bpe, encoder_from_checkpoint
from name_that_llm.train import predict_logits
from name_that_llm.utils.checkpoints import load_checkpoint
from name_that_llm.utils.tokenizer import Tokenizer

DATASETS = ("folds", "typography", "paraphrase-dipper", "ood-train-regen")
FOLDS = range(5)


def verify_rows(rows: pd.DataFrame, path: Path, columns: list[str]) -> None:
    saved = pd.read_parquet(path, columns=columns).sort_values(columns).reset_index(drop=True)
    expected = rows[columns].sort_values(columns).reset_index(drop=True)
    if not saved.equals(expected):
        raise ValueError(f"{path} does not match the evaluation passages and folds.")


def predict_dataset(rows, fold, model, tokenizer, encoder):
    start = perf_counter()
    tokens = [encoding.ids for encoding in tokenizer.encode_batch(rows["text"].tolist())]
    logits = predict_logits(model, encode_bpe(pd.Series(tokens), encoder), batch_size=256)
    log_probs = torch.log_softmax(logits, dim=1).numpy()
    predictions = rows[["id", "source_id", "model"]].rename(columns={"model": "label"})
    predictions = predictions.assign(
        fold=fold,
        predicted=[LABELS[index] for index in log_probs.argmax(axis=1)],
        confidence=np.exp(log_probs.max(axis=1)),
        log_probs=list(log_probs),
    )
    return predictions, round(perf_counter() - start, 3)


def evaluate(
    part1_run: Path, qwen_reference: Path, qwen_ood: Path, ood_set_dir: Path, output: Path
) -> None:
    folds = load_folds()
    sets = {name: read_set(name, folds) for name in DATASETS if name != "ood-train-regen"}
    sets["ood-train-regen"] = read_set("ood-train-regen", folds, ood_set_dir)
    for name, frame in sets.items():
        expected = pd.concat(
            [rows_for_fold(frame, fold).assign(fold=fold) for fold in FOLDS],
            ignore_index=True,
        ).rename(columns={"model": "label"})
        reference = qwen_ood if name == "ood-train-regen" else qwen_reference / name
        verify_rows(
            expected, reference / "predictions.parquet", ["id", "source_id", "fold", "label"]
        )

    predictions = {name: [] for name in DATASETS}
    resources = {name: {} for name in DATASETS}
    for fold in FOLDS:
        fold_dir = part1_run / f"fold-{fold}"
        model, checkpoint = load_checkpoint(fold_dir / "model.pt")
        if (
            checkpoint["model"] != "log-linear"
            or checkpoint["encoder"] != "token-indicator"
            or not checkpoint["normalize"]
            or checkpoint["tokenizer"]["vocab_size"] != 8000
            or tuple(checkpoint["labels"]) != LABELS
        ):
            raise ValueError(f"{fold_dir} is not the Part 1 BPE-8000 token-indicator classifier.")
        training_metrics = json.loads((fold_dir / "metrics.json").read_text())
        verify_rows(
            rows_for_fold(sets["folds"], fold),
            Path(training_metrics["sample_directory"]) / "val.parquet",
            ["id", "model", "text"],
        )
        tokenizer = Tokenizer.from_file(checkpoint["tokenizer_path"])
        encoder = encoder_from_checkpoint(checkpoint, tokenizer)
        for name, frame in sets.items():
            rows = rows_for_fold(frame, fold)
            if rows.empty:
                continue
            scores, seconds = predict_dataset(rows, fold, model, tokenizer, encoder)
            predictions[name].append(scores)
            resources[name][fold] = {
                "inference": {"device": "cpu", "seconds": seconds},
                "part1_fit_and_evaluation_seconds": training_metrics["elapsed_seconds"],
                "trainable_parameters": training_metrics["parameters"],
            }

    for name in DATASETS:
        target = output / "part1-log-linear" / "bpe-token-indicator" / name
        summary = save_run(
            target,
            pd.concat(predictions[name], ignore_index=True),
            model="part1-log-linear",
            experiment="bpe-token-indicator",
            dataset=name,
            settings={"part1_training_run": str(part1_run)},
            resources=resources[name],
        )
        accuracy = summary["scores"]["validation_accuracy"]
        print(f"Saved {target}: accuracy {accuracy['mean']:.4f} +- {accuracy['std']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part1-run", required=True, type=Path)
    parser.add_argument("--qwen-reference", required=True, type=Path)
    parser.add_argument("--qwen-ood", required=True, type=Path)
    parser.add_argument("--ood-set-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.part1_run, args.qwen_reference, args.qwen_ood, args.ood_set_dir, args.output)
