"""Measure whether both classification heads can fit a small set of training passages."""

import gc
import json
from dataclasses import replace
from math import isfinite
from pathlib import Path

import torch

from ntl_llm.data import load_folds
from ntl_llm.experiments import experiment
from ntl_llm.labels import LABELS
from ntl_llm.metrics import fold_scores
from ntl_llm.models import load_tokenizer, model_spec, resolve_dtype
from ntl_llm.prompts import messages
from ntl_llm.run import fine_tuned_model, limit_rows, predict


def overfit(
    model_key: str,
    *,
    fold: int,
    per_label: int,
    epochs: int,
    learning_rate: float,
    device: str,
    data_dir: Path,
    output: Path,
) -> None:
    if min(per_label, epochs) < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Passages per label, epochs, and learning rate must be positive.")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("The diagnostic requested CUDA but no GPU is visible.")
    folds = load_folds(data_dir)
    if fold not in set(folds["fold"]):
        raise ValueError(f"Unknown fold {fold}.")
    training = folds[folds["fold"] != fold]
    counts = training["model"].value_counts().reindex(LABELS, fill_value=0)
    if counts.min() < per_label:
        raise ValueError(f"The smallest label in the training folds has {counts.min()} passages.")
    sample = limit_rows(training, per_label, by=("model",))
    rows = sample.assign(source_id=sample["id"])
    no_demos = sample.iloc[:0]
    spec = model_spec(model_key)
    tokenizer = load_tokenizer(spec)
    dtype = resolve_dtype("auto", device)
    print(
        f"Training and scoring on the same {len(rows)} passages ({per_label} per label). "
        f"Fold {fold} is excluded. Both runs use {epochs} epochs and LR {learning_rate:g}.",
        flush=True,
    )

    for name in ("head", "lora-head"):
        base = experiment(name)
        config = replace(base.training, epochs=epochs, learning_rate=learning_rate)
        run = replace(base, training=config)
        destination = output / name
        destination.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {model_key} {name} overfit diagnostic ===", flush=True)
        model, training_info = fine_tuned_model(
            spec,
            tokenizer,
            run,
            sample,
            destination,
            device=device,
            dtype=dtype,
            retrain=True,
            max_steps=None,
            save_checkpoint=False,
        )

        def render(row, prompt=run.prompt):
            return messages(row.text, prompt, no_demos)

        predictions, usage = predict(
            model,
            tokenizer,
            spec,
            rows,
            run,
            render,
            fold=fold,
            device=device,
            max_tokens=32768,
            max_rows=64,
            option_ids=None,
        )
        scores = fold_scores(predictions)
        correct = int(predictions["label"].eq(predictions["predicted"]).sum())
        summary = {
            "experiment": name,
            "model_repo": spec.repo,
            "model_revision": spec.revision,
            "dtype": str(dtype),
            "excluded_fold": fold,
            "evaluation_split": "training_subset",
            "passages_per_label": per_label,
            "train_accuracy": scores["validation_accuracy"],
            "train_macro_f1": scores["validation_macro_f1"],
            "train_log_loss": scores["validation_log_loss"],
            "scoring": usage,
            **training_info,
        }
        predictions.rename(columns={"fold": "excluded_fold"}).assign(
            source_fold=rows["fold"].to_numpy()
        ).to_parquet(destination / "training_predictions.parquet", index=False)
        (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        print(
            f"{name}: training accuracy {summary['train_accuracy']:.2%} ({correct}/{len(rows)}), "
            f"log loss {summary['train_log_loss']:.4f}. Saved {destination / 'summary.json'}.",
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
