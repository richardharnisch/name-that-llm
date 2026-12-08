"""Run one experiment with one model on the folds and on the chosen evaluation sets.

For each fold k: take the demonstrations (or train the LoRA adapter) from the training part of
fold k, then predict every evaluation row that belongs to fold k (and every row that belongs to
no fold). One run therefore gives 5 per-fold scores for each set.
"""

import fcntl
import gc
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from transformers import GenerationConfig

from ntl_llm.data import DATA_DIR, SET_DIR, inner_split, load_folds, read_set, rows_for_fold
from ntl_llm.experiments import Experiment
from ntl_llm.finetune import InnerValidation, parameter_counts, prepare, train
from ntl_llm.inference import generate, parse_name, score_classes, score_letters
from ntl_llm.labels import INVALID, LABEL_IDS, LABELS, LETTERS
from ntl_llm.metrics import save_run
from ntl_llm.models import (
    ModelSpec,
    answer_token_ids,
    letter_token_ids,
    load_model,
    load_tokenizer,
    model_spec,
    prompt_ids,
    resolve_dtype,
)
from ntl_llm.prompt_variants.make_prompts import LETTER_OF, Builder, builder_for, parse_answer
from ntl_llm.prompts import messages, select_demonstrations
from ntl_llm.resources import Usage
from ntl_llm.sampling import SAMPLING_GRID, sampling_key

OUTPUT_ROOT = Path("artifacts/llm/runs")
ADAPTER_ROOT = Path("artifacts/llm/adapters")
# Contextual calibration (Zhao et al., 2021, "Calibrate Before Use"): the label distribution
# for passages without content estimates the prompt's own bias, for example towards option (A).
CONTENT_FREE = ("N/A", "", "[MASK]")


def limit_rows(
    frame: pd.DataFrame,
    per_label: int | None,
    seed: int = 42,
    by: tuple[str, ...] = ("fold", "model"),
) -> pd.DataFrame:
    """For quick checks: keep at most per_label rows of each group (per fold and label)."""
    if per_label is None:
        return frame
    shuffled = frame.sample(frac=1, random_state=seed)
    return shuffled.groupby(list(by)).head(per_label).sort_values("id")


def predict(
    model,
    tokenizer,
    spec: ModelSpec,
    rows: pd.DataFrame,
    experiment: Experiment,
    render: Builder,
    *,
    fold: int,
    device: str,
    max_tokens: int,
    max_rows: int,
    option_ids: list[list[int]] | None,
    prior: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict]:
    sequences = [prompt_ids(tokenizer, spec, render(row)) for row in rows.itertuples()]
    frame = pd.DataFrame(
        {
            "id": rows["id"].to_numpy(),
            "source_id": rows["source_id"].to_numpy(),
            "fold": fold,
            "label": rows["model"].to_numpy(),
            "n_tokens": [len(s) for s in sequences],
        }
    )
    with Usage(device) as usage:
        if option_ids is not None:
            gold = rows["model"].map(LABEL_IDS).to_numpy()
            scores = score_letters(
                model,
                sequences,
                gold,
                option_ids,
                tokenizer.pad_token_id,
                device,
                max_tokens,
                max_rows,
            )
        elif experiment.decoding == "classify":
            scores = {
                "log_probs": score_classes(
                    model, sequences, tokenizer.pad_token_id, device, max_tokens, max_rows
                )
            }
        else:
            config = GenerationConfig(
                max_new_tokens=256 if experiment.prompt_variant is not None else 24,
                do_sample=experiment.decoding == "sample",
                temperature=experiment.temperature if experiment.decoding == "sample" else None,
                top_p=experiment.top_p if experiment.decoding == "sample" else None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=model.generation_config.eos_token_id,
            )
            texts = generate(
                model,
                tokenizer,
                sequences,
                config,
                device,
                max_tokens,
                max_rows,
                experiment.sample_seed + fold,
            )
    if experiment.decoding in ("score", "classify"):
        log_probs = scores["log_probs"]
        frame["predicted"] = [LABELS[i] for i in log_probs.argmax(axis=1)]
        frame["confidence"] = np.exp(log_probs.max(axis=1))
        frame["log_probs"] = list(log_probs)
        if prior is not None:
            # Divide out the prompt's prior over the letters, then renormalise.
            calibrated = log_probs - prior
            calibrated -= np.logaddexp.reduce(calibrated, axis=1, keepdims=True)
            frame["calibrated_predicted"] = [LABELS[i] for i in calibrated.argmax(axis=1)]
            frame["calibrated_log_probs"] = list(calibrated.astype(np.float32))
        if option_ids is not None:
            frame["option_mass"] = scores["option_mass"]
            frame["greedy"] = [LABELS[g] if g >= 0 else INVALID for g in scores["greedy"]]
            for t, p in SAMPLING_GRID:
                for kind in ("p_correct", "p_valid"):
                    frame[f"{kind}@{sampling_key(t, p)}"] = scores[f"{kind}@{sampling_key(t, p)}"]
    else:
        if experiment.prompt_variant is not None:
            frame["predicted"] = [
                parse_answer(text, require_answer_line=True) or INVALID for text in texts
            ]
        else:
            parsed = [parse_name(text) for text in texts]
            frame["predicted"] = [LABELS[i] if i >= 0 else INVALID for i in parsed]
        frame["confidence"] = np.nan
        frame["log_probs"] = None
        frame["generated"] = texts
    return frame, usage.as_dict(tokens=int(frame["n_tokens"].sum()), rows=len(frame))


def content_free_prior(
    model,
    tokenizer,
    spec: ModelSpec,
    render: Builder,
    option_ids: list[list[int]],
    *,
    device: str,
    max_tokens: int,
) -> np.ndarray:
    """Log of the mean label distribution for the content-free passages, shape [18]."""
    sequences = [
        prompt_ids(tokenizer, spec, render(SimpleNamespace(text=text))) for text in CONTENT_FREE
    ]
    scores = score_letters(
        model,
        sequences,
        np.zeros(len(sequences), dtype=np.int64),
        option_ids,
        tokenizer.pad_token_id,
        device,
        max_tokens,
        len(sequences),
    )
    return np.log(np.exp(scores["log_probs"]).mean(axis=0))


def fine_tuned_model(
    spec: ModelSpec,
    tokenizer,
    experiment: Experiment,
    train_rows: pd.DataFrame,
    adapter_dir: Path,
    *,
    device: str,
    dtype: torch.dtype,
    retrain: bool,
    max_steps: int | None,
    save_checkpoint: bool = True,
    inner_rows: pd.DataFrame | None = None,
    require_checkpoint: bool = False,
):
    """Train the fold model or restore a matching checkpoint."""
    config = experiment.training
    classification = config.loss == "classification"
    if bool(experiment.validation_patience) != (inner_rows is not None):
        raise ValueError("Checkpoint selection requires an inner validation split.")
    cached = (
        save_checkpoint and config.method in ("lora", "head")
        and (not classification or max_steps is None)
    )
    adapter = adapter_dir if config.method == "lora" else None
    weights = adapter_dir / "classification_head.pt"
    info_path = adapter_dir / "training.json"
    if classification:
        rows = pd.util.hash_pandas_object(train_rows[["id", "model", "text"]], index=False)
        signature = sha256(rows.to_numpy().tobytes())
        signature.update(f"{spec.revision}:{dtype}".encode())
        if inner_rows is not None:
            selection_rows = pd.util.hash_pandas_object(
                inner_rows[["id", "model", "text"]], index=False
            )
            signature.update(selection_rows.to_numpy().tobytes())
            signature.update(str(experiment.validation_patience).encode())
        training_digest = signature.hexdigest()
    else:
        training_digest = None
    if cached and info_path.is_file() and not retrain:
        info = json.loads(info_path.read_text("utf-8"))
        if (
            info.get("config") == asdict(config)
            and info.get("max_steps") is None
            and info.get("training_digest") == training_digest
            and info["training"]["train_rows"] == len(train_rows)
            and (config.method != "head" or weights.is_file())
        ):
            print(f"Loading the saved checkpoint {adapter_dir}", flush=True)
            model = load_model(spec, device, dtype, adapter=adapter, classification=classification)
            if config.method == "head":
                state = torch.load(weights, map_location=device, weights_only=True)
                model.classification_head.load_state_dict(state)
            return model, info
        print("The saved checkpoint was trained with different settings or inputs.", flush=True)
    if require_checkpoint:
        raise ValueError(f"No matching checkpoint at {adapter_dir}.")
    # Full fine-tuning keeps float32 master weights and computes in bfloat16.
    load_dtype = torch.float32 if config.method == "full" else dtype
    if classification:
        torch.manual_seed(config.seed)
    model = prepare(load_model(spec, device, load_dtype, classification=classification), config)
    no_demos = train_rows.iloc[:0]

    def encode_rows(rows: pd.DataFrame) -> list[list[int]]:
        return [
            prompt_ids(tokenizer, spec, messages(text, experiment.prompt, no_demos))
            for text in rows["text"]
        ]

    sequences = encode_rows(train_rows)
    labels = train_rows["model"].map(LABEL_IDS).to_numpy()
    validation = None
    if inner_rows is not None:
        validation = InnerValidation(
            encode_rows(inner_rows),
            inner_rows["model"].map(LABEL_IDS).to_numpy(),
            experiment.validation_patience,
        )
    with Usage(device) as usage:
        history, tokens = train(
            model,
            sequences,
            labels,
            [] if classification else answer_token_ids(tokenizer),
            config,
            pad_id=tokenizer.pad_token_id,
            device=device,
            max_steps=max_steps,
            validation=validation,
        )
    model.eval()
    info = {
        "training": usage.as_dict(tokens=tokens, train_rows=len(train_rows)),
        **parameter_counts(model),
        "config": asdict(config),
        "max_steps": max_steps,
        "history": history,
    }
    if classification:
        info["training_digest"] = training_digest
    if inner_rows is not None:
        best = max(
            (entry for entry in history if "inner_accuracy" in entry),
            key=lambda entry: (entry["inner_accuracy"], -entry["inner_log_loss"]),
        )
        info["inner_validation"] = {
            "selected_epoch": best["epoch"],
            "selected_step": best["step"],
            "accuracy": best["inner_accuracy"],
            "log_loss": best["inner_log_loss"],
            "rows": len(inner_rows),
            "prompt_ids": sorted(inner_rows["prompt_id"].unique()),
        }
        print(
            f"Selected epoch {best['epoch']:g} at {best['inner_accuracy']:.2%} "
            "inner validation accuracy.",
            flush=True,
        )
    if cached:
        # Only a checkpoint with a completed training record can be reused.
        info_path.unlink(missing_ok=True)
        if config.method == "lora":
            model.save_pretrained(adapter_dir)
        else:
            torch.save(model.classification_head.state_dict(), weights)
        manifest = info_path.with_suffix(".tmp")
        manifest.write_text(json.dumps(info, indent=2) + "\n", "utf-8")
        manifest.replace(info_path)
    return model, info


def run(
    model_key: str,
    experiment: Experiment,
    *,
    sets: tuple[str, ...],
    folds: list[int] | None = None,
    limit_per_label: int | None = None,
    max_steps: int | None = None,
    retrain: bool = False,
    require_checkpoints: bool = False,
    skip_missing: bool = False,
    device: str = "cuda",
    dtype: str = "auto",
    max_tokens: int = 32768,
    max_rows: int = 64,
    data_dir: Path = DATA_DIR,
    set_dir: Path = SET_DIR,
    output_root: Path = OUTPUT_ROOT,
    adapter_root: Path = ADAPTER_ROOT,
) -> dict[str, dict]:
    if model_key not in experiment.models:
        raise ValueError(f"{experiment.name} runs with {experiment.models} only.")
    if require_checkpoints and (experiment.training is None or retrain):
        raise ValueError("--require-checkpoints requires a trained experiment without --retrain.")
    spec = model_spec(model_key)
    torch_dtype = resolve_dtype(dtype, device)
    all_folds = load_folds(data_dir)
    if experiment.validation_patience:
        if "prompt_id" not in all_folds:
            raise ValueError("Checkpoint selection requires prompt IDs in folds.csv.")
        if all_folds[["prompt_id", "fold"]].drop_duplicates()["prompt_id"].duplicated().any():
            raise ValueError("Checkpoint selection requires prompt-disjoint outer folds.")
    evaluation = {}
    for name in sets:
        try:
            evaluation[name] = limit_rows(read_set(name, all_folds, set_dir), limit_per_label)
        except FileNotFoundError as error:
            if not skip_missing:
                raise
            print(f"Skipping {name}: {error}", flush=True)
    if not evaluation:
        raise ValueError("No evaluation set to run.")
    variant = experiment.prompt_variant
    if variant is not None:
        if "ood-train-regen" in evaluation and variant.prompt in {
            "1star-shot", "agent-notes", "agent-notes-few-shot",
        }:
            raise ValueError(
                f"{variant.prompt} uses material from train_regen. "
                "Choose a separate held-out set instead of ood-train-regen."
            )
        raw = data_dir / "raw" / "extended-v7"
        variant = replace(variant, requests=raw / "prompts.csv", clean=raw / "passages_clean.csv")
    run_folds = folds if folds is not None else sorted(all_folds["fold"].unique())
    tokenizer = load_tokenizer(spec)
    letters = tuple(LETTER_OF[label] for label in LABELS) if variant else LETTERS
    option_ids = letter_token_ids(tokenizer, letters) if experiment.decoding == "score" else None
    predictions = {name: [] for name in evaluation}
    resources: dict[str, dict[int, dict]] = {name: {} for name in evaluation}
    model = None
    demonstration_ids: dict[str, list[str]] = {}
    content_free: dict[str, dict[str, float]] = {}
    for fold in run_folds:
        print(f"\n=== {model_key} {experiment.name}: fold {fold} ===", flush=True)
        fold_sets = {name: rows_for_fold(frame, fold) for name, frame in evaluation.items()}
        fold_sets = {name: rows for name, rows in fold_sets.items() if not rows.empty}
        if not fold_sets:
            continue
        training_frame = all_folds[all_folds["fold"] != fold]
        training_info = {}
        if experiment.training is not None:
            fit_rows, inner_rows = training_frame, None
            if experiment.validation_patience:
                fit_rows, inner_rows = inner_split(training_frame)
                inner_rows = limit_rows(inner_rows, limit_per_label, by=("model",))
            train_rows = limit_rows(fit_rows, limit_per_label, by=("model",))
            adapter_dir = adapter_root / model_key / experiment.name / f"fold-{fold}"
            lock = nullcontext()
            if experiment.training.method in ("lora", "head"):
                adapter_dir.mkdir(parents=True, exist_ok=True)
                lock = (adapter_dir / ".train.lock").open("a")
            with lock as handle:
                if handle is not None:
                    fcntl.flock(handle, fcntl.LOCK_EX)
                model, training_info = fine_tuned_model(
                    spec,
                    tokenizer,
                    experiment,
                    train_rows,
                    adapter_dir,
                    device=device,
                    dtype=torch_dtype,
                    retrain=retrain,
                    max_steps=max_steps,
                    inner_rows=inner_rows,
                    require_checkpoint=require_checkpoints,
                )
        elif model is None:
            model = load_model(spec, device, torch_dtype)
        if variant is None:
            demos = select_demonstrations(training_frame, experiment.prompt)
            demonstration_ids[str(fold)] = demos["id"].tolist()

            def render(row, demos=demos):
                return messages(row.text, experiment.prompt, demos)
        else:
            validation = pd.concat(fold_sets.values()).drop_duplicates(["id", "text"])
            render = builder_for(variant, training_frame, validation, fold)

        prior = None
        # The nearest-neighbour prompt changes its demonstrations for each input.
        if option_ids is not None and (variant is None or variant.prompt != "claude-prompt-3"):
            prior = content_free_prior(
                model, tokenizer, spec, render, option_ids, device=device, max_tokens=max_tokens
            )
            probabilities = np.exp(prior).round(4).tolist()
            content_free[str(fold)] = dict(zip(LABELS, probabilities, strict=True))
        for name, rows in fold_sets.items():
            fold_predictions, usage = predict(
                model,
                tokenizer,
                spec,
                rows,
                experiment,
                render,
                fold=fold,
                device=device,
                max_tokens=max_tokens,
                max_rows=max_rows,
                option_ids=option_ids,
                prior=prior,
            )
            accuracy = (fold_predictions["predicted"] == fold_predictions["label"]).mean()
            print(
                f"{name}: {len(rows)} rows, accuracy {accuracy:.4f}, {usage['seconds']} s",
                flush=True,
            )
            predictions[name].append(fold_predictions)
            resources[name][fold] = {"inference": usage} | (
                {
                    "training": training_info.get("training"),
                    "trainable_parameters": training_info.get("trainable_parameters"),
                }
                if training_info
                else {}
            )
            if "inner_validation" in training_info:
                resources[name][fold]["inner_validation"] = training_info["inner_validation"]
        if experiment.training is not None:
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    experiment_settings = asdict(experiment)
    if variant is not None:
        experiment_settings["prompt_variant"] = asdict(variant) | {
            "requests": str(variant.requests),
            "clean": str(variant.clean),
        }
        experiment_settings["answer_letters"] = dict(zip(LABELS, letters, strict=True))
    else:
        experiment_settings.pop("prompt_variant")
    settings = {
        "model_repo": spec.repo,
        "model_revision": spec.revision,
        "experiment": experiment_settings,
        "demonstration_ids": demonstration_ids,
        "content_free_label_probabilities": content_free,
        "limit_per_label": limit_per_label,
        "max_steps": max_steps,
        "dtype": str(torch_dtype),
    }
    summaries = {}
    for name, parts in predictions.items():
        if not parts:
            continue
        output = output_root / model_key / experiment.name / name
        summaries[name] = save_run(
            output,
            pd.concat(parts, ignore_index=True),
            model=model_key,
            experiment=experiment.name,
            dataset=name,
            settings=settings,
            resources=resources[name],
        )
        accuracy = summaries[name]["scores"]["validation_accuracy"]
        print(
            f"Saved {output}: accuracy {accuracy['mean']:.4f} +- {accuracy['std']:.4f}", flush=True
        )
    return summaries
