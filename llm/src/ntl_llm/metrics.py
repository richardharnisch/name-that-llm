"""Scores and output files for one system on one evaluation set.

`cv_metrics.json` uses the Part 1 format (`model`, `encoder`, and `scores` with per-fold
`values`), so `scripts/results.py` in the repository root compares LLM runs with the Part 1 and
Part 2 runs without changes. `predictions.parquet` has the columns of
`scripts/embedding_sweep.py --save-predictions` (id, fold, label, predicted, confidence,
log_probs), so the error analysis and the confusion-matrix scripts also read it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss

from ntl_llm.labels import INVALID, LABEL_IDS, LABELS, family
from ntl_llm.sampling import SAMPLING_GRID, sampling_key

PART1_SCORES = (
    "train_accuracy",
    "validation_accuracy",
    "validation_macro_f1",
    "validation_log_loss",
)


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, bins: int = 15
) -> float:
    """Mean |accuracy - confidence| over equal-width confidence bins, weighted by bin size."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        in_bin = which == b
        if in_bin.any():
            error += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def fold_scores(frame: pd.DataFrame) -> dict[str, float | int | None]:
    gold = frame["label"].map(LABEL_IDS).to_numpy()
    predicted = frame["predicted"].map(LABEL_IDS).fillna(-1).astype(int).to_numpy()
    correct = gold == predicted
    pairs = list(zip(gold, predicted, strict=True))
    scores: dict[str, float | int | None] = {
        "rows": len(frame),
        "train_accuracy": None,  # The LLM systems are not trained on a feature matrix.
        "validation_accuracy": float(accuracy_score(gold, predicted)),
        # Macro F1 over the labels in the set, so a set with one label (kimi-k3 without
        # reasoning) is not averaged with 17 empty classes. Invalid answers count as wrong.
        "validation_macro_f1": float(
            f1_score(gold, predicted, labels=sorted(set(gold)), average="macro", zero_division=0)
        ),
        "validation_log_loss": None,
        "invalid_rate": float((predicted == -1).mean()),
        "family_accuracy": float(
            np.mean([p != -1 and family(LABELS[p]) == family(LABELS[g]) for g, p in pairs])
        ),
        # 1/18 if the predictions spread like the labels; 1.0 if every answer is one label.
        "top_prediction_share": float(frame["predicted"].value_counts(normalize=True).iloc[0]),
    }
    if "calibrated_predicted" in frame:
        calibrated = frame["calibrated_predicted"].map(LABEL_IDS).to_numpy()
        calibrated_probs = np.exp(np.stack(frame["calibrated_log_probs"].to_numpy()))
        scores |= {
            "calibrated_accuracy": float(accuracy_score(gold, calibrated)),
            "calibrated_macro_f1": float(
                f1_score(
                    gold, calibrated, labels=sorted(set(gold)), average="macro", zero_division=0
                )
            ),
            "calibrated_log_loss": float(
                log_loss(gold, calibrated_probs, labels=list(range(len(LABELS))))
            ),
            "calibrated_top_prediction_share": float(
                frame["calibrated_predicted"].value_counts(normalize=True).iloc[0]
            ),
        }
    if frame["log_probs"].notna().all():
        probs = np.exp(np.stack(frame["log_probs"].to_numpy()))
        confidence = frame["confidence"].to_numpy()
        scores |= {
            "validation_log_loss": float(log_loss(gold, probs, labels=list(range(len(LABELS))))),
            "ece": expected_calibration_error(confidence, correct),
            "mean_confidence": float(confidence.mean()),
        }
    if "option_mass" in frame:
        scores |= {
            "option_mass": float(frame["option_mass"].mean()),
            "greedy_accuracy": float((frame["greedy"] == frame["label"]).mean()),
            "greedy_valid_rate": float((frame["greedy"] != INVALID).mean()),
        }
        for t, p in SAMPLING_GRID:
            key = sampling_key(t, p)
            scores[f"expected_accuracy@{key}"] = float(frame[f"p_correct@{key}"].mean())
            scores[f"expected_valid@{key}"] = float(frame[f"p_valid@{key}"].mean())
    return scores


def _summary(values: list) -> dict | None:
    if any(v is None for v in values):
        return None
    return {
        "values": values,
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def save_run(
    output: Path,
    predictions: pd.DataFrame,
    *,
    model: str,
    experiment: str,
    dataset: str,
    settings: dict,
    resources: dict[int, dict],
) -> dict:
    """Write predictions.parquet, fold-K/metrics.json and cv_metrics.json; return the summary."""
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    folds = sorted(int(f) for f in predictions["fold"].unique())
    per_fold = []
    for fold in folds:
        scores = fold_scores(predictions[predictions["fold"] == fold])
        per_fold.append(scores)
        fold_dir = output / f"fold-{fold}"
        fold_dir.mkdir(exist_ok=True)
        payload = {"fold": fold, **scores, "resources": resources.get(fold, {}), **settings}
        (fold_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    names = [name for name in per_fold[0] if name not in PART1_SCORES]
    report = classification_report(
        predictions["label"],
        predictions["predicted"],
        labels=[label for label in LABELS if label in set(predictions["label"])],
        output_dict=True,
        zero_division=0,
    )
    summary = {
        "folds": folds,
        "model": model,
        "encoder": experiment,  # the Part 1 field name; results.py names a run model+encoder
        "dataset": dataset,
        "scores": {name: _summary([s[name] for s in per_fold]) for name in PART1_SCORES},
        "extra_scores": {name: _summary([s[name] for s in per_fold]) for name in names},
        "resources": {str(fold): resources.get(fold, {}) for fold in folds},
        "settings": settings,
        "pooled_out_of_fold_classification_report": report,
    }
    (output / "cv_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary
