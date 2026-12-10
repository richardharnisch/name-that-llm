"""Figure 3: logistic regression on the 25 style features, and its weights per LLM.

Accuracy: the Part 1 folds (whole prompts in one fold), 4,818 passages. Multinomial logistic
regression with L2; the strength C is chosen inside each training fold (grouped 4-fold CV over
prompts). Count rates get log1p, then every feature is standardised with training-fold
statistics. 95% intervals resample whole prompts. The Part 1 BPE model and the Part 3 Qwen3.5-0.8B
LoRA model are scored on the same passages from their saved out-of-fold predictions.

Weights: one refit on all passages (median chosen C); standardised, so a weight is the change in
log-odds per standard deviation of the feature.

Also counts, per LLM, how many in-word apostrophes are curly (’) and how many straight (').

Writes results/style_regression_summary.json, results/style_regression_coefficients.csv,
results/apostrophes_per_model.csv and figures/exp3_coefficients.png.
"""

from __future__ import annotations

import json
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold

from common import (FIGURES, LABELS, RESULTS, ROOT, TEXT, TEXT2, cluster_bootstrap, family,
                    fmt_ci, load_passages, plot_style)
from features import FEATURE_GROUPS, FEATURES, PRETTY

warnings.filterwarnings("ignore", category=ConvergenceWarning)
LOG_FEATURES = [f for f in FEATURES if f not in (
    "log_words", "mean_sentence_len", "sd_sentence_len", "flesch_reading_ease", "mean_word_len",
    "mattr", "function_word_share", "conjunction_start")]
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
SAVED_PREDICTIONS = {
    "bpe": ROOT / ("llm_artifacts/llm/ood-and-robustness/job-30244918/runs/part1-log-linear/"
                   "bpe-token-indicator/folds/predictions.parquet"),
    "lora": ROOT / ("llm_artifacts/llm/full-study/job-30231453/runs/qwen3.5-0.8b/"
                    "lora-head-selected/folds/predictions.parquet"),
}
RED_WHITE_GREEN = ["#a8201a", "#e8807a", "#ffffff", "#7fc98f", "#14743a"]  # negative -> positive
NAME_PARTS = {"glm": "GLM", "gpt": "GPT", "k3": "K3"}


def transform(x: pd.DataFrame) -> np.ndarray:
    x = x.copy()
    for f in LOG_FEATURES:
        x[f] = np.log1p(x[f])
    return x.to_numpy(dtype=float)


def standardise(train: np.ndarray, *others: np.ndarray):
    mu, sd = train.mean(0), train.std(0) + 1e-9
    return [(train - mu) / sd] + [(o - mu) / sd for o in others]


def fit_select(x, y, groups):
    """Pick C by grouped inner CV on the training part only; refit on all of it."""
    best, best_acc = C_GRID[0], -1.0
    for c in C_GRID:
        accs = []
        for tr, va in GroupKFold(n_splits=4).split(x, y, groups):
            m = LogisticRegression(C=c, max_iter=3000).fit(x[tr], y[tr])
            accs.append(accuracy_score(y[va], m.predict(x[va])))
        if np.mean(accs) > best_acc:
            best, best_acc = c, float(np.mean(accs))
    return LogisticRegression(C=best, max_iter=3000).fit(x, y), best


def cross_validate(frame: pd.DataFrame, x_all: np.ndarray):
    """Out-of-fold predictions for every passage, and the C chosen in each fold."""
    pred = np.zeros(len(frame), dtype=int)
    chosen = []
    for k in sorted(frame.fold.unique()):
        tr, va = (frame.fold != k).to_numpy(), (frame.fold == k).to_numpy()
        xtr, xva = standardise(x_all[tr], x_all[va])
        model, c = fit_select(xtr, frame.y.to_numpy()[tr], frame.prompt_id.to_numpy()[tr])
        pred[va] = model.predict(xva)
        chosen.append(c)
    return pred, chosen


def apostrophes(frame: pd.DataFrame) -> pd.DataFrame:
    curly = frame.text.str.count(r"(?<=\w)’(?=\w)")
    straight = frame.text.str.count(r"(?<=\w)'(?=\w)")
    table = pd.DataFrame({"model": frame.model, "curly": curly, "straight": straight})
    table = table.groupby("model")[["curly", "straight"]].sum().loc[list(LABELS)]
    table["curly_share"] = table.curly / (table.curly + table.straight)
    return table


def model_name(label: str) -> str:
    """claude-opus-4-6 -> Claude Opus 4.6, gpt-5.6-luna -> GPT-5.6 Luna, qwen3.8-max -> Qwen3.8 Max."""
    parts = label.split("-")
    if parts[0] == "gpt":
        return " ".join([f"GPT-{parts[1]}"] + [p.capitalize() for p in parts[2:]])
    words, version = [], []
    for p in parts:
        if p.replace(".", "").isdigit():
            version.append(p)
            continue
        if version:
            words.append(".".join(version))
            version = []
        words.append(NAME_PARTS.get(p, p.capitalize()))
    if version:
        words.append(".".join(version))
    return " ".join(words)


def draw(coef: pd.DataFrame) -> None:
    """Heatmap of the weights: red = negative, white = 0, green = positive, value in every cell.
    Black lines separate model families (rows) and feature groups (columns)."""
    plot_style()
    vals = coef.loc[list(LABELS), FEATURES].to_numpy()
    lim = np.abs(vals).max()

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    cmap = LinearSegmentedColormap.from_list("rwg", RED_WHITE_GREEN)
    im = ax.imshow(vals, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(vals):
        text = "0.0" if round(v, 1) == 0 else f"{v:+.1f}".replace("-", "−")
        ax.text(j, i, text, ha="center", va="center", fontsize=6.8,
                color="white" if abs(v) > 0.55 * lim else TEXT)

    ax.set_xticks(range(len(FEATURES)), [PRETTY[f] for f in FEATURES], rotation=50, ha="right",
                  rotation_mode="anchor", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(LABELS)), [model_name(m) for m in LABELS], fontsize=9.5,
                  color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color("black")
        s.set_linewidth(1.2)

    for i in range(1, len(LABELS)):
        if family(LABELS[i]) != family(LABELS[i - 1]):
            ax.axhline(i - 0.5, color="black", lw=1.2)
    start = 0
    for group, feats in FEATURE_GROUPS.items():
        end = start + len(feats)
        if start:
            ax.axvline(start - 0.5, color="black", lw=1.2)
        ax.text((start + end - 1) / 2, -0.75, group, ha="center", va="bottom", fontsize=9.5,
                color=TEXT, fontweight="bold")
        start = end

    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("weight (log-odds per SD of the feature)", color=TEXT2, fontsize=9)
    cb.outline.set_visible(False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "exp3_coefficients.png")
    plt.close(fig)


def main() -> None:
    frame = load_passages()
    feats = pd.read_parquet(RESULTS / "style_features.parquet")
    assert (feats.id == frame.id).all()
    x_all = transform(feats[FEATURES])
    y = frame.y.to_numpy()
    prompts = frame.prompt_id.to_numpy()

    pred, chosen = cross_validate(frame, x_all)
    correct = (pred == y).astype(float)
    summary = {"style_regression_accuracy": cluster_bootstrap(correct, prompts), "chosen_C": chosen}
    for name, path in SAVED_PREDICTIONS.items():
        other = pd.read_parquet(path).set_index("id").loc[frame.id]
        other_correct = (other.predicted.to_numpy() == frame.model.to_numpy()).astype(float)
        summary[f"{name}_accuracy"] = cluster_bootstrap(other_correct, prompts)
        summary[f"style_minus_{name}"] = cluster_bootstrap(correct - other_correct, prompts)

    (x_std,) = standardise(x_all)
    full = LogisticRegression(C=float(np.median(chosen)), max_iter=5000).fit(x_std, y)
    coef = pd.DataFrame(full.coef_, index=list(LABELS), columns=FEATURES)

    apos = apostrophes(frame)
    RESULTS.mkdir(parents=True, exist_ok=True)
    coef.to_csv(RESULTS / "style_regression_coefficients.csv")
    apos.to_csv(RESULTS / "apostrophes_per_model.csv")
    (RESULTS / "style_regression_summary.json").write_text(json.dumps(summary, indent=2))
    draw(coef)

    print("style regression", fmt_ci(*summary["style_regression_accuracy"]), "C per fold", chosen)
    for name in SAVED_PREDICTIONS:
        print(name, fmt_ci(*summary[f"{name}_accuracy"]),
              "| style minus", name, fmt_ci(*summary[f"style_minus_{name}"]))
    print(apos.round(3).to_string())


if __name__ == "__main__":
    main()
