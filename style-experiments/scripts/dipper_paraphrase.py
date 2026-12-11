"""Blog figure: accuracy before and after DIPPER paraphrasing, as grouped columns.

Two systems: the Part 3 Qwen3.5-0.8B with rank-16 LoRA and a classification head
(`lora-head-selected`), and the Part 1 log-linear model on BPE token indicators. Both are
scored on the same 900 passages (10 per label and fold) and on their DIPPER paraphrases.
Each paraphrase is compared with the prediction for its own source passage.

- Accuracy: the predicted model is the author.
- Correct family: the predicted model is from the same family as the author.

One panel per system. Each panel has a "before" and an "after" group, with one column for
accuracy and one for correct family.

Reads the saved predictions in llm_artifacts/llm/. Writes figures/dipper_paraphrase.png.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES, GRID, ROOT, TEXT, family, plot_style

ARTIFACTS = ROOT / "llm_artifacts" / "llm"
SYSTEMS = {
    "Qwen3.5-0.8B + LoRA":
        ARTIFACTS / "full-study/job-30231453/runs/qwen3.5-0.8b/lora-head-selected",
    "BPE token indicators + logistic regression":
        ARTIFACTS / "ood-and-robustness/job-30244918/runs/part1-log-linear/bpe-token-indicator",
}
ACCURACY = "#257de0"
FAMILY = "#a8c8e8"


def scores(run_dir) -> dict[str, float]:
    original = pd.read_parquet(run_dir / "folds" / "predictions.parquet").set_index("id")
    paraphrased = pd.read_parquet(run_dir / "paraphrase-dipper" / "predictions.parquet")
    rows = paraphrased.join(original["predicted"].rename("original"), on="source_id")
    if rows["original"].isna().any():
        raise ValueError(f"{run_dir}: paraphrases without a source prediction")
    author_family = rows["label"].map(family)
    return {
        "n": len(rows),
        "acc_before": (rows["original"] == rows["label"]).mean(),
        "fam_before": (rows["original"].map(family) == author_family).mean(),
        "acc_after": (rows["predicted"] == rows["label"]).mean(),
        "fam_after": (rows["predicted"].map(family) == author_family).mean(),
    }


def vlabels(ax: plt.Axes, x: np.ndarray, values: np.ndarray) -> None:
    for xi, value in zip(x, values):
        ax.text(xi, value + 1.2, f"{value:.1f}", ha="center", va="bottom",
                fontsize=7.4, color=TEXT)


def panel(ax: plt.Axes, title: str, r: dict[str, float]) -> None:
    groups = ["Before paraphrasing", "After paraphrasing"]
    accuracy = np.array([r["acc_before"], r["acc_after"]]) * 100
    correct_family = np.array([r["fam_before"], r["fam_after"]]) * 100
    x = np.arange(len(groups))
    w = 0.36
    ax.bar(x - w / 2, accuracy, w, color=ACCURACY, label="Accuracy")
    ax.bar(x + w / 2, correct_family, w, color=FAMILY, label="Correct family")
    vlabels(ax, x - w / 2, accuracy)
    vlabels(ax, x + w / 2, correct_family)
    ax.set_xticks(x, groups, fontsize=8.5)
    ax.set_ylim(0, 80)
    ax.set_title(title, loc="left", fontsize=10)
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)


def draw() -> None:
    results = {name: scores(path) for name, path in SYSTEMS.items()}
    counts = {r["n"] for r in results.values()}
    if len(counts) != 1:
        raise ValueError(f"The systems use different passage counts: {counts}")
    for name, r in results.items():
        print(f"{name}: " + ", ".join(f"{k} {v * 100:.1f}" for k, v in r.items() if k != "n"))

    plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.12, wspace=0.12)
    for ax, (name, r) in zip(axes, results.items()):
        panel(ax, name, r)
    axes[0].set_ylabel("Share of passages (%)", fontsize=9)
    axes[0].legend(loc="upper right", fontsize=7.5, handlelength=1.0, handleheight=0.9)

    fig.savefig(FIGURES / "dipper_paraphrase.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    draw()
