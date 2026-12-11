"""Blog figure: accuracy before and after DIPPER paraphrasing, drawn as a table.

Two systems: the Part 3 Qwen3.5-0.8B with rank-16 LoRA and a classification head
(`lora-head-selected`), and the Part 1 log-linear model on BPE token indicators. Both are
scored on the same 900 passages (10 per label and fold) and on their DIPPER paraphrases.
Each paraphrase is compared with the prediction for its own source passage.

- Accuracy: the predicted model is the author.
- Correct family: the predicted model is from the same family as the author.

Reads the saved predictions in llm_artifacts/llm/. Writes figures/dipper_table.png.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import FIGURES, GRID, ROOT, TEXT, TEXT2, family, plot_style

ARTIFACTS = ROOT / "llm_artifacts" / "llm"
SYSTEMS = {
    "Qwen3.5-0.8B + LoRA":
        ARTIFACTS / "full-study/job-30231453/runs/qwen3.5-0.8b/lora-head-selected",
    "BPE token indicators +\nlogistic regression":
        ARTIFACTS / "ood-and-robustness/job-30244918/runs/part1-log-linear/bpe-token-indicator",
}
HEADER_FILL = "#eef4fb"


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


def draw() -> None:
    results = {name: scores(path) for name, path in SYSTEMS.items()}
    counts = {r["n"] for r in results.values()}
    if len(counts) != 1:
        raise ValueError(f"The systems use different passage counts: {counts}")
    for name, r in results.items():
        print(f"{name.replace(chr(10), ' ')}: " + ", ".join(
            f"{k} {v * 100:.1f}" for k, v in r.items() if k != "n"))

    plot_style()
    fig = plt.figure(figsize=(6.8, 1.9))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Column centres: accuracy and family before paraphrasing, then after.
    cols = [0.455, 0.605, 0.775, 0.925]
    groups = [("Before paraphrasing", cols[0], cols[1]), ("After paraphrasing", cols[2], cols[3])]
    half = 0.07  # half width of one column
    y_group, y_sub = 0.92, 0.72
    y_head_rule = 0.62
    y_rows = [0.49, 0.25]
    y_bottom_rule = 0.13

    for title, left, right in groups:
        ax.add_patch(plt.Rectangle((left - half, y_bottom_rule), right - left + 2 * half,
                                   y_group - y_bottom_rule + 0.07, color=HEADER_FILL, lw=0,
                                   zorder=0))
        ax.text((left + right) / 2, y_group, title, ha="center", va="center",
                fontsize=9, fontweight="bold")
        ax.plot([left - half + 0.015, right + half - 0.015], [y_group - 0.09] * 2,
                color=TEXT2, lw=0.8)
        for x, sub in zip((left, right), ("Accuracy", "Correct family")):
            ax.text(x, y_sub, sub, ha="center", va="center", fontsize=8.2, color=TEXT2)

    ax.plot([0, 1], [y_head_rule] * 2, color=TEXT2, lw=0.9)
    ax.plot([0, 1], [(y_rows[0] + y_rows[1]) / 2] * 2, color=GRID, lw=0.8)
    ax.plot([0, 1], [y_bottom_rule] * 2, color=TEXT2, lw=0.9)

    for y, (name, r) in zip(y_rows, results.items()):
        ax.text(0.01, y, name, ha="left", va="center", fontsize=8.6, linespacing=1.15)
        values = (r["acc_before"], r["fam_before"], r["acc_after"], r["fam_after"])
        for x, value in zip(cols, values):
            ax.text(x, y, f"{value * 100:.1f}%", ha="center", va="center", fontsize=9.2)

    ax.text(0.01, 0.03,
            f"The same {counts.pop()} passages (10 per author and fold) before and after DIPPER "
            "paraphrasing. Chance accuracy is 5.6%.",
            fontsize=6.8, color=TEXT2, ha="left", va="center")

    fig.savefig(FIGURES / "dipper_table.png", dpi=220, pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    draw()
