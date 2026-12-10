"""Blog figure: the Part 1 baseline grid (3 models x 3 encoders).

Mean validation accuracy and fold SD over the five prompt-grouped folds. The numbers are
the ones in findings.md, section 1 ("Baseline grid (3 models x 3 encoders)"); the run
directories behind them are not in this checkout.

Writes figures/exp1_baseline_grid.png.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, GRID, TEXT, plot_style

ENCODERS = ("Bag of words", "Token indicators", "TF-IDF")
MODELS = ("Log-linear", "MLP", "Linear SVM")

# Rows are models, columns are encoders. findings.md, section 1.
ACCURACY = np.array([
    [29.4, 30.4, 28.4],  # Log-linear
    [29.7, 28.1, 26.9],  # MLP
    [29.1, 29.2, 27.4],  # SVM
])
STD = np.array([
    [2.7, 2.7, 1.8],
    [2.1, 2.0, 2.1],
    [2.0, 2.2, 1.8],
])

BLUE = "#257de0"
ORANGE = "#f47230"
COLORS = ("#a8c8e8", BLUE, "#c9c9c9")
WIDTH = 0.24


def draw() -> None:
    plot_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    fig.subplots_adjust(top=0.93, bottom=0.15, left=0.10, right=0.98)
    x = np.arange(len(MODELS))

    best = np.unravel_index(ACCURACY.argmax(), ACCURACY.shape)

    for j in range(len(ENCODERS)):
        offset = (j - 1) * (WIDTH + 0.02)
        values = ACCURACY[:, j]
        errors = STD[:, j]
        for i in range(len(MODELS)):
            highlighted = (i, j) == best
            ax.bar(
                x[i] + offset, values[i], WIDTH,
                yerr=errors[i], capsize=3,
                color=ORANGE if highlighted else COLORS[j],
                edgecolor=TEXT if highlighted else "none",
                linewidth=1.2 if highlighted else 0,
                error_kw={"ecolor": TEXT if highlighted else "#6b6b6b",
                          "elinewidth": 0.9, "capthick": 0.9},
                zorder=3,
            )
            ax.text(
                x[i] + offset, values[i] + errors[i] + 0.25, f"{values[i]:.1f}",
                ha="center", va="bottom", fontsize=8.5,
                color=TEXT, fontweight="bold" if highlighted else "normal",
                zorder=4,
            )

    ax.set_xticks(x, MODELS, fontsize=10, color=TEXT)
    ax.set_ylabel("Validation accuracy (%)", fontsize=9.5)
    ax.set_xlabel("Classifier", fontsize=9.5)
    ax.set_ylim(22, 34)
    ax.set_yticks(np.arange(22, 35, 2))
    ax.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=0, pad=4)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=ORANGE, edgecolor=TEXT, linewidth=1.2))
    ax.legend(handles, [*ENCODERS, "Best combination"],
              loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=4, fontsize=8.5, handlelength=1.1, handleheight=0.9,
              columnspacing=1.5)

    fig.savefig(FIGURES / "exp1_baseline_grid.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    draw()
