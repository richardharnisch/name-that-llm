"""Blog figure: Part 2 encoder results.

Two panels from the Part 2 experiments:

- LSTM readout at 300d: last state, mean states, and the hybrid, for GloVe and fastText
  (20 epochs, seed 42).
- Mean pooling vs LSTM at three training budgets: 25 epochs, early stopping, and 200 fixed
  epochs (means over three seeds).

The numbers are the ones in findings.md, Part 2. The run directories behind them are not
in this checkout. Writes figures/part2_results.png.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, GRID, TEXT, TEXT2, plot_style

POOL = "#a8c8e8"
LSTM = "#257de0"
GRAY = "#c9c9c9"


def style_axes(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)


def vlabels(ax: plt.Axes, x: np.ndarray, values: np.ndarray, offset: float = 0.35) -> None:
    for xi, value in zip(x, values):
        ax.text(xi, value + offset, f"{value:.1f}", ha="center", va="bottom",
                fontsize=7.4, color=TEXT)


def panel_readout(ax: plt.Axes) -> None:
    groups = ["GloVe 300d", "fastText 300d"]
    readouts = ["Last state", "Mean states", "Hybrid"]
    values = np.array([[17.41, 26.40, 24.12],
                       [8.43, 26.19, 25.37]])
    colors = [GRAY, LSTM, POOL]
    x = np.arange(len(groups))
    w = 0.26
    for j, (name, color) in enumerate(zip(readouts, colors)):
        offset = (j - 1) * w
        ax.bar(x + offset, values[:, j], w, color=color, label=name)
        vlabels(ax, x + offset, values[:, j], offset=0.25)
    ax.set_xticks(x, groups, fontsize=8.5)
    ax.set_ylim(0, 36)
    ax.set_yticks(np.arange(0, 36, 5))
    ax.set_ylabel("Accuracy (%)", fontsize=9)
    ax.set_title("LSTM readout (300d, 20 epochs)", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.5, ncol=1, handlelength=1.0,
              handleheight=0.9, borderaxespad=0.3)
    style_axes(ax)


def panel_budget(ax: plt.Axes) -> None:
    groups = ["25 epochs", "Early stop", "200 epochs"]
    pool = np.array([23.23, 29.11, 30.17])
    lstm = np.array([27.50, 24.27, 25.15])
    x = np.arange(len(groups))
    w = 0.36
    ax.bar(x - w / 2, pool, w, color=POOL, label="Mean pooling")
    ax.bar(x + w / 2, lstm, w, color=LSTM, label="LSTM")
    vlabels(ax, x - w / 2, pool, offset=0.4)
    vlabels(ax, x + w / 2, lstm, offset=0.4)
    ax.set_xticks(x, groups, fontsize=8.5)
    ax.set_ylim(0, 35)
    ax.set_ylabel("Accuracy (%)", fontsize=9)
    ax.set_title("Mean pooling vs LSTM across training budgets", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.5, handlelength=1.0, handleheight=0.9)
    style_axes(ax)


def draw() -> None:
    plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.19, wspace=0.28)

    panel_readout(axes[0])
    panel_budget(axes[1])

    fig.text(0.075, 0.02,
             "Five prompt-grouped folds. Left: 20 epochs, seed 42. "
             "Right: means over three seeds. Source: findings.md, Part 2.",
             fontsize=6.8, color=TEXT2, ha="left")

    fig.savefig(FIGURES / "part2_results.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    draw()
