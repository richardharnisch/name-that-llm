"""Shared helpers for the style experiments: data, model families, plot style, prompt bootstrap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "style-experiments"
RESULTS = OUT / "results"
FIGURES = OUT / "figures"
FOLDS_CSV = ROOT / "data" / "folds.csv"

LABELS = (
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
)
FAMILIES = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")
LABEL_INDEX = {label: i for i, label in enumerate(LABELS)}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def plot_style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False,
    })


def family(label: str) -> str:
    return next(name for name in FAMILIES if label.startswith(name))


def load_passages() -> pd.DataFrame:
    """The 4,818 Part 1 passages with the Part 1 folds (whole prompts in one fold)."""
    frame = pd.read_csv(FOLDS_CSV)
    frame["y"] = frame["model"].map(LABEL_INDEX)
    return frame.reset_index(drop=True)


def cluster_bootstrap(values: np.ndarray, clusters: np.ndarray, n: int = 2000,
                      seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile interval, resampling whole prompts."""
    values = np.asarray(values, dtype=float)
    uniq, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    rows_by_cluster = [np.flatnonzero(inverse == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    boots = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        boots[b] = values[np.concatenate([rows_by_cluster[k] for k in pick])].mean()
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt_ci(point: float, lo: float, hi: float) -> str:
    return f"{point * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]"
