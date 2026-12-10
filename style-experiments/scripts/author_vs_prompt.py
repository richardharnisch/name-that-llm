"""Figure 2: share of variance explained by the LLM author versus by the prompt.

Uses the 239 prompts that all 18 models answered (one passage per prompt x model cell, 4,302
passages). For every feature, the values are rank-transformed and split with an additive
two-way ANOVA (no interaction): eta2 = SS_author / SS_total and SS_prompt / SS_total.
Features: the 25 style features, and the first five principal components of the
all-mpnet-base-v2 meaning vectors (run embed.py first).

Writes results/author_vs_prompt_variance.csv and figures/exp2_author_vs_prompt_variance.png.
"""

from __future__ import annotations

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import FIGURES, LABELS, RESULTS, TEXT, TEXT2, load_passages, plot_style
from features import FEATURES

LABELLED = {  # feature: (label, label offset in points, horizontal alignment)
    "straight_apostrophe": ("straight apostrophes", (6, 2), "left"),
    "em_dash": ("em dashes", (6, 3), "left"),
    "curly_apostrophe": ("curly apostrophes", (6, -5), "left"),
    "mean_sentence_len": ("sentence length", (0, 10), "center"),
    "mean_word_len": ("word length", (5, 6), "left"),
    "flesch_reading_ease": ("Flesch ease", (6, -2), "left"),
}
BLUE, ORANGE = "#257de0", "#f47230"


def eta_squared(values: np.ndarray, prompts: np.ndarray, models: np.ndarray) -> tuple[float, float]:
    """Additive two-way decomposition for a balanced prompts x models design (1 obs per cell)."""
    df = pd.DataFrame({"v": values, "p": prompts, "m": models})
    grand = df.v.mean()
    total = ((df.v - grand) ** 2).sum()
    ss_m = (df.groupby("m").v.transform("mean") - grand).pow(2).sum()
    ss_p = (df.groupby("p").v.transform("mean") - grand).pow(2).sum()
    return float(ss_m / total), float(ss_p / total)


def decompose() -> pd.DataFrame:
    frame = load_passages()
    feats = pd.read_parquet(RESULTS / "style_features.parquet")
    assert (feats.id == frame.id).all()
    data = pd.concat([frame, feats[FEATURES]], axis=1)
    per_prompt = data.groupby("prompt_id")["model"].nunique()
    bal = data[data.prompt_id.isin(per_prompt[per_prompt == len(LABELS)].index)]
    bal = bal.sort_values(["prompt_id", "model"])
    prompts, models = bal.prompt_id.to_numpy(), bal.model.to_numpy()

    rows = []
    for f in FEATURES:
        em, ep = eta_squared(stats.rankdata(bal[f].to_numpy()), prompts, models)
        rows.append({"feature": f, "kind": "style", "eta2_author": em, "eta2_prompt": ep})

    x = np.load(RESULTS / "emb" / "mpnet-orig.npz")["x"][:, 0, :].astype(np.float32)
    xb = x[bal.index.to_numpy()]
    xb = xb - xb.mean(0)
    _, _, vt = np.linalg.svd(xb, full_matrices=False)
    pcs = xb @ vt[:5].T
    for k in range(5):
        em, ep = eta_squared(stats.rankdata(pcs[:, k]), prompts, models)
        rows.append({"feature": f"meaning PC{k + 1}", "kind": "meaning", "eta2_author": em,
                     "eta2_prompt": ep})
    print(f"{bal.prompt_id.nunique()} prompts, {len(bal)} passages")
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> None:
    plot_style()
    plt.rcParams.update({"font.size": 10})
    style = table[table.kind == "style"].set_index("feature")
    meaning = table[table.kind == "meaning"]

    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=1.2, ls="--", zorder=1)
    ax.scatter(style.eta2_prompt, style.eta2_author, s=45, color=BLUE, edgecolor="white",
               lw=0.8, zorder=3, label="style feature (25)")
    for f, (label, offset, ha) in LABELLED.items():
        r = style.loc[f]
        ax.annotate(label, (r.eta2_prompt, r.eta2_author), xytext=offset, ha=ha, va="center",
                    textcoords="offset points", fontsize=9.5, color=TEXT, zorder=4,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    ax.scatter(meaning.eta2_prompt, meaning.eta2_author, s=45, marker="s", color=ORANGE,
               edgecolor="white", lw=0.8, zorder=3, label="meaning (mpnet PC1–5)", clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ticks, names = [0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"]
    ax.set_xticks(ticks, names)
    ax.set_yticks(ticks, names)
    ax.tick_params(labelsize=9.5)
    ax.set_xlabel("share of variance explained by prompt", fontsize=10.5)
    ax.set_ylabel("share of variance explained by LLM author", fontsize=10.5)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9.5, handletextpad=0.3, borderaxespad=0.2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "exp2_author_vs_prompt_variance.png")
    plt.close(fig)


def main() -> None:
    table = decompose()
    table.to_csv(RESULTS / "author_vs_prompt_variance.csv", index=False)
    print(table.round(3).to_string(index=False))
    draw(table)


if __name__ == "__main__":
    main()
