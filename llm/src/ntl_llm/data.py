"""Cross-validation folds and the evaluation sets of the robustness tests.

An evaluation set is a CSV file with the columns `id`, `source_id`, `fold`, `model` and
`text`. The system of fold k (its demonstrations, or its LoRA adapter) predicts the rows with
`fold == k`. Rows with `fold == -1` share no prompt with the cross-validation data, so the
system of every fold predicts them. This gives 5 scores for every system on every set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ntl_llm.labels import LABELS
from ntl_llm.perturb import PERTURBATIONS

DATA_DIR = Path("data")
RAW_PASSAGES = DATA_DIR / "raw" / "extended-v7" / "passages.csv"
SET_DIR = DATA_DIR / "llm" / "sets"
ALL_FOLDS = -1
SET_COLUMNS = ("id", "source_id", "fold", "model", "text")
DEFAULT_SEED = 42


def load_folds(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read the Part 1 folds.csv. Prompts never cross folds, so validation prompts are new."""
    path = data_dir / "folds.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Create it with `uv run python scripts/split_data.py` "
            "in the repository root."
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["fold"] = frame["fold"].astype(int)
    if set(frame["model"]) != set(LABELS):
        raise ValueError(f"{path} must contain exactly the 18 labels of ntl_llm.labels.LABELS.")
    return frame


def inner_split(training: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve about a fifth of the outer training rows in whole prompt groups."""
    if "prompt_id" not in training or training["prompt_id"].eq("").any():
        raise ValueError("Inner validation requires a prompt_id for every training passage.")
    if training["prompt_id"].nunique() < 5:
        raise ValueError("Inner validation requires at least five training prompts.")
    rows = training.sort_values("id")
    labels = set(LABELS)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=DEFAULT_SEED)
    for fit, validation in splitter.split(rows, rows["model"], groups=rows["prompt_id"]):
        train_rows, validation_rows = rows.iloc[fit], rows.iloc[validation]
        if set(train_rows["model"]) == set(validation_rows["model"]) == labels:
            return train_rows, validation_rows
    raise ValueError("Could not split training prompts with all labels on both sides.")


def fold_validation_set(folds: pd.DataFrame) -> pd.DataFrame:
    """The 'folds' set: every passage once, predicted by the system that did not see it."""
    return folds.assign(source_id=folds["id"]).loc[:, list(SET_COLUMNS)]


def read_set(name: str, folds: pd.DataFrame, set_dir: Path = SET_DIR) -> pd.DataFrame:
    if name == "folds":
        return fold_validation_set(folds)
    path = set_dir / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Build it with `ntl-llm sets {name}`.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["fold"] = frame["fold"].astype(int)
    unknown = set(frame["model"]) - set(LABELS)
    if unknown:
        raise ValueError(f"{path} contains unknown labels: {sorted(unknown)}")
    return frame.loc[:, list(SET_COLUMNS)]


def write_set(frame: pd.DataFrame, name: str, set_dir: Path = SET_DIR) -> Path:
    if frame.empty:
        raise ValueError(f"The set {name} has no rows.")
    if frame["id"].duplicated().any():
        raise ValueError(f"The set {name} has duplicate IDs.")
    set_dir.mkdir(parents=True, exist_ok=True)
    path = set_dir / f"{name}.csv"
    frame.loc[:, list(SET_COLUMNS)].to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def rows_for_fold(frame: pd.DataFrame, fold: int) -> pd.DataFrame:
    return frame[(frame["fold"] == fold) | (frame["fold"] == ALL_FOLDS)].reset_index(drop=True)


def _raw_passages(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Download the data with `uv run python scripts/download_data.py`."
        )
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def ood_train_regen(raw_path: Path = RAW_PASSAGES, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Prompt-source shift: the community reconstruction of the competition's prompts.

    The `train_regen` split answers 150 prompts that are not in folds.csv with the same 18
    models. We keep the rows that pass the dataset's quality funnel for this split, and draw the
    same number of passages for each label (the smallest label count), so that accuracy is not
    driven by the label mix.
    """
    raw = _raw_passages(raw_path)
    rows = raw[(raw["split"] == "train_regen") & (raw["passes_funnel_regen"] == "True")]
    per_label = int(rows.groupby("model").size().min())
    rows = rows.groupby("model", group_keys=False).sample(n=per_label, random_state=seed)
    return rows.assign(source_id=rows["id"], fold=ALL_FOLDS).sort_values("id")


def ood_kimi_nothink(folds: pd.DataFrame, raw_path: Path = RAW_PASSAGES) -> pd.DataFrame:
    """Generation-setting shift for one label: kimi-k3 with its reasoning turned off.

    These passages answer the prompts of the `new` split, which are in folds.csv. A passage goes
    to the fold that holds its prompt, so no system has seen its prompt in training.
    """
    raw = _raw_passages(raw_path)
    rows = raw[(raw["split"] == "new_kimi_nothink") & (raw["passes_funnel"] == "True")]
    prompt_fold = folds.drop_duplicates("prompt_id").set_index("prompt_id")["fold"]
    rows = rows[rows["prompt_id"].isin(prompt_fold.index)]
    return rows.assign(source_id=rows["id"], fold=rows["prompt_id"].map(prompt_fold)).sort_values(
        "id"
    )


def perturbed_set(folds: pd.DataFrame, name: str) -> pd.DataFrame:
    """Apply one perturbation to every validation passage, and keep the changed passages.

    Unchanged passages would make the consistency scores look better than they are.
    """
    function = PERTURBATIONS[name]
    texts = folds["text"].map(function)
    changed = texts.notna() & (texts != folds["text"])
    rows = folds[changed]
    return rows.assign(id=rows["id"] + "~" + name, source_id=rows["id"], text=texts[changed])


def sample_per_fold_and_label(
    folds: pd.DataFrame, per_label: int, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    """Draw the same number of validation passages for each fold and label."""
    smallest = int(folds.groupby(["fold", "model"]).size().min())
    if per_label > smallest:
        raise ValueError(f"Each fold and label has only {smallest} passages; use at most that.")
    rng = np.random.default_rng(seed)
    parts = [
        group.iloc[np.sort(rng.choice(len(group), size=per_label, replace=False))]
        for _, group in folds.sort_values("id").groupby(["fold", "model"])
    ]
    return pd.concat(parts, ignore_index=True)
