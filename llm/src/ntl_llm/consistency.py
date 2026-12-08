"""Consistency under paraphrastic and surface perturbations (project question 4).

Compares the predictions of one system on the original passages with its predictions on the
same passages after a perturbation. The `source_id` column links a perturbed passage to its
original. The variant sets contain only the passages that the perturbation changed, so an
unchanged prediction is a real match, not a passage the perturbation did not touch.
"""

import json
from pathlib import Path

import pandas as pd


def consistency(original: pd.DataFrame, variant: pd.DataFrame, name: str) -> dict:
    left = original.set_index("source_id")
    right = variant.set_index("source_id")
    shared = left.index.intersection(right.index)
    if shared.empty:
        raise ValueError("The two prediction files share no source_id.")
    left, right = left.loc[shared], right.loc[shared]
    changed = (left["predicted"] != right["predicted"]).to_numpy()
    result = {
        "variant": name,
        "passages": len(shared),
        "consistency": float(1 - changed.mean()),
        "accuracy_before": float((left["predicted"] == left["label"]).mean()),
        "accuracy_after": float((right["predicted"] == right["label"]).mean()),
        "stayed_right": float(
            ((left["predicted"] == left["label"]) & ~changed).sum() / len(shared)
        ),
        "became_wrong": float(((left["predicted"] == left["label"]) & changed).sum() / len(shared)),
        "became_right": float(((left["predicted"] != left["label"]) & changed).sum() / len(shared)),
    }
    if "p_correct@T1_p1" in left.columns and "p_correct@T1_p1" in right.columns:
        both = left["p_correct@T1_p1"].to_numpy() * right["p_correct@T1_p1"].to_numpy()
        result["expected_consistency"] = float(both.mean())
    return result


def by_family(original: pd.DataFrame, variant: pd.DataFrame) -> pd.DataFrame:
    """Consistency per true-label family, for the discussion of which models are affected."""
    from ntl_llm.labels import family

    left = original.set_index("source_id")
    right = variant.set_index("source_id").loc[left.index.intersection(variant["source_id"])]
    left = left.loc[right.index]
    rows = []
    for label, group in left.groupby("label"):
        changed = group["predicted"] != right.loc[group.index, "predicted"]
        rows.append(
            {
                "label": label,
                "family": family(label),
                "passages": len(group),
                "consistency": float(1 - changed.mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("consistency")


def report(
    original_path: Path, variant_paths: list[Path], output: Path | None = None
) -> list[dict]:
    original = pd.read_parquet(original_path)
    results = []
    for path in variant_paths:
        variant = pd.read_parquet(path)
        name = path.parts[-3] if path.parts[-3] != "runs" else path.parent.name
        results.append(consistency(original, variant, name))
        frame = by_family(original, variant)
        worst = frame.head(3)["label"].tolist()
        results[-1]["least_consistent_labels"] = worst
        print(json.dumps(results[-1], indent=2))
        print(f"least consistent labels: {', '.join(worst)}")
    if output:
        payload = {
            "original": str(original_path),
            "results": results,
            "by_label": {
                r["variant"]: by_family(original, pd.read_parquet(p)).to_dict("records")
                for r, p in zip(results, variant_paths, strict=True)
            },
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
        print(f"Saved {output}")
    return results
