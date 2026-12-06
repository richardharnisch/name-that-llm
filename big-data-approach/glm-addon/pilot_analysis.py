"""Pilot of the GLM add-on: features, 3-class head, combination with the base model, result table.

Inputs: passages.parquet from prepare_pilot.py and the token scores of the two GLM models
(scorer/glm_score.cpp output). Runs on a laptop.

Steps (all fixed in advance, nothing tuned on these passages):
1. Features per passage, per GLM model: mean, std and 10th percentile of the token log-probs, mean
   entropy, top-1 rate. Plus the two differences GLM-5.3 minus Flash (mean log-prob, mean entropy),
   the base model's log p(glm-5.3), log p(glm-5.3-flash), log(1 - m), and log(number of tokens).
2. Head: StandardScaler + multinomial LogisticRegression (C = 1, balanced class weights), classes
   glm-5.3 / glm-5.3-flash / not-glm. Out-of-fold predictions from 5-fold GroupKFold by prompt.
3. Combination: the head output q replaces the GLM part of the base distribution p:
   p'_k = q_k for the two GLM classes, q_not * p_k / (1 - m) for the other 16.
4. Control: the same head with only the base-model features. The gain of the full head over the
   control is what the GLM likelihood features add.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
GLM = ["glm-5.3", "glm-5.3-flash"]
HEAD_CLASSES = ["glm-5.3", "glm-5.3-flash", "not-glm"]
BASE_FEATURES = ["base_log_p_glm53", "base_log_p_flash", "base_log_1m"]


def token_features(scores, name):
    """Per-passage statistics of one model's token scores."""
    g = scores.groupby("id")
    out = pd.DataFrame({
        f"{name}_mean_lp": g["logprob"].mean(),
        f"{name}_std_lp": g["logprob"].std().fillna(0),
        f"{name}_p10_lp": g["logprob"].quantile(0.10),
        f"{name}_mean_H": g["entropy"].mean(),
        f"{name}_top1": g["top1"].mean(),
        f"{name}_T": g.size(),
    })
    out.index = out.index.astype(str)
    return out


def build_features(passages, flash, glm53):
    labels = [c[2:] for c in passages.columns if c.startswith("p_")]
    p = passages[[f"p_{x}" for x in labels]].to_numpy()
    p = p / p.sum(1, keepdims=True)
    i53, ifl = labels.index("glm-5.3"), labels.index("glm-5.3-flash")
    m = p[:, i53] + p[:, ifl]
    eps = 1e-9
    f = pd.DataFrame({"id": passages["id"].astype(str),
                      "base_log_p_glm53": np.log(p[:, i53] + eps),
                      "base_log_p_flash": np.log(p[:, ifl] + eps),
                      "base_log_1m": np.log(1 - m + eps)})
    f = f.join(token_features(flash, "flash"), on="id").join(token_features(glm53, "glm53"), on="id")
    if f.isna().any().any():
        raise SystemExit("Some passages have no token scores; did both scorer runs finish?")
    f["d_mean_lp"] = f["glm53_mean_lp"] - f["flash_mean_lp"]
    f["d_mean_H"] = f["glm53_mean_H"] - f["flash_mean_H"]
    f["log_T"] = np.log(f["flash_T"])
    f = f.drop(columns=["flash_T", "glm53_T"])
    return f, p, labels


def oof_head(X, y, groups, folds, seed):
    """Out-of-fold class probabilities (columns in HEAD_CLASSES order)."""
    q = np.zeros((len(y), 3))
    for train, test in GroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y, groups):
        head = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
        head.fit(X[train], y[train])
        q[np.ix_(test, head.named_steps["logisticregression"].classes_)] = head.predict_proba(X[test])
    return q


def combine(p, q, i53, ifl):
    m = p[:, i53] + p[:, ifl]
    out = p * (q[:, 2] / np.maximum(1 - m, 1e-9))[:, None]
    out[:, i53], out[:, ifl] = q[:, 0], q[:, 1]
    return out


def summary(y_true, pred, labels):
    i53, ifl = labels.index("glm-5.3"), labels.index("glm-5.3-flash")
    three = lambda a: np.where(a == i53, 0, np.where(a == ifl, 1, 2))
    rec = lambda k: float((pred[y_true == k] == k).mean()) if (y_true == k).any() else float("nan")
    return {"acc_18": float((pred == y_true).mean()), "recall_glm53": rec(i53), "recall_flash": rec(ifl),
            "acc_3way": float((three(pred) == three(y_true)).mean()),
            "recall_not_glm": float((three(pred)[three(y_true) == 2] == 2).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passages", default=str(HERE / "results" / "passages.parquet"))
    parser.add_argument("--flash", default=str(HERE / "results" / "scores-flash.tsv"))
    parser.add_argument("--glm53", default=str(HERE / "results" / "scores-glm53.tsv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-prefix", default=str(HERE / "results" / "pilot"))
    args = parser.parse_args()

    passages = pd.read_parquet(args.passages)
    passages["id"] = passages["id"].astype(str)
    read = lambda path: pd.read_csv(path, sep="\t", dtype={"id": str})
    feats, p, labels = build_features(passages, read(args.flash), read(args.glm53))
    i53, ifl = labels.index("glm-5.3"), labels.index("glm-5.3-flash")
    y18 = passages["label"].map({x: i for i, x in enumerate(labels)}).to_numpy()
    y3 = np.where(y18 == i53, 0, np.where(y18 == ifl, 1, 2))
    groups = passages["group"].to_numpy()
    feature_cols = [c for c in feats.columns if c != "id"]

    q_full = oof_head(feats[feature_cols].to_numpy(), y3, groups, args.folds, args.seed)
    q_ctrl = oof_head(feats[BASE_FEATURES].to_numpy(), y3, groups, args.folds, args.seed)
    preds = {"base": p.argmax(1),
             "control (base features only)": combine(p, q_ctrl, i53, ifl).argmax(1),
             "add-on (base + GLM features)": combine(p, q_full, i53, ifl).argmax(1)}
    rows = {name: summary(y18, pred, labels) for name, pred in preds.items()}

    # Paired test on the 18-class decisions: passages fixed vs broken by the add-on.
    tests = {}
    for ref in ("base", "control (base features only)"):
        a, b = preds[ref] == y18, preds["add-on (base + GLM features)"] == y18
        fixed, broken = int((~a & b).sum()), int((a & ~b).sum())
        tests[ref] = {"fixed": fixed, "broken": broken,
                      "p_value": float(binomtest(fixed, fixed + broken).pvalue) if fixed + broken else 1.0}

    is_glm = (y3 < 2).astype(int)
    auc = {c: float(roc_auc_score(is_glm, feats[c])) for c in feature_cols}

    result = {"n": int(len(y18)), "n_glm53": int((y3 == 0).sum()), "n_flash": int((y3 == 1).sum()),
              "rows": rows, "paired_tests_add_on_vs": tests, "auc_glm_vs_not": auc}
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(f"{args.out_prefix}-results.json", "w"), indent=2)
    feats.to_parquet(f"{args.out_prefix}-features.parquet", index=False)

    lines = [f"Pilot: {result['n']} val passages with GLM mass >= TAU "
             f"({result['n_glm53']} glm-5.3, {result['n_flash']} glm-5.3-flash). Out-of-fold, {args.folds} folds by prompt.",
             "", "| System | 18-class acc | glm-5.3 recall | flash recall | not-GLM recall | 3-way acc |",
             "|---|---|---|---|---|---|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['acc_18']:.3f} | {r['recall_glm53']:.3f} | {r['recall_flash']:.3f} | "
                     f"{r['recall_not_glm']:.3f} | {r['acc_3way']:.3f} |")
    lines += ["", "Add-on against the others (18-class decisions on the same passages):", ""]
    for ref, t in tests.items():
        lines.append(f"- vs {ref}: {t['fixed']} fixed, {t['broken']} broken, exact binomial p = {t['p_value']:.3f}")
    lines += ["", "Single-feature AUC, GLM (either) vs not-GLM (0.5 = no signal; below 0.5 = signal in the other direction):",
              ""] + [f"- {c}: {v:.3f}" for c, v in sorted(auc.items(), key=lambda kv: -abs(kv[1] - 0.5))]
    text = "\n".join(lines)
    open(f"{args.out_prefix}-table.md", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
