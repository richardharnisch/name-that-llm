"""Zero-shot and few-shot classification of Open Pool passages with the Claude API.

Purpose: a reference point for what a strong general model does on the 18-class task without
training. The passages are the first --n rows of the same 5,000-row test sample that the Qwen3 and
DistilRoBERTa runs score (test split, sample(5000, random_state=42)), so the results can be compared
on the same ids.

Modes:
- zero: the prompt gives the task and the 18 label names only.
- few:  the prompt also gives --shots examples per class from the train split (prompt-disjoint from
        test). The examples are in the system prompt with prompt caching, so they are paid in full
        once and then at the cache-read price.

The answer is constrained to one of the 18 labels by structured output (JSON schema with an enum).
Results go to results/<mode>-<model>-n<N>.jsonl, one line per passage, with the token usage and cost.
A run that stops can be started again with the same arguments: passages already done are skipped.

Usage (from the repo root):
  uv run --with anthropic python big-data-approach/claude-api/classify.py --mode zero --n 20 --dry-run
  uv run --with anthropic python big-data-approach/claude-api/classify.py --mode zero --n 20
  uv run --with anthropic python big-data-approach/claude-api/classify.py --mode few --n 500
  uv run --with anthropic python big-data-approach/claude-api/classify.py --mode few --n 500 --summary-only
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
POOL = HERE.parent / "data" / "pool.parquet"

# USD per million tokens: input, cache write (5 min), cache read, output. From the Anthropic price
# list (December 2026). claude-opus-4-8 is here because it can serve a request as the fallback model.
PRICES = {
    "claude-opus-5-5": (4.00, 5.00, 0.20, 20.00),
    "claude-sonnet-5-5": (2.00, 2.50, 0.10, 10.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
    "claude-opus-4-8": (5.00, 6.25, 0.50, 25.00),
}

TASK = """You identify which language model wrote a passage. Each passage was written by exactly one of these {k} models, in answer to a writing prompt that is not shown:

{labels}

Some models are close relatives (for example two sizes or versions of one family), so look at style, word choice, formatting, punctuation, typical phrases and length habits, not only at the topic. Give the single most likely model."""

SHOT = "<example>\n<passage>\n{text}\n</passage>\n<model>{label}</model>\n</example>"


def cost(usage, model):
    p_in, p_write, p_read, p_out = PRICES.get(model, PRICES["claude-opus-5-5"])
    return (usage["input_tokens"] * p_in + usage["cache_creation_input_tokens"] * p_write
            + usage["cache_read_input_tokens"] * p_read + usage["output_tokens"] * p_out) / 1e6


def load_data(pool_path, n, shots, seed):
    frame = pd.read_parquet(pool_path, columns=["id", "text", "model", "split"])
    labels = sorted(frame["model"].unique())
    test = frame[frame["split"] == "test"]
    test = test.sample(min(5000, len(test)), random_state=seed).head(n)
    train = frame[frame["split"] == "train"]
    examples = (train.groupby("model", group_keys=False).sample(shots, random_state=seed)
                if shots else train.head(0))
    # Mix the order of the examples so that no class is always first or last.
    examples = examples.sample(frac=1, random_state=seed)
    return labels, test, examples


def build_system(labels, examples):
    blocks = [{"type": "text", "text": TASK.format(k=len(labels), labels="\n".join(f"- {x}" for x in labels))}]
    if len(examples):
        shots = "\n\n".join(SHOT.format(text=t, label=m) for t, m in zip(examples["text"], examples["model"]))
        blocks.append({"type": "text", "text": f"Labelled examples, {len(examples)} in total:\n\n{shots}",
                       "cache_control": {"type": "ephemeral"}})
    return blocks


def schema(labels):
    return {"type": "json_schema", "schema": {
        "type": "object", "properties": {"model": {"type": "string", "enum": labels}},
        "required": ["model"], "additionalProperties": False}}


def user_message(text):
    return f"<passage>\n{text}\n</passage>\n\nWhich model wrote this passage?"


async def classify_one(client, args, system, out_format, row, lock, out_file, totals):
    import anthropic

    async with lock["sem"]:
        try:
            r = await client.beta.messages.create(
                model=args.model, max_tokens=args.max_tokens, system=system,
                messages=[{"role": "user", "content": user_message(row.text)}],
                output_config={"effort": args.effort, "format": out_format},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except anthropic.APIStatusError as e:
            print(f"  {row.id}: API error {e.status_code}: {e.message}", flush=True)
            return
        except anthropic.APIConnectionError as e:
            print(f"  {row.id}: connection error: {e}", flush=True)
            return
    u = r.usage
    usage = {k: getattr(u, k, 0) or 0 for k in
             ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    pred = None
    if r.stop_reason == "refusal":
        status = "refusal"
    else:
        text = next((b.text for b in r.content if b.type == "text"), "")
        try:
            pred, status = json.loads(text)["model"], "ok"
        except (json.JSONDecodeError, KeyError, TypeError):
            status = f"bad_output:{r.stop_reason}"
    rec = {"id": str(row.id), "true": row.model, "pred": pred, "status": status, "served_by": r.model,
           **usage, "cost_usd": cost(usage, r.model)}
    async with lock["io"]:
        out_file.write(json.dumps(rec) + "\n")
        out_file.flush()
        totals["n"] += 1
        totals["cost"] += rec["cost_usd"]
        totals["correct"] += pred == row.model
        if totals["n"] % 25 == 0 or totals["n"] == totals["todo"]:
            print(f"  {totals['n']}/{totals['todo']} done, running acc {totals['correct'] / totals['n']:.3f}, "
                  f"cost so far ${totals['cost']:.2f}", flush=True)


def summary(path, labels, predictions_npz=None):
    recs = pd.read_json(path, lines=True, dtype={"id": str})
    ok = recs[recs["status"] == "ok"]
    print(f"\n{path.name}: {len(recs)} passages, {len(ok)} with a valid answer, "
          f"{(recs['status'] == 'refusal').sum()} refusals, other: {(~recs['status'].isin(['ok', 'refusal'])).sum()}")
    if (recs["served_by"] != recs["served_by"].mode()[0]).any():
        print("served by:", recs["served_by"].value_counts().to_dict())
    lookup = {x: i for i, x in enumerate(labels)}
    # A missing answer counts as wrong.
    y = recs["true"].map(lookup).to_numpy()
    p = recs["pred"].map(lookup).fillna(-1).astype(int).to_numpy()
    out = {"n": len(recs), "acc": float((p == y).mean()),
           "balanced_acc": float(balanced_accuracy_score(y, p)) if len(set(y)) > 1 else float("nan"),
           "macro_f1": float(f1_score(y, p, labels=list(range(len(labels))), average="macro", zero_division=0)),
           "cost_usd": float(recs["cost_usd"].sum()), "cost_per_passage_usd": float(recs["cost_usd"].mean()),
           "mean_tokens": {k: float(recs[k].mean()) for k in
                           ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}}
    print(f"accuracy {out['acc']:.3f}, balanced accuracy {out['balanced_acc']:.3f}, macro F1 {out['macro_f1']:.3f}")
    print(f"cost ${out['cost_usd']:.2f} in total, ${out['cost_per_passage_usd']:.4f} per passage; "
          f"mean tokens per call: " + ", ".join(f"{k.replace('_input_tokens', '').replace('_tokens', '')} "
                                                 f"{v:.0f}" for k, v in out["mean_tokens"].items()))
    if predictions_npz:
        d = np.load(predictions_npz, allow_pickle=True)
        base = pd.Series(np.asarray(d["test_proba"]).argmax(1), index=[str(x) for x in d["test_id"]])
        common = recs[recs["id"].isin(base.index)]
        if len(common):
            b = base.loc[common["id"]].to_numpy()
            yc = common["true"].map(lookup).to_numpy()
            pc = common["pred"].map(lookup).fillna(-1).astype(int).to_numpy()
            out["same_ids_vs"] = {"file": str(predictions_npz), "n": len(common),
                                  "claude_acc": float((pc == yc).mean()), "base_acc": float((b == yc).mean())}
            print(f"same {len(common)} passages: Claude {out['same_ids_vs']['claude_acc']:.3f}, "
                  f"{Path(predictions_npz).name} {out['same_ids_vs']['base_acc']:.3f}")
    recall = {x: float((p[y == i] == i).mean()) for i, x in enumerate(labels) if (y == i).any()}
    print("recall per class:", ", ".join(f"{k} {v:.2f}" for k, v in sorted(recall.items(), key=lambda kv: kv[1])))
    out["recall"] = recall
    json.dump(out, open(path.with_suffix(".summary.json"), "w"), indent=2)
    return out


async def main_async(args):
    import anthropic

    labels, test, examples = load_data(args.pool, args.n, args.shots if args.mode == "few" else 0, args.seed)
    system, out_format = build_system(labels, examples), schema(labels)
    name = f"{args.mode}{args.shots if args.mode == 'few' else ''}-{args.model}-n{args.n}"
    out_path = Path(args.results_dir) / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_json(out_path, lines=True, dtype={"id": str})["id"]) if out_path.exists() and out_path.stat().st_size else set()
    todo = test[~test["id"].astype(str).isin(done)]
    print(f"{name}: {len(test)} passages, {len(done)} already done, {len(todo)} to do; "
          f"{len(examples)} examples in the prompt")

    client = anthropic.AsyncAnthropic()
    if args.dry_run:
        # Count the tokens of the full prompt for one passage and estimate the cost of the run.
        # Output tokens are not known before a run: thinking cannot be turned off on Opus 5.5, so
        # the estimate uses --guess-output; a run of 20 passages gives the real number.
        c = await client.messages.count_tokens(
            model=args.model, system=system, messages=[{"role": "user", "content": user_message(test.iloc[0].text)}])
        prefix = await client.messages.count_tokens(
            model=args.model, system=system, messages=[{"role": "user", "content": "x"}])
        cached = prefix.input_tokens if args.mode == "few" else 0
        per = {"input_tokens": c.input_tokens - cached, "cache_creation_input_tokens": 0,
               "cache_read_input_tokens": cached, "output_tokens": args.guess_output}
        each = cost(per, args.model)
        print(f"prompt tokens for one passage: {c.input_tokens} ({cached} of them cacheable)")
        print(f"estimated cost: ${each:.4f} per passage, ${each * len(todo):.2f} for {len(todo)} passages "
              f"(assumes {args.guess_output} output tokens per call)")
        return

    lock = {"sem": asyncio.Semaphore(args.concurrency), "io": asyncio.Lock()}
    totals = {"n": 0, "cost": 0.0, "correct": 0, "todo": len(todo)}
    with open(out_path, "a") as f:
        rows = list(todo.itertuples())
        if args.mode == "few" and rows:
            # One call first, so the examples are in the cache before the parallel calls start.
            await classify_one(client, args, system, out_format, rows[0], lock, f, totals)
            rows = rows[1:]
        await asyncio.gather(*(classify_one(client, args, system, out_format, r, lock, f, totals) for r in rows))
    summary(out_path, labels, args.compare)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["zero", "few"], required=True)
    parser.add_argument("--n", type=int, default=100, help="passages, from the start of the test sample")
    parser.add_argument("--shots", type=int, default=3, help="examples per class in few-shot mode")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-tokens", type=int, default=4000, help="output cap per call (thinking included)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--pool", default=str(POOL))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default=str(HERE / "results"))
    parser.add_argument("--compare", help="predictions .npz of a qwen3-lora run, to compare on the same ids")
    parser.add_argument("--dry-run", action="store_true", help="count prompt tokens and estimate the cost; no generation")
    parser.add_argument("--guess-output", type=int, default=300, help="output tokens per call for --dry-run")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.summary_only:
        labels = sorted(pd.read_parquet(args.pool, columns=["model"])["model"].unique())
        name = f"{args.mode}{args.shots if args.mode == 'few' else ''}-{args.model}-n{args.n}"
        summary(Path(args.results_dir) / f"{name}.jsonl", labels, args.compare)
        return
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
