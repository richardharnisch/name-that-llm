"""Run the Part 3 command-line tools from the repository root."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ntl_llm.data import (
    DATA_DIR,
    RAW_PASSAGES,
    SET_DIR,
    load_folds,
    ood_kimi_nothink,
    ood_train_regen,
    perturbed_set,
    sample_per_fold_and_label,
    write_set,
)
from ntl_llm.experiments import EXPERIMENTS, experiment
from ntl_llm.models import MODELS
from ntl_llm.perturb import PERTURBATIONS
from ntl_llm.prompt_variants.make_prompts import ORDERS, PROMPTS

BUILT_SETS = ("ood-train-regen", "ood-kimi-nothink", *PERTURBATIONS)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def command_list(args) -> None:
    for e in EXPERIMENTS.values():
        print(f"{e.name:20s} {', '.join(e.models):27s} {e.question}")
        if len(e.sets) > 1:
            print(f"{'':49s}sets: {', '.join(e.sets)}")
    print("\nShared prompt variants (from make_prompts.py):")
    for name in PROMPTS:
        e = experiment(name)
        print(f"{name:25s} {', '.join(e.models):27s} {e.decoding}")


def command_sets(args) -> None:
    folds = load_folds(args.data_dir)
    for name in args.names or BUILT_SETS:
        if name == "ood-train-regen":
            frame = ood_train_regen(args.raw)
        elif name == "ood-kimi-nothink":
            frame = ood_kimi_nothink(folds, args.raw)
        elif name in PERTURBATIONS:
            frame = perturbed_set(folds, name)
        else:
            raise SystemExit(f"Unknown set {name!r}. Use {BUILT_SETS}.")
        path = write_set(frame, name, args.set_dir)
        folds_used = sorted(int(f) for f in frame["fold"].unique())
        print(
            f"{name:18s} {len(frame):5d} rows, {frame['model'].nunique():2d} labels, "
            f"folds {folds_used} -> {path}"
        )


def command_check(args) -> None:
    """Check the tokenizer, the prompt lengths and (with --model-load) batching on real passages."""
    from ntl_llm.inference import score_letters
    from ntl_llm.labels import LABEL_IDS
    from ntl_llm.models import (
        letter_token_ids,
        load_model,
        load_tokenizer,
        model_spec,
        prompt_ids,
        resolve_dtype,
    )
    from ntl_llm.prompts import messages, select_demonstrations

    spec = model_spec(args.model)
    tokenizer = load_tokenizer(spec)
    options = letter_token_ids(tokenizer)
    print(f"{spec.repo}@{spec.revision[:10]}: letter tokens {options}")
    folds = load_folds(args.data_dir)
    train, val = folds[folds["fold"] != 0], folds[folds["fold"] == 0]
    example = messages(val["text"].iloc[0], experiment("zs").prompt, train.iloc[:0])
    rendered = tokenizer.apply_chat_template(
        example, tokenize=False, add_generation_prompt=True, **dict(spec.template_kwargs)
    )
    print(f"--- zero-shot prompt, end ---\n{rendered[-300:]!r}")
    for name in ("zs", "fs1", "fs2", "fs4"):
        config = experiment(name).prompt
        demos = select_demonstrations(train, config)
        lengths = [
            len(prompt_ids(tokenizer, spec, messages(t, config, demos))) for t in val["text"][:200]
        ]
        print(
            f"{name:4s} prompt tokens (fold 0, 200 passages): "
            f"median {np.median(lengths):.0f}, max {max(lengths)}"
        )
    if not args.model_load:
        return
    device = args.device or default_device()
    model = load_model(spec, device, resolve_dtype(args.dtype, device))
    rows = val.sample(n=args.passages, random_state=0)
    sequences = [
        prompt_ids(tokenizer, spec, messages(t, experiment("zs").prompt, train.iloc[:0]))
        for t in rows["text"]
    ]
    gold = rows["model"].map(LABEL_IDS).to_numpy()
    batched = score_letters(
        model, sequences, gold, options, tokenizer.pad_token_id, device, 1 << 20, 64
    )
    single = [
        score_letters(
            model, [s], gold[i : i + 1], options, tokenizer.pad_token_id, device, 1 << 20, 1
        )
        for i, s in enumerate(sequences)
    ]
    single_lp = np.concatenate([s["log_probs"] for s in single])
    difference = np.abs(batched["log_probs"] - single_lp).max()
    print(f"Batched vs one-by-one: max |log-prob difference| = {difference:.2e}")
    mass = batched["option_mass"].mean()
    print(f"Mean share of the next-token probability on the 18 letters: {mass:.3f}")
    print(f"Greedy token is a letter for {np.mean(batched['greedy'] >= 0):.2f} of the passages")


def command_consistency(args) -> None:
    from ntl_llm.consistency import report

    report(args.original, args.variants, args.output)


def command_run(args) -> None:
    from ntl_llm.run import ADAPTER_ROOT, OUTPUT_ROOT, run

    try:
        e = experiment(args.experiment, shots=args.shots, order=args.order, seed=args.seed)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    device = args.device or default_device()
    if device == "cpu" and not args.allow_cpu and args.limit_per_label is None:
        raise SystemExit("No GPU found. Use --limit-per-label for a CPU check, or --allow-cpu.")
    run(
        args.model,
        e,
        sets=tuple(args.sets) if args.sets else e.sets,
        folds=args.folds,
        limit_per_label=args.limit_per_label,
        max_steps=args.max_steps,
        retrain=args.retrain,
        require_checkpoints=args.require_checkpoints,
        skip_missing=args.skip_missing,
        device=device,
        dtype=args.dtype,
        max_tokens=args.max_tokens,
        max_rows=args.max_rows,
        data_dir=args.data_dir,
        set_dir=args.set_dir,
        output_root=args.output or OUTPUT_ROOT,
        adapter_root=args.adapters or ADAPTER_ROOT,
    )


def command_overfit(args) -> None:
    from ntl_llm.overfit import overfit

    try:
        overfit(
            args.model,
            fold=args.fold,
            per_label=args.per_label,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            device=args.device or default_device(),
            data_dir=args.data_dir,
            output=args.output,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error


def command_paraphrase(args) -> None:
    from ntl_llm.paraphrase import Dipper, quality

    device = args.device or default_device()
    folds = load_folds(args.data_dir)
    rows = sample_per_fold_and_label(folds, args.per_label, args.seed)
    print(f"Paraphrasing {len(rows)} passages ({args.per_label} per fold and label)", flush=True)
    dipper = Dipper(device)
    paraphrases = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows["text"].iloc[start : start + args.batch_size].tolist()
        paraphrases += dipper.paraphrase(
            batch, args.lex_diversity, args.order_diversity, seed=args.seed + start
        )
        print(f"{min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)
    del dipper
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    name = "paraphrase-dipper"
    frame = rows.assign(id=rows["id"] + "~" + name, source_id=rows["id"], text=paraphrases)
    path = write_set(frame, name, args.set_dir)
    scores = quality(
        rows["text"].reset_index(drop=True), frame["text"].reset_index(drop=True), device
    )
    detail = frame.loc[:, ["id", "source_id", "fold", "model"]].reset_index(drop=True)
    detail = detail.join(scores).assign(original=rows["text"].to_numpy(), paraphrase=paraphrases)
    detail.to_csv(args.set_dir / f"{name}-quality.csv", index=False, encoding="utf-8")
    summary = {
        "passages": len(frame),
        "settings": {
            "lex_diversity": args.lex_diversity,
            "order_diversity": args.order_diversity,
            "top_p": 0.75,
            "sentence_window": 3,
            "seed": args.seed,
        },
        "mean": scores.drop(columns=["em_dash_before", "em_dash_after"]).mean().round(4).to_dict(),
        "em_dash_share_before": float(scores["em_dash_before"].mean()),
        "em_dash_share_after": float(scores["em_dash_after"].mean()),
    }
    (args.set_dir / f"{name}-quality.json").write_text(
        json.dumps(summary, indent=2) + "\n", "utf-8"
    )
    print(f"Saved {path}\n{json.dumps(summary, indent=2)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="directory with folds.csv")
    parser.add_argument("--set-dir", type=Path, default=SET_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list the experiments").set_defaults(func=command_list)

    sets = sub.add_parser("sets", help="build the OOD and perturbation sets")
    sets.add_argument("names", nargs="*", help=f"default: all of {BUILT_SETS}")
    sets.add_argument("--raw", type=Path, default=RAW_PASSAGES)
    sets.set_defaults(func=command_sets)

    check = sub.add_parser("check", help="check tokens, prompt lengths and batching")
    check.add_argument("model", choices=sorted(MODELS))
    check.add_argument("--model-load", action="store_true", help="also load the model")
    check.add_argument("--passages", type=int, default=6)
    check.add_argument("--device")
    check.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float32"))
    check.set_defaults(func=command_check)

    run = sub.add_parser("run", help="run one experiment with one model")
    run.add_argument("model", choices=sorted(MODELS))
    run.add_argument("experiment", metavar="EXPERIMENT", help="see ntl-llm list")
    run.add_argument("--shots", type=int, choices=range(1, 6), help="shared prompt shots")
    run.add_argument("--order", choices=ORDERS, help="shared prompt example order")
    run.add_argument("--seed", type=int, help="shared prompt example seed")
    run.add_argument("--sets", nargs="+", help="evaluation sets (default: the experiment's)")
    run.add_argument("--folds", nargs="+", type=int, help="default: all folds")
    run.add_argument("--limit-per-label", type=int, help="at most N rows per fold and label")
    run.add_argument("--max-steps", type=int, help="stop fine-tuning after N steps (checks)")
    run.add_argument("--retrain", action="store_true", help="train even if an adapter exists")
    run.add_argument(
        "--require-checkpoints", action="store_true",
        help="evaluate existing matching checkpoints without training",
    )
    run.add_argument("--skip-missing", action="store_true", help="skip sets not built yet")
    run.add_argument("--device")
    run.add_argument("--allow-cpu", action="store_true")
    run.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float32"))
    run.add_argument("--max-tokens", type=int, default=32768, help="padded tokens per batch")
    run.add_argument("--max-rows", type=int, default=64, help="passages per batch")
    run.add_argument("--output", type=Path, help="default: artifacts/llm/runs")
    run.add_argument("--adapters", type=Path, help="default: artifacts/llm/adapters")
    run.set_defaults(func=command_run)

    overfit = sub.add_parser("overfit", help="fit both heads on the same small training subset")
    overfit.add_argument("model", choices=sorted(MODELS))
    overfit.add_argument("--fold", type=int, default=0, help="fold excluded from the subset")
    overfit.add_argument("--per-label", type=int, default=8, help="training passages per label")
    overfit.add_argument("--epochs", type=int, default=20, help="training epochs")
    overfit.add_argument("--learning-rate", type=float, default=2e-4)
    overfit.add_argument("--device")
    overfit.add_argument("--output", type=Path, required=True, help="directory for diagnostics")
    overfit.set_defaults(func=command_overfit)

    cons = sub.add_parser(
        "consistency", help="compare predictions on original and perturbed passages"
    )
    cons.add_argument(
        "original", type=Path, help="predictions.parquet of the run on the 'folds' set"
    )
    cons.add_argument(
        "variants", type=Path, nargs="+", help="predictions.parquet of perturbed runs"
    )
    cons.add_argument("--output", type=Path, default=None)
    cons.set_defaults(func=command_consistency)

    para = sub.add_parser("paraphrase", help="paraphrase validation passages with DIPPER")
    para.add_argument("--per-label", type=int, default=10, help="passages per fold and label")
    para.add_argument("--lex-diversity", type=int, default=40)
    para.add_argument("--order-diversity", type=int, default=20)
    para.add_argument("--batch-size", type=int, default=32)
    para.add_argument("--seed", type=int, default=42)
    para.add_argument("--device")
    para.set_defaults(func=command_paraphrase)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
