"""Fine-tune Qwen3 with LoRA and an 18-way classification head to name the LLM that wrote a passage.

Same split, same label order and same 5,000-row val/test samples as
../distilroberta/finetune_transformer.py, so the scores can be compared directly.
Uses ../data/pool.parquet from ../prepare.py. Can be run from any folder.

The base model weights stay frozen in bf16. LoRA adapters go on all linear projection layers,
and the new classification head ("score") is fully trained. Trainable weights are kept in float32;
the forward pass runs under bf16 autocast.

Long runs:
- Every --eval-every epochs the script scores the val sample, adds a line to the history file and
  saves a checkpoint (trainable weights, optimizer, scheduler, position in the data) in --run-dir.
- If --run-dir already holds a checkpoint, training resumes from it. The data order comes from the
  seed, so a resumed run sees the same batches in the same order as an uninterrupted run.
- The best checkpoint by val accuracy is kept. The test sample is scored only once, at the end,
  with the best checkpoint, so decisions made from the val curve do not touch the test score.
- --max-tokens caps padded tokens per forward pass: a batch of long passages is split into smaller
  pieces. The loss is weighted so the result is the same as for the unsplit batch.
- --max-hours stops training with a checkpoint; submit the same job again to continue.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, log_loss
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
POOL = HERE.parent / "data" / "pool.parquet"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def make_autocast(device):
    """bf16 autocast on CUDA; plain float32 elsewhere."""
    if device == "cuda":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return lambda: torch.autocast("cpu", enabled=False)


def load_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_model(name, n_labels, pad_token_id, device, r=16, alpha=32, dropout=0.05, grad_checkpointing=True):
    """Base model in bf16 (frozen) + LoRA on all linear layers + a trainable head, float32 master weights."""
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=n_labels, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.config.pad_token_id = pad_token_id
    model.config.use_cache = False
    if grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(task_type="SEQ_CLS", r=r, lora_alpha=alpha, lora_dropout=dropout,
                      target_modules=TARGETS, modules_to_save=["score"])
    model = get_peft_model(model, lora)
    for p in model.parameters():  # float32 master weights for everything that trains
        if p.requires_grad:
            p.data = p.data.float()
    model.to(device)
    model.print_trainable_parameters()
    return model


def length_sorted_batches(lengths, batch_size, rng):
    """Shuffle, sort within chunks of 50 batches (little padding), then shuffle the batch order."""
    order = rng.permutation(len(lengths))
    chunk = batch_size * 50
    order = np.concatenate([c[np.argsort([lengths[i] for i in c])]
                            for c in np.array_split(order, max(1, len(order) // chunk))])
    batch_order = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batch_order)
    return batch_order


def batches(ids, labels, size, order, tokenizer, device):
    for start in range(0, len(order), size):
        index = order[start : start + size]
        batch = tokenizer.pad({"input_ids": [ids[i] for i in index]}, return_tensors="pt")
        yield {k: v.to(device) for k, v in batch.items()}, torch.tensor(labels[index]).to(device)


@torch.no_grad()
def predict_proba(model, ids, labels, args, tokenizer, device, autocast):
    """Return class probabilities, shape (rows, labels), in the original row order."""
    model.eval()
    order = np.argsort([len(x) for x in ids])  # sort by length so batches pad little
    out = np.zeros((len(ids), model.config.num_labels), dtype=np.float32)
    position = 0
    for batch, _ in batches(ids, labels, args.eval_batch_size, order, tokenizer, device):
        with autocast():
            logits = model(**batch).logits.float()
        rows = len(batch["input_ids"])
        out[order[position : position + rows]] = logits.softmax(-1).cpu().numpy()
        position += rows
    model.train()
    return out


def scores(labels, proba, n_labels):
    pred = proba.argmax(1)
    return {"acc": accuracy_score(labels, pred), "macro_f1": f1_score(labels, pred, average="macro"),
            "log_loss": log_loss(labels, proba, labels=list(range(n_labels)))}


def split_by_tokens(index, lengths, max_tokens):
    """Split a batch into pieces whose padded size (rows x longest row) is at most max_tokens."""
    if len(index) == 1 or len(index) * max(lengths[i] for i in index) <= max_tokens:
        return [index]
    half = len(index) // 2
    return split_by_tokens(index[:half], lengths, max_tokens) + split_by_tokens(index[half:], lengths, max_tokens)


def trainable_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


@torch.no_grad()
def load_trainable_state(model, state):
    params = dict(model.named_parameters())
    for k, v in state.items():
        params[k].copy_(v.to(params[k].device))


def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def append_jsonl(row, *paths):
    for path in paths:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--pool", default=str(POOL), help="Split file from prepare.py")
    parser.add_argument("--run-name", required=True, help="Name of the run, used for the result files")
    parser.add_argument("--run-dir", required=True, help="Folder for checkpoints, adapter and predictions")
    parser.add_argument("--results-dir", default=str(HERE / "results"), help="Folder for result JSON and history")
    parser.add_argument("--train-size", type=int, help="Use a random subset of the training set")
    parser.add_argument("--eval-size", type=int, default=5000, help="Rows of val/test to score")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16, help="Passages per forward pass")
    parser.add_argument("--grad-accum", type=int, default=2, help="Forward passes per optimizer step")
    parser.add_argument("--max-tokens", type=int, help="Most padded tokens per forward pass (splits long batches)")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=float, default=0.25, help="Epochs between val scores and checkpoints")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=float, default=0.06, help="Share of all steps used for warm-up")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-hours", type=float, default=100.0, help="Save a checkpoint and stop after this long")
    parser.add_argument("--log-every", type=int, default=50, help="Optimizer steps between log lines")
    args = parser.parse_args()

    run_dir, results_dir = Path(args.run_dir), Path(args.results_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "checkpoint-last.pt", run_dir / "checkpoint-best.pt"
    history_paths = [run_dir / "history.jsonl", results_dir / f"{args.run_name}-history.jsonl"]

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = make_autocast(device)
    print(f"device {device}", flush=True)

    # Data: identical to the DistilRoBERTa script (same label order, same samples).
    frame = pd.read_parquet(args.pool)
    labels_names = sorted(frame["model"].unique())
    lookup = {name: i for i, name in enumerate(labels_names)}
    parts = {s: frame[frame["split"] == s] for s in ("train", "val", "test")}
    if args.train_size:
        parts["train"] = parts["train"].sample(args.train_size, random_state=args.seed)
    for s in ("val", "test"):
        parts[s] = parts[s].sample(min(args.eval_size, len(parts[s])), random_state=args.seed)

    tokenizer = load_tokenizer(args.model)
    ids, labels = {}, {}
    for s, part in parts.items():
        ids[s] = tokenizer(part["text"].tolist(), truncation=True, max_length=args.max_length)["input_ids"]
        labels[s] = part["model"].map(lookup).to_numpy()
    lengths = [len(x) for x in ids["train"]]
    print({s: len(v) for s, v in ids.items()}, "rows;", f"mean train length {np.mean(lengths):.0f} tokens", flush=True)

    model = build_model(args.model, len(labels_names), tokenizer.pad_token_id, device,
                        args.lora_r, args.lora_alpha, args.lora_dropout, not args.no_grad_checkpointing)

    # The full data order for all epochs comes from the seed, so a resumed run sees the same batches.
    rng = np.random.default_rng(args.seed)
    groups = []  # one entry per optimizer step: (epoch, list of micro-batches)
    for epoch in range(args.epochs):
        order = length_sorted_batches(lengths, args.batch_size, rng)
        groups += [(epoch, order[i : i + args.grad_accum]) for i in range(0, len(order), args.grad_accum)]
    steps = len(groups)
    per_epoch = steps / args.epochs
    eval_every = max(1, round(per_epoch * args.eval_every))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)
    step, seen, train_seconds, best = 0, 0, 0.0, None
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["steps"] != steps:
            raise SystemExit(f"Checkpoint in {run_dir} is for a run of {state['steps']} steps, not {steps}. "
                             "Use the same settings, or another --run-dir.")
        load_trainable_state(model, state["trainable"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, seen, train_seconds, best = state["step"], state["seen"], state["train_seconds"], state["best"]
        torch.set_rng_state(state["torch_rng"])  # same dropout masks as an uninterrupted run
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resumed from step {step}/{steps} (epoch {step / per_epoch:.2f}); best so far {best}", flush=True)
    else:
        for path in history_paths:  # a new run starts a new history
            path.unlink(missing_ok=True)
    print(f"{steps} optimizer steps ({per_epoch:.0f} per epoch), val score and checkpoint every {eval_every}",
          flush=True)

    def evaluate_and_save():
        nonlocal best
        proba = predict_proba(model, ids["val"], labels["val"], args, tokenizer, device, autocast)
        row = {"step": step, "epoch": round(step / per_epoch, 3), "rows_seen": seen,
               "train_hours": round(train_seconds / 3600, 3),
               **{f"val_{k}": v for k, v in scores(labels["val"], proba, len(labels_names)).items()}}
        if best is None or row["val_acc"] > best["val_acc"]:
            best = row
            save_atomic({"trainable": trainable_state(model), "row": row, "val_proba": proba}, best_path)
        row["best_step"] = best["step"]
        append_jsonl(row, *history_paths)
        save_last()
        print(f"eval: {row}", flush=True)

    def save_last():
        save_atomic({"trainable": trainable_state(model), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "step": step, "steps": steps, "seen": seen,
                     "train_seconds": train_seconds, "best": best, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None}, last_path)

    model.train()
    job_start = perf_counter()
    window_start, window_rows, window_tokens, running = perf_counter(), 0, 0, 0.0
    while step < steps:
        tick = perf_counter()
        _, micro = groups[step]
        pieces = [piece for index in micro for piece in
                  (split_by_tokens(index, lengths, args.max_tokens) if args.max_tokens else [index])]
        n_rows = sum(len(index) for index in micro)
        for index in pieces:
            batch, target = next(batches(ids["train"], labels["train"], len(index), index, tokenizer, device))
            with autocast():
                logits = model(**batch).logits.float()
            # Sum over rows divided by the rows of the whole step: same loss as one unsplit step.
            loss = torch.nn.functional.cross_entropy(logits, target, reduction="sum") / n_rows
            loss.backward()
            running += loss.item()
            window_tokens += int(batch["attention_mask"].sum())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        step += 1
        seen += n_rows
        window_rows += n_rows
        train_seconds += perf_counter() - tick

        if step % args.log_every == 0:
            elapsed = perf_counter() - window_start
            rate = window_rows / elapsed
            left = (steps - step) * args.batch_size * args.grad_accum / rate / 3600
            print(f"step {step}/{steps} (epoch {step / per_epoch:.2f}) loss {running / args.log_every:.3f} "
                  f"lr {scheduler.get_last_lr()[0]:.2e} {rate:.1f} passages/s {window_tokens / elapsed:.0f} tok/s, "
                  f"about {left:.2f} h of training left", flush=True)
            window_start, window_rows, window_tokens, running = perf_counter(), 0, 0, 0.0
        if step % eval_every == 0 or step == steps:
            evaluate_and_save()
            window_start = perf_counter()  # do not count scoring time in the training speed
        if step < steps and perf_counter() - job_start > args.max_hours * 3600:
            save_last()  # no val score here, so the scored steps are the same as in an uninterrupted run
            print(f"Time limit reached at step {step}/{steps}; checkpoint saved. Submit the job again to "
                  "continue.", flush=True)
            return

    # Training is done: score val and test once with the best checkpoint.
    state = torch.load(best_path, map_location="cpu", weights_only=False)
    load_trainable_state(model, state["trainable"])
    test_proba = predict_proba(model, ids["test"], labels["test"], args, tokenizer, device, autocast)
    result = {"model": args.model, "run_name": args.run_name, "train_rows": len(ids["train"]),
              "epochs": args.epochs, "args": vars(args), "labels": labels_names,
              "best": best, "train_hours": train_seconds / 3600, "rows_seen": seen,
              **{k: v for k, v in best.items() if k.startswith("val_")},
              **{f"test_{k}": v for k, v in scores(labels["test"], test_proba, len(labels_names)).items()}}
    if device == "cuda":
        result["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(result, flush=True)
    json.dump(result, open(results_dir / f"{args.run_name}.json", "w"), indent=2)
    np.savez_compressed(results_dir / f"{args.run_name}-predictions.npz", labels=np.array(labels_names),
                        val_id=parts["val"]["id"].to_numpy(), val_true=labels["val"], val_proba=state["val_proba"],
                        test_id=parts["test"]["id"].to_numpy(), test_true=labels["test"], test_proba=test_proba)
    model.save_pretrained(run_dir / "best-adapter")
    print(f"Done. Best checkpoint: step {best['step']} (epoch {best['epoch']}), val acc {best['val_acc']:.4f}, "
          f"test acc {result['test_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
