"""Fine-tune Qwen3 with LoRA and an 18-way classification head to name the LLM that wrote a passage.

Same split, same label order and same 5,000-row val/test samples as
../distilroberta/finetune_transformer.py, so the scores can be compared directly.
Uses ../data/pool.parquet from ../prepare.py. Can be run from any folder.

The base model weights stay frozen in bf16. LoRA adapters go on all linear projection layers,
and the new classification head ("score") is fully trained. Trainable weights are kept in float32;
the forward pass runs under bf16 autocast.
"""

import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--pool", default=str(POOL), help="Split file from prepare.py")
    parser.add_argument("--train-size", type=int, help="Use a random subset of the training set")
    parser.add_argument("--eval-size", type=int, default=5000, help="Rows of val/test to score")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16, help="Passages per forward pass")
    parser.add_argument("--grad-accum", type=int, default=2, help="Forward passes per optimizer step")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-hours", type=float, default=100.0, help="Stop training after this long")
    parser.add_argument("--log-every", type=int, default=20, help="Optimizer steps between log lines")
    parser.add_argument("--save-adapter", help="Save the LoRA adapter and head to this folder")
    parser.add_argument("--save-predictions", help="Save val/test probabilities to this .npz file")
    parser.add_argument("--output", default=str(HERE / "results.json"))
    args = parser.parse_args()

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
    print({s: len(v) for s, v in ids.items()}, "rows;",
          f"mean train length {np.mean([len(x) for x in ids['train']]):.0f} tokens", flush=True)

    model = build_model(args.model, len(labels_names), tokenizer.pad_token_id, device,
                        args.lora_r, args.lora_alpha, args.lora_dropout, not args.no_grad_checkpointing)

    trainable = [p for p in model.parameters() if p.requires_grad]
    per_epoch = int(np.ceil(len(ids["train"]) / (args.batch_size * args.grad_accum)))
    steps = args.epochs * per_epoch
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    rng = np.random.default_rng(args.seed)
    start, step, seen, out_of_time = perf_counter(), 0, 0, False
    epoch_scores = []
    model.train()
    for epoch in range(args.epochs):
        batch_order = length_sorted_batches([len(x) for x in ids["train"]], args.batch_size, rng)
        running = 0.0
        for n, index in enumerate(batch_order, start=1):
            batch, target = next(batches(ids["train"], labels["train"], len(index), index, tokenizer, device))
            with autocast():
                logits = model(**batch).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, target)
            (loss / args.grad_accum).backward()
            running += loss.item()
            seen += len(index)
            if n % args.grad_accum and n != len(batch_order):
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            step += 1
            if step % args.log_every == 0:
                elapsed = perf_counter() - start
                rate = seen / elapsed
                left = (steps - step) * args.batch_size * args.grad_accum / rate
                print(f"step {step}/{steps} loss {running / (args.log_every * args.grad_accum):.3f} "
                      f"{rate:.1f} samples/s, {elapsed / 60:.1f} min done, about {left / 60:.0f} min left",
                      flush=True)
                running = 0.0
            if perf_counter() - start > args.max_hours * 3600:
                print("Time limit reached; stopping training early.", flush=True)
                out_of_time = True
                break

        val = scores(labels["val"], predict_proba(model, ids["val"], labels["val"], args, tokenizer, device, autocast),
                     len(labels_names))
        epoch_scores.append({"epoch": epoch + 1, **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch + 1}: {epoch_scores[-1]}", flush=True)
        if out_of_time:
            break

    train_seconds = perf_counter() - start
    result = {"model": args.model, "train_rows": len(ids["train"]), "epochs": args.epochs,
              "args": vars(args), "labels": labels_names, "epoch_scores": epoch_scores,
              "stopped_for_time": out_of_time, "train_seconds": train_seconds,
              "samples_per_second": seen / train_seconds}
    proba = {}
    for s in ("val", "test"):
        proba[s] = predict_proba(model, ids[s], labels[s], args, tokenizer, device, autocast)
        for k, v in scores(labels[s], proba[s], len(labels_names)).items():
            result[f"{s}_{k}"] = v
    if device == "cuda":
        result["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(result, flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.output, "w"), indent=2)
    if args.save_predictions:
        np.savez_compressed(args.save_predictions, labels=np.array(labels_names),
                            **{f"{s}_{k}": v for s in proba for k, v in
                               {"id": parts[s]["id"].to_numpy(), "true": labels[s], "proba": proba[s]}.items()})
    if args.save_adapter:
        model.save_pretrained(args.save_adapter)


if __name__ == "__main__":
    main()
