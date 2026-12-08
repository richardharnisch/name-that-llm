"""Measure training and scoring speed of the LoRA classifier for several batch settings.

Goal: the most training signal (passages per second) per SBU on one GPU.

For each setting (gradient checkpointing on or off, micro-batch size), the script trains on the same
real Open Pool passages, batched exactly as in train.py (sorted by length within chunks, so the
padding is realistic), and reports passages/s, tokens/s, peak GPU memory and an estimate of the
model FLOPs utilization (MFU). One optimizer step per micro-batch; the optimizer cost is small.
A setting that runs out of memory is recorded as "oom", and larger batches in that mode are skipped.

The model is loaded once; only the LoRA weights are reset between settings, so all settings use the
same model and the same batches. Results go to a JSON-lines file and a table at the end of the log.
"""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from train import POOL, build_model, length_sorted_batches, load_tokenizer, make_autocast

H100_BF16_FLOPS = 989e12  # dense bf16 peak of an H100 SXM; MFU is relative to this


def parse_settings(text):
    """'on:16,32 off:8,16' -> [(True, 16), (True, 32), (False, 8), (False, 16)]"""
    out = []
    for part in text.split():
        mode, sizes = part.split(":")
        out += [(mode == "on", int(b)) for b in sizes.split(",")]
    return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def set_checkpointing(model, on):
    base = model.base_model.model
    if on:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        base.gradient_checkpointing_disable()


def pad(tokenizer, rows, device):
    batch = tokenizer.pad({"input_ids": rows}, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def train_speed(model, tokenizer, ids, labels, batch_size, samples, device, autocast, rng):
    """Train on about `samples` passages after 2 warm-up batches; return the measurements."""
    batch_order = length_sorted_batches([len(x) for x in ids], batch_size, rng)
    n_batches = int(np.ceil(samples / batch_size))
    warmup, timed = batch_order[:2], batch_order[2 : 2 + n_batches]
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-5)

    def step(index):
        batch = pad(tokenizer, [ids[i] for i in index], device)
        target = torch.tensor(labels[index], device=device)
        with autocast():
            logits = model(**batch).logits.float()
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return int(batch["attention_mask"].sum()), batch["input_ids"].numel()

    model.train()
    for index in warmup:
        step(index)
    sync()
    start = perf_counter()
    real = padded = rows = 0
    for index in timed:
        r, p = step(index)
        real, padded, rows = real + r, padded + p, rows + len(index)
    sync()
    seconds = perf_counter() - start
    del optimizer
    return {"rows": rows, "seconds": seconds, "samples_per_s": rows / seconds,
            "real_tokens_per_s": real / seconds, "padding_efficiency": real / padded}


@torch.no_grad()
def eval_speed(model, tokenizer, ids, batch_size, device, autocast):
    model.eval()
    order = np.argsort([len(x) for x in ids])  # as in train.py: sorted by length
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    with autocast():
        model(**pad(tokenizer, [ids[i] for i in batches[0]], device))  # warm-up
    sync()
    start = perf_counter()
    for index in batches:
        with autocast():
            model(**pad(tokenizer, [ids[i] for i in index], device)).logits.float().cpu()
    sync()
    seconds = perf_counter() - start
    return {"rows": len(ids), "seconds": seconds, "samples_per_s": len(ids) / seconds}


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--pool", default=str(POOL))
    parser.add_argument("--settings", default="on:16,32,64,128 off:8,16,32,64",
                        help="Gradient checkpointing on/off and micro-batch sizes, smallest first")
    parser.add_argument("--samples", type=int, default=1536, help="Timed training passages per setting")
    parser.add_argument("--pool-rows", type=int, default=20000,
                        help="Training rows to build batches from (sets realistic padding)")
    parser.add_argument("--eval-batch-sizes", default="64,128,256")
    parser.add_argument("--eval-rows", type=int, default=2000)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="JSON-lines file for the results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = make_autocast(device)
    if device == "cuda":
        print(torch.cuda.get_device_name(), flush=True)

    frame = pd.read_parquet(args.pool)
    labels_names = sorted(frame["model"].unique())
    lookup = {name: i for i, name in enumerate(labels_names)}
    train = frame[frame["split"] == "train"].sample(args.pool_rows, random_state=args.seed)
    val = frame[frame["split"] == "val"].sample(args.eval_rows, random_state=args.seed)
    tokenizer = load_tokenizer(args.model)

    # Length statistics without truncation: how much text does --max-length cut off?
    full = [len(x) for x in tokenizer(train["text"].tolist())["input_ids"]]
    stats = {"kind": "lengths", "model": args.model, "mean": float(np.mean(full)),
             **{f"p{q}": float(np.percentile(full, q)) for q in (50, 90, 95, 99)},
             "share_over_max_length": float(np.mean(np.array(full) > args.max_length)),
             "share_tokens_cut": float(np.sum(np.maximum(np.array(full) - args.max_length, 0)) / np.sum(full))}
    print(stats, flush=True)

    ids = tokenizer(train["text"].tolist(), truncation=True, max_length=args.max_length)["input_ids"]
    labels = train["model"].map(lookup).to_numpy()
    val_ids = tokenizer(val["text"].tolist(), truncation=True, max_length=args.max_length)["input_ids"]

    settings = parse_settings(args.settings)
    start = perf_counter()
    model = build_model(args.model, len(labels_names), tokenizer.pad_token_id, device,
                        grad_checkpointing=settings[0][0])
    load_seconds = perf_counter() - start
    n_params = sum(p.numel() for p in model.parameters())
    initial = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out = open(args.output, "w")
    out.write(json.dumps({**stats, "load_seconds": load_seconds, "params": n_params}) + "\n")
    rows = []
    skip_mode = set()
    for checkpointing, batch_size in settings:
        name = f"ckpt-{'on' if checkpointing else 'off'} batch {batch_size}"
        if checkpointing in skip_mode:
            row = {"status": "skipped"}
        else:
            set_checkpointing(model, checkpointing)
            with torch.no_grad():  # same starting weights for every setting
                for k, v in model.named_parameters():
                    if k in initial:
                        v.copy_(initial[k])
            try:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                row = train_speed(model, tokenizer, ids, labels, batch_size, args.samples, device, autocast,
                                  np.random.default_rng(args.seed))
                row["status"] = "ok"
                if torch.cuda.is_available():
                    row["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
                # Useful work: forward + backward to the inputs = 4 x params FLOPs per real token.
                row["mfu"] = row["real_tokens_per_s"] * 4 * n_params / H100_BF16_FLOPS
            except torch.OutOfMemoryError:
                row = {"status": "oom"}
                skip_mode.add(checkpointing)
            free_memory()
        row = {"kind": "train", "model": args.model, "checkpointing": checkpointing, "batch_size": batch_size, **row}
        rows.append(row)
        out.write(json.dumps(row) + "\n"); out.flush()
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    set_checkpointing(model, False)
    for batch_size in [int(b) for b in args.eval_batch_sizes.split(",")]:
        try:
            row = {"status": "ok", **eval_speed(model, tokenizer, val_ids, batch_size, device, autocast)}
        except torch.OutOfMemoryError:
            row = {"status": "oom"}
        free_memory()
        row = {"kind": "eval", "model": args.model, "batch_size": batch_size, **row}
        rows.append(row)
        out.write(json.dumps(row) + "\n"); out.flush()
        print(f"eval batch {batch_size}", row, flush=True)

    print(f"\n{args.model}: load {load_seconds:.0f} s; passage lengths {stats}")
    print(f"{'kind':6} {'ckpt':5} {'batch':>5} {'status':8} {'pass/s':>7} {'tok/s':>8} {'pad eff':>7} {'peak GB':>7} {'MFU':>5}")
    for r in rows:
        ok = r["status"] == "ok"
        print(f"{r['kind']:6} {str(r.get('checkpointing', '')):5} {r['batch_size']:>5} {r['status']:8} "
              f"{r['samples_per_s'] if ok else 0:>7.1f} {r.get('real_tokens_per_s', 0):>8.0f} "
              f"{r.get('padding_efficiency', 0):>7.2f} {r.get('peak_gpu_gb', 0):>7.1f} {r.get('mfu', 0):>5.2f}")


if __name__ == "__main__":
    main()
