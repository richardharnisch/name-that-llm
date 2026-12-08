"""Adapt Qwen with a classification head, LoRA, or full fine-tuning.

All experiments use the zero-shot prompt as input. The original loss predicts the answer
letter with the vocabulary head. The letter-restricted loss applies cross-entropy to the 18
answer letters. The classification loss trains a linear head on the same hidden state, with
one output per author model.

LoRA keeps the pretrained weights fixed and learns, for each target matrix W (d x k), a
low-rank update B A with A (r x k) and B (d x r). Only A and B get gradients and optimizer
states, so the memory for training is a small part of what full fine-tuning needs.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from ntl_llm.inference import last_token_logits, score_classes
from ntl_llm.models import LORA_TARGETS, base_model

METHODS = ("lora", "full", "head")
LOSSES = ("vocabulary", "letters", "classification")


@dataclass(frozen=True)
class TrainingConfig:
    method: str = "lora"
    rank: int = 16
    alpha: int = 32  # The update is scaled by alpha / rank.
    dropout: float = 0.05
    targets: str = "all"  # A key of ntl_llm.models.LORA_TARGETS.
    learning_rate: float = 2e-4
    epochs: float = 1.0
    batch_size: int = 16  # Passages per optimizer step.
    micro_batch_size: int = 8  # Passages per forward pass; the rest is gradient accumulation.
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    loss: str = "vocabulary"
    gradient_checkpointing: bool = False
    seed: int = 0

    def __post_init__(self):
        if self.method not in METHODS or self.loss not in LOSSES:
            raise ValueError(f"Use method in {METHODS} and loss in {LOSSES}.")
        if self.method == "head" and self.loss != "classification":
            raise ValueError("Head-only training requires the classification loss.")
        if self.targets not in LORA_TARGETS:
            raise ValueError(f"Unknown LoRA targets {self.targets!r}: use {sorted(LORA_TARGETS)}")
        if self.batch_size % self.micro_batch_size:
            raise ValueError("batch_size must be a multiple of micro_batch_size.")


def prepare(model: torch.nn.Module, config: TrainingConfig) -> torch.nn.Module:
    if config.method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=config.rank,
                lora_alpha=config.alpha,
                lora_dropout=config.dropout,
                target_modules=list(LORA_TARGETS[config.targets]),
                bias="none",
                task_type="CAUSAL_LM",
                modules_to_save=(
                    ["classification_head"] if config.loss == "classification" else None
                ),
            ),
        )
    elif config.method == "head":
        model.requires_grad_(False)
        model.classification_head.requires_grad_(True)
        return model.eval()
    else:
        model.requires_grad_(True)
    if config.gradient_checkpointing:
        base_model(model).gradient_checkpointing_enable({"use_reentrant": False})
        if config.method == "lora":
            model.enable_input_require_grads()
    return model.train()


def parameter_counts(model: torch.nn.Module) -> dict[str, int]:
    parameters = list(model.parameters())
    return {
        "trainable_parameters": sum(p.numel() for p in parameters if p.requires_grad),
        "total_parameters": sum(p.numel() for p in parameters),
    }


@dataclass(frozen=True)
class InnerValidation:
    sequences: list[list[int]]
    labels: np.ndarray
    patience: int


def train(
    model: torch.nn.Module,
    sequences: list[list[int]],
    labels: np.ndarray,
    answer_ids: list[int],
    config: TrainingConfig,
    *,
    pad_id: int,
    device: str,
    max_steps: int | None = None,
    log_every: int = 10,
    validation: InnerValidation | None = None,
) -> tuple[list[dict], int]:
    """Train in place and restore the best checkpoint if inner validation is supplied."""
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    steps_per_epoch = math.ceil(len(sequences) / config.batch_size)
    total_steps = math.ceil(config.epochs * steps_per_epoch)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, round(config.warmup_ratio * total_steps), total_steps
    )
    classification = config.loss == "classification"
    answer_tensor = torch.tensor(answer_ids, device=device)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda"))
    order = rng.permutation(len(sequences))
    history, running, tokens = [], [], 0
    best_score = (-math.inf, -math.inf)
    best_weights = []
    stale_epochs = 0
    epoch_loss, epoch_rows = 0.0, 0
    for step in range(total_steps):
        step_in_epoch = step % steps_per_epoch
        if step and step_in_epoch == 0:
            order = rng.permutation(len(sequences))
        start = step_in_epoch * config.batch_size
        batch = order[start : start + config.batch_size]
        tokens += sum(len(sequences[i]) for i in batch)
        micro_batches = np.array_split(batch, math.ceil(len(batch) / config.micro_batch_size))
        step_loss = 0.0
        for rows in micro_batches:
            targets = torch.as_tensor(labels[rows], device=device)
            with autocast:
                logits = last_token_logits(
                    model,
                    [sequences[i] for i in rows],
                    pad_id,
                    device,
                    classification=classification,
                )
            if classification:
                loss = F.cross_entropy(logits, targets)
            elif config.loss == "letters":
                loss = F.cross_entropy(logits[:, answer_tensor], targets)
            else:
                loss = F.cross_entropy(logits, answer_tensor[targets])
            (loss * len(rows) / len(batch)).backward()
            step_loss += loss.item() * len(rows) / len(batch)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running.append(step_loss)
        epoch_end = step_in_epoch + 1 == steps_per_epoch or step + 1 == total_steps
        inner_scores = {}
        epoch_loss += step_loss * len(batch)
        epoch_rows += len(batch)
        if validation is not None and epoch_end:
            was_training = model.training
            log_probs = score_classes(
                model.eval(), validation.sequences, pad_id, device, max_tokens=32768, max_rows=64
            )
            model.train(was_training)
            accuracy = float((log_probs.argmax(axis=1) == validation.labels).mean())
            loss = float(-log_probs[np.arange(len(validation.labels)), validation.labels].mean())
            if not math.isfinite(loss):
                raise ValueError("Inner validation produced a non-finite log loss.")
            inner_scores = {
                "epoch_train_loss": epoch_loss / epoch_rows,
                "inner_accuracy": accuracy,
                "inner_log_loss": loss,
            }
            score = (accuracy, -loss)
            if score > best_score:
                best_score = score
                best_weights = [param.detach().cpu().clone() for param in trainable]
                stale_epochs = 0
            else:
                stale_epochs += 1
        if inner_scores or (step + 1) % log_every == 0 or step + 1 == total_steps:
            entry = {
                "step": step + 1,
                "epoch": round((step + 1) / steps_per_epoch, 3),
                "train_loss": float(np.mean(running)),
                "learning_rate": scheduler.get_last_lr()[0],
                **inner_scores,
            }
            history.append(entry)
            running = []
            print(
                f"step {entry['step']}/{total_steps}  epoch {entry['epoch']:.2f}  "
                f"loss {entry['train_loss']:.4f}  lr {entry['learning_rate']:.2e}",
                flush=True,
            )
            if inner_scores:
                print(
                    f"Inner validation accuracy {accuracy:.2%}, log loss {loss:.4f}",
                    flush=True,
                )
        if epoch_end:
            epoch_loss, epoch_rows = 0.0, 0
        if validation is not None and stale_epochs >= validation.patience:
            print(f"Early stopping after {stale_epochs} epochs without improvement.", flush=True)
            break
    if best_weights:
        with torch.no_grad():
            for param, weights in zip(trainable, best_weights, strict=True):
                param.copy_(weights)
    return history, tokens
