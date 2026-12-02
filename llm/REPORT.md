# Part 3 report: Name That LLM with Qwen3.5

Fill this from the run outputs. Numbers, not claims; every table names its source directory.

## 1. Classifiers and data

- Task: 18-way attribution of a passage to the model that wrote it. Chance: 5.6%.
- Systems: Qwen3.5-0.8B and Qwen3.5-4B (one family; the same tokenizer, template and recipe),
  each as zero-shot, few-shot (1 demonstration per label) and LoRA-tuned.
- Folds: the Part 1 folds; whole prompts in one fold, so validation prompts are unseen.
- Reference points: Part 1 log-linear + token-indicator 0.304 +- 0.027; Part 2 pooling
  0.252-0.297; distilroberta on a different split 0.534.

## 2. Q1: classification as prompting

Accuracy per fold (mean +- std over 5 folds; source `artifacts/llm/runs/<model>/<exp>/folds`):

| Experiment | 0.8B | 4B |
|---|---|---|
| zs (main) |  |  |
| zs-minimal / zs-detailed |  |  |
| zs-name (generate the label) |  |  |
| fs1 / fs2 / fs4 |  |  |
| fs1-shuffled / seed1 / seed2 / inline |  |  |

- Instruction effect: ...
- Demonstration number, order, choice, format: ...
- Sampling: expected accuracy for the 9 settings (`expected_accuracy@...`); the exact analysis
  replaces sampled runs.
- Framing: multiple choice vs generating the name; invalid rate of the name framing.
- Calibration: the content-free prior, and accuracy before and after.
- Size: 0.8B vs 4B on the same prompt.

## 3. Q2: fine-tuning

| Experiment | Val acc | Trainable params | Train s | Peak GB |
|---|---|---|---|---|
| lora (r16, all) |  |  |  |  |
| lora-r4 / r64 |  |  |  |  |
| lora-attention / full-attention |  |  |  |  |
| lora-2ep / letters |  |  |  |  |
| full |  |  |  |  |

- Why LoRA is computationally approachable: ...
- The DeltaNet target decision and its measured cost.
- Trade-offs settled, and why.

## 4. Q3: comparisons

- ROPE (r = 0.01, paired per fold) against the Part 1 and Part 2 systems; command in
  `llm/README.md`.
- Resource perspective: tokens, seconds, peak memory, per accuracy point gained.

## 5. Q4: robustness

Accuracy by set (mean over 5 folds) and consistency (`ntl-llm consistency`):

| Set | zs 0.8B | lora 0.8B | zs 4B | lora 4B |
|---|---|---|---|---|
| folds |  |  |  |  |
| ood-train-regen |  |  |  |  |
| ood-kimi-nothink |  |  |  |  |
| typography |  |  |  |  |
| truncate-50 / 25 |  |  |  |  |
| paraphrase-dipper |  |  |  |  |

- Prompt-source shift (train_regen) and the one-label setting shift (kimi no-think).
- The typography stress test: why these marks (em dash shares 8-82% by label), what changed.
- Truncation as a "short snippet" shift.
- DIPPER paraphrases: quality report (`paraphrase-dipper-quality.json`), the DIPPER-style
  caveat, consistency overall and per label.

## 6. Q5: what to do about it

Ideas, with the feasibility argument, and (extra mile) the tested one.

## Not verified / limits

- Everything runs on Snellius; local runs were smoke tests on CPU only.
- DIPPER output quality is measured, not human-checked.
