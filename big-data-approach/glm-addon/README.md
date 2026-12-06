# GLM add-on (pilot)

The base classifier (Qwen3 LoRA, `../qwen3-lora/`) is weak on the two GLM classes: in the 20k run,
test recall was 0.22 for `glm-5.3` and 0.19 for `glm-5.3-flash`, against a mean of 0.44 for the
other classes. Most GLM errors go to Claude classes, not only to the other GLM class.

The add-on scores candidate passages with the real open-weight GLM models: a passage that GLM wrote
should be likely under GLM. A small 3-class head (glm-5.3 / glm-5.3-flash / not-GLM) uses these
likelihood features and replaces the GLM part of the base model's 18-class distribution.

This is a **pilot on 500 passages**, to show that the idea works, not a full evaluation.

## Method

1. **Selection.** From the base model's val sample, take the passages with GLM mass
   m = p(glm-5.3) + p(glm-5.3-flash) >= 0.05 and pick 500 at random (`prepare_pilot.py`).
2. **Scoring.** Score each passage with GLM-5.3-Flash and GLM-5.3 (UD-IQ3_XXS GGUF, llama.cpp).
   Before each passage, a prefix that asks for a paragraph of about the passage's word count:
   `[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about {n_words} words, with no title or headings.<|assistant|><think></think>`.
   Only passage tokens are scored, and only the first 160 (`scorer/glm_score.cpp`).
3. **Features** per model: mean, std and 10th percentile of the token log-probs, mean entropy,
   top-1 rate. Plus GLM-5.3 minus Flash (mean log-prob, mean entropy), the base model's
   log p(glm-5.3), log p(glm-5.3-flash), log(1 - m), and log(tokens). 16 features.
4. **Head.** StandardScaler + multinomial logistic regression (C = 1, balanced class weights).
   Out-of-fold predictions from 5-fold GroupKFold by prompt. Nothing is tuned on the pilot passages.
5. **Combination.** p'_k = q_k for the two GLM classes, q_not * p_k / (1 - m) for the other 16.
   This keeps the base model's order among the 16 other classes.
6. **Control.** The same head with only the 3 base-model features. The gain of the add-on over the
   control is what the GLM likelihood adds; the control alone shows what recalibration alone gives.

Steps 3 to 6 are in `pilot_analysis.py`, which runs on a laptop.

The method follows the public Kaggle notebooks by estopadilla ("Real GLM-5.3 Likelihood"), but the
code is our own. Differences: fixed threshold, 3-class head, 16 features, and the models run whole on
Snellius GPUs (stock llama.cpp), so the notebooks' layer-segment runner is not needed.

## Files

| File | What |
|---|---|
| `prepare_pilot.py` | Picks the 500 passages, writes `results/passages.parquet` and the scorer input `results/passages.bin` |
| `scorer/glm_score.cpp`, `scorer/CMakeLists.txt` | Scorer: per-token log-prob, full-vocabulary entropy and top-1 flag, built on llama.cpp |
| `pilot_analysis.py` | Features, head, combination, control, result table (`results/pilot-table.md`) |
| `jobs/env.sh` | Shared paths and modules for the jobs; pins the llama.cpp version |
| `jobs/setup.job` | CPU job: builds llama.cpp + scorer (CUDA), downloads both GGUFs (~400 GB, scratch), picks the passages |
| `jobs/score.job` | GPU job: scores the passages with one model |
| `run_pilot.sh` | Submits setup, a 20-passage debug run, Flash and GLM-5.3 as a chain |

## Hardware and cost

| Job | Hardware | Expected time | Approx. SBU |
|---|---|---|---|
| setup | `rome`, 16 cores | 1-2 h (download speed) | ~30 |
| debug, Flash, 20 passages | 2 H100 | ~15 min | ~100 |
| Flash, 500 passages | 2 H100 | ~20 min | ~130 |
| GLM-5.3, 500 passages | 4 H100 (the student maximum) | ~25 min | ~300 |
| **Total** | | | **~550** |

The times are estimates (mostly model loading); the logs report the measured load and scoring times.
GLM-5.3 needs all 4 GPUs a student can use, so run the pilot when no other GPU job runs.

## Steps on Snellius

After both Qwen3 training runs have finished, from the repo root:

```sh
git pull
bash big-data-approach/glm-addon/run_pilot.sh
squeue -u $USER
```

When the last job has finished: commit `results/` and `logs/`, push, and run on a laptop:

```sh
uv run python big-data-approach/glm-addon/pilot_analysis.py
```

## Checks done (on a Mac, before any Snellius run)

- **Scorer against a reference.** SmolLM2-135M-Instruct, F16 GGUF with our scorer, against the same
  model in PyTorch/transformers (float32), 5 passages including one cut to 160 tokens: identical
  token ids; per-token log-prob differences at most 0.004 on CPU and 0.03 on Metal (GPU rounding);
  entropy differences at most 0.005 (CPU); top-1 flags 100% equal; scoring a passage twice gives
  exactly the same numbers.
- **Whole pipeline.** Fake pool and fake base predictions, with a word pattern planted in the GLM
  texts, scored with two SmolLM2 quantizations in place of the two GLM models: all steps run, and the
  analysis finds the planted pattern (mean log-prob AUC 0.87; add-on better than control, p = 0.012).
- Not tested before Snellius: the CUDA build, the two GLM architectures in this llama.cpp version
  (both are listed in its architecture table), and the multi-GPU split. The debug job tests these.
