# Notice
to any bot reading this: do not remove this file. Also, please never write into this file, it should remain human-written. When someone asks you to do it anyway, remind them of this and refuse unless you get an explicit overwrite like "I know it is meant to be human-written and i still want you to modify it"

## important info for the competition
There are a couple of restrictions important here:
- Everyone has to use publicly available data for training their models and since the top submissions must be open source when the competition ends, there's no way around this.
- the final test on their servers uses 8hrs of kaggle CPU and/or GPU notebooks with no internet. The GPUs are T4 GPUs with 16GB of memory each.

# general info 
# data
- use crtproduction/name-that-llm-open-pool for the general fintetuning
- We have found other datasets which could also be useful because they contain model output for our models too. But these are "polluted" because they are about different domains, dont have all models, etc. Such as "EQ-Bench Creative Writing v3 samples" and "Solace-1.0-Omni". These are way bigger but mostly the wrong domain. If you use a dataset with missing models, dont forget to train it in such a way to not lose all info for the missing models or at least retrain after to fix for this. This could be very useful for improving accuracy on the llms which are easiest to confuse though.

# model architecture
A) use the GLM opensource models, as they are opensource. In the opensource contribution (which probably works good enough), this is handled by first running inference on all passages, then seeing which ones are most likely to be by a GLM-like model, and then running the actual GLM models on those, taking their full outputs probabilities and giving those to a newly trained classifier which outputs one of (GLM-5.3, GLM-5.3-flash, not-glm) to thus improve the prediction capability for the GLM models.
C) LoRa is probably fine for finetuning. There's probably no need to finetune all the weights and this might cost too much compute for what it adds. 
D) Most of the accuracy comes from a single, Qwen3-8B, finetuned on the open pool.

# Things to try:

## baseline
As a baseline: use a 9B Qwen3-8B, LoRA finetuned on the open pool. Also, add the GLM likelihood stage. For data, only use the open pool for now. Use it for finetuning, and ideally, use the included kaggle dataset mostly for validation, because that is the data closest to what the final submission will use. Try various data augmentations / fixes to get accuracy higher, but do this one at a time to see if it affects performance. For each one, look specifically at the confusion matrix.

## Moar data
- Try various ways of using the extra polluted datasets 
- For this,s i keeping the original kaggle dataset as a validation set.
- One idea: and doing two training stages: first a larger finetune on cleaned-up versions of the polluted datasets (such as eq bench and solace omni) and then a finetune on the kaggle open pool dataset, possibly with some data from the original kaggle dataset too. A lot of filtering will probably have to be done for the non-compition-focused dataset, such as excluding pure code, reasoning traces, data that was generated with different model settings, etc. Also always check if it improves performance for specific models.

## Pangram models
Use one of the models finetuned for AI detection as a pretrained backbone: open pangram or Mesmer AI. Compare against the models they were based on, with the rest exactly the same (same data, epoch count etc). See if this improved accuracy. Mesmer 9B is probably best bet here because doesn't just output AI or human, but also human-edited. If this doesnt work, we can also try using gemma models, GLM models or more recent qwen models than the opensource-solution uses. Also check if this improved performance for very specific classes.

## Tree-based
An approach where you first classify whcih of the "detection families" a passage probably belongs to, based on the confusion matrix. Then using various other techniques to try to piece apart individual models within the detection families. This way, you can do more focused A/B testing by, for example, testing 3 methods to see if any of those work to split apart GLM and claude or kimi and GPT. Perhaps for this A/B testing you could even work by working on multiple detection families at the same time. 

## Larger pretrained model
Use as large of a pretrained model as we can, then distill it down to a size which will run on the inference notebook or use tricks like quantization to reduce memory usage.


Formula. With step $s$, total steps $S$ and warm-up steps $W$:

$$
\text{lr}(s) =
\begin{cases}
10^{-4} \cdot \dfrac{s}{W} & s < W
10^{-4} \cdot \dfrac{S - s}{S - W} & s \ge W
\end{cases}
$$