# Which LLM wrote this? The answer is in the style, not the meaning

## The task

We give a classifier a passage of text. The classifier must tell which of 18 LLMs wrote it.
Random guesses are correct 5.6% of the time.

Our data has 4,818 passages for 282 prompts. All 18 models answered the same prompts. We keep
all passages of one prompt in one cross-validation fold. Thus, the classifier always sees
prompts in validation that it did not see in training.

## The problem: most NLP methods remove style

Most NLP methods have one aim: two texts with the same meaning must get the same
representation. "However" and "therefore" must be near each other. A semicolon and a comma
must be near each other. Case, punctuation and stopwords are noise, so we remove them.

For our task, this aim is wrong. All models write about the same topic, so the meaning of a
passage tells us almost nothing about its author. The signal is in the choices that semantic
methods remove: which word, which punctuation mark, which format.

## What our results show

### Pretrained embeddings do worse than raw tokens

| Representation | Validation accuracy |
|---|---|
| BPE token indicators, log-linear | 30.4% |
| fastText 300d, frozen, mean pooling | 19.6% |
| GloVe 300d, frozen, mean pooling | 18.6% |

GloVe and fastText put words with similar contexts near each other. In our nearest-neighbour
check, fastText put `however` near `therefore`. GloVe put the semicolon near the colon and
the comma. These are the differences that identify a model. Mean pooling then averages the
remaining differences.

### TF-IDF did worst of the three BPE encoders

TF-IDF gives less weight to frequent words. But frequent words, such as function words and
punctuation, are the best style markers. Research on authorship has used them for a long time.
The Federalist Papers study by Mosteller and Wallace used words such as "upon" and "whilst".
In our grid, TF-IDF had the lowest validation accuracy for all three models.

### Token indicators did better than bag-of-words

A token indicator records only if a token occurs. Bag-of-words records how many times it
occurs. The best single result came from token indicators. If a model uses a signature token
at all, that is a strong signal. The number of times is less important.

### Content causes overfitting

The meaning of a passage does not identify its author, but it gives the classifier many
features to memorise. Our models reach 89% to 100% training accuracy and only 27% to 30%
validation accuracy. An LSTM on GloVe reached 99.7% training accuracy on four folds, but it
did not do better than mean pooling.

Prompt-grouped folds are necessary here. Without them, the classifier can learn the prompt
and not the author, and the validation score is too high.

## What to do in practice

1. **Keep the raw text.** Do not lowercase. Do not remove stopwords or punctuation. Make sure
   that the tokenizer keeps newlines and markdown symbols.
2. **Use character n-grams.** Sequences of 2 to 5 characters are a strong baseline for
   authorship. They capture punctuation, spacing, word endings and format together.
3. **Add structure features.** Examples: markdown headers, bullet lists, bold text, number of
   paragraphs, an opening sentence such as "Certainly!", a summary at the end.
4. **Use distributions, not only counts.** Examples: the spread of sentence length, the
   variation of punctuation rate, the number of different words.
5. **Fine-tune; do not freeze.** A fine-tuned DistilRoBERTa reached 53% test accuracy on a
   larger dataset of 212,623 passages. Fine-tuning can move the model from meaning to form.
   A frozen sentence encoder keeps its focus on meaning.
6. **Expect short passages to be difficult.** Style signal increases with length. One
   sentence can give the meaning, but not the style. The median passage has about 100 words.

## Summary

For LLM attribution, the usual NLP steps work against the task. Lowercasing, stopword removal,
TF-IDF weights and semantic embeddings all remove the signal. Use methods that stay near the
raw text.
