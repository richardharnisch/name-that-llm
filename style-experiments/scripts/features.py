"""The 25 hand-made stylometric features (Figures 2 and 3). One row per passage.

Rates are per 100 words. Nothing here looks at which topic a passage is about: the features
count punctuation, typography, sentence and word shapes, and closed-class word use.
"""

from __future__ import annotations

import re

import nltk
import numpy as np
import pandas as pd
import textstat

from common import RESULTS, load_passages

# NLTK's English stop-word list (198 words), the standard closed-class list. Frozen here so the
# features do not depend on a downloaded corpus.
FUNCTION_WORDS = frozenset("""
a about above after again against ain all am an and any are aren aren't as at be because been
before being below between both but by can couldn couldn't d did didn didn't do does doesn
doesn't doing don don't down during each few for from further had hadn hadn't has hasn hasn't
have haven haven't having he he'd he'll her here hers herself he's him himself his how i i'd if
i'll i'm in into is isn isn't it it'd it'll it's its itself i've just ll m ma me mightn mightn't
more most mustn mustn't my myself needn needn't no nor not now o of off on once only or other our
ours ourselves out over own re s same shan shan't she she'd she'll she's should shouldn
shouldn't should've so some such t than that that'll the their theirs them themselves then
there these they they'd they'll they're they've this those through to too under until up ve very
was wasn wasn't we we'd we'll we're were weren weren't we've what when where which while who whom
why will with won won't wouldn wouldn't y you you'd you'll your you're yours yourself yourselves
you've
""".split())

# A word is a run of letters, with apostrophes inside it kept ("don't" is one word).
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")

FEATURE_GROUPS = {
    "length & rhythm": ["log_words", "n_sentences", "mean_sentence_len", "sd_sentence_len",
                        "flesch_reading_ease"],
    "punctuation": ["comma", "semicolon", "colon", "em_dash", "question", "hyphen_compound",
                    "numbers"],
    "typography": ["curly_apostrophe", "straight_apostrophe", "curly_double_quote",
                   "straight_double_quote"],
    "vocabulary": ["mean_word_len", "mattr", "function_word_share", "nominalization"],
    "syntax & voice": ["first_person", "second_person", "contraction", "conjunction_start",
                       "participial_clause"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
GROUP_OF = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}

PRETTY = {
    "log_words": "word count (log)", "n_sentences": "sentences", "mean_sentence_len": "sentence length",
    "sd_sentence_len": "sentence length SD", "flesch_reading_ease": "Flesch ease",
    "comma": "commas", "semicolon": "semicolons", "colon": "colons", "em_dash": "em dashes",
    "question": "question marks", "hyphen_compound": "hyphenated words", "numbers": "numbers",
    "curly_apostrophe": "curly apostrophes", "straight_apostrophe": "straight apostrophes",
    "curly_double_quote": "curly quotes", "straight_double_quote": "straight quotes",
    "mean_word_len": "word length", "mattr": "vocab. richness (MATTR)",
    "function_word_share": "function-word share", "nominalization": "nominalisations",
    "first_person": "I / we", "second_person": "you", "contraction": "contractions",
    "conjunction_start": "And/But/Yet openers", "participial_clause": "participial clauses",
}

FIRST = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
SECOND = {"you", "your", "yours"}
CONJ = {"and", "but", "yet", "so", "or"}
NOMINAL = re.compile(r"[a-z]{3,}(?:tion|sion|ment|ness|ity|ance|ence)s?$")


def mattr(words: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio (Covington & McFall 2010); length-independent."""
    if len(words) <= window:
        return len(set(words)) / max(1, len(words))
    ratios = [len(set(words[i:i + window])) / window for i in range(len(words) - window + 1)]
    return float(np.mean(ratios))


def passage_features(text: str) -> dict[str, float]:
    words = [w for w in WORD.findall(text) if not w[0].isdigit()]  # drops superscripts like ²
    lower = [w.lower().replace("’", "'") for w in words]
    n = max(1, len(words))
    per100 = 100.0 / n
    sentences = nltk.sent_tokenize(text)
    sent_lens = [len(re.findall(r"[^\W\d_]+", s)) for s in sentences] or [0]
    return {
        "log_words": float(np.log(n)),
        "n_sentences": float(len(sentences)),
        "mean_sentence_len": float(np.mean(sent_lens)),
        "sd_sentence_len": float(np.std(sent_lens)),
        "flesch_reading_ease": float(textstat.flesch_reading_ease(text)),
        "comma": text.count(",") * per100,
        "semicolon": text.count(";") * per100,
        "colon": text.count(":") * per100,
        "em_dash": text.count("—") * per100,
        "question": text.count("?") * per100,
        "hyphen_compound": len(re.findall(r"[^\W\d_]-[^\W\d_]", text)) * per100,
        "numbers": len(re.findall(r"\d+", text)) * per100,
        "curly_apostrophe": len(re.findall(r"(?<=\w)’(?=\w)", text)) * per100,
        "straight_apostrophe": len(re.findall(r"(?<=\w)'(?=\w)", text)) * per100,
        "curly_double_quote": len(re.findall(r"[“”]", text)) * per100,
        "straight_double_quote": text.count('"') * per100,
        "mean_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "mattr": mattr(lower),
        "function_word_share": sum(w in FUNCTION_WORDS for w in lower) / n,
        "nominalization": sum(bool(NOMINAL.match(w)) for w in lower) * per100,
        "first_person": sum(w in FIRST for w in lower) * per100,
        "second_person": sum(w in SECOND for w in lower) * per100,
        "contraction": sum("'" in w for w in lower) * per100,
        "conjunction_start": sum(
            bool(re.match(r"\W*(\w+)", s)) and re.match(r"\W*(\w+)", s).group(1).lower() in CONJ
            for s in sentences
        ) / max(1, len(sentences)),
        "participial_clause": len(re.findall(r",\s+[a-z]+ing\b", text)) * per100,
    }


def feature_table(texts) -> pd.DataFrame:
    return pd.DataFrame([passage_features(t) for t in texts])[FEATURES]


def main() -> None:
    """Write results/style_features.parquet: the 25 features for every passage."""
    frame = load_passages()
    table = feature_table(frame.text)
    table.insert(0, "id", frame.id)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_parquet(RESULTS / "style_features.parquet")


if __name__ == "__main__":
    main()
