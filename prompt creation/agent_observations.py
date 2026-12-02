"""Style notes and example passages that Claude (the coding agent) chose by reading.

Source: the ``train_regen`` split of the extended-v7 dataset (``passages_clean.csv``).
Its 252 passages answer 14 writing requests, each answered by all 18 models, and none
of them is in ``data/folds.csv``. No validation fold therefore contains a passage that
was read here, and the notes and exemplars are the same for every fold.

Claude read the passages of the ten requests in ``READ_REQUESTS`` side by side: 180
passages, ten per model, with the topic held fixed in each request. It wrote the notes
from that reading and checked the typographic claims (quote style, em-dashes, spaces
before line breaks, sentence openers, spelling) by counting them over all 14 requests.
Length is left out: every passage was generated with its own target length, so length
says little about the model.
"""

READ_REQUESTS = (
    "tr_p051", "tr_p054", "tr_p060", "tr_p063", "tr_p072",
    "tr_p076", "tr_p081", "tr_p085", "tr_p086", "tr_p092",
)

# Habits shared by a company's models. Qwen and Moonshot AI have one model each, so
# their notes are in MODEL_NOTES only.
FAMILY_NOTES = {
    "OpenAI": (
        "Curly apostrophes and quotation marks (’ “ ”), never straight ones, and no "
        "contractions. A sober, explanatory register; lists of four to six nouns with a "
        'comma before the last; contrasts of the form "not X, but Y"; in literary pieces, '
        "chains of short clauses joined by semicolons."
    ),
    "Google": (
        "The most ornate vocabulary (profound, intricate, relentless, tapestry, "
        "architecture, fundamentally). Often restates the request in the first sentence "
        '("From a sociological perspective, ...") and starts sentences with "Ultimately,", '
        '"Consequently," or "Conversely,". Mixes straight and curly quotes. When it writes '
        "several paragraphs, a space often comes before each line break."
    ),
    "Anthropic": (
        "Straight apostrophes and quotation marks (' \"), never curly ones. Em-dashes in "
        "most passages, some contractions (doesn't, isn't) and occasional *italics* in "
        "Markdown for emphasis or titles. Confident, compressed sentences that often end "
        "on a crisp reversal."
    ),
    "ZAI": (
        "Straight quotes and frequent em-dashes, like the Anthropic models, with erudite "
        "specifics (named thinkers, historical details, foreign phrases in *italics*) and "
        "a witty last line."
    ),
}

MODEL_NOTES = {
    "gpt-5.5": (
        "Plain and clear: defines the idea, explains it, and ends on a neat aphorism. Puts "
        "key terms in curly quotes. Told to begin with a given phrase, it may write that "
        "phrase as a sentence of its own, ending in a full stop."
    ),
    "gpt-5.6-luna": (
        "Textbook-like and even-paced: sentences of similar length linked by \"therefore\" "
        "and \"however\", and framings such as \"Its implication is not that ..., but "
        'that ...".'
    ),
    "gpt-5.6-sol": (
        "Thorough and qualified: adds caveats (\"The story is powerful but not simple\", "
        '"scientists debate") and explains with colons. May also write a dictated opening '
        "phrase as a sentence of its own."
    ),
    "gpt-5.6-terra": (
        "Dense, list-heavy sentences full of abstract nouns; either very compressed or "
        "long and exhaustive; hyphenated coinages (bronze-bright)."
    ),
    "gpt-6-astra": (
        "Measured and hedged: states the limits of its own claims (\"only one ingredient\", "
        '"not a simple story of wolves alone"); short paragraphs, often a short last one. '
        "May also write a dictated opening phrase as a sentence of its own."
    ),
    "gemini-3.1-pro-preview": (
        "Dramatic metaphors even in explanations (\"assassinate its soul\", \"a lifeless "
        'autopsy report"), rhetorical questions, and *italic* emphasis on single words.'
    ),
    "gemini-3.6-flash": (
        "The most formulaic Gemini: terms in 'single quotes', \"transformative\" and "
        '"profound", and a last sentence that starts with "Ultimately,".'
    ),
    "gemini-3.7-flash": (
        "Very dense academic jargon (intersubjective, phenomenological, balkanized, reify, "
        'epistemic enclaves) in long sentences; "Crucially,"; book titles in *italics*.'
    ),
    "gemini-3.8-flash": (
        "Lyrical, martial imagery (\"molten clarion\", \"struck shields\", \"wolves drawn to "
        'bleeding prey") and a closing antithesis of the form "One is ..., the other ...".'
    ),
    "claude-fable-5": (
        "Polished and informative: cites titles and dates (*A Theory of Justice* (1971)), "
        'writes "Consider ...", and ends on an elegant reversal.'
    ),
    "claude-opus-4-6": (
        "Compressed, at times a single long sentence; sometimes puts spaces around "
        "em-dashes ( — ); evaluative adverbs (elegantly, remarkable, unmistakably)."
    ),
    "claude-opus-4-8": (
        'Plain and conversational: contractions, "Imagine ..." openings, short clear '
        "sentences and a tidy one-line conclusion."
    ),
    "claude-opus-5": (
        "British spelling (favour, colour, maximises), concrete specifics (numbers, names, "
        "foreign words in *italics*), dry wit, and sometimes a candid caveat "
        '("Worth noting: ...").'
    ),
    "claude-sonnet-5": (
        "Long flowing sentences strung together with em-dashes, academic name-dropping "
        '(Habermasian, pluralistic ignorance), groups of three, and "less X than Y" '
        "phrasing."
    ),
    "qwen3.8-max": (
        "Curly apostrophes but almost never an em-dash. Plain, compact wording and "
        "comma-separated lists; often ends with one extra sentence that restates the point "
        '("Necessary treason is often translation’s deepest fidelity to the original '
        'work.").'
    ),
    "glm-5.3": (
        "Erudite essays that name thinkers and specifics (Frankfurt, Dennett, Berger and "
        'Luckmann, Linear B), often in several paragraphs, with conversational turns ("Perhaps. '
        'But ...") and a witty last line ("less an insult than a job description").'
    ),
    "glm-5.3-flash": (
        'Compressed and quotable: colon-led openings ("The bronze world was a web: ..."), '
        "sometimes spaces around em-dashes ( — ), brief name-drops (Durkheim, Habermas, "
        "Frost)."
    ),
    "kimi-k3": (
        'Earnest and somewhat generic; mixes curly and straight quotes; "not merely X, but '
        'Y"; long sentences that trail off in participle clauses; ends on an uplifting moral '
        '("proving that nature’s connections run deeper than we often imagine").'
    ),
}

# The passage judged most typical of each model, out of its ten read passages.
STAR_EXEMPLARS = {
    # Curly quotes, a list of nouns, and an aphoristic last sentence.
    "gpt-5.5": "tr_p060__gpt-5.5__a0",
    # Textbook explanation with "Its implication is not that ..., but that ...".
    "gpt-5.6-luna": "tr_p051__gpt-5.6-luna__a0",
    # Dictated opener written as a fragment, short paragraphs, an explicit caveat.
    "gpt-5.6-sol": "tr_p086__gpt-5.6-sol__a0",
    # Exhaustive, list-heavy sentences of abstract nouns.
    "gpt-5.6-terra": "tr_p063__gpt-5.6-terra__a0",
    # A hedged explanation that states the limits of its own claims.
    "gpt-6-astra": "tr_p085__gpt-6-astra__a0",
    # Dramatic metaphors, italic emphasis, "Ultimately,".
    "gemini-3.1-pro-preview": "tr_p060__gemini-3.1-pro-preview__a0",
    # 'Single quotes', "transformative", "Consequently," and "Ultimately,".
    "gemini-3.6-flash": "tr_p051__gemini-3.6-flash__a0",
    # Dense academic jargon in long sentences.
    "gemini-3.7-flash": "tr_p063__gemini-3.7-flash__a0",
    # Martial imagery, "Conversely,", spaces before line breaks, closing antithesis.
    "gemini-3.8-flash": "tr_p092__gemini-3.8-flash__a0",
    # Italic title with its year, straight quotes, em-dash, closing reversal.
    "claude-fable-5": "tr_p051__claude-fable-5__a0",
    # Em-dash with spaces around it, "elegantly".
    "claude-opus-4-6": "tr_p085__claude-opus-4-6__a0",
    # Contractions, short sentences, straight quotes.
    "claude-opus-4-8": "tr_p072__claude-opus-4-8__a0",
    # British spelling (favour, maximises), straight quotes, em-dashes.
    "claude-opus-5": "tr_p051__claude-opus-5__a0",
    # Long sentences joined by em-dashes, academic name-dropping.
    "claude-sonnet-5": "tr_p063__claude-sonnet-5__a0",
    # No em-dash, curly apostrophe, a last sentence that restates the point.
    "qwen3.8-max": "tr_p060__qwen3.8-max__a0",
    # Named thinkers, "Perhaps. But ...", paragraphs.
    "glm-5.3": "tr_p072__glm-5.3__a0",
    # Em-dashes with spaces around them, compressed sentences.
    "glm-5.3-flash": "tr_p086__glm-5.3-flash__a0",
    # Earnest tone and an uplifting moral at the end.
    "kimi-k3": "tr_p086__kimi-k3__a0",
}
