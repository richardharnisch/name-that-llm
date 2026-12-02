"""Sampling settings for the exact expected-accuracy analysis (project question 1).

For each setting, scoring computes the probability that one sampled answer token is the
correct letter (and that it is any letter), so no sampling runs or seeds are needed.
Kept apart from `inference` so that `metrics` imports without torch.
"""

TEMPERATURES = (0.5, 1.0, 1.5)
TOP_PS = (0.8, 0.95, 1.0)
SAMPLING_GRID = tuple((t, p) for t in TEMPERATURES for p in TOP_PS)


def sampling_key(temperature: float, top_p: float) -> str:
    return f"T{temperature:g}_p{top_p:g}"
