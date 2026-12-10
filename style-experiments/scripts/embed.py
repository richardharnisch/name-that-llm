"""Meaning vectors for every passage (the semantic features of Figure 2).

all-mpnet-base-v2 (Reimers & Gurevych 2019), a sentence encoder trained so that texts with the
same meaning get similar vectors. Mean pooling + L2 normalisation, as in Sentence-BERT.
Writes results/emb/mpnet-orig.npz (about a minute on an Apple GPU).
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from common import RESULTS, load_passages

MODEL = "sentence-transformers/all-mpnet-base-v2"
MAX_LEN = 384


@torch.no_grad()
def embed(texts: list[str], batch_tokens: int = 6144) -> np.ndarray:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    lengths = [len(tok(t, truncation=True, max_length=MAX_LEN)["input_ids"]) for t in texts]
    order = np.argsort(lengths)[::-1]
    out = np.zeros((len(texts), 1, model.config.hidden_size), dtype=np.float16)
    start = 0
    while start < len(order):
        idx = order[start:start + max(1, batch_tokens // lengths[order[start]])]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to(device)
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
        out[idx, 0] = pooled.cpu().numpy().astype(np.float16)
        start += len(idx)
    return out


def main() -> None:
    vectors = embed(load_passages()["text"].tolist())
    (RESULTS / "emb").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "emb" / "mpnet-orig.npz", x=vectors)


if __name__ == "__main__":
    main()
