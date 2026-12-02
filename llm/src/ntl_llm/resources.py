"""Measure time and GPU memory, for the resource side of the comparisons."""

from time import perf_counter

import torch


class Usage:
    """Wall time and peak GPU memory of a block of work."""

    def __init__(self, device: str):
        self.cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.seconds = 0.0
        self.peak_gb = None

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.start = perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
            self.peak_gb = torch.cuda.max_memory_allocated() / 2**30
        self.seconds = perf_counter() - self.start
        return False

    def as_dict(self, tokens: int | None = None, **extra) -> dict:
        result = {
            "seconds": round(self.seconds, 2),
            "peak_gpu_memory_gb": None if self.peak_gb is None else round(self.peak_gb, 3),
            "gpu": torch.cuda.get_device_name() if self.cuda else None,
        }
        if tokens is not None:
            result |= {
                "tokens": tokens,
                "tokens_per_second": round(tokens / self.seconds, 1) if self.seconds else None,
            }
        return result | extra
