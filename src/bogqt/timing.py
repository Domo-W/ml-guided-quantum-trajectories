"""Wall-clock sections with a CUDA sync on either side of GPU work."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

import torch


def synchronize(device: torch.device | str) -> None:
    resolved = torch.device(device)
    if resolved.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved)


class Timer:
    def __init__(self, enabled: bool, device: torch.device | str) -> None:
        self.enabled = enabled
        self.device = torch.device(device)
        self.totals: dict[str, float] = defaultdict(float)

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        synchronize(self.device)
        started = time.perf_counter()
        try:
            yield
        finally:
            synchronize(self.device)
            self.totals[name] += time.perf_counter() - started

    def as_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in self.totals.items()}
