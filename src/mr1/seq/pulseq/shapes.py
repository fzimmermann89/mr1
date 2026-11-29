"""Pulseq shape compression: run-length encoding of the derivative.

Two equal consecutive values ``v v n`` stand for ``v`` repeated ``n + 2`` times; the cumulative
sum of the expanded values is the shape. A shape whose stored count equals its number of
samples is stored uncompressed.
"""

from __future__ import annotations

import math

import numpy as np
import torch

_QUANTUM = 1e-7
"""Quantization of the derivative before run-length encoding, as MATLAB and pypulseq."""


def compress(samples: torch.Tensor) -> tuple[str, ...]:
    """Compress a shape into formatted strings, or return formatted samples if not shorter (always for <= 4 samples)."""
    values = samples.detach().to(torch.float64).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError('A shape must be finite')

    def fmt(v: float) -> str:
        return f'{0.0 if v == 0 else v:.9g}'

    if len(values) <= 4:
        return tuple(fmt(v) for v in values.tolist())
    scaled = values / _QUANTUM
    quantized = np.round(np.concatenate((scaled[:1], np.diff(scaled))))
    error = scaled - np.cumsum(quantized)
    derivative = quantized + np.concatenate(([0.0], np.diff(np.round(error))))
    # Run-length encode on the formatted strings so two distinct derivatives that format identically never collide.
    formatted = [fmt(v) for v in (derivative * _QUANTUM).tolist()]
    packed: list[str] = []
    i, n = 0, len(formatted)
    while i < n:
        token = formatted[i]
        j = i + 1
        while j < n and formatted[j] == token:
            j += 1
        if j - i > 1:
            packed.extend((token, token, str(j - i - 2)))
        else:
            packed.append(token)
        i = j
    return tuple(packed) if len(packed) < n else tuple(fmt(v) for v in values.tolist())


def decompress(packed: list[float], num_samples: int, where: str = 'shape') -> torch.Tensor:
    """Decompress a shape, checking the run counts and the number of samples.

    Raises
    ------
    ValueError
        If a run count is not a nonnegative integer, or the samples do not add up to `num_samples`.
    """
    if len(packed) == num_samples:
        return torch.tensor(packed, dtype=torch.float64)
    if len(packed) > num_samples:
        raise ValueError(f'{where}: {len(packed)} stored values for {num_samples} samples')
    derivative: list[float] = []
    i = 0
    while i < len(packed):
        value = packed[i]
        if i + 1 < len(packed) and packed[i + 1] == value:
            if i + 2 >= len(packed):
                raise ValueError(f'{where}: a run lacks its count')
            count = packed[i + 2]
            if count < 0 or count != math.floor(count):
                raise ValueError(f'{where}: invalid run count {count}')
            repeat = int(count) + 2
            if len(derivative) + repeat > num_samples:
                raise ValueError(f'{where}: more than {num_samples} samples')
            derivative += [value] * repeat
            i += 3
        else:
            derivative.append(value)
            i += 1
    if len(derivative) != num_samples:
        raise ValueError(f'{where}: {len(derivative)} samples instead of {num_samples}')
    return torch.cumsum(torch.tensor(derivative, dtype=torch.float64), 0)
