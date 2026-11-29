"""Warnings attributed to the caller of mr1."""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import mr2
import torch

_INTERNAL = (Path(__file__).parent, Path(torch.__file__).parent, Path(mr2.__file__).parent)


def warn(message: str, category: type[Warning] = UserWarning) -> None:
    """Warn, attributing the warning to the first caller outside of mr1, mr2 and torch.

    Parameters
    ----------
    message
        The warning message.
    category
        The warning category.
    """
    level, frame = 1, inspect.currentframe()
    while frame is not None and any(Path(frame.f_code.co_filename).is_relative_to(p) for p in _INTERNAL):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level)
