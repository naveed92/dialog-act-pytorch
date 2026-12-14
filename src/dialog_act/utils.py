"""Small helpers shared by the models and the trainer."""

from __future__ import annotations

import random

import numpy as np
import torch


def lengths_to_mask(lengths, max_len=None):
    """Turn a 1-D tensor of lengths into a boolean mask of shape ``(len(lengths), max_len)``.

    ``mask[i, j]`` is True for ``j < lengths[i]``. ``max_len`` defaults to the largest length.
    """
    if lengths.dim() != 1:
        raise ValueError("lengths must be 1-dimensional")
    if max_len is None:
        max_len = int(lengths.max())
    positions = torch.arange(max_len, device=lengths.device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name="auto"):
    """Resolve a device name. ``auto`` picks CUDA when available and the CPU otherwise."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)
