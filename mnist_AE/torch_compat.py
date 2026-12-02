"""Compatibility helpers for local PyTorch 2.x and server PyTorch 1.12."""

from __future__ import annotations

from pathlib import Path

import torch


def load_state(path: Path, device: torch.device | str):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
