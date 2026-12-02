from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    precision = np.cumsum(ranked) / np.arange(1, ranked.size + 1)
    return float((precision * ranked).sum() / positives)


def mean_average_precision(labels: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray]:
    per_class = np.array(
        [average_precision(labels[:, index], scores[:, index]) for index in range(labels.shape[1])]
    )
    return float(np.nanmean(per_class)), per_class


def relative_error(reference: float, value: float) -> float:
    return abs(value - reference) / max(abs(reference), 1e-12)


def sparse_budget(n: int, m: int, multiplier: float) -> int:
    s0 = 1e-3 * max(n, m) * np.log(max(n, m)) ** 4
    return min(n * m, max(max(n, m) + 1, int(round(multiplier * s0))))


@dataclass
class Timer:
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0


@contextmanager
def timed(timer: Timer):
    wall = time.perf_counter()
    cpu = time.process_time()
    yield
    timer.wall_seconds += time.perf_counter() - wall
    timer.cpu_seconds += time.process_time() - cpu


def aggregate_seed_rows(rows: list[dict]) -> dict:
    numeric = {
        key
        for row in rows
        for key, value in row.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    summary = {"runs": len(rows)}
    for key in sorted(numeric):
        values = np.asarray([row[key] for row in rows if key in row], dtype=float)
        summary[key] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        }
    return summary


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
