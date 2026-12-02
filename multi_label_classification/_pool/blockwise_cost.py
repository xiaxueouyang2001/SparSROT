from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairEvaluationAudit:
    n_hard: int
    n_relaxed: int
    total_possible_pairs: int
    pairs_evaluated: int
    pair_evaluation_ratio: float
    max_block_pairs: int
    full_cost_materialized: bool
    cost_evaluation_seconds: float
    pairs_by_stage: dict[str, int]


def _normalize_rows(features: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(features, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError(f"{name} contains a zero-norm feature")
    return np.ascontiguousarray(array / norms)


class IndexedCosineCost:
    """Blockwise and indexed clipped cosine costs with pair accounting.

    The object deliberately has no method that returns the full cost matrix.
    Sparse-plan evaluation can use ``cost[rows, cols]`` through ``__getitem__``.
    """

    def __init__(
        self,
        hard_features: np.ndarray,
        relaxed_features: np.ndarray,
        *,
        assume_l2_normalized: bool = False,
    ):
        if assume_l2_normalized:
            # The real-feature benchmark normalizes its frozen inputs once
            # before either method is timed. Re-normalizing here would retain a
            # second O(n_relaxed * dim) float64 copy only on the sparse path.
            self.hard = self._validated_normalized_view(hard_features, "hard_features")
            self.relaxed = self._validated_normalized_view(relaxed_features, "relaxed_features")
        else:
            self.hard = _normalize_rows(hard_features, "hard_features")
            self.relaxed = _normalize_rows(relaxed_features, "relaxed_features")
        if self.hard.shape[1] != self.relaxed.shape[1]:
            raise ValueError("hard and relaxed features must have the same dimension")
        self.shape = (self.hard.shape[0], self.relaxed.shape[0])
        self._pairs_by_stage: Counter[str] = Counter()
        self._max_block_pairs = 0
        self._cost_evaluation_seconds = 0.0

    @staticmethod
    def _validated_normalized_view(features: np.ndarray, name: str) -> np.ndarray:
        array = np.asarray(features, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError(f"{name} must be a non-empty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values")
        norms = np.linalg.norm(array, axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-7, atol=1e-8):
            raise ValueError(f"{name} must be row L2-normalized when assume_l2_normalized=True")
        return np.ascontiguousarray(array)

    def _record(self, pairs: int, elapsed: float, stage: str) -> None:
        pairs = int(pairs)
        self._pairs_by_stage[stage] += pairs
        self._max_block_pairs = max(self._max_block_pairs, pairs)
        self._cost_evaluation_seconds += float(elapsed)

    @staticmethod
    def _clip_cosine_in_place(similarity: np.ndarray) -> np.ndarray:
        np.subtract(1.0, similarity, out=similarity)
        np.clip(similarity, 0.0, 2.0, out=similarity)
        return similarity

    def cost_rows(self, start: int, stop: int, *, stage: str) -> np.ndarray:
        if not 0 <= start <= stop <= self.shape[0]:
            raise IndexError("invalid hard-feature row block")
        started = time.perf_counter()
        values = self.hard[start:stop] @ self.relaxed.T
        self._clip_cosine_in_place(values)
        self._record(values.size, time.perf_counter() - started, stage)
        return values

    def cost_columns(self, start: int, stop: int, *, stage: str) -> np.ndarray:
        if not 0 <= start <= stop <= self.shape[1]:
            raise IndexError("invalid relaxed-feature column block")
        started = time.perf_counter()
        values = self.hard @ self.relaxed[start:stop].T
        self._clip_cosine_in_place(values)
        self._record(values.size, time.perf_counter() - started, stage)
        return values

    def cost_row_indices(self, rows: np.ndarray, *, stage: str) -> np.ndarray:
        row_array = np.asarray(rows, dtype=np.int64)
        if row_array.ndim != 1 or (
            row_array.size and (row_array.min() < 0 or row_array.max() >= self.shape[0])
        ):
            raise IndexError("invalid hard-feature row indices")
        started = time.perf_counter()
        values = self.hard[row_array] @ self.relaxed.T
        self._clip_cosine_in_place(values)
        self._record(values.size, time.perf_counter() - started, stage)
        return values

    def cost_column_indices(self, cols: np.ndarray, *, stage: str) -> np.ndarray:
        col_array = np.asarray(cols, dtype=np.int64)
        if col_array.ndim != 1 or (
            col_array.size and (col_array.min() < 0 or col_array.max() >= self.shape[1])
        ):
            raise IndexError("invalid relaxed-feature column indices")
        started = time.perf_counter()
        values = self.hard @ self.relaxed[col_array].T
        self._clip_cosine_in_place(values)
        self._record(values.size, time.perf_counter() - started, stage)
        return values

    def cost_coordinates(
        self,
        rows: np.ndarray,
        cols: np.ndarray,
        *,
        stage: str,
    ) -> np.ndarray:
        row_array = np.asarray(rows, dtype=np.int64)
        col_array = np.asarray(cols, dtype=np.int64)
        if row_array.shape != col_array.shape:
            raise IndexError("row and column coordinate arrays must have the same shape")
        if row_array.ndim != 1:
            raise IndexError("coordinate arrays must be one-dimensional")
        if row_array.size and (
            row_array.min() < 0
            or row_array.max() >= self.shape[0]
            or col_array.min() < 0
            or col_array.max() >= self.shape[1]
        ):
            raise IndexError("cost coordinate is out of bounds")
        started = time.perf_counter()
        similarities = np.einsum(
            "ij,ij->i",
            self.hard[row_array],
            self.relaxed[col_array],
        )
        values = np.clip(1.0 - similarities, 0.0, 2.0)
        self._record(values.size, time.perf_counter() - started, stage)
        return values

    def log_kernel_rows(
        self,
        start: int,
        stop: int,
        epsilon: float,
        *,
        stage: str,
    ) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        values = self.cost_rows(start, stop, stage=stage)
        values *= -1.0 / epsilon
        return values

    def log_kernel_columns(
        self,
        start: int,
        stop: int,
        epsilon: float,
        *,
        stage: str,
    ) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        values = self.cost_columns(start, stop, stage=stage)
        values *= -1.0 / epsilon
        return values

    def log_kernel_row_indices(
        self,
        rows: np.ndarray,
        epsilon: float,
        *,
        stage: str,
    ) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        values = self.cost_row_indices(rows, stage=stage)
        values *= -1.0 / epsilon
        return values

    def log_kernel_column_indices(
        self,
        cols: np.ndarray,
        epsilon: float,
        *,
        stage: str,
    ) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        values = self.cost_column_indices(cols, stage=stage)
        values *= -1.0 / epsilon
        return values

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("IndexedCosineCost supports only cost[rows, cols]")
        rows, cols = key
        return self.cost_coordinates(rows, cols, stage="scalar_evaluation")

    def audit(self) -> PairEvaluationAudit:
        total = int(self.shape[0] * self.shape[1])
        evaluated = int(sum(self._pairs_by_stage.values()))
        return PairEvaluationAudit(
            n_hard=self.shape[0],
            n_relaxed=self.shape[1],
            total_possible_pairs=total,
            pairs_evaluated=evaluated,
            pair_evaluation_ratio=(float(evaluated) / total if total else 0.0),
            max_block_pairs=self._max_block_pairs,
            full_cost_materialized=False,
            cost_evaluation_seconds=self._cost_evaluation_seconds,
            pairs_by_stage=dict(self._pairs_by_stage),
        )


class PrecomputedDenseCost:
    """Indexed cost access backed by shared dense cost and log-kernel arrays.

    This provider mirrors the finalized runtime protocol: feature-level pair
    costs are constructed once before timing, then both Dense-SROT and
    SparSROT consume the same dense ``cost``/``log_kernel`` inputs.  It counts
    accesses to those arrays, not recomputed feature-pair evaluations.
    """

    def __init__(self, cost: np.ndarray, log_kernel: np.ndarray):
        self.cost = np.asarray(cost, dtype=np.float64)
        self.log_kernel = np.asarray(log_kernel, dtype=np.float64)
        if self.cost.ndim != 2 or self.cost.shape[0] == 0 or self.cost.shape[1] == 0:
            raise ValueError("cost must be a non-empty two-dimensional array")
        if self.log_kernel.shape != self.cost.shape:
            raise ValueError("log_kernel must have the same shape as cost")
        if not np.isfinite(self.cost).all() or not np.isfinite(self.log_kernel).all():
            raise ValueError("cost and log_kernel must be finite")
        self.shape = self.cost.shape
        self._pairs_by_stage: Counter[str] = Counter()
        self._max_block_pairs = 0
        self._cost_evaluation_seconds = 0.0

    def _record(self, pairs: int, elapsed: float, stage: str) -> None:
        pairs = int(pairs)
        self._pairs_by_stage[stage] += pairs
        self._max_block_pairs = max(self._max_block_pairs, pairs)
        self._cost_evaluation_seconds += float(elapsed)

    def _log_rows(self, values: np.ndarray, *, stage: str) -> np.ndarray:
        started = time.perf_counter()
        output = np.asarray(values, dtype=np.float64).view()
        output.setflags(write=False)
        self._record(output.size, time.perf_counter() - started, stage)
        return output

    def log_kernel_rows(self, start: int, stop: int, epsilon: float, *, stage: str) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if not 0 <= start <= stop <= self.shape[0]:
            raise IndexError("invalid hard-feature row block")
        return self._log_rows(self.log_kernel[start:stop], stage=stage)

    def log_kernel_columns(self, start: int, stop: int, epsilon: float, *, stage: str) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if not 0 <= start <= stop <= self.shape[1]:
            raise IndexError("invalid relaxed-feature column block")
        return self._log_rows(self.log_kernel[:, start:stop], stage=stage)

    def log_kernel_row_indices(self, rows: np.ndarray, epsilon: float, *, stage: str) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        row_array = np.asarray(rows, dtype=np.int64)
        if row_array.ndim != 1 or (row_array.size and (row_array.min() < 0 or row_array.max() >= self.shape[0])):
            raise IndexError("invalid hard-feature row indices")
        return self._log_rows(self.log_kernel[row_array], stage=stage)

    def log_kernel_column_indices(self, cols: np.ndarray, epsilon: float, *, stage: str) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        col_array = np.asarray(cols, dtype=np.int64)
        if col_array.ndim != 1 or (col_array.size and (col_array.min() < 0 or col_array.max() >= self.shape[1])):
            raise IndexError("invalid relaxed-feature column indices")
        return self._log_rows(self.log_kernel[:, col_array], stage=stage)

    def mutable_log_kernel_rows(self, start: int, stop: int, *, stage: str) -> np.ndarray:
        """Return a writable auxiliary block for the consuming sparse path.

        The caller explicitly opts into consuming ``log_kernel`` after the
        shared dense inputs have been built. Dense and sparse methods run in
        isolated processes, so this does not alter another method's input.
        """

        if not 0 <= start <= stop <= self.shape[0]:
            raise IndexError("invalid hard-feature row block")
        started = time.perf_counter()
        output = self.log_kernel[start:stop]
        self._record(output.size, time.perf_counter() - started, stage)
        return output

    def original_log_kernel_row_indices(
        self,
        rows: np.ndarray,
        epsilon: float,
        *,
        stage: str,
    ) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        row_array = np.asarray(rows, dtype=np.int64)
        if row_array.ndim != 1 or (
            row_array.size and (row_array.min() < 0 or row_array.max() >= self.shape[0])
        ):
            raise IndexError("invalid hard-feature row indices")
        started = time.perf_counter()
        output = -self.cost[row_array] / epsilon
        self._record(output.size, time.perf_counter() - started, stage)
        return output

    def original_log_kernel_column_indices(
        self,
        cols: np.ndarray,
        epsilon: float,
        *,
        stage: str,
    ) -> np.ndarray:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        col_array = np.asarray(cols, dtype=np.int64)
        if col_array.ndim != 1 or (
            col_array.size and (col_array.min() < 0 or col_array.max() >= self.shape[1])
        ):
            raise IndexError("invalid relaxed-feature column indices")
        started = time.perf_counter()
        output = -self.cost[:, col_array] / epsilon
        self._record(output.size, time.perf_counter() - started, stage)
        return output

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("PrecomputedDenseCost supports only cost[rows, cols]")
        rows, cols = key
        started = time.perf_counter()
        values = self.cost[rows, cols]
        self._record(np.asarray(values).size, time.perf_counter() - started, "scalar_evaluation")
        return values

    def audit(self) -> PairEvaluationAudit:
        total = int(self.shape[0] * self.shape[1])
        accessed = int(sum(self._pairs_by_stage.values()))
        return PairEvaluationAudit(
            n_hard=self.shape[0],
            n_relaxed=self.shape[1],
            total_possible_pairs=total,
            pairs_evaluated=accessed,
            pair_evaluation_ratio=(float(accessed) / total if total else 0.0),
            max_block_pairs=self._max_block_pairs,
            full_cost_materialized=True,
            cost_evaluation_seconds=self._cost_evaluation_seconds,
            pairs_by_stage=dict(self._pairs_by_stage),
        )
