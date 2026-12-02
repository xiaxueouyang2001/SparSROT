from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from .blockwise_cost import IndexedCosineCost, PairEvaluationAudit, PrecomputedDenseCost


EPS = 1e-300


@dataclass(frozen=True)
class ExactBlockwiseTimings:
    sampling_weight_seconds: float
    sampling_weight_cpu_seconds: float
    inclusion_and_index_seconds: float
    inclusion_and_index_cpu_seconds: float
    sampling_seconds: float
    sampling_cpu_seconds: float
    repair_seconds: float
    repair_cpu_seconds: float
    sparse_kernel_seconds: float
    sparse_kernel_cpu_seconds: float
    total_algorithm_seconds: float
    total_algorithm_cpu_seconds: float


@dataclass
class ExactBlockwiseKernel:
    log_kernel: sparse.csr_matrix
    support: sparse.csr_matrix
    sampled_rows: np.ndarray
    sampled_cols: np.ndarray
    sampled_probabilities: np.ndarray
    repair_rows: int
    repair_cols: int
    repaired_a_mass: float
    target_s: int
    reserve: int
    block_rows: int
    timings: ExactBlockwiseTimings
    cost_provider: IndexedCosineCost

    @property
    def nnz(self) -> int:
        return int(self.log_kernel.nnz)

    @property
    def kernel(self) -> sparse.csr_matrix:
        """Materialize the ordinary kernel only for legacy callers.

        Production SROT solving must use ``log_kernel``.  At small epsilon,
        exponentiating here can underflow and remove support entries.
        """

        values = np.exp(self.log_kernel.data)
        kernel = sparse.csr_matrix(
            (
                values,
                self.log_kernel.indices.copy(),
                self.log_kernel.indptr.copy(),
            ),
            shape=self.log_kernel.shape,
        )
        kernel.eliminate_zeros()
        return kernel

    def pair_audit(self) -> PairEvaluationAudit:
        return self.cost_provider.audit()


def rho_tau(tau: float) -> float:
    return tau / (1.0 + 2.0 * tau)


def _validate_mass(mass: np.ndarray, size: int, name: str) -> np.ndarray:
    value = np.asarray(mass, dtype=np.float64)
    if value.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    if not np.isfinite(value).all() or np.any(value <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive")
    total = float(value.sum())
    if total <= 0.0:
        raise ValueError(f"{name} has nonpositive total mass")
    return value / total


def _log_weight_block(
    log_kernel: np.ndarray,
    row_slice: slice,
    log_a: np.ndarray,
    log_b: np.ndarray,
    row_den: np.ndarray,
    alpha: float,
    beta: float,
    rho: float,
) -> np.ndarray:
    score = alpha * log_kernel
    score += beta * log_b[None, :]
    score += alpha * log_a[row_slice, None]
    score -= row_den[row_slice, None]
    score *= 1.0 - rho
    score += rho * log_a[row_slice, None]
    return score


def _fill_log_weight_block(
    output: np.ndarray,
    log_kernel: np.ndarray,
    row_slice: slice,
    alpha_log_a: np.ndarray,
    beta_log_b: np.ndarray,
    rho_log_a: np.ndarray,
    row_den: np.ndarray,
    alpha: float,
    rho: float,
) -> np.ndarray:
    """Fill a reusable work buffer with the finalized log sampling weight."""

    np.multiply(log_kernel, alpha, out=output)
    output += beta_log_b[None, :]
    output += alpha_log_a[row_slice, None]
    output -= row_den[row_slice, None]
    output *= 1.0 - rho
    output += rho_log_a[row_slice, None]
    return output


def build_exact_blockwise_sparsrot_kernel(
    cost_provider: IndexedCosineCost,
    a: np.ndarray,
    b: np.ndarray,
    *,
    epsilon: float,
    tau: float,
    target_s: int,
    rng: np.random.Generator,
    block_rows: int = 128,
    consume_precomputed_log_kernel: bool = False,
) -> ExactBlockwiseKernel:
    """Build the finalized exact SparSROT sketch without a dense cost matrix.

    The function intentionally performs two complete pair scans: one for exact
    normalization and one for Bernoulli sampling. Repair may evaluate additional
    row or column blocks. All such work is exposed by ``pair_audit``.
    """

    started_total = time.perf_counter()
    started_total_cpu = time.process_time()
    if epsilon <= 0.0 or tau <= 0.0:
        raise ValueError("epsilon and tau must be positive")
    if block_rows <= 0:
        raise ValueError("block_rows must be positive")
    if consume_precomputed_log_kernel and not isinstance(cost_provider, PrecomputedDenseCost):
        raise TypeError(
            "consume_precomputed_log_kernel requires PrecomputedDenseCost"
        )
    n, m = cost_provider.shape
    a = _validate_mass(a, n, "a")
    b = _validate_mass(b, m, "b")
    reserve = max(n, m)
    if target_s <= reserve:
        raise ValueError("target_s must exceed max(n_hard, n_relaxed)")
    target_s = min(int(target_s), n * m)
    sketch_budget = float(target_s - reserve)
    block_rows = min(int(block_rows), n)

    log_a = np.log(np.maximum(a, EPS))
    log_b = np.log(np.maximum(b, EPS))
    alpha = 1.0 / (1.0 + tau)
    beta = tau / (1.0 + tau)
    rho = rho_tau(tau)
    alpha_log_a = alpha * log_a
    beta_log_b = beta * log_b
    rho_log_a = rho * log_a
    row_den = np.empty(n, dtype=np.float64)
    weight_buffer = np.empty((block_rows, m), dtype=np.float64)
    random_buffer = np.empty((block_rows, m), dtype=np.float64)
    selection_buffer = np.empty((block_rows, m), dtype=bool)

    stage_started = time.perf_counter()
    stage_cpu_started = time.process_time()
    log_normalizer = -np.inf
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        rows = slice(start, stop)
        active_rows = stop - start
        if consume_precomputed_log_kernel:
            log_kernel = cost_provider.mutable_log_kernel_rows(
                start,
                stop,
                stage="sampling_normalization",
            )
            row_score = log_kernel
            np.multiply(row_score, alpha, out=row_score)
        else:
            log_kernel = cost_provider.log_kernel_rows(
                start,
                stop,
                epsilon,
                stage="sampling_normalization",
            )
            row_score = weight_buffer[:active_rows]
            np.multiply(log_kernel, alpha, out=row_score)
        row_score += beta_log_b[None, :]
        block_row_den = logsumexp(row_score, axis=1)
        row_den[rows] = block_row_den
        row_score += alpha_log_a[rows, None]
        row_score -= block_row_den[:, None]
        row_score *= 1.0 - rho
        row_score += rho_log_a[rows, None]
        log_normalizer = float(np.logaddexp(log_normalizer, float(logsumexp(row_score))))
    sampling_weight_seconds = time.perf_counter() - stage_started
    sampling_weight_cpu_seconds = time.process_time() - stage_cpu_started

    sampled_rows: list[np.ndarray] = []
    sampled_cols: list[np.ndarray] = []
    sampled_probabilities: list[np.ndarray] = []
    sampled_log_values: list[np.ndarray] = []
    inclusion_and_index_seconds = 0.0
    inclusion_and_index_cpu_seconds = 0.0
    sampling_seconds = 0.0
    sampling_cpu_seconds = 0.0

    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        rows = slice(start, stop)
        active_rows = stop - start
        stage_started = time.perf_counter()
        stage_cpu_started = time.process_time()
        if consume_precomputed_log_kernel:
            probability = cost_provider.mutable_log_kernel_rows(
                start,
                stop,
                stage="sampling_draw",
            )
        else:
            log_kernel = cost_provider.log_kernel_rows(
                start,
                stop,
                epsilon,
                stage="sampling_draw",
            )
            probability = _fill_log_weight_block(
                weight_buffer[:active_rows],
                log_kernel,
                rows,
                alpha_log_a,
                beta_log_b,
                rho_log_a,
                row_den,
                alpha,
                rho,
            )
        probability -= log_normalizer
        np.exp(probability, out=probability)
        probability *= sketch_budget
        np.minimum(probability, 1.0, out=probability)
        inclusion_and_index_seconds += time.perf_counter() - stage_started
        inclusion_and_index_cpu_seconds += time.process_time() - stage_cpu_started

        stage_started = time.perf_counter()
        stage_cpu_started = time.process_time()
        random_values = random_buffer[:active_rows]
        selected = selection_buffer[:active_rows]
        rng.random(out=random_values)
        np.less(random_values, probability, out=selected)
        local_rows, cols = np.nonzero(selected)
        sampling_seconds += time.perf_counter() - stage_started
        sampling_cpu_seconds += time.process_time() - stage_cpu_started
        if cols.size:
            sampled_rows.append(local_rows.astype(np.int64, copy=False) + start)
            sampled_cols.append(cols.astype(np.int64, copy=False))
            sampled_probabilities.append(probability[local_rows, cols].copy())
            if consume_precomputed_log_kernel:
                sampled_log_values.append(
                    -cost_provider.cost[local_rows + start, cols] / epsilon
                )
            else:
                sampled_log_values.append(log_kernel[local_rows, cols].copy())

    rows = np.concatenate(sampled_rows) if sampled_rows else np.empty(0, dtype=np.int64)
    cols = np.concatenate(sampled_cols) if sampled_cols else np.empty(0, dtype=np.int64)
    probabilities = (
        np.concatenate(sampled_probabilities)
        if sampled_probabilities
        else np.empty(0, dtype=np.float64)
    )
    sampled_logs = (
        np.concatenate(sampled_log_values)
        if sampled_log_values
        else np.empty(0, dtype=np.float64)
    )

    stage_started = time.perf_counter()
    stage_cpu_started = time.process_time()
    row_counts = np.bincount(rows, minlength=n)
    col_counts = np.bincount(cols, minlength=m)
    empty_rows = set(np.flatnonzero(row_counts == 0).tolist())
    empty_cols = set(np.flatnonzero(col_counts == 0).tolist())
    repair_rows = len(empty_rows)
    repair_cols = len(empty_cols)
    repair_row_list: list[int] = []
    repair_col_list: list[int] = []
    repair_log_list: list[float] = []

    if len(empty_rows) >= len(empty_cols):
        row_order = np.asarray(list(empty_rows), dtype=np.int64)
        available_cols = np.zeros(m, dtype=bool)
        available_cols[list(empty_cols)] = True
        available_count = len(empty_cols)
        for block_start in range(0, row_order.size, block_rows):
            block_ids = row_order[block_start : block_start + block_rows]
            if not block_ids.size:
                continue
            if consume_precomputed_log_kernel:
                log_kernel = cost_provider.original_log_kernel_row_indices(
                    block_ids,
                    epsilon,
                    stage="repair",
                )
            else:
                log_kernel = cost_provider.log_kernel_row_indices(
                    block_ids,
                    epsilon,
                    stage="repair",
                )
            values = _log_weight_block(
                log_kernel,
                slice(0, block_ids.size),
                log_a[block_ids],
                log_b,
                row_den[block_ids],
                alpha,
                beta,
                rho,
            )
            values = np.minimum(np.exp(values - log_normalizer) * sketch_budget, 1.0)
            for local_index, i in enumerate(block_ids):
                valid = available_cols if available_count else np.ones(m, dtype=bool)
                j = int(np.flatnonzero(valid)[np.argmax(values[local_index, valid])])
                repair_row_list.append(int(i))
                repair_col_list.append(j)
                repair_log_list.append(float(log_kernel[local_index, j]))
                if available_count and available_cols[j]:
                    available_cols[j] = False
                    available_count -= 1
                if available_count == 0:
                    remaining_rows = block_ids[local_index + 1 :]
                    if remaining_rows.size:
                        remaining_values = values[local_index + 1 :]
                        remaining_cols = np.argmax(remaining_values, axis=1)
                        repair_row_list.extend(remaining_rows.tolist())
                        repair_col_list.extend(remaining_cols.tolist())
                        repair_log_list.extend(
                            log_kernel[
                                np.arange(local_index + 1, block_ids.size),
                                remaining_cols,
                            ].tolist()
                        )
                    break
    else:
        col_order = np.asarray(list(empty_cols), dtype=np.int64)
        available_rows = np.zeros(n, dtype=bool)
        available_rows[list(empty_rows)] = True
        available_count = len(empty_rows)
        for block_start in range(0, col_order.size, block_rows):
            block_ids = col_order[block_start : block_start + block_rows]
            if not block_ids.size:
                continue
            if consume_precomputed_log_kernel:
                log_kernel = cost_provider.original_log_kernel_column_indices(
                    block_ids,
                    epsilon,
                    stage="repair",
                )
            else:
                log_kernel = cost_provider.log_kernel_column_indices(
                    block_ids,
                    epsilon,
                    stage="repair",
                )
            log_weight = _log_weight_block(
                log_kernel,
                slice(0, n),
                log_a,
                log_b[block_ids],
                row_den,
                alpha,
                beta,
                rho,
            )
            log_weight = np.minimum(
                np.exp(log_weight - log_normalizer) * sketch_budget,
                1.0,
            )
            for local_index, j in enumerate(block_ids):
                valid = available_rows if available_count else np.ones(n, dtype=bool)
                i = int(np.flatnonzero(valid)[np.argmax(log_weight[valid, local_index])])
                repair_row_list.append(i)
                repair_col_list.append(int(j))
                repair_log_list.append(float(log_kernel[i, local_index]))
                if available_count and available_rows[i]:
                    available_rows[i] = False
                    available_count -= 1
                if available_count == 0:
                    remaining_cols = block_ids[local_index + 1 :]
                    if remaining_cols.size:
                        remaining_rows = np.argmax(
                            log_weight[:, local_index + 1 :], axis=0
                        )
                        repair_row_list.extend(remaining_rows.tolist())
                        repair_col_list.extend(remaining_cols.tolist())
                        repair_log_list.extend(
                            log_kernel[
                                remaining_rows,
                                np.arange(local_index + 1, block_ids.size),
                            ].tolist()
                        )
                    break
    repair_seconds = time.perf_counter() - stage_started
    repair_cpu_seconds = time.process_time() - stage_cpu_started

    stage_started = time.perf_counter()
    stage_cpu_started = time.process_time()
    sampled_kernel_logs = sampled_logs - np.log(np.maximum(probabilities, EPS))
    repair_row_array = np.asarray(repair_row_list, dtype=np.int64)
    repair_col_array = np.asarray(repair_col_list, dtype=np.int64)
    repair_logs = np.asarray(repair_log_list, dtype=np.float64)
    all_rows = np.concatenate([rows, repair_row_array])
    all_cols = np.concatenate([cols, repair_col_array])
    all_log_values = np.concatenate([sampled_kernel_logs, repair_logs])
    flat_coordinates = all_rows * np.int64(m) + all_cols
    if np.unique(flat_coordinates).size != flat_coordinates.size:
        raise RuntimeError("sampled and repair coordinates must be unique")
    log_kernel = sparse.csr_matrix(
        (all_log_values, (all_rows, all_cols)),
        shape=(n, m),
    )
    log_kernel.sort_indices()
    support = sparse.csr_matrix(
        (
            np.ones(log_kernel.nnz, dtype=bool),
            log_kernel.indices.copy(),
            log_kernel.indptr.copy(),
        ),
        shape=log_kernel.shape,
    )
    sparse_kernel_seconds = time.perf_counter() - stage_started
    sparse_kernel_cpu_seconds = time.process_time() - stage_cpu_started
    repaired_unique_rows = np.unique(repair_row_array)

    timings = ExactBlockwiseTimings(
        sampling_weight_seconds=sampling_weight_seconds,
        sampling_weight_cpu_seconds=sampling_weight_cpu_seconds,
        inclusion_and_index_seconds=inclusion_and_index_seconds,
        inclusion_and_index_cpu_seconds=inclusion_and_index_cpu_seconds,
        sampling_seconds=sampling_seconds,
        sampling_cpu_seconds=sampling_cpu_seconds,
        repair_seconds=repair_seconds,
        repair_cpu_seconds=repair_cpu_seconds,
        sparse_kernel_seconds=sparse_kernel_seconds,
        sparse_kernel_cpu_seconds=sparse_kernel_cpu_seconds,
        total_algorithm_seconds=time.perf_counter() - started_total,
        total_algorithm_cpu_seconds=time.process_time() - started_total_cpu,
    )
    return ExactBlockwiseKernel(
        log_kernel=log_kernel,
        support=support,
        sampled_rows=rows,
        sampled_cols=cols,
        sampled_probabilities=probabilities,
        repair_rows=repair_rows,
        repair_cols=repair_cols,
        repaired_a_mass=float(a[repaired_unique_rows].sum()) if repaired_unique_rows.size else 0.0,
        target_s=target_s,
        reserve=reserve,
        block_rows=block_rows,
        timings=timings,
        cost_provider=cost_provider,
    )
