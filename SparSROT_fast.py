from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from typing import Union

import numpy as np
from scipy import sparse, special
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.special import logsumexp


EPS = 1e-300
CONVERGENCE_CHECK_EVERY = 10
SPARSROT_CONSTRUCTION_WORKERS = max(
    1, int(os.environ.get("SPARSROT_CONSTRUCTION_WORKERS", "1"))
)
Array = np.ndarray

@dataclass(frozen=True)
class LowRankKernel:
    left: Array                 # (n, r)
    right: Array                # (r, m)
    @property
    def shape(self) -> tuple[int, int]:
        return self.left.shape[0], self.right.shape[1]


@dataclass(frozen=True)
class SymmetricLowRankKernel:
    basis: Array                # (n, r)
    core: Array                 # (r, r)
    @property
    def shape(self) -> tuple[int, int]:
        return self.basis.shape[0], self.basis.shape[0]


Kernel = Union[Array, sparse.csr_matrix, LowRankKernel, SymmetricLowRankKernel]

@dataclass(frozen=True)
class LowRankPlan:
    """Plan ``diag(a / (K v)) K diag(v)`` stored without an n-by-m array."""
    a: Array
    v: Array
    kernel: LowRankKernel | SymmetricLowRankKernel


@dataclass
class Solution:
    phi: Array
    psi: Array
    kernel: Kernel
    iterations: int
    converged: bool
    active_set_updates: int = 0


@dataclass(frozen=True)
class SparseKernel:
    kernel: sparse.csr_matrix
    sampled_nnz: int
    repaired_rows: int
    repaired_cols: int


@dataclass(frozen=True)
class PrimalTerms:
    transport_cost: float
    entropy: float
    target_kl: float

    def objective(self, epsilon: float, lam: float) -> float:
        return self.transport_cost + epsilon * self.entropy + lam * self.target_kl

    def value(self, lam: float) -> float:
        return self.transport_cost + lam * self.target_kl


def squared_cost(x: Array, y: Array) -> Array:
    return np.maximum(
        np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2.0 * x @ y.T,
        0.0,
    )


def wfr_cost(x: Array, y: Array, epsilon: float, eta: float) -> Array:
    """WFR cost; entries outside the WFR cut locus are ``+inf``."""
    distance = np.sqrt(squared_cost(x, y))
    theta = distance / (2.0 * eta)
    cost = np.full_like(distance, np.inf)
    keep = theta < 0.5 * np.pi
    cost[keep] = -2.0 * np.log(np.maximum(np.cos(theta[keep]), EPS))
    return cost


# def log_kernel_from_cost(cost: Array, epsilon: float) -> Array:
#     if epsilon <= 0:
#         raise ValueError("epsilon must be positive")
#     return -np.asarray(cost, dtype=float) / epsilon


def kernel_from_log(log_kernel: Array) -> Array | sparse.csr_matrix:
    """Exponentiate finite log-kernel entries, preserving genuine sparsity."""
    finite = np.isfinite(log_kernel)
    if finite.mean() < 0.5:
        rows, cols = np.nonzero(finite)
        return sparse.csr_matrix((np.exp(log_kernel[rows, cols]), (rows, cols)), shape=log_kernel.shape)
    out = np.zeros_like(log_kernel, dtype=float)
    out[finite] = np.exp(log_kernel[finite])
    return out


def matvec(kernel: Kernel, vector: Array) -> Array:
    if isinstance(kernel, LowRankKernel):
        out = kernel.left @ (kernel.right @ vector)
    elif isinstance(kernel, SymmetricLowRankKernel):
        out = kernel.basis @ (kernel.core @ (kernel.basis.T @ vector))
    else:
        out = kernel @ vector
    return np.asarray(out, dtype=float).reshape(-1)


def rmatvec(kernel: Kernel, vector: Array) -> Array:
    if isinstance(kernel, LowRankKernel):
        out = kernel.right.T @ (kernel.left.T @ vector)
    elif isinstance(kernel, SymmetricLowRankKernel):
        out = kernel.basis @ (kernel.core.T @ (kernel.basis.T @ vector))
    else:
        out = kernel.T @ vector
    return np.asarray(out, dtype=float).reshape(-1)


def solve_srot(
    a: Array,
    b: Array,
    kernel: Kernel,
    epsilon: float,
    lam: float,
    *,
    max_iter: int = 5_000,
    stop_thr: float = 1e-8,
    damping: float = 1.0,
) -> Solution:
    """Solve the SROT scaling equations for a fixed kernel representation."""
    if kernel.shape != (a.size, b.size):
        raise ValueError("kernel, a, and b have incompatible shapes")

    tau = lam / epsilon
    phi, psi = np.zeros_like(a), np.zeros_like(b)
    checkpoint_phi, checkpoint_psi = phi.copy(), psi.copy()
    for iteration in range(1, max_iter + 1):
        v = np.exp(psi / epsilon)
        phi_new = epsilon * (np.log(np.maximum(a, EPS)) - np.log(np.maximum(matvec(kernel, v), EPS)))
        u_new = np.exp(phi_new / epsilon)
        psi_new = (tau * epsilon / (1.0 + tau)) * (
            np.log(np.maximum(b, EPS)) - np.log(np.maximum(rmatvec(kernel, u_new), EPS))
        )
        phi = (1.0 - damping) * phi + damping * phi_new
        psi = (1.0 - damping) * psi + damping * psi_new
        if iteration % CONVERGENCE_CHECK_EVERY == 0:
            step = np.abs(phi - checkpoint_phi).sum() + np.abs(psi - checkpoint_psi).sum()
            if step <= stop_thr:
                return Solution(phi, psi, kernel, iteration, True)
            checkpoint_phi, checkpoint_psi = phi.copy(), psi.copy()
    return Solution(phi, psi, kernel, max_iter, False)


def solve_ot(
    a: Array,
    b: Array,
    kernel: Kernel,
    epsilon: float,
    *,
    max_iter: int = 5_000,
    stop_thr: float = 1e-8,
    damping: float = 1.0,
) -> Solution:
    """Solve the OT scaling."""
    if kernel.shape != (a.size, b.size):
        raise ValueError("kernel, a, and b have incompatible shapes")

    phi, psi = np.zeros_like(a), np.zeros_like(b)
    checkpoint_phi, checkpoint_psi = phi.copy(), psi.copy()
    for iteration in range(1, max_iter + 1):
        v = np.exp(psi / epsilon)
        phi_new = epsilon * (np.log(np.maximum(a, EPS)) - np.log(np.maximum(matvec(kernel, v), EPS)))
        u_new = np.exp(phi_new / epsilon)
        psi_new = epsilon * (np.log(np.maximum(b, EPS)) - np.log(np.maximum(rmatvec(kernel, u_new), EPS)))
        phi = (1.0 - damping) * phi + damping * phi_new
        psi = (1.0 - damping) * psi + damping * psi_new
        if iteration % CONVERGENCE_CHECK_EVERY == 0:
            step = np.abs(phi - checkpoint_phi).sum() + np.abs(psi - checkpoint_psi).sum()
            if step <= stop_thr:
                return Solution(phi, psi, kernel, iteration, True)
            checkpoint_phi, checkpoint_psi = phi.copy(), psi.copy()
    return Solution(phi, psi, kernel, max_iter, False)


def recover_plan(a: Array, kernel: Kernel, psi: Array, epsilon: float) -> Array | sparse.csr_matrix | LowRankPlan:
    """Recover the primal plan without densifying sparse or low-rank kernels."""
    v = np.exp(psi / epsilon)
    if isinstance(kernel, (LowRankKernel, SymmetricLowRankKernel)):
        return LowRankPlan(np.asarray(a, float), v, kernel)
    u = np.asarray(a, float) / np.maximum(matvec(kernel, v), EPS)
    if sparse.issparse(kernel):
        return kernel.multiply(u[:, None]).multiply(v[None, :]).tocsr()
    return u[:, None] * kernel * v[None, :]


def primal_terms(
    plan: Array | sparse.spmatrix | LowRankPlan,
    b: Array,
    cost: Array,
    *,
    block_rows: int = 512,
) -> PrimalTerms:
    """Evaluate a plan; low-rank plans are streamed one row block at a time."""
    b, cost = np.asarray(b, float), np.asarray(cost, float)
    transport_cost = entropy = 0.0
    target = np.zeros_like(b)

    def add(block: Array, costs: Array) -> None:
        nonlocal transport_cost, entropy, target
        positive = block > 0
        values = block[positive]
        transport_cost += float(values @ costs[positive])
        entropy += float(values @ (np.log(values) - 1.0))
        target += block.sum(axis=0)

    if isinstance(plan, LowRankPlan):
        n = plan.a.size
        for start in range(0, n, block_rows):
            stop = min(start + block_rows, n)
            if isinstance(plan.kernel, LowRankKernel):
                block_kernel = plan.kernel.left[start:stop] @ plan.kernel.right
            else:
                block_kernel = plan.kernel.basis[start:stop] @ plan.kernel.core @ plan.kernel.basis.T
            np.maximum(block_kernel, 0.0, out=block_kernel)
            weights = block_kernel * plan.v[None, :]
            block = plan.a[start:stop, None] * weights / np.maximum(weights.sum(axis=1), EPS)[:, None]
            add(block, cost[start:stop])
    elif sparse.issparse(plan):
        coo = plan.tocoo(copy=False)
        positive = coo.data > 0
        values = coo.data[positive]
        transport_cost = float(values @ cost[coo.row[positive], coo.col[positive]])
        entropy = float(values @ (np.log(values) - 1.0))
        target = np.asarray(plan.sum(axis=0)).reshape(-1)
    else:
        add(np.asarray(plan, float), cost)

    positive_target = target > 0
    kl = float(
        target[positive_target] @ (np.log(target[positive_target]) - np.log(np.maximum(b[positive_target], EPS)))
        - target.sum() + b.sum()
    )
    return PrimalTerms(transport_cost, entropy, kl)


def sampling_log_weight(method: str, a: Array, b: Array, log_kernel: Array, tau: float) -> Array:
    if method == "Rand-SROT":
        return np.zeros_like(log_kernel)
    log_a, log_b = np.log(np.maximum(a, EPS)), np.log(np.maximum(b, EPS))
    if method == "Boundary-SROT":
        return log_a[:, None] + log_kernel - logsumexp(log_kernel, axis=1, keepdims=True)
    if method == "SparSink-OT":
        return 0.5 * (log_a[:, None] + log_b[None, :])
    if method != "SparSROT":
        raise ValueError(f"unknown sampling method: {method}")

    alpha, beta = 1.0 / (1.0 + tau), tau / (1.0 + tau)
    score = alpha * log_kernel + beta * log_b[None, :]
    score -= logsumexp(score, axis=1, keepdims=True)
    score += alpha * log_a[:, None]
    rho = tau / (1.0 + 2.0 * tau)
    return (1.0 - rho) * score + rho * log_a[:, None]


def _repair_mask(mask: Array, finite: Array, priority: Array) -> tuple[Array, int, int]:
    """Add one admissible high-priority edge for every initially empty vertex."""
    rows = set(np.flatnonzero(~mask.any(axis=1)).tolist())
    cols = set(np.flatnonzero(~mask.any(axis=0)).tolist())
    repair_rows, repair_cols = len(rows), len(cols)
    repair = np.zeros_like(mask, bool)

    def best_col(i: int, candidates: set[int] | None) -> int:
        pool = np.asarray(sorted(candidates), int) if candidates else np.empty(0, int)
        pool = pool[finite[i, pool]] if pool.size else pool
        if not pool.size:
            pool = np.flatnonzero(finite[i])
        return int(pool[np.argmax(priority[i, pool])])

    def best_row(j: int, candidates: set[int] | None) -> int:
        pool = np.asarray(sorted(candidates), int) if candidates else np.empty(0, int)
        pool = pool[finite[pool, j]] if pool.size else pool
        if not pool.size:
            pool = np.flatnonzero(finite[:, j])
        return int(pool[np.argmax(priority[pool, j])])

    if len(rows) >= len(cols):
        for i in list(rows):
            j = best_col(i, cols)
            repair[i, j] = True
            cols.discard(j)
    else:
        for j in list(cols):
            i = best_row(j, rows)
            repair[i, j] = True
            rows.discard(i)
    return mask | repair, repair_rows, repair_cols


def _sample_sparse_kernel_legacy(
    method: str,
    a: Array,
    b: Array,
    log_kernel: Array,
    tau: float,
    target_s: int,
    rng: np.random.Generator,
) -> SparseKernel:
    
    """Poisson sparsification with unbiased reweighting and empty-row repair."""
    n, m = log_kernel.shape
    if target_s < max(n, m):
        raise ValueError("target_s must be at least max(n, m) for row/column support")
    finite = np.isfinite(log_kernel)
    if not finite.any(axis=1).all() or not finite.any(axis=0).all():
        raise ValueError("base kernel has an empty row or column")
    
    weights = sampling_log_weight(method, a, b, log_kernel, tau)
    weights[~finite] = -np.inf
    normalizer = logsumexp(weights[finite])
    inclusion = np.zeros_like(weights)
    inclusion[finite] = np.exp(weights[finite] - normalizer) #得到p_ij
    inclusion *= max(float(target_s) - max(n, m), 0.0) 
    np.minimum(inclusion, 1.0, out=inclusion) #得到p_ij^*
    sampled = rng.random(log_kernel.shape) < inclusion
    sampled &= finite #Poisson采样

    mask, repaired_rows, repaired_cols = _repair_mask(sampled, finite, inclusion)
    rows, cols = np.nonzero(mask)
    values = np.exp(log_kernel[rows, cols])
    sampled_entries = sampled[rows, cols]
    values[sampled_entries] /= np.maximum(inclusion[rows[sampled_entries], cols[sampled_entries]], EPS)
    kernel = sparse.csr_matrix((values, (rows, cols)), shape=(n, m))
    kernel.sum_duplicates()
    return SparseKernel(kernel, int(sampled.sum()), repaired_rows, repaired_cols)


def _sparsrot_log_weight_parts(
    a: Array,
    b: Array,
    log_kernel: Array,
    tau: float,
    block_entries: int,
    workers: int,
) -> tuple[Array, Array, float, float, int, bool]:
    """Return separable sampling-weight terms and their normalizer.

    The global normalizer is accumulated while the row normalizers are being
    computed.  Keeping both reductions in the same block traversal avoids a
    separate full read of ``log_kernel`` without changing either formula.
    """
    n, m = log_kernel.shape
    rows_per_block = max(1, block_entries // max(m, 1))
    log_a = np.log(np.maximum(a, EPS))
    log_b = np.log(np.maximum(b, EPS))
    alpha, beta = 1.0 / (1.0 + tau), tau / (1.0 + tau)
    rho = tau / (1.0 + 2.0 * tau)
    coefficient = (1.0 - rho) * alpha
    column_term = (1.0 - rho) * beta * log_b
    row_term = np.empty(n, dtype=float)
    blocks = [(start, min(start + rows_per_block, n)) for start in range(0, n, rows_per_block)]
    all_finite_input = bool(np.isfinite(log_kernel).all())

    def reduce_block(bounds: tuple[int, int]) -> tuple[int, int, Array, float, Array, bool]:
        start, stop = bounds
        block = log_kernel[start:stop]
        if all_finite_input:
            score = alpha * block + beta * log_b[None, :]
            row_max = np.max(score, axis=1)
            row_normalizer = row_max + np.log(np.exp(score - row_max[:, None]).sum(axis=1))
            columns_valid = np.ones(m, dtype=bool)
            block_all_finite = True
        else:
            finite = np.isfinite(block)
            rows_valid = finite.any(axis=1)
            columns_valid = finite.any(axis=0)
            row_normalizer = logsumexp(alpha * block + beta * log_b[None, :], axis=1)
            block_all_finite = bool(rows_valid.all() and finite.all())
            score = alpha * block + beta * log_b[None, :]
        local_row_term = (
            -(1.0 - rho) * row_normalizer
            + ((1.0 - rho) * alpha + rho) * log_a[start:stop]
        )
        score *= 1.0 - rho
        score += local_row_term[:, None]
        if all_finite_input:
            block_max = float(np.max(score))
            block_normalizer = block_max + math.log(float(np.exp(score - block_max).sum()))
        else:
            block_normalizer = float(logsumexp(score))
        return start, stop, local_row_term, block_normalizer, columns_valid, block_all_finite

    column_has_finite = np.zeros(m, dtype=bool)
    block_normalizers: list[float] = []
    all_finite = True
    if workers == 1:
        reduced = map(reduce_block, blocks)
        for start, stop, local_row_term, block_normalizer, columns_valid, block_all_finite in reduced:
            if not np.isfinite(local_row_term).all():
                raise ValueError("base kernel has an empty row or column")
            row_term[start:stop] = local_row_term
            block_normalizers.append(block_normalizer)
            column_has_finite |= columns_valid
            all_finite &= block_all_finite
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sparsrot-build") as executor:
            for start, stop, local_row_term, block_normalizer, columns_valid, block_all_finite in executor.map(reduce_block, blocks):
                if not np.isfinite(local_row_term).all():
                    raise ValueError("base kernel has an empty row or column")
                row_term[start:stop] = local_row_term
                block_normalizers.append(block_normalizer)
                column_has_finite |= columns_valid
                all_finite &= block_all_finite
    if not column_has_finite.all():
        raise ValueError("base kernel has an empty row or column")
    normalizer = float(logsumexp(np.asarray(block_normalizers)))
    return row_term, column_term, coefficient, normalizer, rows_per_block, all_finite


def _sparsrot_probability(
    log_kernel: Array,
    row_term: Array,
    column_term: Array,
    coefficient: float,
    normalizer: float,
    budget: float,
    rows: Array,
    cols: Array,
) -> Array:
    log_probability = (
        coefficient * log_kernel[rows, cols]
        + row_term[rows]
        + column_term[cols]
        - normalizer
    )
    probability = budget * np.exp(log_probability)
    np.minimum(probability, 1.0, out=probability)
    return probability


def _sample_sparsrot_block(
    job: tuple[int, int, Array, Array, Array, float, float, float, Array, bool],
) -> tuple[Array, Array, Array]:
    """Sample one block using random values generated by the caller."""
    start, stop, log_kernel, row_term, column_term, coefficient, normalizer, budget, random_values, all_finite = job
    block = log_kernel[start:stop]
    inclusion = coefficient * block
    inclusion += row_term[start:stop, None]
    inclusion += column_term[None, :]
    inclusion -= normalizer
    np.exp(inclusion, out=inclusion)
    inclusion *= budget
    np.minimum(inclusion, 1.0, out=inclusion)
    sampled = random_values < inclusion
    if not all_finite:
        sampled &= np.isfinite(block)
    local_rows, cols = np.nonzero(sampled)
    if not local_rows.size:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, float)
    rows = local_rows.astype(np.int64, copy=False) + start
    cols = cols.astype(np.int64, copy=False)
    probabilities = inclusion[local_rows, cols]
    log_values = block[local_rows, cols] - np.log(np.maximum(probabilities, EPS))
    values = np.exp(log_values)
    return rows, cols, values


def _sample_sparsrot_kernel_fast(
    a: Array,
    b: Array,
    log_kernel: Array,
    tau: float,
    target_s: int,
    rng: np.random.Generator,
    *,
    block_entries: int,
) -> SparseKernel:
    """Blockwise SparSROT Poisson sampling without dense temporary matrices."""
    n, m = log_kernel.shape
    if target_s < max(n, m):
        raise ValueError("target_s must be at least max(n, m) for row/column support")
    if block_entries <= 0:
        raise ValueError("block_entries must be positive")

    workers = min(SPARSROT_CONSTRUCTION_WORKERS, max(1, math.ceil(n / max(1, block_entries // m))))
    row_term, column_term, coefficient, normalizer, rows_per_block, all_finite = _sparsrot_log_weight_parts(
        a, b, log_kernel, tau, block_entries, workers
    )
    budget = max(float(target_s) - max(n, m), 0.0)

    sampled_rows: list[Array] = []
    sampled_cols: list[Array] = []
    sampled_values_parts: list[Array] = []
    row_has_sample = np.zeros(n, dtype=bool)
    column_has_sample = np.zeros(m, dtype=bool)
    blocks = [(start, min(start + rows_per_block, n)) for start in range(0, n, rows_per_block)]
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sparsrot-sample") if workers > 1 else None
    try:
        for batch_start in range(0, len(blocks), workers):
            batch = blocks[batch_start:batch_start + workers]
            jobs = [
                (
                    start, stop, log_kernel, row_term, column_term, coefficient,
                    normalizer, budget, rng.random((stop - start, m)), all_finite,
                )
                for start, stop in batch
            ]
            results = map(_sample_sparsrot_block, jobs) if executor is None else executor.map(_sample_sparsrot_block, jobs)
            for rows, cols, values in results:
                if not rows.size:
                    continue
                sampled_rows.append(rows)
                sampled_cols.append(cols)
                sampled_values_parts.append(values)
                row_has_sample[rows] = True
                column_has_sample[cols] = True
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    rows = set(np.flatnonzero(~row_has_sample).tolist())
    cols = set(np.flatnonzero(~column_has_sample).tolist())
    repaired_rows, repaired_cols = len(rows), len(cols)
    repair_rows: list[int] = []
    repair_cols: list[int] = []

    def best_col(i: int, candidates: set[int] | None) -> int:
        pool = np.asarray(sorted(candidates), int) if candidates else np.empty(0, int)
        pool = pool[np.isfinite(log_kernel[i, pool])] if pool.size else pool
        if not pool.size:
            pool = np.flatnonzero(np.isfinite(log_kernel[i]))
        priority = _sparsrot_probability(
            log_kernel, row_term, column_term, coefficient, normalizer, budget,
            np.full(pool.size, i, dtype=int), pool,
        )
        return int(pool[np.argmax(priority)])

    def best_row(j: int, candidates: set[int] | None) -> int:
        pool = np.asarray(sorted(candidates), int) if candidates else np.empty(0, int)
        pool = pool[np.isfinite(log_kernel[pool, j])] if pool.size else pool
        if not pool.size:
            pool = np.flatnonzero(np.isfinite(log_kernel[:, j]))
        priority = _sparsrot_probability(
            log_kernel, row_term, column_term, coefficient, normalizer, budget,
            pool, np.full(pool.size, j, dtype=int),
        )
        return int(pool[np.argmax(priority)])

    if len(rows) >= len(cols):
        for i in list(rows):
            j = best_col(i, cols)
            repair_rows.append(i)
            repair_cols.append(j)
            cols.discard(j)
    else:
        for j in list(cols):
            i = best_row(j, rows)
            repair_rows.append(i)
            repair_cols.append(j)
            rows.discard(i)

    selected_rows = np.concatenate(sampled_rows) if sampled_rows else np.empty(0, dtype=np.int64)
    selected_cols = np.concatenate(sampled_cols) if sampled_cols else np.empty(0, dtype=np.int64)
    sampled_values = (
        np.concatenate(sampled_values_parts) if sampled_values_parts else np.empty(0, dtype=float)
    )
    sampled_nnz = int(selected_rows.size)

    if repair_rows:
        repair_rows_array = np.asarray(repair_rows, dtype=np.int64)
        repair_cols_array = np.asarray(repair_cols, dtype=np.int64)
        selected_rows = np.concatenate((selected_rows, repair_rows_array))
        selected_cols = np.concatenate((selected_cols, repair_cols_array))
        sampled_values = np.concatenate((
            sampled_values,
            np.exp(log_kernel[repair_rows_array, repair_cols_array]),
        ))
    kernel = sparse.csr_matrix((sampled_values, (selected_rows, selected_cols)), shape=(n, m))
    kernel.sum_duplicates()
    return SparseKernel(kernel, sampled_nnz, repaired_rows, repaired_cols)


def sample_sparse_kernel(
    method: str,
    a: Array,
    b: Array,
    log_kernel: Array,
    tau: float,
    target_s: int,
    rng: np.random.Generator,
    *,
    block_entries: int = 1_000_000,
) -> SparseKernel:
    """Sample a sparse kernel; only SparSROT uses the blockwise fast path."""
    if method == "SparSROT":
        return _sample_sparsrot_kernel_fast(
            a, b, log_kernel, tau, target_s, rng, block_entries=block_entries
        )
    return _sample_sparse_kernel_legacy(method, a, b, log_kernel, tau, target_s, rng)


def _top_score_indices(
    log_kernel: Array,
    phi: Array,
    psi: Array,
    epsilon: float,
    k: int,
    *,
    block_entries: int,
    excluded: Array = np.empty(0, dtype=np.int64),
) -> Array:
    """Global top-k scores, scanning blocks to avoid a second n-by-m buffer."""
    if k == 0:
        return np.empty(0, dtype=np.int64)
    
    n, m = log_kernel.shape
    rows_per_block = max(1, block_entries // max(m, 1))
    excluded = np.unique(np.asarray(excluded, np.int64))
    best_idx, best_score = np.empty(0, np.int64), np.empty(0)
    count = 0
    
    for start in range(0, n, rows_per_block):
        stop = min(start + rows_per_block, n)
        score = (epsilon * log_kernel[start:stop] + phi[start:stop, None] + psi[None, :]).ravel()
        valid = np.isfinite(score)
        lo, hi = np.searchsorted(excluded, start * m), np.searchsorted(excluded, stop * m)
        if hi > lo:
            valid[excluded[lo:hi] - start * m] = False
        local = np.flatnonzero(valid)
        count += local.size
        if local.size > k:
            local = local[np.argpartition(score[local], -k)[-k:]]
        idx = np.concatenate((best_idx, local.astype(np.int64) + start * m))
        val = np.concatenate((best_score, score[local]))
        if idx.size > k:
            keep = np.argpartition(val, -k)[-k:]
            best_idx, best_score = idx[keep], val[keep]
        else:
            best_idx, best_score = idx, val
    if count < k:
        raise ValueError("not enough finite entries for requested truncation budget")
    return best_idx


def _best_column(log_kernel: Array, phi: Array, psi: Array, epsilon: float, row: int) -> int:
    score = epsilon * log_kernel[row] + phi[row] + psi
    finite = np.flatnonzero(np.isfinite(score))
    return int(finite[np.argmax(score[finite])])


def _best_row(log_kernel: Array, phi: Array, psi: Array, epsilon: float, col: int) -> int:
    score = epsilon * log_kernel[:, col] + phi + psi[col]
    finite = np.flatnonzero(np.isfinite(score))
    return int(finite[np.argmax(score[finite])])


def adaptive_edge_cover(log_kernel: Array, phi: Array, psi: Array, epsilon: float) -> Array:
    """A score-adaptive edge cover with the smallest possible cardinality.

    It has exactly ``max(n, m)`` entries when the finite support admits a
    matching of the smaller side.  This always holds for the dense Gaussian
    kernels used in the squared-cost experiments.
    """
    n, m = log_kernel.shape
    finite = np.isfinite(log_kernel)
    if not finite.any(axis=1).all() or not finite.any(axis=0).all():
        raise ValueError("cannot cover an empty row or column")

    if finite.all():
        # A score-biased matching.  Distinct endpoints on the smaller side are
        # forced before the remaining vertices choose their best edge.
        if n >= m:
            unused = np.ones(n, bool)
            pairs: list[tuple[int, int]] = []
            for j in range(m):
                rows = np.flatnonzero(unused)
                scores = epsilon * log_kernel[rows, j] + phi[rows] + psi[j]
                i = int(rows[np.argmax(scores)])
                pairs.append((i, j))
                unused[i] = False
            pairs.extend((int(i), _best_column(log_kernel, phi, psi, epsilon, int(i))) for i in np.flatnonzero(unused))
        else:
            unused = np.ones(m, bool)
            pairs = []
            for i in range(n):
                cols = np.flatnonzero(unused)
                scores = epsilon * log_kernel[i, cols] + phi[i] + psi[cols]
                j = int(cols[np.argmax(scores)])
                pairs.append((i, j))
                unused[j] = False
            pairs.extend((_best_row(log_kernel, phi, psi, epsilon, int(j)), int(j)) for j in np.flatnonzero(unused))
    else:
        # Hopcroft--Karp supplies the structural matching for a genuinely
        # sparse WFR support.  The remaining edges are still score-selected.
        graph = sparse.csr_matrix(finite)
        if n >= m:
            rows_for_cols = maximum_bipartite_matching(graph, perm_type="row")
            if np.any(rows_for_cols < 0):
                raise ValueError("finite support has no matching covering all columns")
            pairs = [(int(i), j) for j, i in enumerate(rows_for_cols)]
            used = np.zeros(n, bool); used[rows_for_cols] = True
            pairs.extend((int(i), _best_column(log_kernel, phi, psi, epsilon, int(i))) for i in np.flatnonzero(~used))
        else:
            cols_for_rows = maximum_bipartite_matching(graph, perm_type="column")
            if np.any(cols_for_rows < 0):
                raise ValueError("finite support has no matching covering all rows")
            pairs = [(i, int(j)) for i, j in enumerate(cols_for_rows)]
            used = np.zeros(m, bool); used[cols_for_rows] = True
            pairs.extend((_best_row(log_kernel, phi, psi, epsilon, int(j)), int(j)) for j in np.flatnonzero(~used))
    rows, cols = np.asarray(pairs, int).T
    return np.ravel_multi_index((rows, cols), (n, m))


def _cyclic_edge_cover(shape: tuple[int, int]) -> Array:
    """Cheap deterministic cover for a dense square/rectangular kernel."""
    n, m = shape
    if n >= m:
        rows = np.arange(n, dtype=np.int64)
        cols = rows % m
    else:
        cols = np.arange(m, dtype=np.int64)
        rows = cols % n
    return np.ravel_multi_index((rows, cols), shape)


def truncation_kernel(
    log_kernel: Array,
    phi: Array,
    psi: Array,
    epsilon: float,
    target_s: int,
    *,
    block_entries: int = 1_000_000,
) -> sparse.csr_matrix:
    """Exactly-budgeted adaptive truncation: cover first, top scores second."""
    n, m = log_kernel.shape
    if np.isfinite(log_kernel).all():
        cover = _cyclic_edge_cover(log_kernel.shape)
    else:
        cover = np.unique(adaptive_edge_cover(log_kernel, phi, psi, epsilon))
    if target_s < cover.size:
        raise ValueError(f"target_s must be at least {cover.size} for this support")
    extra = _top_score_indices(
        log_kernel, phi, psi, epsilon, target_s - cover.size,
        block_entries=block_entries, excluded=cover,
    )
    selected = np.concatenate((cover, extra))
    rows, cols = np.unravel_index(selected, (n, m))
    kernel = sparse.csr_matrix((np.exp(log_kernel[rows, cols]), (rows, cols)), shape=(n, m))
    return kernel


def _same_support(left: sparse.csr_matrix, right: sparse.csr_matrix) -> bool:
    return left.shape == right.shape and np.array_equal(left.indptr, right.indptr) and np.array_equal(left.indices, right.indices)


def solve_trunc_srot(
    a: Array,
    b: Array,
    log_kernel: Array,
    epsilon: float,
    lam: float,
    target_s: int,
    *,
    update_every: int = 10,
    max_iter: int = 5_000,
    stop_thr: float = 1e-8,
    damping: float = 1.0,
    block_entries: int = 1_000_000,
) -> Solution:
    if update_every <= 0:
        raise ValueError("update_every must be positive")
    a, b = np.asarray(a, float), np.asarray(b, float)
    tau = lam / epsilon
    phi, psi = np.zeros_like(a), np.zeros_like(b)
    kernel = truncation_kernel(log_kernel, phi, psi, epsilon, target_s, block_entries=block_entries)
    active_set_updates = 0
    checkpoint_phi, checkpoint_psi = phi.copy(), psi.copy()
    for iteration in range(1, max_iter + 1):
        phi_new = epsilon * (
            np.log(np.maximum(a, EPS)) - np.log(np.maximum(matvec(kernel, np.exp(psi / epsilon)), EPS))
        )
        psi_new = (tau * epsilon / (1.0 + tau)) * (
            np.log(np.maximum(b, EPS)) - np.log(np.maximum(rmatvec(kernel, np.exp(phi_new / epsilon)), EPS))
        )
        phi = (1.0 - damping) * phi + damping * phi_new
        psi = (1.0 - damping) * psi + damping * psi_new
        refreshed = iteration % update_every == 0
        changed = False
        if refreshed:
            new_kernel = truncation_kernel(log_kernel, phi, psi, epsilon, target_s, block_entries=block_entries)
            changed = not _same_support(kernel, new_kernel)
            active_set_updates += int(changed)
            kernel = new_kernel
        if iteration % CONVERGENCE_CHECK_EVERY == 0:
            step = np.abs(phi - checkpoint_phi).sum() + np.abs(psi - checkpoint_psi).sum()
            if step <= stop_thr:
                return Solution(phi, psi, kernel, iteration, True, active_set_updates)
            checkpoint_phi, checkpoint_psi = phi.copy(), psi.copy()
    return Solution(phi, psi, kernel, max_iter, False, active_set_updates)


# 直接把对偶势设为0就能得到原始的topK了
def static_topk_kernel(log_kernel: Array, target_s: int, *, block_entries: int = 1_000_000) -> sparse.csr_matrix:
    zeros_n, zeros_m = np.zeros(log_kernel.shape[0]), np.zeros(log_kernel.shape[1])
    return truncation_kernel(log_kernel, zeros_n, zeros_m, 1.0, target_s, block_entries=block_entries)


def nystrom_kernel(
    x: Array,
    y: Array,
    epsilon: float,
    target_s: int,
    rng: np.random.Generator,
    *,
    scale: float | None = None,
    nonnegative_coefficients: bool = True,
    symmetric: bool = False,
) -> tuple[LowRankKernel | SymmetricLowRankKernel, int]:
    """Nyström on a shared support; return the x-y cross block when needed."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("x and y must be non-empty matrices with matching feature dimensions")
    if x.shape[0] == 0 or y.shape[0] == 0:
        raise ValueError("x and y must contain at least one point")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must contain only finite values")
    if epsilon <= 0 or target_s <= 0:
        raise ValueError("epsilon and target_s must be positive")
    n, m = x.shape[0], y.shape[0]
    same_support = x.shape == y.shape and np.array_equal(x, y)
    support = x if same_support else np.vstack((x, y))
    support_size = support.shape[0]
    scale = float(scale if scale is not None else squared_cost(support, support).max())
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")

    rank = min(n, max(1, int(math.floor(target_s / n))))
    anchor_indices = rng.choice(support_size, rank, replace=False)
    anchors = support[anchor_indices]
    basis = np.exp(-squared_cost(support, anchors) / (scale * epsilon))
    landmark = np.exp(-squared_cost(anchors, anchors) / (scale * epsilon))
    core = np.linalg.pinv(landmark + 1e-12 * np.eye(rank), hermitian=True)
    if nonnegative_coefficients:
        np.maximum(core, 0.0, out=core)

    if same_support or symmetric:
        if not same_support:
            raise ValueError("symmetric Nyström output requires x and y to share the same support")
        return SymmetricLowRankKernel(basis, core), rank

    basis_x = basis[:n]
    basis_y = basis[n:n + m]
    return LowRankKernel(basis_x @ core, basis_y.T), rank


# def nystrom_kernel(
#     kernel: Array | sparse.spmatrix,
#     target_s: int,
#     rng: np.random.Generator,
# ) -> tuple[SymmetricLowRankKernel, int]:
#     """Sample a symmetric Nyström sketch directly from a kernel matrix."""
#     dense = kernel.toarray() if sparse.issparse(kernel) else np.asarray(kernel, dtype=float)
#     if dense.ndim != 2 or not dense.size:
#         raise ValueError("kernel must be a non-empty matrix")
#     if not np.isfinite(dense).all():
#         raise ValueError("kernel must contain only finite values")
#     if target_s <= 0:
#         raise ValueError("target_s must be positive")
#     n, m = dense.shape
#     if n != m or not np.allclose(dense, dense.T, rtol=1e-10, atol=1e-12):
#         raise ValueError("Nyström requires a symmetric square kernel")
#     nominal_rank = max(1, int(math.ceil(target_s / n)))
#     columns = np.unique(rng.choice(n, size=nominal_rank, replace=True))
#     basis = dense[:, columns]
#     landmark = dense[np.ix_(columns, columns)] + 1e-20 * np.eye(columns.size)
#     core = np.linalg.inv(landmark)
#     return SymmetricLowRankKernel(basis, core), int(columns.size)


# def augmented_nystrom_kernel(
#     x: Array,
#     y: Array,
#     epsilon: float,
#     target_s: int,
#     rng: np.random.Generator,
#     *,
#     scale: float,
# ) -> tuple[LowRankKernel, int]:
#     """Nyström on the union support, restricted back to the x-by-y block."""
#     if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
#         raise ValueError("x and y must have matching feature dimensions")
#     if epsilon <= 0 or target_s <= 0 or scale <= 0:
#         raise ValueError("epsilon, target_s, and scale must be positive")
#     n, m = x.shape[0], y.shape[0]
#     union = np.vstack((x, y))
#     union_size = n + m
#     nominal_rank = max(1, int(math.ceil(target_s / union_size)))
#     columns = np.unique(rng.choice(union_size, size=nominal_rank, replace=True))
#     basis = np.exp(-squared_cost(union, union[columns]) / (scale * epsilon))
#     landmark = basis[columns] + 1e-20 * np.eye(columns.size)
#     core = np.linalg.inv(landmark)
#     left = basis[:n] @ core
#     right = basis[n:].T
#     return LowRankKernel(left, right), int(columns.size)


def positive_feature_kernel(
    x: Array,
    y: Array,
    epsilon: float,
    target_s: int,
    rng: np.random.Generator,
    *,
    scale: float,
    rank_multiplier: float = 1.0,
) -> tuple[LowRankKernel, int]:
    """Positive Gaussian features for ``exp(-||x-y||^2 / (scale*epsilon))``."""
    n, m, d = x.shape[0], y.shape[0], x.shape[1]
    if y.shape[1] != d or epsilon <= 0 or scale <= 0 or rank_multiplier <= 0:
        raise ValueError("positive features require matching dimensions and positive scale/epsilon")
    rank = max(1, int(math.ceil(rank_multiplier * target_s / n)))
    reg = epsilon * scale
    center = 0.5 * (np.minimum(x.min(0), y.min(0)) + np.maximum(x.max(0), y.max(0)))
    x0, y0 = x - center, y - center
    radius = max(np.linalg.norm(x0, axis=1).max(), np.linalg.norm(y0, axis=1).max())
    q = 0.5 * math.exp(float(np.real(special.lambertw(radius * radius / max(reg * d, EPS)))))
    centers = rng.normal(0.0, math.sqrt(q * reg / 4.0), size=(rank, d))
    prefactor = (d / 4.0) * math.log(2.0 * q) - 0.5 * math.log(rank)
    center_norm = np.sum(centers * centers, axis=1)

    def features(z: Array) -> Array:
        log_features = prefactor + center_norm[None, :] / (reg * q) - 2.0 * squared_cost(z, centers) / reg
        return np.exp(np.clip(log_features, math.log(EPS), 350.0))

    left = features(x0)
    right = left.T if x.shape == y.shape and np.array_equal(x, y) else features(y0).T
    return LowRankKernel(left, right), rank
