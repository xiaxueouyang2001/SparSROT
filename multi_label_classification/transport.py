from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import logsumexp


EPS = 1e-300


@dataclass
class SROTResult:
    transport: np.ndarray | sparse.csr_matrix | "LowRankTransport"
    value: float
    objective: float
    iters: int
    converged: bool
    nnz: int
    repair_rows: int
    rank: int
    elapsed: float
    iteration_elapsed: float = 0.0
    iteration_cpu_elapsed: float = 0.0
    plan_recovery_elapsed: float = 0.0
    plan_recovery_cpu_elapsed: float = 0.0
    evaluation_elapsed: float = 0.0
    evaluation_cpu_elapsed: float = 0.0
    kernel_conversion_elapsed: float = 0.0
    eval_kernel_conversion_elapsed: float = 0.0
    negative_kernel_fraction: float = 0.0
    hard_row_residual_l1: float = 0.0
    phi: np.ndarray | None = None
    psi: np.ndarray | None = None


@dataclass(frozen=True)
class LowRankKernel:
    """Cross-Nystrom kernel represented as left @ right."""

    left: np.ndarray
    right: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.left.shape[0], self.right.shape[1]

    @property
    def rank(self) -> int:
        return self.left.shape[1]


@dataclass(frozen=True)
class SymmetricLowRankKernel:
    """Symmetric Nystrom kernel represented as basis @ core @ basis.T."""

    basis: np.ndarray
    core: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.basis.shape[0], self.basis.shape[0]

    @property
    def rank(self) -> int:
        return self.basis.shape[1]


@dataclass
class LowRankTransport:
    """Lazy one-hard SROT plan recovered from a low-rank kernel."""

    a: np.ndarray
    v: np.ndarray
    kernel: LowRankKernel | SymmetricLowRankKernel
    block_rows: int = 128
    positive_entries: int = 0
    negative_kernel_entries: int = 0
    kernel_entries: int = 0


def _plan_terms(
    plan: np.ndarray | sparse.spmatrix | LowRankTransport,
    b: np.ndarray,
    cost: np.ndarray,
) -> tuple[float, float, float]:
    if isinstance(plan, LowRankTransport):
        transport_cost = 0.0
        entropy = 0.0
        s = np.zeros_like(b, dtype=float)
        positive_entries = 0
        negative_kernel_entries = 0
        kernel_entries = 0
        n = plan.kernel.shape[0]
        block_rows = max(1, int(plan.block_rows))
        for start in range(0, n, block_rows):
            stop = min(start + block_rows, n)
            if isinstance(plan.kernel, SymmetricLowRankKernel):
                kernel_block = plan.kernel.basis[start:stop] @ (plan.kernel.core @ plan.kernel.basis.T)
            else:
                kernel_block = plan.kernel.left[start:stop] @ plan.kernel.right
            negative_kernel_entries += int(np.count_nonzero(kernel_block < 0.0))
            kernel_entries += int(kernel_block.size)
            np.maximum(kernel_block, 0.0, out=kernel_block)
            weights = kernel_block * plan.v[None, :]
            row_den = np.maximum(weights.sum(axis=1), EPS)
            block_plan = plan.a[start:stop, None] * weights / row_den[:, None]
            positive = block_plan > 0
            values = block_plan[positive]
            transport_cost += float(np.dot(values, cost[start:stop][positive]))
            entropy += float(np.dot(values, np.log(values) - 1.0))
            s += block_plan.sum(axis=0)
            positive_entries += int(positive.sum())
        plan.positive_entries = positive_entries
        plan.negative_kernel_entries = negative_kernel_entries
        plan.kernel_entries = kernel_entries
    elif sparse.issparse(plan):
        coo = plan.tocoo(copy=False)
        positive = coo.data > 0
        values = coo.data[positive]
        rows = coo.row[positive]
        cols = coo.col[positive]
        transport_cost = float(np.dot(values, cost[rows, cols]))
        entropy = float(np.dot(values, np.log(values) - 1.0))
        s = np.asarray(plan.sum(axis=0), dtype=float).reshape(-1)
    else:
        dense_plan = np.asarray(plan, dtype=float)
        nz = dense_plan > 0
        values = dense_plan[nz]
        transport_cost = float((values * cost[nz]).sum())
        entropy = float((values * (np.log(values) - 1.0)).sum())
        s = dense_plan.sum(axis=0)
    snz = s > 0
    kl = float(
        (s[snz] * (np.log(s[snz]) - np.log(np.maximum(b[snz], EPS))) - s[snz] + b[snz]).sum()
        + b[~snz].sum()
    )
    return transport_cost, entropy, kl


def transport_from_log_kernel(a: np.ndarray, log_kernel: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    log_w = log_kernel + log_q[None, :]
    row_norm = logsumexp(log_w, axis=1, keepdims=True)
    return a[:, None] * np.exp(log_w - row_norm)


def _sparse_logsumexp(
    log_kernel: sparse.spmatrix,
    log_scale: np.ndarray,
    *,
    transpose: bool,
    counts: np.ndarray | None = None,
    segment_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Compute log(K @ exp(log_scale)) without exponentiating sparse K."""

    matrix = log_kernel.tocsc(copy=False) if transpose else log_kernel.tocsr(copy=False)
    segments = matrix.shape[1] if transpose else matrix.shape[0]
    if counts is None:
        counts = np.diff(matrix.indptr)
    result = np.full(segments, -np.inf, dtype=np.float64)
    nonempty = counts > 0
    if not np.any(nonempty):
        return result

    values = matrix.data + log_scale[matrix.indices]
    starts = matrix.indptr[:-1][nonempty]
    maxima = np.maximum.reduceat(values, starts)
    result[nonempty] = maxima
    if segment_ids is None:
        segment_ids = np.repeat(np.arange(segments, dtype=np.int64), counts)
    shifted = np.exp(values - result[segment_ids])
    sums = np.bincount(segment_ids, weights=shifted, minlength=segments)
    result[nonempty] += np.log(sums[nonempty])
    return result


def _transport_from_sparse_log_dual(
    a: np.ndarray,
    log_kernel: sparse.csr_matrix,
    psi: np.ndarray,
    epsilon: float,
) -> sparse.csr_matrix:
    """Recover a CSR plan while enforcing the hard row marginal exactly."""

    kernel = log_kernel.tocsr(copy=False)
    counts = np.diff(kernel.indptr)
    row_ids = np.repeat(np.arange(kernel.shape[0], dtype=np.int64), counts)
    log_weights = kernel.data + psi[kernel.indices] / epsilon
    row_normalizers = _sparse_logsumexp(
        kernel,
        psi / epsilon,
        transpose=False,
    )
    if np.any(~np.isfinite(row_normalizers)):
        raise ValueError("every hard-marginal row must have finite sparse log-kernel support")
    log_plan_values = (
        np.log(np.maximum(a[row_ids], EPS))
        + log_weights
        - row_normalizers[row_ids]
    )
    plan = sparse.csr_matrix(
        (
            np.exp(log_plan_values),
            kernel.indices.copy(),
            kernel.indptr.copy(),
        ),
        shape=kernel.shape,
    )
    plan.eliminate_zeros()
    return plan


def solve_srot_sparse_log_kernel(
    a: np.ndarray,
    b: np.ndarray,
    cost: np.ndarray,
    epsilon: float,
    lam: float,
    log_kernel: sparse.spmatrix,
    max_iter: int,
    stop_thr: float,
    damping: float = 1.0,
    value_mode: str = "primal",
) -> SROTResult:
    """Solve one-hard SROT on sparse support entirely in the log domain."""

    if value_mode != "primal":
        raise ValueError("sparse log-domain solver currently supports value_mode='primal'")
    if not sparse.issparse(log_kernel):
        raise TypeError("log_kernel must be a scipy sparse matrix containing log-values")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")

    kernel = log_kernel.tocsr(copy=False)
    kernel_csc = kernel.tocsc()
    row_counts = np.diff(kernel.indptr)
    col_counts = np.diff(kernel_csc.indptr)
    row_ids = np.repeat(np.arange(kernel.shape[0], dtype=np.int64), row_counts)
    col_ids = np.repeat(np.arange(kernel.shape[1], dtype=np.int64), col_counts)
    if kernel.shape != (a.size, b.size):
        raise ValueError("sparse log-kernel shape must match a and b")
    if np.any(row_counts == 0):
        raise ValueError("every hard-marginal row must have sparse support")
    if np.any(col_counts == 0):
        raise ValueError("every relaxed-marginal column must have sparse support")

    tau = lam / epsilon
    psi = np.zeros_like(b)
    phi = np.zeros_like(a)
    converged_by_step = False
    iters = max_iter

    iteration_start = time.perf_counter()
    iteration_cpu_start = time.process_time()
    for it in range(max_iter):
        previous_phi = phi.copy()
        previous_psi = psi.copy()
        row_lse = _sparse_logsumexp(
            kernel,
            psi / epsilon,
            transpose=False,
            counts=row_counts,
            segment_ids=row_ids,
        )
        phi_new = epsilon * (np.log(np.maximum(a, EPS)) - row_lse)
        col_lse = _sparse_logsumexp(
            kernel_csc,
            phi_new / epsilon,
            transpose=True,
            counts=col_counts,
            segment_ids=col_ids,
        )
        psi_new = (tau * epsilon / (1.0 + tau)) * (
            np.log(np.maximum(b, EPS)) - col_lse
        )
        phi = (1.0 - damping) * phi + damping * phi_new
        psi = (1.0 - damping) * psi + damping * psi_new
        step = float(
            np.abs(phi - previous_phi).sum()
            + np.abs(psi - previous_psi).sum()
        )
        if step <= stop_thr:
            converged_by_step = True
            iters = it + 1
            break
    iteration_elapsed = time.perf_counter() - iteration_start
    iteration_cpu_elapsed = time.process_time() - iteration_cpu_start

    plan_start = time.perf_counter()
    plan_cpu_start = time.process_time()
    plan = _transport_from_sparse_log_dual(a, kernel, psi, epsilon)
    plan_recovery_elapsed = time.perf_counter() - plan_start
    plan_recovery_cpu_elapsed = time.process_time() - plan_cpu_start

    evaluation_start = time.perf_counter()
    evaluation_cpu_start = time.process_time()
    transport_cost, entropy, kl = _plan_terms(plan, b, cost)
    objective = transport_cost + epsilon * entropy + lam * kl
    value = transport_cost + lam * kl
    hard_row_residual_l1 = float(
        np.abs(np.asarray(plan.sum(axis=1)).reshape(-1) - a).sum()
    )
    residual_tolerance = max(100.0 * np.finfo(float).eps, 10.0 * stop_thr)
    converged = converged_by_step and hard_row_residual_l1 <= residual_tolerance
    evaluation_elapsed = time.perf_counter() - evaluation_start
    evaluation_cpu_elapsed = time.process_time() - evaluation_cpu_start

    return SROTResult(
        transport=plan,
        value=value,
        objective=objective,
        iters=iters,
        converged=converged,
        nnz=int(kernel.nnz),
        repair_rows=0,
        rank=0,
        elapsed=iteration_elapsed + plan_recovery_elapsed,
        iteration_elapsed=iteration_elapsed,
        iteration_cpu_elapsed=iteration_cpu_elapsed,
        plan_recovery_elapsed=plan_recovery_elapsed,
        plan_recovery_cpu_elapsed=plan_recovery_cpu_elapsed,
        evaluation_elapsed=evaluation_elapsed,
        evaluation_cpu_elapsed=evaluation_cpu_elapsed,
        hard_row_residual_l1=hard_row_residual_l1,
        phi=phi,
        psi=psi,
    )


def _solve_srot_dense_log_primal(
    a: np.ndarray,
    b: np.ndarray,
    cost: np.ndarray,
    epsilon: float,
    lam: float,
    log_kernel: np.ndarray,
    max_iter: int,
    stop_thr: float,
    damping: float,
) -> SROTResult:
    """Stable dense primal path used by VLM scalar-cost evaluation."""

    tau = lam / epsilon
    psi = np.zeros_like(b)
    phi = np.zeros_like(a)
    converged_by_step = False
    iters = max_iter

    iteration_start = time.perf_counter()
    iteration_cpu_start = time.process_time()
    for it in range(max_iter):
        previous_phi = phi.copy()
        previous_psi = psi.copy()
        phi_new = epsilon * (
            np.log(np.maximum(a, EPS))
            - logsumexp(log_kernel + psi[None, :] / epsilon, axis=1)
        )
        psi_new = (tau * epsilon / (1.0 + tau)) * (
            np.log(np.maximum(b, EPS))
            - logsumexp(log_kernel + phi_new[:, None] / epsilon, axis=0)
        )
        phi = (1.0 - damping) * phi + damping * phi_new
        psi = (1.0 - damping) * psi + damping * psi_new
        step = float(
            np.abs(phi - previous_phi).sum()
            + np.abs(psi - previous_psi).sum()
        )
        if step <= stop_thr:
            converged_by_step = True
            iters = it + 1
            break
    iteration_elapsed = time.perf_counter() - iteration_start
    iteration_cpu_elapsed = time.process_time() - iteration_cpu_start

    plan_start = time.perf_counter()
    plan_cpu_start = time.process_time()
    plan = transport_from_log_kernel(a, log_kernel, psi / epsilon)
    plan_recovery_elapsed = time.perf_counter() - plan_start
    plan_recovery_cpu_elapsed = time.process_time() - plan_cpu_start

    evaluation_start = time.perf_counter()
    evaluation_cpu_start = time.process_time()
    transport_cost, entropy, kl = _plan_terms(plan, b, cost)
    objective = transport_cost + epsilon * entropy + lam * kl
    value = transport_cost + lam * kl
    hard_row_residual_l1 = float(np.abs(plan.sum(axis=1) - a).sum())
    converged = (
        converged_by_step
        and hard_row_residual_l1
        <= max(100.0 * np.finfo(float).eps, 10.0 * stop_thr)
    )
    evaluation_elapsed = time.perf_counter() - evaluation_start
    evaluation_cpu_elapsed = time.process_time() - evaluation_cpu_start

    return SROTResult(
        transport=plan,
        value=value,
        objective=objective,
        iters=iters,
        converged=converged,
        nnz=int(np.isfinite(log_kernel).sum()),
        repair_rows=0,
        rank=0,
        elapsed=iteration_elapsed + plan_recovery_elapsed,
        iteration_elapsed=iteration_elapsed,
        iteration_cpu_elapsed=iteration_cpu_elapsed,
        plan_recovery_elapsed=plan_recovery_elapsed,
        plan_recovery_cpu_elapsed=plan_recovery_cpu_elapsed,
        evaluation_elapsed=evaluation_elapsed,
        evaluation_cpu_elapsed=evaluation_cpu_elapsed,
        hard_row_residual_l1=hard_row_residual_l1,
        phi=phi,
        psi=psi,
    )


def cosine_cost(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    return np.clip(1.0 - x @ y.T, 0.0, 2.0)


def _sparsrot_log_weight(
    a: np.ndarray,
    b: np.ndarray,
    log_kernel: np.ndarray,
    tau: float,
) -> np.ndarray:
    log_a = np.log(np.maximum(a, EPS))
    log_b = np.log(np.maximum(b, EPS))
    alpha = 1.0 / (1.0 + tau)
    beta = tau / (1.0 + tau)
    score = alpha * log_kernel + beta * log_b[None, :]
    row_den = logsumexp(score, axis=1, keepdims=True)
    score += alpha * log_a[:, None]
    score -= row_den
    rho = tau / (1.0 + 2.0 * tau)
    score *= 1.0 - rho
    score += rho * log_a[:, None]
    return score


def _inclusion_probabilities(
    log_weight: np.ndarray,
    target_s: int,
    reserve: int,
) -> np.ndarray:
    flat = log_weight.ravel()
    flat -= logsumexp(flat)
    np.exp(flat, out=flat)
    flat *= max(0, target_s - reserve)
    np.minimum(flat, 1.0, out=flat)
    return log_weight


def _repair_support(mask: np.ndarray, inclusion: np.ndarray) -> np.ndarray:
    repaired = mask.copy()
    empty_rows = set(np.flatnonzero(~repaired.any(axis=1)).tolist())
    empty_cols = set(np.flatnonzero(~repaired.any(axis=0)).tolist())
    if len(empty_rows) >= len(empty_cols):
        for row in list(empty_rows):
            candidates = np.array(sorted(empty_cols), dtype=int)
            col = (
                int(candidates[np.argmax(inclusion[row, candidates])])
                if candidates.size
                else int(np.argmax(inclusion[row]))
            )
            repaired[row, col] = True
            empty_cols.discard(col)
    else:
        for col in list(empty_cols):
            candidates = np.array(sorted(empty_rows), dtype=int)
            row = (
                int(candidates[np.argmax(inclusion[candidates, col])])
                if candidates.size
                else int(np.argmax(inclusion[:, col]))
            )
            repaired[row, col] = True
            empty_rows.discard(row)
    return repaired


def make_sparsrot_log_kernel(
    a: np.ndarray,
    b: np.ndarray,
    cost: np.ndarray,
    *,
    epsilon: float,
    lam: float,
    target_s: int,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    """Construct the released uncalibrated-reserve SparSROT log-kernel."""

    n, m = cost.shape
    reserve = max(n, m)
    if not reserve < target_s <= n * m:
        raise ValueError("target_s must lie in (max(n,m), n*m]")
    base_log_kernel = -cost / epsilon
    inclusion = _inclusion_probabilities(
        _sparsrot_log_weight(a, b, base_log_kernel, lam / epsilon),
        target_s,
        reserve,
    )
    sampled = rng.random(cost.shape) < inclusion
    support = _repair_support(sampled, inclusion)
    rows, cols = np.nonzero(support)
    values = base_log_kernel[rows, cols].copy()
    sampled_entries = sampled[rows, cols]
    values[sampled_entries] -= np.log(
        np.maximum(inclusion[rows[sampled_entries], cols[sampled_entries]], EPS)
    )
    return sparse.csr_matrix((values, (rows, cols)), shape=cost.shape)


def solve_dense_cost(
    cost: np.ndarray,
    *,
    epsilon: float,
    lam: float,
    damping: float,
    max_iter: int,
    stop_thr: float,
) -> SROTResult:
    n, m = cost.shape
    return _solve_srot_dense_log_primal(
        np.full(n, 1.0 / n),
        np.full(m, 1.0 / m),
        cost,
        epsilon,
        lam,
        -cost / epsilon,
        max_iter,
        stop_thr,
        damping,
    )


def solve_sparse_cost(
    cost: np.ndarray,
    *,
    epsilon: float,
    lam: float,
    damping: float,
    max_iter: int,
    stop_thr: float,
    target_s: int,
    seed: int,
) -> SROTResult:
    n, m = cost.shape
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    log_kernel = make_sparsrot_log_kernel(
        a,
        b,
        cost,
        epsilon=epsilon,
        lam=lam,
        target_s=target_s,
        rng=np.random.default_rng(seed),
    )
    return solve_srot_sparse_log_kernel(
        a,
        b,
        cost,
        epsilon,
        lam,
        log_kernel,
        max_iter,
        stop_thr,
        damping=damping,
        value_mode="primal",
    )


def debiased_srot_score(
    prompts: np.ndarray,
    patches: np.ndarray,
    *,
    epsilon: float,
    lam: float,
    damping: float,
    max_iter: int,
    stop_thr: float,
    target_supports: tuple[int, int, int] | None = None,
    seed: int = 0,
) -> tuple[float, tuple[SROTResult, SROTResult, SROTResult]]:
    """Return the higher-is-better debiased SROT image-class score."""

    costs = (
        cosine_cost(prompts, patches),
        cosine_cost(prompts, prompts),
        cosine_cost(patches, patches),
    )
    if target_supports is None:
        results = tuple(
            solve_dense_cost(
                cost,
                epsilon=epsilon,
                lam=lam,
                damping=damping,
                max_iter=max_iter,
                stop_thr=stop_thr,
            )
            for cost in costs
        )
    else:
        results = tuple(
            solve_sparse_cost(
                cost,
                epsilon=epsilon,
                lam=lam,
                damping=damping,
                max_iter=max_iter,
                stop_thr=stop_thr,
                target_s=target,
                seed=seed + offset,
            )
            for offset, (cost, target) in enumerate(zip(costs, target_supports))
        )
    cross, prompt_self, patch_self = (result.objective for result in results)
    return -(cross - 0.5 * prompt_self - 0.5 * patch_self), results


def balanced_ot_score(
    cost: np.ndarray,
    *,
    epsilon: float,
    max_iter: int,
    stop_thr: float,
) -> float:
    """Entropic balanced-OT pooling score with two fixed marginals."""

    n, m = cost.shape
    log_kernel = -cost / epsilon
    log_u = np.zeros(n)
    log_v = np.zeros(m)
    for _ in range(max_iter):
        old_u, old_v = log_u.copy(), log_v.copy()
        log_u = -np.log(n) - logsumexp(log_kernel + log_v[None, :], axis=1)
        log_v = -np.log(m) - logsumexp(log_kernel + log_u[:, None], axis=0)
        if np.abs(log_u - old_u).sum() + np.abs(log_v - old_v).sum() <= stop_thr:
            break
    plan = np.exp(log_u[:, None] + log_kernel + log_v[None, :])
    return -float(np.sum(plan * cost))
