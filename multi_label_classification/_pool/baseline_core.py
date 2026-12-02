from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import logsumexp


EPS = 1e-300


@dataclass
class SROTResult:
    transport: np.ndarray | sparse.csr_matrix | "LowRankTransport" | "LogLowRankTransport"
    value: float
    objective: float
    iters: int
    converged: bool
    nnz: int
    repair_rows: int
    rank: int
    elapsed: float
    iteration_elapsed: float = 0.0
    plan_recovery_elapsed: float = 0.0
    evaluation_elapsed: float = 0.0
    kernel_conversion_elapsed: float = 0.0
    eval_kernel_conversion_elapsed: float = 0.0
    iteration_cpu_sec: float = 0.0
    plan_recovery_cpu_sec: float = 0.0
    evaluation_cpu_sec: float = 0.0
    kernel_conversion_cpu_sec: float = 0.0
    eval_kernel_conversion_cpu_sec: float = 0.0
    negative_kernel_fraction: float = 0.0
    primal_evaluation_mode: str = "blockwise"
    transport_cost: float = float("nan")
    target_kl: float = float("nan")
    objective_computed: bool = True
    hard_row_residual_l1: float = float("nan")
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
class LogLowRankKernel:
    """Certified-positive low-rank kernel whose factors stay in log space."""

    log_left: np.ndarray
    log_right: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.log_left.shape[0], self.log_right.shape[1]

    @property
    def rank(self) -> int:
        return self.log_left.shape[1]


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


@dataclass
class LogLowRankTransport:
    """Lazy one-hard SROT plan backed by log-domain positive features."""

    a: np.ndarray
    log_v: np.ndarray
    kernel: LogLowRankKernel
    block_rows: int = 16


@dataclass
class PlanEvaluation:
    transport_cost: float
    entropy: float
    kl: float
    target_marginal: np.ndarray
    mode: str
    negative_kernel_fraction: float = 0.0
    hard_row_residual_l1: float = float("nan")


def _target_kl(target_marginal: np.ndarray, b: np.ndarray) -> float:
    s = np.asarray(target_marginal, dtype=float)
    snz = s > 0
    return float(
        (s[snz] * (np.log(s[snz]) - np.log(np.maximum(b[snz], EPS))) - s[snz] + b[snz]).sum()
        + b[~snz].sum()
    )


def _legacy_plan_evaluation(
    plan: np.ndarray | sparse.spmatrix | LowRankTransport,
    b: np.ndarray,
    cost: np.ndarray,
    compute_entropy: bool = True,
) -> PlanEvaluation:
    """Evaluate a plan exactly, reconstructing clipped low-rank blocks when needed."""
    if isinstance(plan, LowRankTransport):
        transport_cost = 0.0
        entropy = 0.0
        s = np.zeros_like(b, dtype=float)
        positive_entries = 0
        negative_kernel_entries = 0
        kernel_entries = 0
        hard_row_residual = 0.0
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
            if compute_entropy:
                entropy += float(np.dot(values, np.log(values) - 1.0))
            s += block_plan.sum(axis=0)
            hard_row_residual += float(
                np.abs(block_plan.sum(axis=1) - plan.a[start:stop]).sum()
            )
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
        entropy = float(np.dot(values, np.log(values) - 1.0)) if compute_entropy else float("nan")
        s = np.asarray(plan.sum(axis=0), dtype=float).reshape(-1)
        row_mass = np.asarray(plan.sum(axis=1)).reshape(-1)
        hard_row_residual = float(
            np.abs(row_mass - float(plan.sum()) / row_mass.size).sum()
        )
    else:
        dense_plan = np.asarray(plan, dtype=float)
        nz = dense_plan > 0
        values = dense_plan[nz]
        transport_cost = float((values * cost[nz]).sum())
        entropy = float((values * (np.log(values) - 1.0)).sum()) if compute_entropy else float("nan")
        s = dense_plan.sum(axis=0)
        row_mass = dense_plan.sum(axis=1)
        hard_row_residual = float(
            np.abs(row_mass - row_mass.sum() / row_mass.size).sum()
        )
    if isinstance(plan, LowRankTransport) and not compute_entropy:
        entropy = float("nan")
    negative_fraction = (
        float(plan.negative_kernel_entries) / float(plan.kernel_entries)
        if isinstance(plan, LowRankTransport) and plan.kernel_entries > 0
        else 0.0
    )
    return PlanEvaluation(
        transport_cost=transport_cost,
        entropy=entropy,
        kl=_target_kl(s, b),
        target_marginal=s,
        mode="blockwise",
        negative_kernel_fraction=negative_fraction,
        hard_row_residual_l1=hard_row_residual,
    )


def _lowrank_factors(plan: LowRankTransport) -> tuple[np.ndarray, np.ndarray]:
    """Return L and R.T for K=L@R.T without materializing the square kernel."""
    if isinstance(plan.kernel, SymmetricLowRankKernel):
        return plan.kernel.basis, plan.kernel.core @ plan.kernel.basis.T
    return plan.kernel.left, plan.kernel.right


def _log_matvec(kernel: LogLowRankKernel, log_x: np.ndarray) -> np.ndarray:
    """Return log(K @ x) without materializing K or exponentiating its factors."""
    log_middle = logsumexp(kernel.log_right + log_x[None, :], axis=1)
    return logsumexp(kernel.log_left + log_middle[None, :], axis=1)


def _log_rmatvec(kernel: LogLowRankKernel, log_x: np.ndarray) -> np.ndarray:
    """Return log(K.T @ x) without materializing K or exponentiating its factors."""
    log_middle = logsumexp(kernel.log_left.T + log_x[None, :], axis=1)
    return logsumexp(kernel.log_right.T + log_middle[None, :], axis=1)


def _blockwise_log_lowrank_plan_evaluation(
    plan: LogLowRankTransport,
    b: np.ndarray,
    cost: np.ndarray,
    compute_entropy: bool,
) -> PlanEvaluation:
    """Evaluate the exact log-feature plan by reconstructing every row block."""
    n, m = plan.kernel.shape
    if cost.shape != (n, m):
        raise ValueError("cost matrix does not match the log-low-rank transport shape")
    transport_cost = 0.0
    entropy = 0.0
    target_marginal = np.zeros_like(b, dtype=float)
    hard_row_residual = 0.0
    block_rows = max(1, int(plan.block_rows))
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        log_kernel_block = np.full((stop - start, m), -np.inf, dtype=float)
        for component in range(plan.kernel.rank):
            np.logaddexp(
                log_kernel_block,
                plan.kernel.log_left[start:stop, component, None]
                + plan.kernel.log_right[component, None, :],
                out=log_kernel_block,
            )
        log_weights = log_kernel_block + plan.log_v[None, :]
        row_norm = logsumexp(log_weights, axis=1, keepdims=True)
        block_plan = plan.a[start:stop, None] * np.exp(log_weights - row_norm)
        transport_cost += float(np.sum(block_plan * cost[start:stop]))
        if compute_entropy:
            positive = block_plan > 0.0
            values = block_plan[positive]
            entropy += float(np.dot(values, np.log(values) - 1.0))
        target_marginal += block_plan.sum(axis=0)
        hard_row_residual += float(
            np.abs(block_plan.sum(axis=1) - plan.a[start:stop]).sum()
        )
    return PlanEvaluation(
        transport_cost=transport_cost,
        entropy=entropy if compute_entropy else float("nan"),
        kl=_target_kl(target_marginal, b),
        target_marginal=target_marginal,
        mode="blockwise-log",
        negative_kernel_fraction=0.0,
        hard_row_residual_l1=hard_row_residual,
    )


def _structured_log_lowrank_plan_evaluation(
    plan: LogLowRankTransport,
    b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    cost_scale: float,
) -> PlanEvaluation:
    """Evaluate a positive-feature plan stably from normalized component moments."""
    if cost_scale <= 0.0 or not np.isfinite(cost_scale):
        raise ValueError("structured log-low-rank evaluation requires a positive finite cost scale")
    if plan.kernel.shape != (x.shape[0], y.shape[0]):
        raise ValueError("support arrays do not match the log-low-rank transport shape")

    log_kv = _log_matvec(plan.kernel, plan.log_v)
    log_u = np.log(np.maximum(plan.a, EPS)) - log_kv
    log_a_factor = log_u[:, None] + plan.kernel.log_left
    log_b_factor = plan.log_v[:, None] + plan.kernel.log_right.T
    log_a_mass = logsumexp(log_a_factor, axis=0)
    log_b_mass = logsumexp(log_b_factor, axis=0)
    component_mass = np.exp(log_a_mass + log_b_mass)

    a_prob = np.exp(log_a_factor - log_a_mass[None, :])
    b_prob = np.exp(log_b_factor - log_b_mass[None, :])
    x_norm_sq = np.einsum("ij,ij->i", x, x)
    y_norm_sq = np.einsum("ij,ij->i", y, y)
    x_second = x_norm_sq @ a_prob
    y_second = y_norm_sq @ b_prob
    x_mean = x.T @ a_prob
    y_mean = y.T @ b_prob
    component_cost = x_second + y_second - 2.0 * np.einsum("ij,ij->j", x_mean, y_mean)
    cancellation_scale = np.maximum(x_second + y_second, 1.0)
    tolerance = 64.0 * np.finfo(float).eps * cancellation_scale
    if np.any(component_cost < -tolerance):
        raise FloatingPointError("structured log-low-rank transport cost is significantly negative")
    component_cost = np.maximum(component_cost, 0.0)
    transport_cost = float(component_mass @ component_cost) / cost_scale

    log_target = plan.log_v + logsumexp(
        plan.kernel.log_right.T + log_a_mass[None, :],
        axis=1,
    )
    target_marginal = np.exp(log_target)
    recovered_rows = np.exp(log_u + log_kv)
    hard_row_residual = float(np.abs(recovered_rows - plan.a).sum())
    return PlanEvaluation(
        transport_cost=transport_cost,
        entropy=float("nan"),
        kl=_target_kl(target_marginal, b),
        target_marginal=target_marginal,
        mode="structured-log",
        negative_kernel_fraction=0.0,
        hard_row_residual_l1=hard_row_residual,
    )


def _structured_lowrank_plan_evaluation(
    plan: LowRankTransport,
    b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    cost_scale: float,
) -> PlanEvaluation:
    """Evaluate the reported primal value in O(nrd) for a certified nonnegative plan."""
    left, right_t = _lowrank_factors(plan)
    if np.any(left < 0.0) or np.any(right_t < 0.0):
        raise ValueError("structured low-rank evaluation requires certified nonnegative factors")
    if cost_scale <= 0.0 or not np.isfinite(cost_scale):
        raise ValueError("structured low-rank evaluation requires a positive finite cost scale")
    if left.shape[0] != x.shape[0] or right_t.shape[1] != y.shape[0]:
        raise ValueError("support arrays do not match the low-rank transport shape")

    kv = left @ (right_t @ plan.v)
    u = plan.a / np.maximum(kv, EPS)
    a_factor = u[:, None] * left
    b_factor = plan.v[:, None] * right_t.T

    x_norm_sq = np.einsum("ij,ij->i", x, x)
    y_norm_sq = np.einsum("ij,ij->i", y, y)
    a_mass = a_factor.sum(axis=0)
    b_mass = b_factor.sum(axis=0)
    term_x = float((x_norm_sq @ a_factor) @ b_mass)
    term_y = float(a_mass @ (y_norm_sq @ b_factor))
    cross = 2.0 * float(np.sum((x.T @ a_factor) * (y.T @ b_factor)))
    numerator = term_x + term_y - cross
    cancellation_scale = max(abs(term_x) + abs(term_y) + abs(cross), 1.0)
    tolerance = 64.0 * np.finfo(float).eps * cancellation_scale
    if numerator < -tolerance:
        raise FloatingPointError(
            f"structured transport cost is significantly negative: {numerator / cost_scale}"
        )
    transport_cost = max(numerator, 0.0) / cost_scale
    target_marginal = plan.v * (right_t.T @ (left.T @ u))
    target_marginal = np.maximum(target_marginal, 0.0)
    return PlanEvaluation(
        transport_cost=transport_cost,
        entropy=float("nan"),
        kl=_target_kl(target_marginal, b),
        target_marginal=target_marginal,
        mode="structured",
        negative_kernel_fraction=0.0,
        hard_row_residual_l1=float(np.abs(a_factor @ b_mass - plan.a).sum()),
    )


def evaluate_plan(
    plan: np.ndarray | sparse.spmatrix | LowRankTransport | LogLowRankTransport,
    b: np.ndarray,
    cost: np.ndarray,
    *,
    lowrank_primal_eval: str = "blockwise",
    squared_supports: tuple[np.ndarray, np.ndarray, float] | None = None,
    compute_entropy: bool = True,
) -> PlanEvaluation:
    if lowrank_primal_eval not in {"auto", "structured", "blockwise"}:
        raise ValueError(f"unknown low-rank primal evaluation mode: {lowrank_primal_eval}")
    if isinstance(plan, LogLowRankTransport):
        if lowrank_primal_eval == "blockwise" or compute_entropy or squared_supports is None:
            return _blockwise_log_lowrank_plan_evaluation(
                plan,
                b,
                cost,
                compute_entropy=compute_entropy,
            )
        x, y, cost_scale = squared_supports
        return _structured_log_lowrank_plan_evaluation(plan, b, x, y, cost_scale)
    if not isinstance(plan, LowRankTransport):
        if lowrank_primal_eval == "structured":
            raise ValueError("structured evaluation requires a low-rank transport")
        return _legacy_plan_evaluation(plan, b, cost, compute_entropy=compute_entropy)

    can_use_structured = False
    if squared_supports is not None:
        left, right_t = _lowrank_factors(plan)
        can_use_structured = bool(np.all(left >= 0.0) and np.all(right_t >= 0.0))
    if lowrank_primal_eval == "structured" and not can_use_structured:
        raise ValueError(
            "structured evaluation is not equivalent because nonnegative low-rank factors are not certified"
        )
    if can_use_structured and compute_entropy:
        if lowrank_primal_eval == "structured":
            raise ValueError(
                "structured primal evaluation does not provide plan entropy; use compute_objective=False or blockwise"
            )
        can_use_structured = False
    if can_use_structured and lowrank_primal_eval in {"auto", "structured"}:
        x, y, cost_scale = squared_supports
        return _structured_lowrank_plan_evaluation(plan, b, x, y, cost_scale)
    return _legacy_plan_evaluation(plan, b, cost, compute_entropy=compute_entropy)


def _matvec(kernel, x: np.ndarray) -> np.ndarray:
    if isinstance(kernel, LogLowRankKernel):
        raise TypeError("LogLowRankKernel requires _log_matvec with log-domain inputs")
    if isinstance(kernel, SymmetricLowRankKernel):
        y = kernel.basis @ (kernel.core @ (kernel.basis.T @ x))
    elif isinstance(kernel, LowRankKernel):
        y = kernel.left @ (kernel.right @ x)
    else:
        y = kernel @ x
    return np.asarray(y, dtype=float).reshape(-1)


def _rmatvec(kernel, x: np.ndarray) -> np.ndarray:
    if isinstance(kernel, LogLowRankKernel):
        raise TypeError("LogLowRankKernel requires _log_rmatvec with log-domain inputs")
    if isinstance(kernel, SymmetricLowRankKernel):
        y = kernel.basis @ (kernel.core.T @ (kernel.basis.T @ x))
    elif isinstance(kernel, LowRankKernel):
        y = kernel.right.T @ (kernel.left.T @ x)
    else:
        y = kernel.T @ x
    return np.asarray(y, dtype=float).reshape(-1)


def _transport_from_dual(
    a: np.ndarray,
    kernel,
    psi: np.ndarray,
    epsilon: float,
    output_format: str = "dense",
) -> np.ndarray | sparse.csr_matrix | LowRankTransport | LogLowRankTransport:
    if output_format not in {"dense", "csr", "lowrank"}:
        raise ValueError(f"unknown transport format: {output_format}")
    if isinstance(kernel, LogLowRankKernel):
        if output_format != "lowrank":
            raise ValueError("log-low-rank kernel requires lowrank transport output")
        return LogLowRankTransport(a=a, log_v=psi / epsilon, kernel=kernel)
    v = np.exp(psi / epsilon)
    if isinstance(kernel, (LowRankKernel, SymmetricLowRankKernel)):
        if output_format != "lowrank":
            raise ValueError("low-rank kernel requires lowrank transport output")
        return LowRankTransport(a=a, v=v, kernel=kernel)
    if output_format == "lowrank":
        raise ValueError("lowrank transport output requires a low-rank kernel")
    kv = np.maximum(_matvec(kernel, v), EPS)
    u = a / kv
    if sparse.issparse(kernel):
        plan = kernel.multiply(u[:, None]).multiply(v[None, :]).tocsr()
        plan.eliminate_zeros()
        return plan if output_format == "csr" else plan.toarray()
    if output_format == "csr":
        raise ValueError("CSR transport output requires a sparse kernel")
    return u[:, None] * np.asarray(kernel, dtype=float) * v[None, :]


def _materialized_lowrank_transport_from_dual(
    a: np.ndarray,
    kernel: LowRankKernel | SymmetricLowRankKernel,
    psi: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, float]:
    """Recover a separate clipped dense plan as in the reference plan-returning API."""
    v = np.exp(psi / epsilon)
    if isinstance(kernel, SymmetricLowRankKernel):
        dense_kernel = kernel.basis @ (kernel.core @ kernel.basis.T)
    else:
        dense_kernel = kernel.left @ kernel.right
    negative_fraction = float(np.count_nonzero(dense_kernel < 0.0)) / float(dense_kernel.size)
    np.maximum(dense_kernel, 0.0, out=dense_kernel)
    weighted_kernel = dense_kernel * v[None, :]
    row_den = np.maximum(weighted_kernel.sum(axis=1), EPS)
    plan = (a / row_den)[:, None] * weighted_kernel
    return plan, negative_fraction


def dual_value_with_a(
    a: np.ndarray,
    b: np.ndarray,
    phi: np.ndarray,
    psi: np.ndarray,
    kernel,
    epsilon: float,
    lam: float,
) -> float:
    if isinstance(kernel, LogLowRankKernel):
        log_kernel_action = logsumexp(phi / epsilon + _log_matvec(kernel, psi / epsilon))
        kernel_action = float(np.exp(log_kernel_action))
        return float(
            a @ phi
            + lam * b.sum()
            - lam * float(b @ np.exp(-psi / lam))
            - epsilon * kernel_action
        )
    u = np.exp(phi / epsilon)
    v = np.exp(psi / epsilon)
    kernel_action = float(u @ _matvec(kernel, v))
    return float(
        a @ phi
        + lam * b.sum()
        - lam * float(b @ np.exp(-psi / lam))
        - epsilon * kernel_action
    )


def solve_srot_kernel(
    a: np.ndarray,
    b: np.ndarray,
    cost: np.ndarray,
    epsilon: float,
    lam: float,
    kernel,
    max_iter: int,
    stop_thr: float,
    damping: float = 1.0,
    eval_kernel=None,
    transport_format: str = "dense",
    value_mode: str = "dual",
    lowrank_primal_eval: str = "blockwise",
    squared_supports: tuple[np.ndarray, np.ndarray, float] | None = None,
    compute_objective: bool = True,
) -> SROTResult:
    if value_mode not in {"dual", "primal"}:
        raise ValueError(f"unknown value mode: {value_mode}")
    tau = lam / epsilon
    psi = np.zeros_like(b)
    phi = np.zeros_like(a)
    converged = False
    iters = max_iter

    iteration_start = time.perf_counter()
    iteration_cpu_start = time.process_time()
    for it in range(max_iter):
        prev_phi = phi.copy()
        prev_psi = psi.copy()
        if isinstance(kernel, LogLowRankKernel):
            log_v = psi / epsilon
            phi_new = epsilon * (np.log(np.maximum(a, EPS)) - _log_matvec(kernel, log_v))
            log_u_new = phi_new / epsilon
            psi_new = (tau * epsilon / (1.0 + tau)) * (
                np.log(np.maximum(b, EPS)) - _log_rmatvec(kernel, log_u_new)
            )
        else:
            v = np.exp(psi / epsilon)
            phi_new = epsilon * (
                np.log(np.maximum(a, EPS)) - np.log(np.maximum(_matvec(kernel, v), EPS))
            )
            u_new = np.exp(phi_new / epsilon)
            psi_new = (tau * epsilon / (1.0 + tau)) * (
                np.log(np.maximum(b, EPS)) - np.log(np.maximum(_rmatvec(kernel, u_new), EPS))
            )
        phi = (1.0 - damping) * phi + damping * phi_new
        psi = (1.0 - damping) * psi + damping * psi_new
        step = float(np.abs(phi - prev_phi).sum() + np.abs(psi - prev_psi).sum())
        if step <= stop_thr:
            converged = True
            iters = it + 1
            break
    iteration_elapsed = time.perf_counter() - iteration_start
    iteration_cpu_sec = time.process_time() - iteration_cpu_start

    plan_start = time.perf_counter()
    plan_cpu_start = time.process_time()
    materialized_negative_fraction = 0.0
    if transport_format == "materialized":
        if not isinstance(kernel, (LowRankKernel, SymmetricLowRankKernel)):
            raise ValueError("materialized transport output requires a low-rank kernel")
        plan, materialized_negative_fraction = _materialized_lowrank_transport_from_dual(
            a,
            kernel,
            psi,
            epsilon,
        )
    else:
        plan = _transport_from_dual(a, kernel, psi, epsilon, output_format=transport_format)
    plan_recovery_elapsed = time.perf_counter() - plan_start
    plan_recovery_cpu_sec = time.process_time() - plan_cpu_start

    evaluation_start = time.perf_counter()
    evaluation_cpu_start = time.process_time()
    evaluation = evaluate_plan(
        plan,
        b,
        cost,
        lowrank_primal_eval=lowrank_primal_eval,
        squared_supports=squared_supports,
        compute_entropy=compute_objective,
    )
    transport_cost = evaluation.transport_cost
    kl = evaluation.kl
    objective = (
        transport_cost + epsilon * evaluation.entropy + lam * kl
        if compute_objective
        else float("nan")
    )
    if value_mode == "primal":
        value = transport_cost + lam * kl
    else:
        value_kernel = kernel if eval_kernel is None else eval_kernel
        value = dual_value_with_a(a, b, phi, psi, value_kernel, epsilon, lam)
    evaluation_elapsed = time.perf_counter() - evaluation_start
    evaluation_cpu_sec = time.process_time() - evaluation_cpu_start
    negative_kernel_fraction = (
        materialized_negative_fraction
        if transport_format == "materialized"
        else evaluation.negative_kernel_fraction
    )
    hard_row_residual = evaluation.hard_row_residual_l1
    if isinstance(plan, LogLowRankTransport):
        converged = bool(converged and hard_row_residual <= stop_thr)
    elapsed = iteration_elapsed + plan_recovery_elapsed
    return SROTResult(
        transport=plan,
        value=value,
        objective=objective,
        iters=iters,
        converged=converged,
        nnz=int(
            plan.positive_entries
            if isinstance(plan, LowRankTransport)
            else kernel.log_left.size + kernel.log_right.size
            if isinstance(plan, LogLowRankTransport)
            else kernel.nnz
            if sparse.issparse(kernel)
            else np.count_nonzero(plan)
            if transport_format == "materialized"
            else np.count_nonzero(kernel)
        ),
        repair_rows=0,
        rank=0,
        elapsed=elapsed,
        iteration_elapsed=iteration_elapsed,
        plan_recovery_elapsed=plan_recovery_elapsed,
        evaluation_elapsed=evaluation_elapsed,
        iteration_cpu_sec=iteration_cpu_sec,
        plan_recovery_cpu_sec=plan_recovery_cpu_sec,
        evaluation_cpu_sec=evaluation_cpu_sec,
        negative_kernel_fraction=negative_kernel_fraction,
        primal_evaluation_mode=(
            "materialized" if transport_format == "materialized" else evaluation.mode
        ),
        transport_cost=transport_cost,
        target_kl=kl,
        objective_computed=compute_objective,
        hard_row_residual_l1=hard_row_residual,
        phi=phi,
        psi=psi,
    )
