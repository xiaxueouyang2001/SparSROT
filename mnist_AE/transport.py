from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch
from scipy import sparse
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from SparSROT_fast import (  # noqa: E402
    kernel_from_log,
    recover_plan,
    sample_sparse_kernel,
    solve_ot,
    solve_srot,
)


EPS = 1e-300
POSTERIOR_SELF_MAX_ITER = 100
PRIOR_SELF_MAX_ITER = 100

METHODS = {
    "balanced_ot_ae": "balanced",
    "dense_srot_ae": "dense",
    "sparsrot_ae": "SparSROT",
}


@dataclass
class TransportDiagnostics:
    iterations: int
    converged: bool
    density: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _uniform(size: int) -> np.ndarray:
    return np.full(size, 1.0 / size, dtype=np.float64)


def _kl(mass: np.ndarray, reference: np.ndarray) -> float:
    positive = mass > 0
    value = np.sum(
        mass[positive]
        * (np.log(mass[positive]) - np.log(np.maximum(reference[positive], EPS)))
        - mass[positive]
        + reference[positive]
    )
    return float(value + reference[~positive].sum())


def _target_s(n: int, m: int, budget_multiplier: float) -> int:
    """SparSROT edge budget: c * 1e-3 * N * log(N)^4."""
    if budget_multiplier <= 0.0:
        raise ValueError("sparse budget multiplier must be positive")
    side = max(n, m)
    target = int(round(budget_multiplier * 1e-3 * side * (math.log(side) ** 4)))
    return max(side, min(n * m, target))


def _normalized_cost(
    left_samples: torch.Tensor,
    right_samples: torch.Tensor,
) -> tuple[torch.Tensor, np.ndarray]:
    raw_cost = torch.cdist(left_samples, right_samples, p=2).square()
    scale = raw_cost.detach().amax().clamp_min(1e-12)
    cost = raw_cost / scale
    return cost, cost.detach().cpu().double().numpy()


def _cost_numpy_for_solver(
    left_samples: torch.Tensor,
    right_samples: torch.Tensor,
    cost_np: np.ndarray | None,
) -> np.ndarray:
    if cost_np is not None:
        return np.asarray(cost_np, dtype=float)

    left_np = left_samples.detach().cpu().double().numpy()
    right_np = right_samples.detach().cpu().double().numpy()
    n, m = left_np.shape[0], right_np.shape[0]
    if left_samples.device.type == "cpu" and max(n, m) >= 2_048:
        raw_cost_np = cdist(left_np, right_np, "sqeuclidean")
        return raw_cost_np / max(float(raw_cost_np.max(initial=0.0)), 1e-12)

    _, generated_cost_np = _normalized_cost(left_samples, right_samples)
    return generated_cost_np


def _iter_plan_blocks(
    plan: np.ndarray | sparse.spmatrix,
    *,
    block_rows: int = 512,
) -> Iterator[tuple[int, int, np.ndarray]]:
    if block_rows <= 0:
        raise ValueError("block_rows must be positive")
    for start in range(0, plan.shape[0], block_rows):
        stop = min(start + block_rows, plan.shape[0])
        block = plan[start:stop].toarray() if sparse.issparse(plan) else plan[start:stop]
        yield start, stop, np.asarray(block, dtype=float)


def _objective_terms(
    plan: np.ndarray | sparse.spmatrix,
    cost: torch.Tensor,
    method: str,
    epsilon: float,
    srot_lambda: float,
) -> tuple[torch.Tensor, float, np.ndarray, int, int]:
    n, m = plan.shape
    if sparse.issparse(plan):
        coo = plan.tocoo(copy=False)
        positive = coo.data > 0
        values = coo.data[positive]
        rows_np = coo.row[positive]
        cols_np = coo.col[positive]
        col_mass = np.bincount(cols_np, weights=values, minlength=m).astype(float)
        entropy = float(values @ (np.log(values) - 1.0)) if values.size else 0.0
        if values.size:
            rows = torch.as_tensor(rows_np, dtype=torch.long, device=cost.device)
            cols = torch.as_tensor(cols_np, dtype=torch.long, device=cost.device)
            weights = torch.as_tensor(
                values, dtype=cost.dtype, device=cost.device
            ).detach()
            transport = torch.sum(weights * cost[rows, cols])
        else:
            transport = torch.zeros((), dtype=cost.dtype, device=cost.device)
        nnz = int(values.size)
    else:
        transport_pieces: list[torch.Tensor] = []
        col_mass = np.zeros(m, dtype=float)
        entropy = 0.0
        nnz = 0
        for start, stop, block in _iter_plan_blocks(plan):
            values = block[block > 0]
            entropy += float(values @ (np.log(values) - 1.0))
            col_mass += block.sum(axis=0)
            nnz += int(values.size)
            weights = torch.as_tensor(block, dtype=cost.dtype, device=cost.device).detach()
            transport_pieces.append(torch.sum(weights * cost[start:stop]))
        transport = (
            torch.stack(transport_pieces).sum()
            if transport_pieces
            else torch.zeros((), dtype=cost.dtype, device=cost.device)
        )

    kl = 0.0 if METHODS[method] == "balanced" else _kl(col_mass, _uniform(m))
    objective = transport + torch.as_tensor(
        epsilon * entropy + srot_lambda * kl,
        dtype=cost.dtype,
        device=cost.device,
    )
    return objective, kl, col_mass, nnz, n * m


def _solve_plan(
    left_samples: torch.Tensor,
    right_samples: torch.Tensor,
    method: str,
    epsilon: float,
    srot_lambda: float,
    sparse_density: float,
    seed: int,
    max_iter: int,
    stop_thr: float,
    damping: float,
    cost_np: np.ndarray | None = None,
) -> tuple[np.ndarray | sparse.spmatrix, object]:
    backend = METHODS.get(method)
    if backend is None:
        raise ValueError(f"unsupported transport method: {method}")

    cost_np = _cost_numpy_for_solver(left_samples, right_samples, cost_np)
    log_kernel = -cost_np / epsilon
    n, m = cost_np.shape
    a, b = _uniform(n), _uniform(m)

    if backend == "balanced":
        kernel = kernel_from_log(log_kernel)
        solution = solve_ot(
            a,
            b,
            kernel,
            epsilon,
            max_iter=max_iter,
            stop_thr=stop_thr,
            damping=damping,
        )
    elif backend == "dense":
        kernel = kernel_from_log(log_kernel)
        solution = solve_srot(
            a,
            b,
            kernel,
            epsilon,
            srot_lambda,
            max_iter=max_iter,
            stop_thr=stop_thr,
            damping=damping,
        )
    else:
        sampled = sample_sparse_kernel(
            backend,
            a,
            b,
            log_kernel,
            srot_lambda / epsilon,
            _target_s(n, m, sparse_density),
            np.random.default_rng(seed),
        )
        solution = solve_srot(
            a,
            b,
            sampled.kernel,
            epsilon,
            srot_lambda,
            max_iter=max_iter,
            stop_thr=stop_thr,
            damping=damping,
        )

    return recover_plan(a, solution.kernel, solution.psi, epsilon), solution


def _solve_objective(
    left_samples: torch.Tensor,
    right_samples: torch.Tensor,
    method: str,
    epsilon: float,
    srot_lambda: float,
    sparse_density: float,
    seed: int,
    max_iter: int,
    stop_thr: float,
    damping: float,
) -> tuple[torch.Tensor, float, np.ndarray, int, int, object]:
    cost, cost_np = _normalized_cost(left_samples, right_samples)
    plan, solution = _solve_plan(
        left_samples,
        right_samples,
        method,
        epsilon,
        srot_lambda,
        sparse_density,
        seed,
        max_iter,
        stop_thr,
        damping,
        cost_np=cost_np,
    )
    objective, kl, col_mass, nnz, size = _objective_terms(
        plan, cost, method, epsilon, srot_lambda
    )
    return objective, kl, col_mass, nnz, size, solution


def debiased_regularizer(
    prior_samples: torch.Tensor,
    posterior_samples: torch.Tensor,
    method: str,
    epsilon: float = 0.01,
    srot_lambda: float = 1.0,
    sparse_density: float = 8.0,
    seed: int = 0,
    corrupt_mask: torch.Tensor | None = None,
    max_iter: int = 20_000,
    stop_thr: float = 1e-8,
    damping: float = 1.0,
) -> tuple[torch.Tensor, TransportDiagnostics]:
    """Sinkhorn-divergence style regularizer used by current MNIST AE experiments."""
    if method not in METHODS:
        raise ValueError(f"unsupported transport method: {method}")
    if prior_samples.ndim != 2 or posterior_samples.ndim != 2:
        raise ValueError("latent samples must be two-dimensional")
    if prior_samples.shape[1] != posterior_samples.shape[1]:
        raise ValueError("latent feature dimensions must match")

    cross = _solve_objective(
        prior_samples,
        posterior_samples,
        method,
        epsilon,
        srot_lambda,
        sparse_density,
        seed,
        max_iter,
        stop_thr,
        damping,
    )
    posterior_self = _solve_objective(
        posterior_samples,
        posterior_samples,
        method,
        epsilon,
        srot_lambda,
        sparse_density,
        seed + 1,
        min(max_iter, POSTERIOR_SELF_MAX_ITER),
        stop_thr,
        damping,
    )
    prior_self = _solve_objective(
        prior_samples,
        prior_samples,
        method,
        epsilon,
        srot_lambda,
        sparse_density,
        seed + 2,
        min(max_iter, PRIOR_SELF_MAX_ITER),
        stop_thr,
        damping,
    )

    infos = (cross, posterior_self, prior_self)
    diagnostics = TransportDiagnostics(
        iterations=sum(info[5].iterations for info in infos),
        converged=all(info[5].converged for info in infos),
        density=sum(info[3] for info in infos) / max(sum(info[4] for info in infos), 1),
    )
    return cross[0] - 0.5 * (posterior_self[0] + prior_self[0]), diagnostics
