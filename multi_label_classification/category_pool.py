from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np

from _pool.baseline_core import solve_srot_kernel
from _pool.blockwise_cost import IndexedCosineCost
from _pool.budget_utils import resolve_target_support
from _pool.exact_sparsrot import build_exact_blockwise_sparsrot_kernel
from _pool.memory import PeakMemoryMonitor
from baselines import (
    cross_nystrom_kernel_from_supports,
    gaussian_positive_feature_kernel_from_supports,
    topk_sparse_kernel_from_log,
)
from evaluation import relative_error
from transport import solve_dense_cost, solve_srot_sparse_log_kernel


def _time_call(function):
    wall = time.perf_counter()
    cpu = time.process_time()
    value = function()
    return value, time.perf_counter() - wall, time.process_time() - cpu


def run_category_pool(
    hard: np.ndarray,
    relaxed: np.ndarray,
    *,
    epsilon: float,
    lam: float,
    damping: float,
    max_iter: int,
    stop_thr: float,
    budget_s0: float,
    block_rows: int,
    seeds: list[int],
    equal_budget_rank: int,
    sensitivity_rank: int,
) -> dict:
    """Run the final cat/2048 cross-SROT protocol on frozen real features."""

    n, m = hard.shape[0], relaxed.shape[0]
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    target_s = resolve_target_support(n, m, budget_s0, "s0")
    cost = np.clip(1.0 - hard @ relaxed.T, 0.0, 2.0)

    dense_monitor = PeakMemoryMonitor(enable_cuda=False)
    with dense_monitor:
        dense, dense_wall, dense_cpu = _time_call(
            lambda: solve_dense_cost(
                cost,
                epsilon=epsilon,
                lam=lam,
                damping=damping,
                max_iter=max_iter,
                stop_thr=stop_thr,
            )
        )
    dense_row = _row(
        "DenseSROT", dense, dense_wall, dense_cpu, asdict(dense_monitor.audit()), dense.value
    )

    rows = [dense_row]
    for seed in seeds:
        provider = IndexedCosineCost(hard, relaxed, assume_l2_normalized=True)
        sketch, construction_wall, construction_cpu = _time_call(
            lambda: build_exact_blockwise_sparsrot_kernel(
                provider,
                a,
                b,
                epsilon=epsilon,
                tau=lam / epsilon,
                target_s=target_s,
                rng=np.random.default_rng(seed),
                block_rows=block_rows,
            )
        )
        sparse_monitor = PeakMemoryMonitor(enable_cuda=False)
        with sparse_monitor:
            sparse_result, solver_wall, solver_cpu = _time_call(
                lambda: solve_srot_sparse_log_kernel(
                    a,
                    b,
                    provider,
                    epsilon,
                    lam,
                    sketch.log_kernel,
                    max_iter,
                    stop_thr,
                    damping=damping,
                    value_mode="primal",
                )
            )
        rows.append(
            _row(
                "SparSROT",
                sparse_result,
                construction_wall + solver_wall,
                construction_cpu + solver_cpu,
                asdict(sparse_monitor.audit()),
                dense.value,
                seed=seed,
                storage_entries=sketch.nnz,
            )
        )
        for rank in (equal_budget_rank, sensitivity_rank):
            rows.extend(
                _run_baselines(
                    hard,
                    relaxed,
                    cost,
                    a,
                    b,
                    dense.value,
                    epsilon,
                    lam,
                    damping,
                    max_iter,
                    stop_thr,
                    seed,
                    rank,
                    target_s,
                )
            )
    dense_peak = _peak_increment(dense_row["memory"])
    for row in rows:
        row["cpu_speedup"] = dense_cpu / max(row["cpu_seconds"], 1e-12)
        peak = _peak_increment(row["memory"])
        row["memory_reduction"] = (
            1.0 - peak / dense_peak
            if peak is not None and dense_peak not in (None, 0)
            else None
        )
    return {
        "matrix_shape": [n, m],
        "target_support": target_s,
        "rows": rows,
    }


def _peak_increment(memory: dict) -> int | None:
    before = memory.get("cpu_rss_before_bytes")
    peak = memory.get("cpu_peak_rss_bytes")
    return None if before is None or peak is None else max(0, int(peak) - int(before))


def _run_baselines(
    hard,
    relaxed,
    cost,
    a,
    b,
    dense_value,
    epsilon,
    lam,
    damping,
    max_iter,
    stop_thr,
    seed,
    rank,
    target_s,
):
    outputs = []
    log_kernel = -cost / epsilon
    for method in ("Trunc-SROT", "Nys-SROT", "FeatSROT"):
        if method == "Trunc-SROT" and rank != 3:
            continue
        rng = np.random.default_rng(seed + 104729)
        monitor = PeakMemoryMonitor(enable_cuda=False)
        with monitor:
            started_wall, started_cpu = time.perf_counter(), time.process_time()
            if method == "Trunc-SROT":
                kernel, _, _, _, _ = topk_sparse_kernel_from_log(
                    log_kernel, target_s, reserve_support_cover=True
                )
                transport_format, squared_supports = "csr", None
            elif method == "Nys-SROT":
                kernel, _ = cross_nystrom_kernel_from_supports(
                    hard,
                    relaxed,
                    epsilon,
                    rank * (hard.shape[0] + relaxed.shape[0]),
                    rng,
                    squared_cost_scale=2.0,
                    landmark_mode="pooled-uniform",
                    coefficient_mode="pinv",
                    storage_accounting="actual-factors",
                )
                transport_format, squared_supports = "lowrank", (hard, relaxed, 2.0)
            else:
                kernel, _, _ = gaussian_positive_feature_kernel_from_supports(
                    hard,
                    relaxed,
                    epsilon,
                    rank * (hard.shape[0] + relaxed.shape[0]),
                    rng,
                    squared_cost_scale=2.0,
                    log_domain=True,
                )
                transport_format, squared_supports = "lowrank", (hard, relaxed, 2.0)
            result = solve_srot_kernel(
                a,
                b,
                cost,
                epsilon,
                lam,
                kernel,
                max_iter,
                stop_thr,
                damping=damping,
                transport_format=transport_format,
                value_mode="primal",
                lowrank_primal_eval="blockwise",
                squared_supports=squared_supports,
                compute_objective=False,
            )
            wall = time.perf_counter() - started_wall
            cpu = time.process_time() - started_cpu
        if hasattr(kernel, "nnz"):
            storage = int(kernel.nnz)
        elif hasattr(kernel, "log_left"):
            storage = int(kernel.log_left.size + kernel.log_right.size)
        else:
            storage = int(kernel.left.size + kernel.right.size)
        outputs.append(
            _row(
                method,
                result,
                wall,
                cpu,
                asdict(monitor.audit()),
                dense_value,
                seed=seed,
                rank=rank,
                storage_entries=storage,
            )
        )
    return outputs


def _row(
    method,
    result,
    wall,
    cpu,
    memory,
    dense_value,
    *,
    seed=None,
    rank=None,
    storage_entries=None,
):
    value = float(result.value)
    return {
        "method": method,
        "seed": seed,
        "rank": rank,
        "value": value,
        "rmae": relative_error(dense_value, value),
        "cpu_seconds": cpu,
        "wall_seconds": wall,
        "iterations": int(result.iters),
        "converged": bool(result.converged),
        "hard_row_residual_l1": float(result.hard_row_residual_l1),
        "storage_entries": storage_entries,
        "memory": memory,
    }
