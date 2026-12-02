from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
from types import ModuleType
import zlib

import numpy as np
import pandas as pd
import SparSROT_fast as methods
from scipy.stats import t as student_t


def parse_csv(text: str, convert):
    return [convert(item.strip()) for item in text.split(",") if item.strip()]


def normalize(weights: np.ndarray) -> np.ndarray:
    total = float(weights.sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("weights must have positive finite total mass")
    return weights / total


def support(n: int, d: int, case: str, rng: np.random.Generator, correlation: float) -> np.ndarray:
    if case in {"C1", "C3"}:
        return rng.uniform(0.0, 1.0, size=(n, d))
    if case == "C2":
        index = np.arange(d)
        covariance = correlation ** np.abs(index[:, None] - index[None, :])
        return rng.multivariate_normal(np.zeros(d), covariance, size=n)
    raise ValueError(f"unknown case: {case}")


def make_case(args, case: str, d: int, rng: np.random.Generator):
    """The C1--C3 construction used by the previous RMAE experiment."""
    x = support(args.n, d, case, rng, args.c2_correlation)
    if args.target_mode == "same":
        y = x.copy()
    elif args.target_mode == "independent":
        y = support(args.n, d, case, rng, args.c2_correlation)
    elif args.target_mode == "shifted":
        y = x + 0.15 * rng.normal(size=x.shape)
    else:
        raise ValueError(f"unknown target mode: {args.target_mode}")

    grid = np.arange(args.n, dtype=float)
    mean_a, mean_b = args.n / 3.0, args.n / 2.0
    scale = args.n / (args.c3_scale_divisor if case == "C3" else 25.0)
    if case in {"C1", "C2"}:
        a = normalize(np.exp(-0.5 * ((grid - mean_a) / scale) ** 2))
        b = normalize(np.exp(-0.5 * ((grid - mean_b) / scale) ** 2))
    else:
        a = normalize(student_t.pdf(grid, df=args.c3_df, loc=mean_a, scale=scale))
        b = normalize(student_t.pdf(grid, df=args.c3_df, loc=mean_b, scale=scale))
    return x, y, a, b


def squared_cost(x: np.ndarray, y: np.ndarray, normalization: str) -> np.ndarray:
    cost = np.maximum(
        np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2.0 * x @ y.T,
        0.0,
    )
    if normalization == "max" and cost.max() > 0:
        cost /= cost.max()
    elif normalization != "max" and normalization != "none":
        raise ValueError(f"unknown cost normalization: {normalization}")
    return cost


def wfr_eta(case: str, d: int, regime: str) -> float:
    table = {
        "C1": {
            "R1": {5: .33, 10: .45, 20: .62, 50: .96},
            "R2": {5: .28, 10: .40, 20: .57, 50: .91},
            "R3": {5: .23, 10: .35, 20: .52, 50: .86},
        },
        "C2": {
            "R1": {5: 1.1, 10: 1.5, 20: 2.1, 50: 3.3},
            "R2": {5: .9, 10: 1.3, 20: 1.9, 50: 3.1},
            "R3": {5: .7, 10: 1.1, 20: 1.7, 50: 2.9},
        },
        "C3": {
            "R1": {5: .33, 10: .45, 20: .62, 50: .96},
            "R2": {5: .28, 10: .40, 20: .57, 50: .91},
            "R3": {5: .23, 10: .35, 20: .52, 50: .86},
        },
    }
    return table[case][regime][d]


def make_cost(args, methods: ModuleType, x: np.ndarray, y: np.ndarray, case: str, d: int, epsilon: float):
    if args.cost_mode == "squared":
        return squared_cost(x, y, args.cost_normalization), math.nan
    eta = wfr_eta(case, d, args.eta_regime)
    return methods.wfr_cost(x, y, epsilon, eta), eta


def dense_kernel(methods: ModuleType, log_kernel: np.ndarray):
    return methods.kernel_from_log(log_kernel)


def method_solution(
    methods: ModuleType,
    method: str,
    a: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    log_kernel: np.ndarray,
    reference_kernel,
    epsilon: float,
    lam: float,
    tau: float,
    budget: int,
    rng: np.random.Generator,
    args,
    feature_scale: float,
):
    """Run one approximation and return solution, rank, and realized storage."""
    if method == "Dense-SROT":
        kernel = reference_kernel
        solution = methods.solve_srot(
            a, b, kernel, epsilon, lam,
            max_iter=args.max_iter, stop_thr=args.stop_thr, damping=args.damping,
        )
        return solution, 0, int(a.size * b.size), None

    if method == "Trunc-SROT":
        kernel = methods.static_topk_kernel(
            log_kernel, budget, block_entries=args.trunc_block_entries)
        solution = methods.solve_srot(
            a, b, kernel, epsilon, lam,
            max_iter=args.max_iter, stop_thr=args.stop_thr, damping=args.damping)
        return solution, 0, int(kernel.nnz), None

    if method == "Nys-SROT":
        if args.cost_mode != "squared":
            raise ValueError("Nys-SROT requires --cost-mode squared")
        symmetric = x.shape == y.shape and np.array_equal(x, y)
        kernel, rank = methods.nystrom_kernel(
            x, y, epsilon, budget, rng,
            scale=feature_scale, symmetric=symmetric,
        )
        solution = methods.solve_srot(
            a, b, kernel, epsilon, lam,
            max_iter=args.max_iter, stop_thr=args.stop_thr, damping=args.damping)
        if isinstance(kernel, methods.SymmetricLowRankKernel):
            actual_storage = int(kernel.basis.size + kernel.core.size)
        else:
            actual_storage = int(kernel.left.size + kernel.right.size)
        return solution, rank, actual_storage, None

    if method == "PosFeat-SROT":
        if args.cost_mode != "squared":
            raise ValueError("PosFeat-SROT requires --cost-mode squared")
        kernel, rank = methods.positive_feature_kernel(
            x, y, epsilon, budget, rng,
            scale=feature_scale,
            rank_multiplier=args.posfeat_rank_mult)
        solution = methods.solve_srot(
            a, b, kernel, epsilon, lam,
            max_iter=args.max_iter, stop_thr=args.stop_thr, damping=args.damping)
        return solution, rank, int((x.shape[0] + y.shape[0]) * rank), None

    if method in {"Rand-SROT", "Boundary-SROT", "SparSink-OT", "SparSROT"}:
        sampled = methods.sample_sparse_kernel(method, a, b, log_kernel, tau, budget, rng)
        solution = methods.solve_srot(
            a, b, sampled.kernel, epsilon, lam,
            max_iter=args.max_iter, stop_thr=args.stop_thr, damping=args.damping,
        )
        return solution, 0, int(sampled.kernel.nnz), sampled
    raise ValueError(f"unknown method: {method}")


def value_record(methods: ModuleType, solution, a, b, cost, epsilon, lam):
    """Recover the plan and evaluate its primal quantities."""
    plan = methods.recover_plan(a, solution.kernel, solution.psi, epsilon)
    terms = methods.primal_terms(plan, b, cost)
    return terms.value(lam), terms.objective(epsilon, lam)


def run_condition(args, methods: ModuleType, case: str, d: int, epsilon: float, lam: float, rep: int, seed: int):
    rng = np.random.default_rng(seed)
    x, y, a, b = make_case(args, case, d, rng)
    cost, eta = make_cost(args, methods, x, y, case, d, epsilon)
    log_kernel, tau = -cost / epsilon, lam / epsilon
    reference_kernel = dense_kernel(methods, log_kernel)
    reference = methods.solve_srot(
        a, b, reference_kernel, epsilon, lam,
        max_iter=args.max_iter, stop_thr=args.stop_thr, damping=args.damping,
    )
    dense_plan_value, dense_objective = value_record(
        methods, reference, a, b, cost, epsilon, lam
    )

    method_names = list(args.methods)
    needs_sparsrot_budget = (
        "Trunc-SROT" in method_names
        or (
            args.comparison_budget == "sparsrot-realized"
            and any(name in {"PosFeat-SROT", "Nys-SROT"} for name in method_names)
        )
    )
    if needs_sparsrot_budget and "SparSROT" not in method_names:
        raise ValueError("matched budgets require SparSROT to be included in --methods")
    if needs_sparsrot_budget:
        method_names.sort(key=lambda name: name != "SparSROT")

    raw_sq = squared_cost(x, y, normalization="none")
    feature_scale = (
        max(float(raw_sq.max()), 1e-12)
        if args.cost_normalization == "max"
        else 1.0
    )

    rows = []
    base_budget = args.n * math.log(args.n) ** 4 * 1e-3
    for budget_multiplier in args.budget_mults:
        raw_budget = min(args.n * args.n, max(args.n, int(round(budget_multiplier * base_budget))))
        sparsrot_nnz = None
        for method in method_names:
            matched = method == "Trunc-SROT"
            optionally_matched = (
                args.comparison_budget == "sparsrot-realized"
                and method in {"PosFeat-SROT", "Nys-SROT"}
            )
            budget = sparsrot_nnz if matched or optionally_matched else raw_budget
            if budget is None:
                raise RuntimeError("SparSROT must be evaluated before its matched baselines")
            method_rng = np.random.default_rng(seed + zlib.crc32(method.encode("utf-8")))
            solution, rank, actual_nnz, sampled = method_solution(
                methods, method, a, b, x, y, log_kernel, reference_kernel,
                epsilon, lam, tau, int(budget), method_rng, args, feature_scale
            )
            plan_value, objective = value_record(methods, solution, a, b, cost, epsilon, lam)
            if method == "SparSROT":
                sparsrot_nnz = actual_nnz
            rows.append({
                "case": case, "d": d, "epsilon": epsilon, "lambda": lam,
                "rep": rep, "seed": seed, "method": method,
                "budget_multiplier": budget_multiplier, "target_s": raw_budget,
                "comparison_budget": budget, "actual_nnz": actual_nnz, "rank": rank,
                "eta": eta,
                # "rmae": abs(objective - dense_objective) / max(abs(dense_objective), 1e-12),
                "rmae": abs(plan_value - dense_plan_value) / max(abs(dense_plan_value), 1e-12),
                "dense_plan_value": dense_plan_value, "plan_value": plan_value,
                "plan_value_error": plan_value - dense_plan_value,
                "dense_objective": dense_objective, "objective": objective,
                "objective_error": objective - dense_objective,
                "dense_converged": reference.converged, "converged": solution.converged,
                "dense_iterations": reference.iterations, "iterations": solution.iterations,
                "active_set_updates": getattr(solution, "active_set_updates", 0),
                "sampled_nnz": math.nan if sampled is None else sampled.sampled_nnz
            })
    return rows


def run_task(task):
    """Run one independent experimental condition in a worker process."""
    args, case, d, epsilon, lam, rep, seed = task
    rows = run_condition(args, methods, case, d, epsilon, lam, rep, seed)
    return rows, rep, case, d, epsilon, lam


# def finite_rmse(values: pd.Series) -> float:
#     values = np.asarray(values, float)
#     values = values[np.isfinite(values)]
#     return float(np.sqrt(np.mean(values * values))) if values.size else float("inf")


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    groups = [
        "case", "d", "epsilon", "lambda", "method",
        "budget_multiplier", "target_s", "comparison_budget",
    ]
    return raw.groupby(groups, dropna=False).agg(
        # plan_value_rmse=("plan_value_error", finite_rmse),
        # objective_rmse=("objective_error", finite_rmse),
        rmae_mean=("rmae", "mean"),
        actual_nnz_mean=("actual_nnz", "mean"),
        convergence_rate=("converged", "mean"),
        active_set_updates_mean=("active_set_updates", "mean"),
        reps=("rep", "count"),
    ).reset_index()


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description="Run paired RMSE experiments for SparSROT baselines.")
    out.add_argument("--out-dir", type=Path, default=Path("rmse_output"))
    out.add_argument("--tag", type=str, default="main")
    out.add_argument("--n", type=int, default=1000)
    out.add_argument("--reps", type=int, default=100)
    out.add_argument("--rep-start", type=int, default=0)
    out.add_argument("--cases", type=str, default="C1,C2,C3")
    out.add_argument("--dims", type=str, default="5,10,20,50")
    out.add_argument("--epsilons", type=str, default="0.1,0.01,0.001")
    out.add_argument("--lambdas", type=str, default="1.0",
                     help="fixed unbalanced/SROT relaxation lambda values; tau is derived as lambda / epsilon")
    out.add_argument("--taus", type=str, default=None, help=argparse.SUPPRESS)
    out.add_argument("--budget-mults", type=str, default="4,8,12,16")
    out.add_argument(
        "--comparison-budget",
        choices=["nominal", "sparsrot-realized"],
        default="sparsrot-realized",
        help="match PosFeat-SROT and Nys-SROT to realized SparSROT nnz; Trunc-SROT is always matched",
    )
    out.add_argument(
        "--methods",
        type=str,
        default="Rand-SROT,Nys-SROT,Trunc-SROT,PosFeat-SROT,SparSink-OT,Boundary-SROT,SparSROT",
    )
    out.add_argument("--target-mode", choices=["same", "independent", "shifted"], default="independent")
    out.add_argument("--cost-mode", choices=["squared", "wfr"], default="squared")
    out.add_argument("--cost-normalization", choices=["max", "none"], default="max")
    out.add_argument("--eta-regime", choices=["R1", "R2", "R3"], default="R2")
    out.add_argument("--c2-correlation", type=float, default=0.2)
    out.add_argument("--c3-df", type=float, default=10.0)
    out.add_argument("--c3-scale-divisor", type=float, default=25.0)
    out.add_argument("--seed", type=int, default=20260626)
    out.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    out.add_argument("--max-iter", type=int, default=1000)
    out.add_argument("--stop-thr", type=float, default=1e-6)
    out.add_argument("--damping", type=float, default=0.7)
    out.add_argument("--posfeat-rank-mult", type=float, default=1.0)
    out.add_argument("--trunc-block-entries", type=int, default=1_000_000)
    return out


def main() -> None:
    args = parser().parse_args()
    if args.taus is not None:
        raise ValueError("--taus is no longer an RMAE input; use --lambdas instead, with tau derived as lambda / epsilon")
    args.cases = parse_csv(args.cases, str)
    args.dims = parse_csv(args.dims, int)
    args.epsilons = parse_csv(args.epsilons, float)
    args.lambdas = parse_csv(args.lambdas, float)
    args.budget_mults = parse_csv(args.budget_mults, float)
    args.methods = parse_csv(args.methods, str)
    if args.n <= 1 or args.reps <= 0 or args.workers <= 0 or not args.budget_mults or min(args.budget_mults) <= 0:
        raise ValueError("n, reps, workers, and budget multipliers must be positive")
    if not args.lambdas or min(args.lambdas) <= 0:
        raise ValueError("lambda values must be positive")
    if not 0 <= args.c2_correlation < 1 or args.damping <= 0 or args.damping > 1:
        raise ValueError("invalid correlation or damping")
    if "Nys-SROT" in args.methods and args.cost_mode != "squared":
        raise ValueError("Nys-SROT requires --cost-mode squared")
    method_path = Path(methods.__file__).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for rep in range(args.rep_start, args.rep_start + args.reps):
        for case in args.cases:
            offset = {"C1": 101, "C2": 202, "C3": 303}[case]
            for d in args.dims:
                for epsilon in args.epsilons:
                    for lam in args.lambdas:
                        seed = (
                            args.seed
                            + 100_000 * rep
                            + 1_000 * args.n
                            + 1_000 * d
                            + int(round(10_000 * epsilon))
                            + offset
                        )
                        tasks.append((args, case, d, epsilon, lam, rep, seed))

    rows = []
    if args.workers == 1:
        results = map(run_task, tasks)
        for done, result in enumerate(results, 1):
            condition_rows, rep, case, d, epsilon, lam = result
            rows.extend(condition_rows)
            print(f"[{done}/{len(tasks)}] rep={rep} case={case} d={d} epsilon={epsilon:g} lambda={lam:g}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for done, result in enumerate(executor.map(run_task, tasks, chunksize=1), 1):
                condition_rows, rep, case, d, epsilon, lam = result
                rows.extend(condition_rows)
                print(f"[{done}/{len(tasks)}] rep={rep} case={case} d={d} epsilon={epsilon:g} lambda={lam:g}", flush=True)

    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    raw_path = args.out_dir / f"sparsrot_rmse_raw_{args.tag}.csv"
    summary_path = args.out_dir / f"sparsrot_rmse_summary_{args.tag}.csv"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"methods={method_path}")
    print(f"raw={raw_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
