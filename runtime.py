from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd
import SparSROT_fast as methods


def parse_csv(text: str, convert):
    return [convert(item.strip()) for item in text.split(",") if item.strip()]


def parse_skip_rules(text: str) -> dict[tuple[str, float], int]:
    rules: dict[tuple[str, float], int] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError("--skip entries must have METHOD:EPSILON:MAX_N format")
        method, epsilon_text, max_n_text = parts
        rules[(method, float(epsilon_text))] = int(max_n_text)
    return rules


def allowed_methods_for_condition(args, n: int, epsilon: float) -> list[str]:
    methods = []
    for method in args.methods:
        max_n = next(
            (
                limit for (name, eps), limit in args.skip_rules.items()
                if name == method and np.isclose(eps, epsilon)
            ),
            None,
        )
        if max_n is None or n <= max_n:
            methods.append(method)
    return methods


def normalize(weights: np.ndarray) -> np.ndarray:
    return weights / float(weights.sum())


def support(n: int, d: int, case: str, rng: np.random.Generator, correlation: float) -> np.ndarray:
    if case == "C1":
        return rng.uniform(0.0, 1.0, size=(n, d))
    index = np.arange(d)
    covariance = correlation ** np.abs(index[:, None] - index[None, :])
    return rng.multivariate_normal(np.zeros(d), covariance, size=n)


def make_case(args, n: int, rng: np.random.Generator):
    c2_correlation = 0.2
    x = support(n, args.d, args.case, rng, c2_correlation)
    if args.target_mode == "same":
        y = x.copy()
    elif args.target_mode == "independent":
        y = support(n, args.d, args.case, rng, c2_correlation)
    else:
        raise ValueError(f"unknown target mode: {args.target_mode}")

    grid = np.arange(n, dtype=float)
    scale = n / 25.0
    a = normalize(np.exp(-0.5 * ((grid - n / 3.0) / scale) ** 2))
    b = normalize(np.exp(-0.5 * ((grid - n / 2.0) / scale) ** 2))
    return x, y, a, b


def squared_cost(x: np.ndarray, y: np.ndarray, normalization: str) -> tuple[np.ndarray, float]:
    raw = np.maximum(
        np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2.0 * x @ y.T,
        0.0,
    )
    scale = max(float(raw.max()), 1e-12) if normalization == "max" else 1.0
    return raw / scale, scale


def wfr_eta(case: str, d: int, regime: str) -> float:
    common = {
        "R1": {5: .33, 10: .45, 20: .62, 50: .96},
        "R2": {5: .28, 10: .40, 20: .57, 50: .91},
        "R3": {5: .23, 10: .35, 20: .52, 50: .86},
    }
    c2 = {
        "R1": {5: 1.1, 10: 1.5, 20: 2.1, 50: 3.3},
        "R2": {5: .9, 10: 1.3, 20: 1.9, 50: 3.1},
        "R3": {5: .7, 10: 1.1, 20: 1.7, 50: 2.9},
    }
    return (c2 if case == "C2" else common)[regime][d]


def timed(callable_):
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    value = callable_()
    return value, time.perf_counter() - wall_start, time.process_time() - cpu_start


def solve_method(method, a, b, x, y, log_kernel, epsilon, lam, tau, budget, rng, args, feature_scale):
    """Return solution, rank, storage, construction time, and solver time."""
    rank = 0
    if method == "Dense-SROT":
        kernel, build_wall, build_cpu = timed(lambda: methods.kernel_from_log(log_kernel))
    elif method == "Trunc-SROT":
        kernel, build_wall, build_cpu = timed(
            lambda: methods.static_topk_kernel(
                log_kernel, budget, block_entries=args.topk_block_entries
            )
        )
    elif method == "Nys-SROT":
        if args.cost_mode != "squared":
            raise ValueError("Nys-SROT requires --cost-mode squared")
        symmetric = x.shape == y.shape and np.array_equal(x, y)
        nystrom = lambda: methods.nystrom_kernel(
            x, y, epsilon, budget, rng,
            scale=feature_scale, symmetric=symmetric,
        )
        (kernel, rank), build_wall, build_cpu = timed(nystrom)
    elif method == "PosFeat-SROT":
        if args.cost_mode != "squared":
            raise ValueError("PosFeat-SROT requires squared cost")
        (kernel, rank), build_wall, build_cpu = timed(
            lambda: methods.positive_feature_kernel(
                x, y, epsilon, budget, rng, scale=feature_scale, rank_multiplier=args.posfeat_rank_mult
            )
        )
    elif method in {"Rand-SROT", "Boundary-SROT", "SparSink-OT", "SparSROT"}:
        sampled, build_wall, build_cpu = timed(
            lambda: methods.sample_sparse_kernel(method, a, b, log_kernel, tau, budget, rng)
        )
        kernel, rank = sampled.kernel, 0
    else:
        raise ValueError(f"unknown method: {method}")

    solution, solve_wall, solve_cpu = timed(
        lambda: methods.solve_srot(
            a, b, kernel, epsilon, lam,
            max_iter=args.max_iter, stop_thr=args.stop_thr, damping=args.damping,
        )
    )
    if method == "Nys-SROT":
        if isinstance(kernel, methods.SymmetricLowRankKernel):
            storage = int(kernel.basis.size + kernel.core.size)
        else:
            storage = int(kernel.left.size + kernel.right.size)
    elif method == "PosFeat-SROT":
        storage = int((x.shape[0] + y.shape[0]) * rank)
    else:
        storage = int(kernel.nnz) if hasattr(kernel, "nnz") else int(kernel.size)
    return solution, rank, storage, build_wall, build_cpu, solve_wall, solve_cpu


def run_condition(args, n: int, epsilon: float, rep: int) -> list[dict]:
    case_offset = {"C1": 101, "C2": 202}[args.case]
    seed = args.seed + 100_000 * rep + 1_000 * n + 1_000 * args.d + int(10_000 * epsilon) + case_offset
    rng = np.random.default_rng(seed)

    # Shared cost/log-kernel construction is excluded from method timing.
    x, y, a, b = make_case(args, n, rng)
    if args.cost_mode == "squared":
        cost, feature_scale = squared_cost(x, y, args.cost_normalization)
    else:
        eta = wfr_eta(args.case, args.d, args.eta_regime)
        cost = methods.wfr_cost(x, y, epsilon, eta)
        feature_scale = math.nan
    log_kernel = -cost / epsilon
    shared_kernel_cpu = 0.0
    lam = args.lambda_value
    tau = lam / epsilon
    target_s = min(n * n, max(n, int(round(args.budget_mult * 1e-3 * n * math.log(n) ** 4))))

    requested_methods = allowed_methods_for_condition(args, n, epsilon)
    method_names = ["Trunc-SROT" if name in {"TopK-SROT", "Trunc-SparSROT"} else name
                    for name in requested_methods]
    if len(method_names) != len(set(method_names)):
        raise ValueError("--methods contains duplicate methods after alias normalization")
    if "Trunc-SROT" in method_names and "SparSROT" not in method_names:
        raise ValueError("Trunc-SROT uses the paired SparSROT realized budget; include SparSROT")
    if "SparSROT" in method_names:
        method_names.sort(key=lambda name: name != "SparSROT")

    sparsrot_nnz = None
    rows = []
    for method in method_names:
        # Fixed budget convention:
        # Dense/Nys/PosFeat/SparSROT use the nominal target_s budget.
        # Trunc-SROT is paired to the realized SparSROT nonzeros.
        match_to_sparsrot = method == "Trunc-SROT"
        budget = sparsrot_nnz if match_to_sparsrot else target_s
        if budget is None:
            raise RuntimeError("SparSROT must run before paired baselines")
        method_rng = np.random.default_rng(seed + zlib.crc32(method.encode()))
        solution, rank, storage, build_wall, build_cpu, solve_wall, solve_cpu = solve_method(
            method, a, b, x, y, log_kernel, epsilon, lam, tau,
            int(budget), method_rng, args, feature_scale,
        )
        if method == "SparSROT":
            sparsrot_nnz = storage
        rows.append({
            "rep": rep, "seed": seed, "case": args.case, "target_mode": args.target_mode,
            "d": args.d, "n": n,
            "epsilon": epsilon, "lambda": lam, "method": method,
            "target_s": target_s, "comparison_budget": budget, "actual_nnz": storage, "rank": rank,
            "shared_kernel_cpu_sec": shared_kernel_cpu,
            "construction_wall_sec": build_wall, "construction_cpu_sec": build_cpu,
            "solver_wall_sec": solve_wall, "solver_cpu_sec": solve_cpu,
            "construction_solver_cpu_sec": build_cpu + solve_cpu,
            "wall_sec": build_wall + solve_wall,
            "cpu_sec": build_cpu + solve_cpu,
            "iterations": solution.iterations, "converged": solution.converged,
            "wall_sec_per_iteration": solve_wall / max(solution.iterations, 1),
            "cpu_sec_per_iteration": solve_cpu / max(solution.iterations, 1),
            "active_set_updates": getattr(solution, "active_set_updates", 0),
            "workers": args.effective_workers,
            "thread_env": thread_environment(),
        })
    return rows


def run_replication(args, rep: int) -> tuple[int, list[dict]]:
    """Run one complete replication in a worker process."""
    rows = []
    for n in args.ns:
        for epsilon in args.epsilons:
            rows.extend(run_condition(args, n, epsilon, rep))
    return rep, rows


def finite_se(values: pd.Series) -> float:
    array = np.asarray(values, float)
    array = array[np.isfinite(array)]
    return float(array.std(ddof=1) / np.sqrt(array.size)) if array.size > 1 else 0.0


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["case", "target_mode", "d", "n", "epsilon", "lambda", "method", "target_s",
            "comparison_budget", "workers", "thread_env"]
    return raw.groupby(keys, dropna=False).agg(
        wall_sec_mean=("wall_sec", "mean"), wall_sec_se=("wall_sec", finite_se),
        cpu_sec_mean=("cpu_sec", "mean"), cpu_sec_se=("cpu_sec", finite_se),
        construction_wall_sec_mean=("construction_wall_sec", "mean"),
        solver_wall_sec_mean=("solver_wall_sec", "mean"),
        solver_cpu_sec_mean=("solver_cpu_sec", "mean"),
        wall_sec_per_iteration_mean=("wall_sec_per_iteration", "mean"),
        cpu_sec_per_iteration_mean=("cpu_sec_per_iteration", "mean"),
        iterations_mean=("iterations", "mean"), converged_rate=("converged", "mean"),
        actual_nnz_mean=("actual_nnz", "mean"), rank_mean=("rank", "mean"),
        active_set_updates_mean=("active_set_updates", "mean"), reps=("rep", "count"),
    ).reset_index()


def thread_environment() -> str:
    names = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]
    return ",".join(f"{name}={os.environ.get(name, 'unset')}" for name in names)


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description="Benchmark the current SparSROT methods without validation overhead.")
    out.add_argument("--out-dir", type=Path, default=Path("runtime_output"))
    out.add_argument("--tag", type=str, default="main")
    out.add_argument("--ns", type=str, default="400,800,1600,2400,3200")
    out.add_argument("--epsilons", type=str, default="0.1,0.01,0.001")
    out.add_argument("--reps", type=int, default=10)
    out.add_argument("--workers", type=int, default=8,
                     help="worker processes used to run independent replications")
    out.add_argument("--case", choices=["C1", "C2"], default="C1")
    out.add_argument("--d", type=int, default=5)
    out.add_argument("--lambda", dest="lambda_value", type=float, default=1.0,
                     help="fixed unbalanced/SROT relaxation lambda; tau is derived as lambda / epsilon")
    out.add_argument("--tau", type=float, default=None, help=argparse.SUPPRESS)
    out.add_argument("--budget-mult", type=float, default=8.0)
    out.add_argument("--methods", type=str, default="Dense-SROT,Nys-SROT,PosFeat-SROT,Trunc-SROT,SparSROT")
    out.add_argument("--skip", type=str, default="",
                     help="comma-separated METHOD:EPSILON:MAX_N rules; matching methods are skipped for larger n")
    out.add_argument("--target-mode", choices=["same", "independent"], default="independent")
    out.add_argument("--cost-mode", choices=["squared", "wfr"], default="squared")
    out.add_argument("--cost-normalization", choices=["max", "none"], default="max")
    out.add_argument("--eta-regime", choices=["R1", "R2", "R3"], default="R2")
    out.add_argument("--seed", type=int, default=20260626)
    out.add_argument("--max-iter", type=int, default=1000)
    out.add_argument("--stop-thr", type=float, default=1e-6)
    out.add_argument("--damping", type=float, default=1.0)
    out.add_argument("--posfeat-rank-mult", type=float, default=1.0)
    out.add_argument("--topk-block-entries", "--trunc-block-entries", dest="topk_block_entries",
                     type=int, default=1_000_000)
    out.add_argument("--plot", action="store_true", help="Write a runtime figure after the benchmark finishes.")
    out.add_argument("--plot-time", choices=["cpu", "wall"], default="cpu")
    out.add_argument("--plot-epsilons", type=str, default=None,
                     help="Epsilons to include in the figure; defaults to --epsilons.")
    out.add_argument("--plot-min-n", type=int, default=None, help="Exclude sample sizes smaller than this in the figure.")
    out.add_argument("--plot-output-name", type=str, default=None,
                     help="Figure filename; defaults to CPU_time.png for CPU time.")
    out.add_argument("--plot-error-bars", action="store_true",
                     help="Draw standard errors across repetitions in the runtime figure.")
    return out


def main() -> None:
    args = parser().parse_args()
    if args.tau is not None:
        raise ValueError("--tau is no longer a runtime input; use --lambda instead, with tau derived as lambda / epsilon")
    args.ns, args.epsilons, args.methods = parse_csv(args.ns, int), parse_csv(args.epsilons, float), parse_csv(args.methods, str)
    args.skip_rules = parse_skip_rules(args.skip)
    if not args.ns or not args.epsilons or not args.methods:
        raise ValueError("ns, epsilons, and methods must not be empty")
    if args.reps <= 0 or args.workers <= 0 or min(args.ns) <= 1 or args.budget_mult <= 0:
        raise ValueError("reps, n, and budget multiplier must be positive")
    if min(args.epsilons) <= 0 or args.topk_block_entries <= 0 or args.lambda_value <= 0:
        raise ValueError("epsilons, lambda, and top-k block size must be positive")
    if "Nys-SROT" in args.methods and args.cost_mode != "squared":
        raise ValueError("Nys-SROT requires --cost-mode squared")
    args.effective_workers = min(args.workers, args.reps)
    rows = []
    if args.effective_workers == 1:
        for rep in range(args.reps):
            _, rep_rows = run_replication(args, rep)
            rows.extend(rep_rows)
            print(f"[{rep + 1}/{args.reps}] completed rep={rep}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.effective_workers) as executor:
            futures = {executor.submit(run_replication, args, rep): rep for rep in range(args.reps)}
            for done, future in enumerate(as_completed(futures), start=1):
                rep, rep_rows = future.result()
                rows.extend(rep_rows)
                print(f"[{done}/{args.reps}] completed rep={rep}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows).sort_values(["rep", "n", "epsilon", "method"]).reset_index(drop=True)
    summary = summarize(raw)
    raw_path = args.out_dir / f"sparsrot_runtime_raw_{args.tag}.csv"
    summary_path = args.out_dir / f"sparsrot_runtime_summary_{args.tag}.csv"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"methods={Path(methods.__file__).resolve()}")
    print(f"replication_workers={args.effective_workers}")
    print(f"raw={raw_path}")
    print(f"summary={summary_path}")
    if args.plot:
        import plot_runtime

        plot_epsilons = args.epsilons if args.plot_epsilons is None else parse_csv(args.plot_epsilons, float)
        metric = f"{args.plot_time}_sec"
        plot_raw = raw.copy()
        if args.plot_min_n is not None:
            plot_raw = plot_raw.loc[plot_raw["n"] >= args.plot_min_n].copy()
        plot_raw = plot_raw.loc[
            np.logical_or.reduce([np.isclose(plot_raw["epsilon"], epsilon) for epsilon in plot_epsilons])
        ].copy()
        plot_summary = plot_runtime.aggregate(plot_raw, metric)
        plot_summary_path = args.out_dir / f"{args.tag}_{args.plot_time}_time_plot_summary.csv"
        plot_summary.to_csv(plot_summary_path, index=False)
        fig = plot_runtime.plot(plot_summary, args.methods, plot_epsilons, metric,
                                error_bars=args.plot_error_bars)
        fig.subplots_adjust(top=0.92, bottom=0.16, left=0.13, right=0.98)
        plot_name = args.plot_output_name or (
            "CPU_time.png" if args.plot_time == "cpu" else f"{args.plot_time}_time.png"
        )
        plot_path = args.out_dir / plot_name
        fig.savefig(plot_path, dpi=300, bbox_inches="tight")
        plot_runtime.plt.close(fig)
        print(f"plot_summary={plot_summary_path}")
        print(f"plot={plot_path}")


if __name__ == "__main__":
    main()
