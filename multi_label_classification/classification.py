from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evaluation import mean_average_precision, sparse_budget
from transport import (
    balanced_ot_score,
    cosine_cost,
    solve_dense_cost,
    solve_sparse_cost,
)


def _objective(result) -> float:
    if not result.converged:
        raise RuntimeError(
            f"SROT did not converge: iterations={result.iters}, "
            f"hard-row residual={result.hard_row_residual_l1:.3e}"
        )
    return float(result.objective)


def _solver_kwargs(parameters):
    return {
        "epsilon": float(parameters["epsilon"]),
        "lam": float(parameters["lambda"]),
        "damping": float(parameters["damping"]),
        "max_iter": int(parameters["max_iter"]),
        "stop_thr": float(parameters["stop_thr"]),
    }


def _prompt_self_objectives(prompts, settings, parameters):
    kwargs = _solver_kwargs(parameters)
    dense = []
    sparse = {setting: [] for setting in settings}
    for class_index, class_prompts in enumerate(prompts):
        cost = cosine_cost(class_prompts, class_prompts)
        dense.append(_objective(solve_dense_cost(cost, **kwargs)))
        for budget, seed in settings:
            sparse[(budget, seed)].append(
                _objective(
                    solve_sparse_cost(
                        cost,
                        **kwargs,
                        target_s=sparse_budget(*cost.shape, budget),
                        seed=seed + class_index * 1009,
                    )
                )
            )
    return np.asarray(dense), {key: np.asarray(value) for key, value in sparse.items()}


def _score_image(task):
    index, patch_path, prompts, global_feature, parameters, settings, prompt_dense, prompt_sparse = task
    patches = np.load(patch_path)
    kwargs = _solver_kwargs(parameters)
    patch_cost = cosine_cost(patches, patches)
    patch_dense = _objective(solve_dense_cost(patch_cost, **kwargs))
    patch_sparse = {
        setting: _objective(
            solve_sparse_cost(
                patch_cost,
                **kwargs,
                target_s=sparse_budget(*patch_cost.shape, setting[0]),
                seed=setting[1] + index * 100003,
            )
        )
        for setting in settings
    }
    prompt_ensemble = prompts.mean(axis=1)
    prompt_ensemble /= np.maximum(
        np.linalg.norm(prompt_ensemble, axis=1, keepdims=True), 1e-12
    )
    output = {
        "GlobalCLIP": prompt_ensemble @ global_feature,
        "MeanPatch": np.empty(prompts.shape[0]),
        "OT": np.empty(prompts.shape[0]),
        "DenseSROT": np.empty(prompts.shape[0]),
    }
    for setting in settings:
        output[f"SparSROT_{setting[0]:g}s0_seed{setting[1]}"] = np.empty(prompts.shape[0])

    cpu_started = time.process_time()
    for class_index, class_prompts in enumerate(prompts):
        cost = cosine_cost(class_prompts, patches)
        output["MeanPatch"][class_index] = -float(cost.mean())
        output["OT"][class_index] = balanced_ot_score(
            cost,
            epsilon=kwargs["epsilon"],
            max_iter=kwargs["max_iter"],
            stop_thr=kwargs["stop_thr"],
        )
        cross_dense = _objective(solve_dense_cost(cost, **kwargs))
        output["DenseSROT"][class_index] = -(
            cross_dense - 0.5 * prompt_dense[class_index] - 0.5 * patch_dense
        )
        for budget, seed in settings:
            cross_sparse = _objective(
                solve_sparse_cost(
                    cost,
                    **kwargs,
                    target_s=sparse_budget(*cost.shape, budget),
                    seed=seed + index * 100003 + class_index * 1009,
                )
            )
            output[f"SparSROT_{budget:g}s0_seed{seed}"][class_index] = -(
                cross_sparse
                - 0.5 * prompt_sparse[(budget, seed)][class_index]
                - 0.5 * patch_sparse[(budget, seed)]
            )
    return index, output, time.process_time() - cpu_started


def run_classification(
    prompts: np.ndarray,
    globals_: np.ndarray,
    labels: np.ndarray,
    patch_dir: Path,
    *,
    parameters: dict,
    budgets: list[float],
    seeds: list[int],
    workers: int,
) -> dict:
    settings = [(float(budget), int(seed)) for budget in budgets for seed in seeds]
    prompt_dense, prompt_sparse = _prompt_self_objectives(
        prompts, settings, parameters
    )
    tasks = [
        (
            index,
            patch_dir / f"{index:08d}.npy",
            prompts,
            np.asarray(globals_[index]),
            parameters,
            settings,
            prompt_dense,
            prompt_sparse,
        )
        for index in range(labels.shape[0])
    ]
    rows = [None] * len(tasks)
    cpu_seconds = 0.0
    wall_started = time.perf_counter()
    if workers == 1:
        iterator = map(_score_image, tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=workers)
        iterator = executor.map(_score_image, tasks, chunksize=1)
    try:
        for index, scores, cpu in iterator:
            rows[index] = scores
            cpu_seconds += cpu
    finally:
        if workers != 1:
            executor.shutdown()
    method_names = rows[0].keys()
    score_matrices = {
        method: np.stack([row[method] for row in rows]) for method in method_names
    }
    metrics = {}
    for method, scores in score_matrices.items():
        mean_ap, class_ap = mean_average_precision(labels, scores)
        entry = {"mAP": mean_ap, "class_AP": class_ap.tolist()}
        if method.startswith("SparSROT"):
            dense = score_matrices["DenseSROT"]
            entry["RMAE"] = float(
                np.mean(np.abs(scores - dense) / np.maximum(np.abs(dense), 1e-12))
            )
        metrics[method] = entry
    return {
        "images": int(labels.shape[0]),
        "classes": int(labels.shape[1]),
        "metrics": metrics,
        "aggregate_worker_cpu_seconds": cpu_seconds,
        "parallel_wall_seconds": time.perf_counter() - wall_started,
    }
