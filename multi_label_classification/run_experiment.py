from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from category_pool import run_category_pool
from classification import run_classification
from data_preprocessing import load_category_pool, load_feature_cache
from evaluation import write_json
from feature_extraction import extract_dataset_features


ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    parameters = config["parameters"]
    locked = {
        "epsilon": 0.001,
        "lambda": 0.01,
        "damping": 1.0,
        "max_iter": 1000,
        "stop_thr": 1e-6,
        "prompt_set": "curated8",
        "seeds": [0, 1, 2],
    }
    if parameters != locked:
        raise ValueError(
            "scientific parameters differ from the released result configuration"
        )
    return config


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (ROOT.parent / value).resolve()


def prepare(config: dict) -> None:
    paths = config["paths"]
    for dataset in config["classification"]["datasets"]:
        extract_dataset_features(
            dataset=dataset,
            images=resolve(paths[f"{dataset.split('20')[0]}_images"]),
            split=resolve(paths[f"{dataset.split('20')[0]}_split"]),
            checkpoint=resolve(paths["clip_checkpoint"]),
            output_root=resolve(paths["feature_cache"]),
            device=config["execution"]["device"],
        )


def classify(config: dict) -> dict:
    outputs = {}
    for dataset in config["classification"]["datasets"]:
        _, prompts, globals_, labels, patches = load_feature_cache(
            resolve(config["paths"]["feature_cache"]), dataset
        )
        outputs[dataset] = run_classification(
            prompts,
            globals_,
            labels,
            patches,
            parameters=config["parameters"],
            budgets=config["classification"]["sparse_budget_s0"],
            seeds=config["parameters"]["seeds"],
            workers=int(config["execution"]["workers"]),
        )
    return outputs


def category_pool(config: dict) -> dict:
    protocol = config["category_pool"]
    paths = config["paths"]
    hard, relaxed = load_category_pool(
        resolve(paths["category_pool_manifest"]),
        resolve(paths["category_pool_captions"]),
        resolve(paths["category_pool_patches"]),
        class_name=protocol["class_name"],
        caption_kind=protocol["caption_kind"],
        captions=int(protocol["captions"]),
        images=int(protocol["images"]),
    )
    parameters = config["parameters"]
    return run_category_pool(
        hard,
        relaxed,
        epsilon=parameters["epsilon"],
        lam=parameters["lambda"],
        damping=parameters["damping"],
        max_iter=parameters["max_iter"],
        stop_thr=parameters["stop_thr"],
        budget_s0=protocol["sparsrot_budget_s0"],
        block_rows=protocol["block_rows"],
        seeds=parameters["seeds"],
        equal_budget_rank=protocol["equal_budget_rank"],
        sensitivity_rank=protocol["sensitivity_rank"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the final VLM experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "default_experiment_config.json",
    )
    parser.add_argument(
        "--experiment",
        choices=("prepare", "classification", "category_pool", "all"),
        default=None,
    )
    args = parser.parse_args()
    config = load_config(args.config)
    experiment = args.experiment or config["experiment"]
    threads = str(config["execution"]["blas_threads_per_worker"])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = threads

    if experiment in {"prepare", "all"}:
        prepare(config)
    output = {}
    if experiment in {"classification", "all"}:
        output["classification"] = classify(config)
    if experiment in {"category_pool", "all"}:
        output["category_pool"] = category_pool(config)
    if output:
        target = resolve(config["paths"]["output"]) / "results.json"
        write_json(target, output)
        print(f"Results written to {target}")


if __name__ == "__main__":
    main()
