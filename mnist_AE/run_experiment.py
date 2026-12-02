"""Run the default MNIST AE experiment from default_experiment_config.json."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import FashionMNIST, MNIST

from ae.models import MNISTAutoencoder
from mnist_fid import collect_real_features, frechet_distance, load_or_train_evaluator
from torch_compat import load_state


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "default_experiment_config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="download MNIST before running the experiment",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=ROOT,
        help="experiment directory (default: this directory)",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-quality", action="store_true")
    return parser.parse_args()


def run(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def download_mnist(data_dir: Path) -> None:
    MNIST(data_dir, train=True, download=True)
    MNIST(data_dir, train=False, download=True)
    print(f"MNIST is ready at {data_dir}")


def download_visualization_data(data_dir: Path) -> None:
    FashionMNIST(data_dir, train=True, download=True)
    print(f"FashionMNIST visualization data is ready at {data_dir}")


def load_config(project: Path) -> dict:
    config_path = project / CONFIG_PATH.name
    if not config_path.exists():
        raise SystemExit(f"default config not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def blas_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[name] = str(threads)
    return env


def train_command(project: Path, config: dict, method: str, device: str) -> list[str]:
    training = config["training"]
    transport = config["transport"]
    scope = config["scope"]
    outputs = config["outputs"]
    noise_type = scope.get("noise_type", "clean")
    contamination = scope.get("contamination", {})
    if noise_type not in {"clean", "contamination"}:
        raise ValueError("scope.noise_type must be 'clean' or 'contamination'")
    command = [
        sys.executable,
        str(ROOT / "train.py"),
        "--method",
        method,
        "--data-dir",
        str(project / "mnist"),
        "--results-dir",
        str(project / outputs["results_dir"]),
        "--epochs",
        str(training["epochs"]),
        "--batch-size",
        str(training["batch_size"]),
        "--max-train-batches",
        str(training["max_train_batches"]),
        "--max-test-batches",
        str(training["max_test_batches"]),
        "--seed",
        str(training["seed"]),
        "--device",
        device,
        "--weight",
        str(training["weight"]),
        "--epsilon",
        str(training["epsilon"]),
        "--srot-lambda",
        str(training["srot_lambda"]),
        "--sparse-density",
        str(transport["sparse_density"]),
        "--regularizer-mode",
        transport["regularizer_mode"],
        "--max-transport-iter",
        str(transport["cross_max_iter"]),
        "--transport-stop-thr",
        str(transport["transport_stop_thr"]),
        "--transport-damping",
        str(transport["transport_damping"]),
        "--checkpoint-every",
        str(training["checkpoint_every"]),
        "--reconstruction-loss",
        training["reconstruction_loss"],
    ]
    if noise_type == "contamination":
        contamination_dataset = contamination.get("dataset", "fashion_mnist")
        contamination_rate = float(contamination.get("rate", 0.0))
        if contamination_rate <= 0.0:
            raise ValueError("contamination noise requires a positive contamination rate")
        command.extend(
            [
                "--contamination-dataset",
                contamination_dataset,
                "--contamination-rate",
                str(contamination_rate),
                "--contamination-data-dir",
                str(project / "contamination_data"),
            ]
        )
    return command


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    print("$", " ".join(command), ">", log_path, flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=cwd,
            env=env,
            check=True,
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def completed_run_dirs(results_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in results_dir.iterdir()
        if path.is_dir() and (path / "config.json").exists()
    )


def reconstruction_metrics(
    model: MNISTAutoencoder,
    data_dir: Path,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> dict[str, float | int]:
    from data_preprocessing import make_loaders

    _, loader = make_loaders(data_dir, batch_size, seed=0)
    bce_sum = l1_sum = bce_l1_sum = 0.0
    batches = samples = 0
    model.eval()
    with torch.no_grad():
        for batch_index, (images, _) in enumerate(loader):
            if batch_index >= max_batches:
                break
            images = images.to(device)
            if device.type == "cpu":
                images = images.contiguous(memory_format=torch.channels_last)
            reconstruction = model(images)
            bce = F.binary_cross_entropy(reconstruction, images)
            l1 = F.l1_loss(reconstruction, images)
            bce_sum += float(bce)
            l1_sum += float(l1)
            bce_l1_sum += float(bce + l1)
            batches += 1
            samples += int(images.shape[0])
    if batches == 0:
        raise RuntimeError("test loader produced no batches")
    return {
        "test_reconstruction_bce_l1": bce_l1_sum / batches,
        "test_bce": bce_sum / batches,
        "test_l1": l1_sum / batches,
        "test_batches": batches,
        "test_samples": samples,
    }


def feature_frechet(
    model: MNISTAutoencoder,
    evaluator,
    real_features: np.ndarray,
    latent_dim: int,
    sample_count: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float | int]:
    generator = torch.Generator().manual_seed(4242)
    feature_chunks = []
    probability_chunks = []
    model.eval()
    evaluator.eval()
    with torch.no_grad():
        for offset in range(0, sample_count, batch_size):
            size = min(batch_size, sample_count - offset)
            latent = torch.randn((size, latent_dim), generator=generator).to(device)
            images = model.decoder(latent)
            logits, features = evaluator(images, return_features=True)
            feature_chunks.append(features.cpu().numpy())
            probability_chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    generated_features = np.concatenate(feature_chunks, axis=0)
    probabilities = np.concatenate(probability_chunks, axis=0)
    distribution = probabilities.mean(axis=0)
    entropy = -float(np.sum(distribution * np.log(distribution + 1e-12)))
    score = frechet_distance(real_features, generated_features)
    return {
        "feature_frechet_64": score,
        "fid": score,
        "mean_classifier_confidence": float(probabilities.max(axis=1).mean()),
        "normalized_class_entropy": entropy / np.log(10.0),
        "predicted_classes": int(np.count_nonzero(distribution > 0.01)),
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_checkpoints(project: Path, config: dict, device_name: str) -> None:
    training = config["training"]
    evaluation = config["evaluation"]
    outputs = config["outputs"]
    scope = config["scope"]
    noise_type = scope.get("noise_type", "clean")
    if noise_type == "contamination":
        contamination = scope.get("contamination", {})
        noise_label = f"{contamination.get('dataset', 'fashion_mnist')}_{float(contamination.get('rate', 0.0)):g}"
    else:
        noise_label = "clean"
    device = torch.device("cuda" if device_name == "cuda" else "cpu")

    evaluator_args = argparse.Namespace(
        data_dir=project / "mnist",
        checkpoint=project / "mnist_fid_classifier.pt",
        no_auto_train_evaluator=False,
        classifier_epochs=5,
        classifier_seed=123,
        validation_size=0,
        split_seed=0,
    )
    evaluator = load_or_train_evaluator(evaluator_args, device)
    real_features = collect_real_features(
        evaluator,
        project / "mnist",
        int(evaluation["fid_sample_count"]),
        device,
        "test",
        0,
        0,
    )

    rows = []
    results_dir = project / outputs["results_dir"]
    for run_dir in completed_run_dirs(results_dir):
        run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        for epoch in evaluation["checkpoint_epochs"]:
            model_path = run_dir / f"model_epoch_{epoch}.pt"
            if not model_path.exists():
                continue
            png_path = run_dir / "checkpoint_visualizations" / f"reconstruction_epoch_{epoch}.png"
            if not png_path.exists():
                run(
                    [
                        sys.executable,
                        str(ROOT / "visualize_checkpoint_png.py"),
                        "--run-dir",
                        str(run_dir),
                        "--epoch",
                        str(epoch),
                        "--fashion-data-dir",
                        str(project / "contamination_data"),
                    ],
                    project,
                )

            start = time.process_time()
            model = MNISTAutoencoder(embedding_dim=int(run_config["latent_dim"])).to(device)
            if device.type == "cpu":
                model = model.to(memory_format=torch.channels_last)
            model.load_state_dict(load_state(model_path, device))
            reconstruction = reconstruction_metrics(
                model,
                project / "mnist",
                int(training["batch_size"]),
                int(training["max_test_batches"]),
                device,
            )
            quality = feature_frechet(
                model,
                evaluator,
                real_features,
                int(run_config["latent_dim"]),
                int(evaluation["fid_sample_count"]),
                int(evaluation["fid_generation_batch_size"]),
                device,
            )
            rows.append(
                {
                    "run": run_dir.name,
                    "method": run_config["method"],
                    "seed": run_config["seed"],
                    "epsilon": run_config["epsilon"],
                    "weight": run_config["weight"],
                    "noise": noise_label,
                    "reconstruction_loss": training["reconstruction_loss"],
                    "epoch": epoch,
                    "test_reconstruction_selected": reconstruction[
                        "test_reconstruction_bce_l1"
                    ],
                    **reconstruction,
                    **quality,
                    "quality_cpu_seconds": time.process_time() - start,
                    "visualization": str(png_path),
                }
            )
            print(json.dumps(rows[-1]), flush=True)

    rows.sort(key=lambda row: (row["method"], row["epoch"]))
    write_rows(project / outputs["quality_csv"], rows)
    write_rows(project / outputs["quality_json"], rows)


def main() -> None:
    args = parse_args()
    project = args.project.resolve()
    config = load_config(project)
    data_dir = project / "mnist"

    if args.prepare:
        download_mnist(data_dir)
        download_visualization_data(project / "contamination_data")
        return
    if not (data_dir / "MNIST" / "raw").exists():
        raise SystemExit(
            f"MNIST data was not found at {data_dir}. "
            "Run `python run_experiment.py --prepare` first."
        )

    device = args.device or config["training"]["device"]
    env = blas_env(int(config["training"]["blas_threads_per_run"]))
    outputs = config["outputs"]
    (project / outputs["results_dir"]).mkdir(parents=True, exist_ok=True)
    (project / outputs["logs_dir"]).mkdir(parents=True, exist_ok=True)

    if not args.skip_train:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = []
            for method in config["methods"]:
                command = train_command(project, config, method, device)
                log_path = project / outputs["logs_dir"] / f"{method}.log"
                futures.append(
                    executor.submit(run_logged, command, project, env, log_path)
                )
            for future in futures:
                future.result()

    if not args.skip_quality:
        score_checkpoints(project, config, device)

    status = {
        "config": config,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results_dir": str(project / outputs["results_dir"]),
        "quality_csv": str(project / outputs["quality_csv"]),
    }
    (project / outputs["status_json"]).write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(f"Finished. Results are in {project / outputs['results_dir']}")


if __name__ == "__main__":
    main()
