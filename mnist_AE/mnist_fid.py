"""Evaluate MNIST AE generations with the delivery Feature-Fréchet-64 metric.

This replaces ImageNet Inception-FID with the SparSINK/delivery evaluator:
a frozen MNIST classifier provides 64-dimensional features, and the Fréchet
distance is computed between clean MNIST images and prior-generated AE samples.
For compatibility with older scripts, the CSV also exposes ``fid`` as an alias
of ``feature_frechet_64``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torch import nn

from ae.models import MNISTAutoencoder
from data_preprocessing import make_loaders, make_validation_loaders
from torch_compat import load_state


class MNISTClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.projection(self.features(x))
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    mu_x, mu_y = x.mean(axis=0), y.mean(axis=0)
    cov_x, cov_y = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    cov_mean = linalg.sqrtm(cov_x @ cov_y)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real
    if not np.isfinite(cov_mean).all():
        offset = np.eye(cov_x.shape[0]) * 1e-6
        cov_mean = linalg.sqrtm((cov_x + offset) @ (cov_y + offset)).real
    difference = mu_x - mu_y
    return float(
        difference @ difference
        + np.trace(cov_x)
        + np.trace(cov_y)
        - 2.0 * np.trace(cov_mean)
    )


def train_classifier(
    data_dir: Path,
    checkpoint: Path,
    epochs: int,
    seed: int,
    device: torch.device,
    validation_size: int,
    split_seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if validation_size > 0:
        train_loader, eval_loader, _ = make_validation_loaders(
            data_dir,
            256,
            loader_seed=seed,
            validation_size=validation_size,
            split_seed=split_seed,
        )
        eval_split = "validation"
    else:
        train_loader, eval_loader = make_loaders(data_dir, 256, seed)
        eval_split = "test"

    model = MNISTClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        model.train()
        correct = total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(dim=1) == labels).sum())
            total += labels.numel()
        print(f"classifier epoch {epoch + 1}: train_accuracy={correct / total:.6f}", flush=True)

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in eval_loader:
            logits = model(images.to(device))
            correct += int((logits.argmax(dim=1).cpu() == labels).sum())
            total += labels.numel()
    accuracy = correct / total
    if accuracy < 0.98:
        raise RuntimeError(f"classifier accuracy {accuracy:.4f} is below 0.98")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "evaluation_accuracy": accuracy,
            "evaluation_split": eval_split,
            "validation_size": validation_size,
            "split_seed": split_seed,
            "seed": seed,
        },
        checkpoint,
    )
    print(f"saved {checkpoint}; {eval_split}_accuracy={accuracy:.6f}", flush=True)


def load_or_train_evaluator(args: argparse.Namespace, device: torch.device) -> MNISTClassifier:
    if not args.checkpoint.exists():
        if args.no_auto_train_evaluator:
            raise FileNotFoundError(f"missing evaluator checkpoint: {args.checkpoint}")
        train_classifier(
            args.data_dir,
            args.checkpoint,
            args.classifier_epochs,
            args.classifier_seed,
            device,
            args.validation_size,
            args.split_seed,
        )
    payload = load_state(args.checkpoint, device)
    model = MNISTClassifier().to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def collect_real_features(
    model: MNISTClassifier,
    data_dir: Path,
    sample_count: int,
    device: torch.device,
    real_split: str,
    validation_size: int,
    split_seed: int,
) -> np.ndarray:
    if real_split == "validation":
        _, loader, _ = make_validation_loaders(
            data_dir,
            500,
            loader_seed=0,
            validation_size=validation_size,
            split_seed=split_seed,
        )
    elif real_split == "test":
        _, loader = make_loaders(data_dir, 500, seed=0)
    else:
        raise ValueError("real split must be validation or test")

    chunks: list[np.ndarray] = []
    remaining = sample_count
    with torch.no_grad():
        for images, _ in loader:
            if remaining <= 0:
                break
            images = images[:remaining].to(device)
            _, features = model(images, return_features=True)
            chunks.append(features.cpu().numpy())
            remaining -= images.shape[0]
    if not chunks:
        raise RuntimeError("real image loader produced no samples")
    return np.concatenate(chunks, axis=0)


def score_run(
    run_dir: Path,
    evaluator: MNISTClassifier,
    real_features: np.ndarray,
    sample_count: int,
    generation_batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    start = time.perf_counter()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    config = summary["config"]
    ae = MNISTAutoencoder(embedding_dim=int(config["latent_dim"])).to(device)
    ae.load_state_dict(load_state(run_dir / "model.pt", device))
    ae.eval()

    generator = torch.Generator().manual_seed(4242)
    feature_chunks: list[np.ndarray] = []
    probability_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for offset in range(0, sample_count, generation_batch_size):
            size = min(generation_batch_size, sample_count - offset)
            latent = torch.randn(
                (size, int(config["latent_dim"])),
                generator=generator,
                dtype=next(ae.parameters()).dtype,
            ).to(device)
            images = ae.decoder(latent)
            logits, features = evaluator(images, return_features=True)
            feature_chunks.append(features.cpu().numpy())
            probability_chunks.append(torch.softmax(logits, dim=1).cpu().numpy())

    generated_features = np.concatenate(feature_chunks, axis=0)
    probabilities = np.concatenate(probability_chunks, axis=0)
    predicted_distribution = probabilities.mean(axis=0)
    entropy = -float(np.sum(predicted_distribution * np.log(predicted_distribution + 1e-12)))
    feature_frechet = frechet_distance(real_features, generated_features)
    elapsed = time.perf_counter() - start
    return {
        "run": summary["run"],
        "method": config["method"],
        "noise_rate": config.get("noise_rate"),
        "seed": config["seed"],
        "feature_frechet_64": feature_frechet,
        "fid": feature_frechet,
        "mean_classifier_confidence": float(probabilities.max(axis=1).mean()),
        "normalized_class_entropy": entropy / math.log(10.0),
        "predicted_classes": int(np.count_nonzero(predicted_distribution > 0.01)),
        "quality_evaluation_seconds": elapsed,
        "fid_evaluation_seconds": elapsed,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "evaluate"), default="evaluate")
    parser.add_argument("--data-dir", type=Path, default=root / "mnist")
    parser.add_argument("--checkpoint", type=Path, default=root / "evaluator" / "mnist_classifier.pt")
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--classifier-epochs", type=int, default=3)
    parser.add_argument("--classifier-seed", type=int, default=731)
    parser.add_argument("--epochs", type=int, default=None, help="deprecated alias for --classifier-epochs")
    parser.add_argument("--sample-count", type=int, default=5000)
    parser.add_argument("--run-pattern", default="*_e10_mtb20_vtb10*")
    parser.add_argument("--real-split", choices=("test", "validation"), default="test")
    parser.add_argument("--validation-size", type=int, default=10_000)
    parser.add_argument("--split-seed", type=int, default=2023)
    parser.add_argument("--generation-batch-size", type=int, default=500)
    parser.add_argument("--fid-batch-size", type=int, default=50, help="accepted for CLI compatibility; unused")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-auto-train-evaluator", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None:
        args.classifier_epochs = args.epochs
    if args.sample_count <= 1:
        raise ValueError("sample-count must exceed one")

    device = choose_device(args.device)
    if args.mode == "train":
        train_classifier(
            args.data_dir,
            args.checkpoint,
            args.classifier_epochs,
            args.classifier_seed,
            device,
            args.validation_size,
            args.split_seed,
        )
        return

    evaluator = load_or_train_evaluator(args, device)
    real_features = collect_real_features(
        evaluator,
        args.data_dir,
        args.sample_count,
        device,
        args.real_split,
        args.validation_size,
        args.split_seed,
    )

    rows = []
    for run_dir in sorted(args.results_dir.glob(args.run_pattern)):
        if (run_dir / "summary.json").exists() and (run_dir / "model.pt").exists():
            rows.append(
                score_run(
                    run_dir,
                    evaluator,
                    real_features,
                    args.sample_count,
                    args.generation_batch_size,
                    device,
                )
            )
            print(json.dumps(rows[-1]), flush=True)
    if not rows:
        raise RuntimeError("no matching completed runs")

    output = args.output or (args.results_dir / "generation_quality.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
