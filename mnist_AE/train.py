"""Unified MNIST trainer for the SparSROT-AE small application."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ae.models import MNISTAutoencoder
from data_preprocessing import (
    make_loaders,
    make_validation_loaders,
)
from transport import debiased_regularizer


METHODS = (
    "balanced_ot_ae",
    "dense_srot_ae",
    "sparsrot_ae",
)
SROT_METHODS = {"dense_srot_ae", "sparsrot_ae"}
IMPLEMENTATION_VERSION = "streamlined_v4"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--data-dir", type=Path, default=root / "mnist")
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--latent-dim", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--reconstruction-loss",
        choices=("bce_l1",),
        default="bce_l1",
        help="pixel reconstruction objective",
    )
    parser.add_argument("--weight", type=float, default=0.05)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--srot-lambda", type=float, default=1.0)
    parser.add_argument(
        "--sparse-density",
        type=float,
        default=8.0,
        help=(
            "SparSROT budget multiplier c in "
            "s = c * 1e-3 * n * log(n)^4; not a dense fraction."
        ),
    )
    parser.add_argument(
        "--regularizer-mode",
        choices=("debiased",),
        default="debiased",
    )
    parser.add_argument(
        "--contamination-dataset",
        choices=("none", "fashion_mnist", "kmnist"),
        default="none",
        help="replace a fixed fraction of training MNIST with real OOD images",
    )
    parser.add_argument("--contamination-rate", type=float, default=0.0)
    parser.add_argument("--contamination-data-dir", type=Path)
    parser.add_argument(
        "--download-contamination",
        action="store_true",
        help="allow torchvision to download the selected contamination dataset",
    )
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-test-batches", type=int, default=20)
    parser.add_argument("--max-transport-iter", type=int, default=20_000)
    parser.add_argument("--transport-stop-thr", type=float, default=1e-8)
    parser.add_argument("--transport-damping", type=float, default=1.0)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="also save model/checkpoint snapshots every N epochs; 0 disables snapshots",
    )
    parser.add_argument("--validation-size", type=int, default=0)
    parser.add_argument("--lam-train-size", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=2023)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help=(
            "Resume from a checkpoint.pt saved by this script. "
            "--epochs is interpreted as the target total epoch count."
        ),
    )
    parser.add_argument(
        "--evaluation-split", choices=("test", "validation"), default="test"
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but this environment has CPU-only PyTorch")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rng_state() -> dict[str, object]:
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: MNISTAutoencoder,
    optimizer: torch.optim.Optimizer,
    config: dict[str, object],
    epoch_records: list[dict[str, object]],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": rng_state(),
            "config": config,
            "epoch_records": epoch_records,
        },
        path,
    )


def image_batch_to_device(
    images: torch.Tensor,
    device: torch.device,
    channels_last: bool,
) -> torch.Tensor:
    images = images.to(device)
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images


def evaluate_reconstruction(
    model: MNISTAutoencoder,
    loader,
    device: torch.device,
    max_batches: int | None,
    channels_last: bool = False,
    loss_mode: str = "bce_l1",
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch_index, (clean, _) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            clean = image_batch_to_device(clean, device, channels_last)
            reconstruction = model(clean)
            loss = reconstruction_loss_value(reconstruction, clean, loss_mode)
            total += float(loss)
            count += 1
    if count == 0:
        raise RuntimeError("test loader produced no batches")
    return total / count


def reconstruction_loss_value(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == "bce_l1":
        return F.binary_cross_entropy(reconstruction, target) + F.l1_loss(
            reconstruction, target
        )
    raise ValueError(f"unknown reconstruction loss: {mode}")


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 1:
        raise ValueError("epochs must be positive and batch size must exceed one")
    if args.epsilon <= 0 or args.srot_lambda <= 0:
        raise ValueError("epsilon and srot_lambda must be positive")
    if args.max_transport_iter <= 0:
        raise ValueError("max_transport_iter must be positive")
    if args.checkpoint_every < 0:
        raise ValueError("checkpoint_every must be non-negative")
    if not 0.0 < args.transport_damping <= 1.0:
        raise ValueError("transport_damping must be in (0, 1]")
    if not 0.0 <= args.contamination_rate <= 1.0:
        raise ValueError("contamination_rate must be in [0, 1]")
    if args.contamination_dataset == "none" and args.contamination_rate > 0:
        raise ValueError("positive contamination_rate requires a contamination dataset")
    if args.contamination_dataset != "none" and args.contamination_rate == 0:
        raise ValueError("a contamination dataset requires positive contamination_rate")
    if args.evaluation_split == "validation" and args.validation_size <= 0:
        raise ValueError("validation evaluation requires a positive validation size")
    if args.lam_train_size < 0:
        raise ValueError("lambda sweep train size cannot be negative")
    if args.lam_train_size > 0 and args.validation_size <= 0:
        raise ValueError("lambda sweep train size requires a validation split")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    use_channels_last = device.type == "cpu"

    train_scope = "full" if args.max_train_batches is None else f"mtb{args.max_train_batches}"
    test_scope = "full" if args.max_test_batches is None else f"vtb{args.max_test_batches}"
    transport_tag = (
        f"_eps{args.epsilon:g}_w{args.weight:g}"
        f"_mi{args.max_transport_iter}_thr{args.transport_stop_thr:g}"
        f"_reg{args.regularizer_mode}"
    )
    if args.method in SROT_METHODS:
        transport_tag += f"_lam{args.srot_lambda:g}_damp{args.transport_damping:g}"
    if args.method == "sparsrot_ae":
        transport_tag += f"_density{args.sparse_density:g}"
    if args.contamination_rate > 0:
        transport_tag += (
            f"_contam{args.contamination_dataset}{args.contamination_rate:g}"
        )
    if args.reconstruction_loss != "bce_l1":
        transport_tag += f"_rec{args.reconstruction_loss}"
    if args.validation_size > 0:
        transport_tag += (
            f"_val{args.validation_size}_split{args.split_seed}"
            f"_eval{args.evaluation_split}"
        )
    if args.lam_train_size > 0:
        transport_tag += f"_trainsub{args.lam_train_size}"
    run_name = (
        f"{args.method}_seed{args.seed}_"
        f"b{args.batch_size}_e{args.epochs}_{train_scope}_{test_scope}{transport_tag}"
    )
    run_dir = args.resume_from.parent if args.resume_from is not None else args.results_dir / run_name
    run_name = run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["implementation_version"] = IMPLEMENTATION_VERSION
    config["data_dir"] = str(args.data_dir.resolve())
    config["results_dir"] = str(args.results_dir.resolve())
    config["contamination_data_dir"] = (
        None
        if args.contamination_data_dir is None
        else str(args.contamination_data_dir.resolve())
    )
    config["resume_from"] = (
        None if args.resume_from is None else str(args.resume_from.resolve())
    )
    config["device_resolved"] = str(device)
    config["memory_format"] = "channels_last" if use_channels_last else "contiguous"
    config["reconstruction_loss"] = args.reconstruction_loss
    config["tau_derived"] = (
        args.srot_lambda / args.epsilon
        if args.method in SROT_METHODS
        else None
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

#划分训练集、验证集、测试集
    if args.validation_size > 0:
        train_loader, validation_loader, test_loader = make_validation_loaders(
            args.data_dir,
            args.batch_size,
            loader_seed=args.seed,
            validation_size=args.validation_size,
            training_size=args.lam_train_size or None,
            split_seed=args.split_seed,
            contamination_dataset=args.contamination_dataset,
            contamination_rate=args.contamination_rate,
            contamination_data_dir=args.contamination_data_dir,
            download_contamination=args.download_contamination,
        )
        evaluation_loader = (
            validation_loader if args.evaluation_split == "validation" else test_loader
        )
    else:
        train_loader, test_loader = make_loaders(
            args.data_dir,
            args.batch_size,
            args.seed,
            contamination_dataset=args.contamination_dataset,
            contamination_rate=args.contamination_rate,
            contamination_data_dir=args.contamination_data_dir,
            download_contamination=args.download_contamination,
        )
        evaluation_loader = test_loader
    model = MNISTAutoencoder(embedding_dim=args.latent_dim).to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    epoch_records: list[dict[str, object]] = []
    start_epoch = 0
    if args.resume_from is not None:
        checkpoint = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        restore_rng_state(checkpoint["rng_state"])
        start_epoch = int(checkpoint["epoch"])
        epoch_records = list(checkpoint.get("epoch_records", []))
        if args.epochs <= start_epoch:
            raise ValueError(
                f"resume checkpoint is already at epoch {start_epoch}; "
                f"set --epochs greater than {start_epoch}"
            )
    total_start = time.process_time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        synchronize(device)
        epoch_start = time.process_time()
        loss_sum = rec_sum = reg_sum = transport_time = 0.0
        batches = 0
        convergence_count = 0
        densities: list[float] = []
        iteration_counts: list[int] = []

        for batch_index, (clean_cpu, labels_cpu) in enumerate(train_loader):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            clean = image_batch_to_device(clean_cpu, device, use_channels_last)
            corrupt_mask = labels_cpu.lt(0).to(device)

            optimizer.zero_grad(set_to_none=True)
            encoded = model.encoder(clean)
            reconstruction = model.decoder(encoded)
            reconstruction_loss = reconstruction_loss_value(
                reconstruction, clean, args.reconstruction_loss
            )

            posterior = encoded
            regularizer_mask = corrupt_mask
            prior_generator = torch.Generator().manual_seed(
                args.seed + 10_000_000 + epoch * 100_000 + batch_index
            )
            prior = torch.randn(
                posterior.shape,
                generator=prior_generator,
                dtype=posterior.dtype,
            ).to(device)
            synchronize(device)
            transport_start = time.process_time()
            reg_loss, diagnostics = debiased_regularizer(
                prior,
                posterior,
                method=args.method,
                epsilon=args.epsilon,
                srot_lambda=args.srot_lambda,
                sparse_density=args.sparse_density,
                seed=args.seed + epoch * 100_000 + batch_index,
                corrupt_mask=regularizer_mask,
                max_iter=args.max_transport_iter,
                stop_thr=args.transport_stop_thr,
                damping=args.transport_damping,
            )
            synchronize(device)
            transport_time += time.process_time() - transport_start

            loss = reconstruction_loss + args.weight * reg_loss
            loss.backward()
            optimizer.step()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch + 1}, batch {batch_index}")

            loss_sum += float(loss.detach())
            rec_sum += float(reconstruction_loss.detach())
            reg_sum += float(reg_loss.detach())
            batches += 1
            if diagnostics is not None:
                convergence_count += int(diagnostics.converged)
                densities.append(diagnostics.density)
                iteration_counts.append(diagnostics.iterations)

        synchronize(device)
        epoch_seconds = time.process_time() - epoch_start
        if batches == 0:
            raise RuntimeError("training loader produced no batches")
        # Validation/test reconstruction is a selection/reporting metric, not
        # part of training.  Evaluate it once on the final epoch.  FID remains
        # a separate post-training step using model.pt.
        evaluation_reconstruction = None
        evaluation_seconds = 0.0
        if epoch + 1 == args.epochs:
            synchronize(device)
            evaluation_start = time.process_time()
            evaluation_reconstruction = evaluate_reconstruction(
                model,
                evaluation_loader,
                device,
                args.max_test_batches,
                use_channels_last,
                args.reconstruction_loss,
            )
            synchronize(device)
            evaluation_seconds = time.process_time() - evaluation_start

        record: dict[str, object] = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / batches,
            "train_reconstruction": rec_sum / batches,
            "train_regularizer": reg_sum / batches,
            "evaluation_split": args.evaluation_split,
            "evaluation_clean_reconstruction": evaluation_reconstruction,
            f"{args.evaluation_split}_clean_reconstruction": evaluation_reconstruction,
            "epoch_seconds": epoch_seconds,
            "transport_seconds": transport_time,
            "evaluation_seconds": evaluation_seconds,
            "batches": batches,
            "transport_convergence_rate": (
                convergence_count / batches
            ),
            "mean_density": float(np.mean(densities)) if densities else None,
            "mean_transport_iterations": (
                float(np.mean(iteration_counts)) if iteration_counts else None
            ),
        }
        epoch_records.append(record)
        # Overwriting an existing run must not append new epochs to stale logs.
        mode = "w" if epoch == 0 and start_epoch == 0 else "a"
        with (run_dir / "metrics.jsonl").open(mode, encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)
        save_checkpoint(
            run_dir / "checkpoint.pt",
            epoch=epoch + 1,
            model=model,
            optimizer=optimizer,
            config=config,
            epoch_records=epoch_records,
        )
        if args.checkpoint_every and (epoch + 1) % args.checkpoint_every == 0:
            torch.save(model.state_dict(), run_dir / f"model_epoch_{epoch + 1}.pt")
            save_checkpoint(
                run_dir / f"checkpoint_epoch_{epoch + 1}.pt",
                epoch=epoch + 1,
                model=model,
                optimizer=optimizer,
                config=config,
                epoch_records=epoch_records,
            )

    torch.save(model.state_dict(), run_dir / "model.pt")
    save_checkpoint(
        run_dir / "checkpoint.pt",
        epoch=args.epochs,
        model=model,
        optimizer=optimizer,
        config=config,
        epoch_records=epoch_records,
    )
    summary = {
        "run": run_name,
        "config": config,
        "final": epoch_records[-1],
        "timing": {
            "time_kind": "cpu_process_time",
            "total_cpu_seconds": time.process_time() - total_start,
            "total_epoch_seconds": float(
                sum(float(record["epoch_seconds"]) for record in epoch_records)
            ),
            "total_transport_seconds": float(
                sum(float(record["transport_seconds"]) for record in epoch_records)
            ),
            "total_evaluation_seconds": float(
                sum(float(record["evaluation_seconds"]) for record in epoch_records)
            ),
        },
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
