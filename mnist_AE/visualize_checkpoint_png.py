"""Create PNG-only clean/OOD reconstruction grids for one AE checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision import datasets

from ae.models import MNISTAutoencoder
from torch_compat import load_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--fashion-data-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    model = MNISTAutoencoder(embedding_dim=int(config["latent_dim"]))
    model.load_state_dict(
        load_state(args.run_dir / f"model_epoch_{args.epoch}.pt", "cpu")
    )
    model.eval()

    mnist = datasets.MNIST(Path(config["data_dir"]), train=False, download=False)
    fashion = datasets.FashionMNIST(args.fashion_data_dir, train=True, download=False)
    clean = mnist.data[:10].unsqueeze(1).float().div(255.0)
    ood = fashion.data[:10].unsqueeze(1).float().div(255.0)
    with torch.no_grad():
        clean_reconstruction = model(clean)
        ood_reconstruction = model(ood)

    rows = (
        ("Clean MNIST", clean),
        ("Clean reconstruction", clean_reconstruction),
        ("FashionMNIST", ood),
        ("Fashion reconstruction", ood_reconstruction),
    )
    figure, axes = plt.subplots(4, 10, figsize=(10, 4.2))
    for row_index, (label, images) in enumerate(rows):
        for column in range(10):
            axes[row_index, column].imshow(
                images[column, 0].cpu(), cmap="gray", vmin=0, vmax=1
            )
            axes[row_index, column].axis("off")
        axes[row_index, 0].text(
            -0.15,
            0.5,
            label,
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
        )
    figure.suptitle(
        f"{config['method']} | seed={config['seed']} | "
        f"epsilon={config['epsilon']} | epoch={args.epoch}"
    )
    figure.subplots_adjust(
        left=0.19, right=0.995, top=0.9, bottom=0.02, wspace=0.03, hspace=0.08
    )
    output_dir = args.run_dir / "checkpoint_visualizations"
    output_dir.mkdir(exist_ok=True)
    figure.savefig(
        output_dir / f"reconstruction_epoch_{args.epoch}.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
