"""Data loading and controlled corruption for the MNIST AE probe."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset, default_collate
from torchvision import datasets


def _mnist_tensor_dataset(data_dir: Path, train: bool) -> TensorDataset:
    """Expose torchvision's cached uint8 tensors without a PIL round-trip."""
    source = datasets.MNIST(data_dir, train=train, download=False)
    return TensorDataset(source.data.unsqueeze(1), source.targets)


def _collate_mnist(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate first, then normalize the whole image batch in one operation."""
    images, labels = default_collate(batch)
    return images.to(dtype=torch.float32).div_(255.0), labels


class ReplacementContaminatedDataset(Dataset):
    """Replace a fixed subset with real images from another 28x28 dataset."""

    def __init__(
        self,
        clean_dataset: Dataset,
        contaminant_dataset: TensorDataset,
        rate: float,
        seed: int,
    ) -> None:
        if not 0.0 <= rate <= 1.0:
            raise ValueError("dataset contamination rate must be in [0, 1]")
        self.clean_dataset = clean_dataset
        self.contaminant_dataset = contaminant_dataset
        count = int(round(rate * len(clean_dataset)))
        generator = torch.Generator().manual_seed(seed)
        clean_indices = torch.randperm(len(clean_dataset), generator=generator)[:count]
        contaminant_indices = torch.randint(
            len(contaminant_dataset), (count,), generator=generator
        )
        self.replacements = dict(
            zip(clean_indices.tolist(), contaminant_indices.tolist())
        )

    def __len__(self) -> int:
        return len(self.clean_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        contaminant_index = self.replacements.get(index)
        if contaminant_index is None:
            return self.clean_dataset[index]
        image, _ = self.contaminant_dataset[contaminant_index]
        return image, torch.tensor(-1, dtype=torch.long)


def _real_contaminant_dataset(
    data_dir: Path,
    name: str,
    download: bool,
) -> TensorDataset:
    dataset_types = {
        "fashion_mnist": datasets.FashionMNIST,
        "kmnist": datasets.KMNIST,
    }
    try:
        dataset_type = dataset_types[name]
    except KeyError as error:
        raise ValueError(f"unsupported contamination dataset: {name}") from error
    source = dataset_type(data_dir, train=True, download=download)
    return TensorDataset(source.data.unsqueeze(1), source.targets)


def _with_real_contamination(
    clean_dataset: Dataset,
    data_dir: Path,
    name: str,
    rate: float,
    seed: int,
    download: bool,
) -> Dataset:
    if name == "none" or rate == 0.0:
        return clean_dataset
    contaminant = _real_contaminant_dataset(data_dir, name, download)
    return ReplacementContaminatedDataset(clean_dataset, contaminant, rate, seed)


def make_loaders(
    data_dir: Path,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
    contamination_dataset: str = "none",
    contamination_rate: float = 0.0,
    contamination_data_dir: Path | None = None,
    download_contamination: bool = False,
) -> tuple[DataLoader, DataLoader]:
    train_set = _mnist_tensor_dataset(data_dir, train=True)
    train_set = _with_real_contamination(
        train_set,
        contamination_data_dir or data_dir,
        contamination_dataset,
        contamination_rate,
        seed,
        download_contamination,
    )
    test_set = _mnist_tensor_dataset(data_dir, train=False)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        drop_last=True,
        collate_fn=_collate_mnist,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=_collate_mnist,
    )
    return train_loader, test_loader


def split_train_validation_indices(
    dataset_size: int,
    validation_size: int,
    split_seed: int,
    training_size: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return deterministic, disjoint train and validation indices."""

    if validation_size <= 0 or validation_size >= dataset_size:
        raise ValueError("validation size must be between zero and dataset size")
    available_training = dataset_size - validation_size
    if training_size is not None and not 0 < training_size <= available_training:
        raise ValueError("training size must fit outside the validation subset")
    generator = torch.Generator().manual_seed(split_seed)
    permutation = torch.randperm(dataset_size, generator=generator).tolist()
    validation_indices = permutation[:validation_size]
    train_indices = permutation[validation_size:]
    if training_size is not None:
        train_indices = train_indices[:training_size]
    return train_indices, validation_indices


def make_validation_loaders(
    data_dir: Path,
    batch_size: int,
    loader_seed: int,
    validation_size: int = 10_000,
    training_size: int | None = None,
    split_seed: int = 2023,
    num_workers: int = 0,
    contamination_dataset: str = "none",
    contamination_rate: float = 0.0,
    contamination_data_dir: Path | None = None,
    download_contamination: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build a fixed train/validation split and untouched official test loader."""

    full_train = _mnist_tensor_dataset(data_dir, train=True)
    test_set = _mnist_tensor_dataset(data_dir, train=False)
    train_indices, validation_indices = split_train_validation_indices(
        len(full_train), validation_size, split_seed, training_size
    )
    train_set = Subset(full_train, train_indices)
    train_set = _with_real_contamination(
        train_set,
        contamination_data_dir or data_dir,
        contamination_dataset,
        contamination_rate,
        loader_seed,
        download_contamination,
    )
    validation_set = Subset(full_train, validation_indices)
    loader_generator = torch.Generator().manual_seed(loader_seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=loader_generator,
        drop_last=True,
        collate_fn=_collate_mnist,
    )
    validation_loader = DataLoader(
        validation_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=_collate_mnist,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=_collate_mnist,
    )
    return train_loader, validation_loader, test_loader
