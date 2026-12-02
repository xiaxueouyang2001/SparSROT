from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)

COCO_CLASSES = (
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
    "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


@dataclass(frozen=True)
class DatasetRecord:
    image_name: str
    labels: tuple[int, ...]


def class_names(dataset: str) -> tuple[str, ...]:
    if dataset == "voc2007":
        return VOC_CLASSES
    if dataset == "coco2014":
        return COCO_CLASSES
    raise ValueError(f"unsupported dataset: {dataset}")


def read_split(path: Path) -> list[DatasetRecord]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if fields:
            name = fields[0] if fields[0].lower().endswith(".jpg") else fields[0] + ".jpg"
            records.append(DatasetRecord(name, tuple(map(int, fields[1:]))))
    if not records:
        raise ValueError(f"empty dataset split: {path}")
    return records


def label_matrix(records: list[DatasetRecord], classes: int) -> np.ndarray:
    labels = np.zeros((len(records), classes), dtype=np.int8)
    for row, record in enumerate(records):
        valid = [label for label in record.labels if 0 <= label < classes]
        labels[row, valid] = 1
    return labels


def load_feature_cache(root: Path, dataset: str):
    dataset_root = root / dataset
    metadata = json.loads((dataset_root / "metadata.json").read_text(encoding="utf-8"))
    prompts = np.load(dataset_root / "prompt_features.npy")
    globals_ = np.load(dataset_root / "global_features.npy", mmap_mode="r")
    labels = np.load(dataset_root / "labels.npy", mmap_mode="r")
    patch_dir = dataset_root / "patches"
    return metadata, prompts, globals_, labels, patch_dir


def load_category_pool(
    manifest_path: Path,
    caption_file: Path,
    patch_cache: Path,
    *,
    class_name: str,
    caption_kind: str,
    captions: int,
    images: int,
) -> tuple[np.ndarray, np.ndarray]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_ids = manifest["image_selection"][class_name]["nested_image_ids"][str(images)]
    relaxed = np.concatenate(
        [np.load(patch_cache / "patches" / f"{int(image_id):012d}.npy") for image_id in image_ids],
        axis=0,
    )
    with np.load(caption_file) as archive:
        hard = archive[f"{caption_kind}__{class_name}__{captions}"]
    return normalize(hard), normalize(relaxed)


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(
        values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)
    )
