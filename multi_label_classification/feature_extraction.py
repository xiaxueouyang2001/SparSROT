from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from data_preprocessing import class_names, label_matrix, normalize, read_split


CURATED8 = (
    "a photo of a {}.",
    "a photo of the {}.",
    "there is a {} in the scene.",
    "there is the {} in the scene.",
    "this is a {} in the scene.",
    "this is the {} in the scene.",
    "a photo of one {}.",
    "a good photo of a {}.",
)


def _transform(height: int, width: int):
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    from torchvision.transforms import InterpolationMode

    return Compose(
        [
            Resize((height, width), interpolation=InterpolationMode.BICUBIC),
            lambda image: image.convert("RGB"),
            ToTensor(),
            Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def _device(name: str):
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def extract_dataset_features(
    *,
    dataset: str,
    images: Path,
    split: Path,
    checkpoint: Path,
    output_root: Path,
    device: str = "auto",
) -> None:
    """Create the exact frozen prompt/global/patch cache used by the experiments."""

    import torch
    import tagclip as clip

    device = _device(device)
    records = read_split(split)
    names = class_names(dataset)
    model, global_preprocess = clip.load(str(checkpoint), device=device)
    model.eval()

    with torch.no_grad():
        prompt_groups = []
        for name in names:
            tokens = clip.tokenize([template.format(name) for template in CURATED8]).to(device)
            prompt_groups.append(normalize(model.encode_text(tokens).float().cpu().numpy()))
        prompts = np.stack(prompt_groups)

    dataset_root = output_root / dataset
    patch_root = dataset_root / "patches"
    patch_root.mkdir(parents=True, exist_ok=True)
    globals_ = np.empty((len(records), prompts.shape[-1]), dtype=np.float32)
    for index, record in enumerate(records):
        image = Image.open(images / record.image_name).convert("RGB")
        global_tensor = global_preprocess(image).unsqueeze(0).to(device)
        width, height = image.size
        height = int(np.ceil(height / 16) * 16)
        width = int(np.ceil(width / 16) * 16)
        tensor = _transform(height, width)(image).unsqueeze(0).to(device)
        with torch.no_grad():
            tokens, _ = model.encode_image_tagclip(
                tensor, tensor.shape[-2], tensor.shape[-1], attn_mask=1
            )
            visual_output = model.encode_image(global_tensor)
            image_tokens = visual_output[0] if isinstance(visual_output, tuple) else visual_output
        features = normalize(tokens.squeeze(0).float().cpu().numpy())
        globals_[index] = normalize(
            image_tokens[:, 0, :].float().cpu().numpy()
        )[0]
        np.save(patch_root / f"{index:08d}.npy", features[1:].astype(np.float32))

    np.save(dataset_root / "prompt_features.npy", prompts.astype(np.float32))
    np.save(dataset_root / "global_features.npy", globals_)
    np.save(dataset_root / "labels.npy", label_matrix(records, len(names)))
    (dataset_root / "metadata.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "images": len(records),
                "classes": len(names),
                "prompts_per_class": len(CURATED8),
                "checkpoint": str(checkpoint),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
