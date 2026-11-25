"""Extract frozen SSCD features for original images and all matrix cells."""

import argparse
import hashlib
import io
import json
import math
import os

import PIL
import torch
from config import add_config_argument, checkpoint_digests, inventory, load_settings
from matrix import CELLS, LONG_EDGE, SEED, VERSION, variants
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Resize
from torchvision.transforms.functional import pil_to_tensor

from sscd.models.model import Model

CHUNK = 96
RESIZE = Resize(288)


class Rows(Dataset):
    def __init__(self, path, rows):
        self.path, self.rows = path, rows
        self.fd = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        name, offset, size = self.rows[i]
        if self.path.is_dir():
            raw = (self.path / name).read_bytes()
        else:
            if self.fd is None:
                self.fd = os.open(self.path, os.O_RDONLY)
            raw = os.pread(self.fd, size, offset)
        if len(raw) != size:
            raise OSError(f"Short archive read {self.path}/{name}")
        digest = hashlib.sha256(raw).hexdigest()
        try:
            with Image.open(io.BytesIO(raw)) as source:
                image = ImageOps.exif_transpose(source)
                if image.mode != "RGB" or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    image = Image.alpha_composite(
                        Image.new("RGBA", rgba.size, "white"), rgba
                    ).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            return {
                "name": name,
                "sha256": digest,
                "error": f"{type(error).__name__}: {error}",
            }, None
        sequence = variants(image, digest)
        params = next(sequence)
        images = [pil_to_tensor(RESIZE(image)) for image in sequence]
        sizes = [tuple(image.shape) for image in images]
        packed = torch.cat([image.reshape(-1) for image in images])
        return {"name": name, "sha256": digest, "parameters": params}, (sizes, packed)


def identity(batch):
    return batch


def pool(models, images, mean, std, device):
    groups = {}
    for index, image in enumerate(images):
        groups.setdefault(tuple(image.shape), []).append((index, image))
    result = {
        name: torch.empty(
            (len(images), 2048 if name == "original" else 512), device=device
        )
        for name in models
    }
    for group in groups.values():
        for start in range(0, len(group), 16):
            indices, data = zip(*group[start : start + 16])
            batch = torch.stack(data).to(
                device=device, dtype=torch.float32, memory_format=torch.channels_last
            )
            batch = batch.div_(255).sub_(mean).div_(std)
            for name, model in models.items():
                value = model.backbone(batch)
                output = (
                    model.embeddings[0](value)
                    if name == "original"
                    else model.embeddings(value)
                )
                result[name][list(indices)] = output
    return {name: value.cpu() for name, value in result.items()}


@torch.inference_mode()
def generate(settings, shard):
    torch.set_num_threads(2)
    destination = settings.output
    destination.mkdir(parents=True, exist_ok=True)
    device = settings.device
    path, expected_size = settings.sources[shard]
    rows = inventory(path, expected_size)
    print(f"{shard}: {len(rows)} archive members × {len(CELLS)} cells", flush=True)
    digests = checkpoint_digests(settings)
    models = {}
    for name, checkpoint in {
        "original": settings.pretrained,
        **settings.checkpoints,
    }.items():
        model = Model("CV_RESNET50", 512, 3.0)
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        models[name] = model.to(device=device, memory_format=torch.channels_last).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    completed = []
    for start in range(0, len(rows), CHUNK):
        target = destination / f"{shard}-{start:05}.pt"
        completed.append(target.name)
        if target.exists():
            chunk = torch.load(target, map_location="cpu", weights_only=True)
            if chunk.get("checkpoint_sha256") != digests:
                raise ValueError(f"Checkpoint mismatch for cached chunk {target}")
            continue
        selected = rows[start : start + CHUNK]
        cached = DataLoader(
            Rows(path, selected),
            batch_size=4,
            num_workers=settings.workers,
            collate_fn=identity,
            prefetch_factor=1 if settings.workers else None,
        )
        records, errors = [], []
        features = {name: [] for name in models}
        for batch in cached:
            flat = []
            for record, images in batch:
                if images is None:
                    errors.append(record)
                else:
                    sizes, packed = images
                    assert len(sizes) == len(CELLS)
                    records.append(record)
                    flat.extend(
                        data.view(size)
                        for data, size in zip(
                            packed.split([math.prod(size) for size in sizes]), sizes
                        )
                    )
            if flat:
                for name, vectors in pool(models, flat, mean, std, device).items():
                    features[name].append(
                        vectors.view(-1, len(CELLS), vectors.shape[1])
                    )
        assert len(records) + len(errors) == len(selected)
        matrix = {
            name: torch.cat(values)
            if values
            else torch.empty(0, len(CELLS), 2048 if name == "original" else 512)
            for name, values in features.items()
        }
        temporary = target.with_suffix(".partial")
        torch.save(
            {
                "features": matrix.pop("original"),
                "embeddings": matrix,
                "records": records,
                "errors": errors,
                "checkpoint_sha256": digests,
            },
            temporary,
        )
        temporary.replace(target)
        if start % (CHUNK * 3) == 0 or start + len(selected) == len(rows):
            print(
                f"{shard} {start + len(selected)}/{len(rows)}; {len(errors)} unreadable in last chunk",
                flush=True,
            )
    meta = {
        "archive": shard,
        "bytes": path.stat().st_size if path.is_file() else None,
        "members": len(rows),
        "pillow": PIL.__version__,
        "version": VERSION,
        "seed": SEED,
        "edit_canvas_long_edge_limit": LONG_EDGE,
        "cells": CELLS,
        "chunks": completed,
        "checkpoint_sha256": digests,
    }
    ready = destination / f"{shard}-inventory.json"
    ready.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--source", help="Generate one configured source")
    args = parser.parse_args()
    settings = load_settings(args.config)
    for source in (args.source,) if args.source else settings.sources:
        generate(settings, source)
