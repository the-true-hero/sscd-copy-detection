"""Paths and input inventory for the evaluation."""

import hashlib
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_CONFIG = Path(__file__).with_name("dataset.json")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff", ".tif"}
BASE_MODELS = ("original", "production_center", "historical_whitening", "linear_projection_optimized")


@dataclass(frozen=True)
class Settings:
    sources: Dict[str, Tuple[Path, Optional[int]]]
    output: Path
    pretrained: Path
    projection: Path
    baselines: Path
    review: Optional[Path]
    device: str
    workers: int
    checkpoints: Dict[str, Path]


def checkpoint_digests(settings):
    paths = {"original": settings.pretrained, **settings.checkpoints}
    digests = {}
    for label, path in paths.items():
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        digests[label] = digest.hexdigest()
    return digests


def add_config_argument(parser):
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)


def load_settings(path):
    path = path.resolve()
    data = json.loads(path.read_text())

    def resolve(relative):
        return (path.parent / relative).resolve()

    sources = {}
    for name, entry in data["sources"].items():
        if name == "all" or not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError(f"Invalid source label: {name!r}")
        sources[name] = (resolve(entry["path"]), entry.get("expected_bytes"))
    if not sources:
        raise ValueError("Supply at least one image directory or TAR archive")
    checkpoints = {}
    for name, checkpoint in data.get("checkpoints", {}).items():
        if name in BASE_MODELS or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid checkpoint label: {name!r}")
        checkpoints[name] = resolve(checkpoint)
    return Settings(
        sources=sources,
        output=resolve(data["output"]),
        pretrained=resolve(data["pretrained"]),
        projection=resolve(data.get("projection", "assets/projection.pt")),
        baselines=resolve(data.get("baselines", "assets/baselines.npz")),
        review=resolve(data["review"]) if data.get("review") else None,
        device=data.get("device", "cuda"),
        workers=int(data.get("workers", 6)),
        checkpoints=checkpoints,
    )


def inventory(path, expected_bytes):
    if path.is_dir():
        return [
            (p.relative_to(path).as_posix(), 0, p.stat().st_size)
            for p in sorted(path.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise ValueError(f"Archive byte count mismatch: {path}")
    with tarfile.open(path, "r:") as archive:
        entries = [(m.name, m.offset_data, m.size) for m in archive if m.isfile()]
    if len(entries) != len({row[0] for row in entries}):
        raise ValueError(f"Duplicate member paths in {path}")
    return entries
