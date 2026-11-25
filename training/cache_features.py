import hashlib
import io
import json
import random

import torch
from paths import IMAGES, PRETRAINED, RUN, SPLITS
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from sscd.models.model import Model

SIZE = 288
NORM = T.Compose(
    [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
)
SHORT_EDGE = T.Compose([T.Resize(SIZE, antialias=True), NORM])
SEED = 50271


def edit(image, rng):
    width, height = image.size
    kind = rng.randrange(4)
    if kind in (0, 1):
        width_fraction = rng.uniform(
            0.31 if kind == 1 else 0.60, 0.76 if kind == 1 else 0.95
        )
        height_fraction = rng.uniform(0.42 if kind == 1 else 0.60, 0.91)
        w, h = (
            max(1, int(width * width_fraction)),
            max(1, int(height * height_fraction)),
        )
        x, y = rng.randint(0, width - w), rng.randint(0, height - h)
        image = image.crop((x, y, x + w, y + h))
    if rng.random() < 0.28:
        image = ImageOps.mirror(image)
    if kind == 3:
        border = max(1, min(image.size) // 9)
        image = ImageOps.expand(image, border=border, fill=(22, 28, 36))
    size = rng.randint(120, 480)
    image.thumbnail((size, size))
    with io.BytesIO() as buffer:
        image.save(buffer, "JPEG", quality=rng.randint(23, 80))
        buffer.seek(0)
        with Image.open(buffer) as changed:
            return changed.convert("RGB")


class Images(Dataset):
    def __init__(self, paths, paired):
        self.paths, self.paired = paths, paired

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        name = self.paths[index]
        try:
            raw = (IMAGES / name).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as source:
                image = ImageOps.exif_transpose(source)
                if image.mode != "RGB" or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    image = Image.alpha_composite(
                        Image.new("RGBA", rgba.size, "white"), rgba
                    ).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            return None
        clean = SHORT_EDGE(image)
        if self.paired:
            return (
                name,
                digest,
                clean,
                SHORT_EDGE(edit(image, random.Random(SEED + index))),
            )
        return name, digest, clean


def collate(rows):
    rows = [row for row in rows if row is not None]
    return list(zip(*rows)) if rows else None


def pool(model, images):
    return (
        model.embeddings[0](model.backbone(images.cuda(non_blocking=True)))
        .float()
        .cpu()
    )


def pool_grouped(model, images):
    groups = {}
    pooled = torch.empty(len(images), 2048)
    for index, image in enumerate(images):
        groups.setdefault(tuple(image.shape), []).append((index, image))
    for group in groups.values():
        for start in range(0, len(group), 8):
            tokens, batch = zip(*group[start : start + 8])
            pooled[list(tokens)] = pool(model, torch.stack(batch))
    return pooled


@torch.inference_mode()
def cache_side(model, paths, group, paired):
    for start in range(0, len(paths), 1000):
        path = RUN / f"short288-{group}-{start:05}.pt"
        if path.exists():
            continue
        selected = paths[start : start + 1000]
        loader = DataLoader(
            Images(selected, paired),
            batch_size=32,
            num_workers=6,
            pin_memory=True,
            collate_fn=collate,
        )
        out = {"names": [], "digests": [], "clean": [], "edited": []}
        for row in loader:
            if row is None:
                continue
            names, digests, *images = row
            out["names"].extend(names)
            out["digests"].extend(digests)
            out["clean"].append(pool_grouped(model, images[0]))
            if paired:
                out["edited"].append(pool_grouped(model, images[1]))
        for key in ("clean", "edited") if paired else ("clean",):
            out[key] = torch.cat(out[key])
        temporary = path.with_suffix(".partial")
        torch.save(out, temporary)
        temporary.replace(path)
        print(
            f"{group} {start + len(selected)}/{len(paths)}; chunk={len(out['names'])}",
            flush=True,
        )


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    RUN.mkdir(parents=True, exist_ok=True)
    model = Model("CV_RESNET50", 512, 3.0)
    model.load_state_dict(torch.load(PRETRAINED, map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    splits = json.loads((SPLITS / "image-splits.json").read_text())
    extra = json.loads((SPLITS / "regularization-candidates.json").read_text())
    missing = next(
        (
            name
            for name in (*splits["train"], *splits["dev"], *extra)
            if not (IMAGES / name).is_file()
        ),
        None,
    )
    if missing is not None:
        raise FileNotFoundError(IMAGES / missing)
    for role in ("train", "dev"):
        cache_side(model, splits[role], role, True)
    cache_side(model, extra, "regularize", False)


if __name__ == "__main__":
    main()
