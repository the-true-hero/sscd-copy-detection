import json
import random

import torch
from cache_features import NORM, edit, pool
from paths import IMAGES, PRETRAINED, RUN, SPLITS
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from sscd.models.model import Model

PAIRS = 900
SEED = 831872
SIZE = 224


def load(name):
    with Image.open(IMAGES / name) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGBA")
        image = Image.alpha_composite(
            Image.new("RGBA", image.size, "white"), image
        ).convert("RGB")
        return image


class Mixed(Dataset):
    def __init__(self, pairs, seed):
        self.pairs, self.seed = pairs, seed
        self.resize = T.Resize((SIZE, SIZE), antialias=True)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        a, b = self.pairs[index]
        rng = random.Random(self.seed + index)
        first, second = (self.resize(edit(load(name), rng)) for name in (a, b))
        factor = rng.betavariate(2, 2)
        if rng.random() < 0.5:
            result = Image.blend(first, second, factor)
        else:
            side = max(1, min(SIZE - 1, int(SIZE * ((1 - factor) ** 0.5))))
            x, y = rng.randint(0, SIZE - side), rng.randint(0, SIZE - side)
            result = first.copy()
            result.paste(second.crop((x, y, x + side, y + side)), (x, y))
        return NORM(result)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    selected = json.loads((SPLITS / "selected-training-images.json").read_text())
    random.Random(SEED).shuffle(selected)
    pairs = list(zip(selected[: 2 * PAIRS : 2], selected[1 : 2 * PAIRS : 2]))
    loader = DataLoader(
        Mixed(pairs, SEED), batch_size=32, num_workers=6, pin_memory=True
    )
    checkpoint = PRETRAINED
    model = Model("CV_RESNET50", 512, 3.0)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    features = []
    for batch in loader:
        features.append(pool(model, batch))
    torch.save(
        {"pairs": pairs, "features": torch.cat(features)}, RUN / "mixed-pairs.pt"
    )
    print(f"Cached {len(pairs)} pixel-space Mixup/CutMix samples", flush=True)


if __name__ == "__main__":
    main()
