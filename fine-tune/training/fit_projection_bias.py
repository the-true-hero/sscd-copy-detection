import hashlib
import json

import torch
import torch.nn.functional as F
from cache_features import IMAGES, SHORT_EDGE, Images, collate
from cache_mixed import load
from matrix import variants
from paths import INITIAL, ROOT, RUN, SPLITS
from torch.utils.data import DataLoader, Dataset
from train_backbone import DEV_CELLS, dev_names

from sscd.models.model import Model


class DeploymentValidation(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        digest = hashlib.sha256((IMAGES / name).read_bytes()).hexdigest()
        views = variants(load(name), digest)
        next(views)
        return tuple(
            SHORT_EDGE(im) for k, im in enumerate(views) if k == 0 or k in DEV_CELLS
        )


def as_rows(rows):
    return rows


@torch.inference_mode()
def logits(images, models):
    grouped = {}
    for i, tensor in enumerate(images):
        grouped.setdefault(tuple(tensor.shape), []).append((i, tensor))
    out = {name: torch.empty(len(images), 512, device="cuda") for name in models}
    for group in grouped.values():
        for start in range(0, len(group), 16):
            ids, items = zip(*group[start : start + 16])
            x = torch.stack(items).cuda().contiguous(memory_format=torch.channels_last)
            for name, m in models.items():
                y = m.embeddings[0](m.backbone(x))
                out[name][list(ids)] = m.embeddings[1](y)
    return out


def dev_metrics(raw, delta):
    z = F.normalize(raw + delta, dim=-1)
    gallery = z[:, 0]
    n = len(gallery)
    ids = torch.arange(n, device="cuda")
    y = z[:, 1:].transpose(0, 1) @ gallery.T
    diagonal = torch.eye(n, dtype=torch.bool, device="cuda")
    paired = y[:, ids, ids]
    negative = y.masked_fill(diagonal, -torch.inf).amax(-1)
    gap = paired - negative
    aps = []
    for cell in y:
        values, matches = [], []
        for side in (0, 1):
            block = ids[side::2]
            v, j = cell[:, block].topk(10)
            values.append(v.flatten())
            matches.append((block[j] == ids[:, None]).flatten())
        values, matches = torch.cat(values), torch.cat(matches)
        hits = matches[values.argsort(descending=True)].float()
        rank = torch.arange(1, len(hits) + 1, device="cuda")
        aps.append((hits * hits.cumsum(0) / rank).sum() / n)
    centered = gallery - gallery.mean(0)
    cov = centered.T @ centered
    return dict(
        uAP=torch.stack(aps).mean().item(),
        top1=(y.argmax(-1) == ids).float().mean().item(),
        gap_p10=gap.quantile(0.1, dim=1).mean().item(),
        gap_median=gap.quantile(0.5, dim=1).mean().item(),
        random_cosine=((gallery.sum(0).square().sum() - n) / (n * (n - 1))).item(),
        effective_dimension=(cov.trace().square() / cov.square().sum()).item(),
    )


def direction_delta(raw):
    raw = raw.detach().clone()
    typical = raw.norm(dim=1).median()
    shift = torch.zeros(512, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([shift], lr=0.005, weight_decay=0)
    for step in range(180):
        opt.zero_grad(set_to_none=True)
        shifted = F.normalize(raw + shift * typical)
        loss = shifted.mean(0).square().sum() + 0.002 * shift.square().sum()
        loss.backward()
        opt.step()
        if step in (79, 139):
            opt.param_groups[0]["lr"] *= 0.35
    return shift.detach() * typical


def main():
    torch.set_num_threads(2)
    root = RUN / "backbone"
    root.mkdir(parents=True, exist_ok=True)
    candidates = {
        "all-layers-b1024": "all-layers-b1024.classy.pt",
        "all-layers-b4096-optimized": "all-layers-b4096-optimized.classy.pt",
    }
    states, models = {}, {}
    for name in candidates:
        directory = root / name
        selected_path = directory / "selected.txt"
        checkpoint = (
            directory / selected_path.read_text().strip()
            if selected_path.is_file()
            else ROOT / "checkpoints" / candidates[name]
        )
        states[name] = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = Model("CV_RESNET50", 512, 3.0)
        model.load_state_dict(states[name])
        models[name] = model.cuda().to(memory_format=torch.channels_last).eval()
    anchor = Model("CV_RESNET50", 512, 3.0)
    anchor.load_state_dict(torch.load(INITIAL, map_location="cpu", weights_only=True))
    anchor = anchor.cuda().to(memory_format=torch.channels_last).eval()

    selected = json.loads((SPLITS / "selected-training-images.json").read_text())
    loader = DataLoader(
        Images(selected, False),
        batch_size=20,
        num_workers=7,
        collate_fn=collate,
        prefetch_factor=1,
    )
    raw = {name: [] for name in models}
    for i, (_, _, tensors) in enumerate(loader):
        for name, values in logits(tensors, models).items():
            raw[name].append(values)
        if i % 80 == 0:
            print(
                f"Training originals cached: {min((i + 1) * 20, len(selected))}/{len(selected)}",
                flush=True,
            )
    raw = {name: torch.cat(rows).clone() for name, rows in raw.items()}
    assert all(len(x) == len(selected) for x in raw.values())
    shifts = {name: direction_delta(x) for name, x in raw.items()}

    loader = DataLoader(
        DeploymentValidation(dev_names()),
        batch_size=5,
        num_workers=7,
        collate_fn=as_rows,
        prefetch_factor=1,
    )
    models["linear_projection_optimized"] = anchor
    dev = {name: [] for name in models}
    width = len(DEV_CELLS) + 1
    for i, batch in enumerate(loader):
        images = [im for row in batch for im in row]
        for name, values in logits(images, models).items():
            dev[name].append(values.view(-1, width, 512))
        if i % 80 == 0:
            print(
                f"Development originals cached: {(i + 1) * 5}/{len(loader.dataset)}",
                flush=True,
            )
    dev = {name: torch.cat(rows) for name, rows in dev.items()}
    with torch.no_grad():
        info = {name: {"before": dev_metrics(x, 0)} for name, x in dev.items()}
        for name, shift in shifts.items():
            info[name]["after"] = dev_metrics(dev[name], shift)
    print(json.dumps(info, indent=2), flush=True)

    best = []
    for name in candidates:
        old, new = info[name]["before"], info[name]["after"]
        anchor_dev = info["linear_projection_optimized"]["before"]
        if (
            new["random_cosine"] <= 0.0005
            and new["uAP"] >= max(old["uAP"] - 0.0002, anchor_dev["uAP"])
            and new["gap_p10"] >= anchor_dev["gap_p10"] - 0.003
            and new["effective_dimension"] >= 0.97 * anchor_dev["effective_dimension"]
        ):
            best.append(name)
        state = states[name]
        state["embeddings.1.bias"] = state["embeddings.1.bias"] + shifts[name].cpu()
        (root / name).mkdir(exist_ok=True)
        torch.save(state, root / name / "projection-bias-only-short288.pt")
    chosen = (
        max(best, key=lambda n: (info[n]["after"]["uAP"], info[n]["after"]["gap_p10"]))
        if best
        else None
    )
    payload = {
        "selected": chosen,
        "training_originals": len(selected),
        "development": info,
    }
    (root / "deployment-bias-development.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    if not chosen:
        print("Inspect deployment-bias-development.json for the baseline comparisons.")


if __name__ == "__main__":
    main()
