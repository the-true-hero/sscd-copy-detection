import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from cache_features import edit
from cache_mixed import load
from matrix import variants
from paths import INITIAL, PRETRAINED, RUN, SPLITS
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from sscd.models.model import Model

SEED = 7695
SIZE = 224
DEV_CELLS = (2, 6, 9, 15, 20, 27, 38, 46, 57)


def pixels(image):
    return torch.from_numpy(
        np.array(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    )


class Views(Dataset):
    def __init__(self, names, epoch):
        self.names = names
        self.epoch = epoch

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        image = load(self.names[idx])
        rng = random.Random(SEED + 17749 * self.epoch + idx)
        return idx, torch.stack((pixels(image), pixels(edit(image, rng))))


class Validation(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        import hashlib

        name = self.names[idx]
        image = load(name)
        stream = variants(image, hashlib.sha256(name.encode()).hexdigest())
        next(stream)
        return torch.stack(
            [pixels(im) for j, im in enumerate(stream) if j == 0 or j in DEV_CELLS]
        )


def dev_names():
    names = {}
    for path in sorted(RUN.glob("short288-dev-*.pt")):
        rows = torch.load(path, map_location="cpu", weights_only=True)
        for digest, name in zip(rows["digests"], rows["names"]):
            names.setdefault(digest, name)
    items = sorted(names.values())
    random.Random(SEED).shuffle(items)
    return items[:1536]


def training_names():
    selected = set(json.loads((SPLITS / "selected-training-images.json").read_text()))
    names, descriptors = [], []
    with torch.no_grad():
        base = torch.load(PRETRAINED, map_location="cpu", weights_only=True)
        for path in sorted(RUN.glob("short288-train-*.pt")):
            block = torch.load(path, map_location="cpu", weights_only=True)
            index = [i for i, n in enumerate(block["names"]) if n in selected]
            names.extend(block["names"][i] for i in index)
            descriptors.append(
                F.normalize(
                    F.linear(
                        block["clean"][index],
                        base["embeddings.1.weight"],
                        base["embeddings.1.bias"],
                    )
                )
            )
    assert len(set(names)) == len(names) == len(selected)
    return names, torch.cat(descriptors).cuda()


def cutmix(views, a, b, rng):
    weight = rng.betavariate(2, 2)
    if rng.random() < 0.5:
        return (
            (views[a].float() * weight + views[b].float() * (1 - weight))
            .round()
            .to(torch.uint8)
        )
    d = max(1, min(SIZE - 1, int(SIZE * math.sqrt(1 - weight))))
    y, x = rng.randrange(SIZE - d + 1), rng.randrange(SIZE - d + 1)
    mixed = views[a].clone()
    mixed[y : y + d, x : x + d] = views[b][y : y + d, x : x + d]
    return mixed


def mixed_batch(batch, rng):
    n = len(batch)
    clean, edits = batch.unbind(1)
    permutation = torch.randperm(n, generator=rng[0]).tolist()
    k = max(1, n // 10)
    pairs = list(zip(permutation[: 2 * k : 2], permutation[1 : 2 * k : 2]))
    mixed = torch.stack([cutmix(edits, a, b, rng[1]) for a, b in pairs])
    key = torch.arange(n, device="cuda")
    endpoints = torch.as_tensor(pairs, device="cuda")
    primary = torch.cat((key, key, endpoints[:, 0]))
    secondary = torch.cat((torch.full_like(key, -1).repeat(2), endpoints[:, 1]))
    return torch.cat((clean, edits, mixed)), primary, secondary


def contrastive(z, first, second, masked, n):
    affinity = z @ z.T
    shared = (
        (first[:, None] == first)
        | (first[:, None] == second)
        | (second[:, None] == first)
        | ((second[:, None] == second) & (second >= 0))
    )
    diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
    positive = shared & ~diagonal
    probably_same = masked[first[:, None], first]
    opposite = ~shared & ~probably_same
    logits = affinity / 0.05
    log_neg = logits.masked_fill(~opposite, -torch.inf).logsumexp(1, keepdim=True)
    pair_loss = ((torch.logaddexp(logits, log_neg) - logits) * positive).sum(
        1
    ) / positive.sum(1)
    hardest = affinity.masked_fill(~opposite, -torch.inf).amax(1)
    entropy = -0.5 * (2 - 2 * hardest).clamp_min(1e-6).log().mean()
    clean_similarity = affinity[:n, :n]
    offdiag = clean_similarity.masked_fill(diagonal[:n, :n], 0.0)
    # Pair estimator of the second moment's squared Frobenius norm.
    frame = 512 * offdiag.square().sum() / (n * (n - 1))
    direction = offdiag.sum() / (n * (n - 1))
    return pair_loss.mean() + 0.7 * entropy + 3 * frame + 12 * direction


class Forward:
    def __init__(self, model, block):
        self.model = model
        self.block = block
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def __call__(self, chunk):
        x = chunk.permute(0, 3, 1, 2).to(
            device="cuda", dtype=torch.float32, non_blocking=True
        )
        x = ((x / 255 - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pooled = self.model.embeddings[0](self.model.backbone(x))
        return F.normalize(self.model.embeddings[1](pooled.float()), dim=1)

    def train_step(self, batch, masked, rng, optimizer):
        x, a, b = mixed_batch(batch, rng)
        optimizer.zero_grad(set_to_none=True)
        chunks = x.split(self.block)
        with torch.no_grad():
            activation = torch.cat([self(chunk) for chunk in chunks])
        activation.requires_grad_()
        loss = contrastive(activation, a, b, masked, len(batch))
        (gradients,) = torch.autograd.grad(loss, activation)
        if not bool(loss.isfinite() & gradients.isfinite().all()):
            raise RuntimeError("Nonfinite gradient")
        for part, grad in zip(chunks, gradients.split(self.block)):
            self(part).backward(grad)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 2.0, error_if_nonfinite=True
        )
        optimizer.step()
        return loss.item()


@torch.no_grad()
def validate(forward, dev, out_cache):
    if out_cache is not None:
        z = torch.cat([forward(x.flatten(0, 1)).view(len(x), -1, 512) for x in dev])
    else:
        raise ValueError("Validation data required")
    gallery = z[:, 0]
    n = len(gallery)
    ids = torch.arange(n, device="cuda")
    group = (gallery @ gallery.T) >= 0.90 if isinstance(out_cache, bool) else out_cache
    scores = z[:, 1:].transpose(0, 1) @ gallery.T
    harder = scores.masked_fill(group.unsqueeze(0), -torch.inf).amax(-1)
    positive = scores[:, ids, ids]
    positive_margin = positive - harder
    results = []
    for cell in scores:
        # Use all queries with two fixed, balanced gallery folds.
        chunks, matches = [], []
        for side in (0, 1):
            block = ids[side::2]
            top, positions = cell[:, block].topk(10)
            chunks.append(top.flatten())
            matches.append((block[positions] == ids[:, None]).flatten())
        values, targets = torch.cat(chunks), torch.cat(matches)
        ranking = targets[values.argsort(descending=True)].float()
        recall = ranking.cumsum(0) / n
        precision = ranking.cumsum(0) / torch.arange(1, len(ranking) + 1, device="cuda")
        results.append(
            (
                (precision * ranking).sum() / n,
                recall[precision >= 0.9].max()
                if (precision >= 0.9).any()
                else recall[0],
            )
        )
    centered = gallery - gallery.mean(0)
    covariance = centered.T @ centered
    dimension = covariance.trace().square() / covariance.square().sum()
    return dict(
        uAP=torch.stack([a for a, b in results]).mean().item(),
        recall_p90=torch.stack([b for a, b in results]).mean().item(),
        top1=(scores.argmax(-1) == ids).float().mean().item(),
        gap_p10=positive_margin.quantile(0.1, dim=1).mean().item(),
        gap_median=positive_margin.quantile(0.5, dim=1).mean().item(),
        random_cosine=((gallery.sum(0).square().sum() - n) / (n * (n - 1))).item(),
        dimension=dimension.item(),
    ), group


def save(model, path):
    temp = path.with_suffix(".partial")
    torch.save(model.state_dict(), temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("head", "stage4", "all"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("highest")
    out = RUN / "backbone" / f"{args.mode}-b{args.batch}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    model = Model("CV_RESNET50", 512, 3.0)
    model.load_state_dict(
        torch.load(args.resume or INITIAL, map_location="cpu", weights_only=True)
    )
    model = (
        model.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    )
    model.embeddings.requires_grad_(True)
    if args.mode == "stage4":
        model.backbone.blocks[-1].requires_grad_(True)
    if args.mode == "all":
        model.backbone.requires_grad_(True)
    head = list(model.embeddings.parameters())
    base = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [dict(params=head, lr=6e-5)]
    if base:
        groups.append(dict(params=base, lr=1e-5 if args.mode == "stage4" else 4e-6))
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-5)
    fwd = Forward(model, args.block)
    names, orig = training_names()
    dev = DataLoader(
        Validation(dev_names()),
        batch_size=min(12, args.block // 10),
        num_workers=7,
        prefetch_factor=1,
    )
    dev = [batch.clone() for batch in dev]
    baseline, reference_mask = validate(fwd, dev, True)
    (out / "epochs.jsonl").write_text("")
    (out / "selected.txt").unlink(missing_ok=True)
    print(json.dumps(dict(epoch=0, **baseline)), flush=True)
    best, chosen = None, None
    for epoch in range(1, args.epochs + 1):
        rng = torch.Generator().manual_seed(SEED + epoch)
        order = torch.randperm(len(names), generator=rng).tolist()
        loader = DataLoader(
            Views(names, epoch),
            batch_size=32,
            sampler=order,
            num_workers=8,
            pin_memory=True,
            prefetch_factor=2,
        )
        logical = [len(x) for x in torch.arange(len(names)).split(args.batch)]
        if logical[-1] < min(128, args.batch // 2):
            logical[-2:] = [sum(logical[-2:])]
        pool_ids, pool_views = [], []
        pending, steps, consumed = 0, 0, 0
        started = time.monotonic()
        losses = []
        torch.cuda.reset_peak_memory_stats()
        for ids, views in loader:
            pool_ids.append(ids)
            pool_views.append(views)
            pending += len(ids)
            while steps < len(logical) and pending >= logical[steps]:
                count = logical[steps]
                ids_now, images_now = torch.cat(pool_ids), torch.cat(pool_views)
                source = orig[ids_now[:count].cuda()]
                mask = source @ source.T > 0.97
                r = (rng, random.Random(SEED + epoch * 100000 + steps))
                losses.append(fwd.train_step(images_now[:count], mask, r, optimizer))
                consumed += count
                pending -= count
                pool_ids, pool_views = [ids_now[count:]], [images_now[count:]]
                steps += 1
                if steps == 1 or steps % 8 == 0:
                    print(
                        json.dumps(
                            dict(
                                epoch=epoch,
                                step=steps,
                                images=consumed,
                                loss=losses[-1],
                                seconds=round(time.monotonic() - started, 1),
                                peak_gib=round(
                                    torch.cuda.max_memory_allocated() / 2**30, 2
                                ),
                                reserved_gib=round(
                                    torch.cuda.max_memory_reserved() / 2**30, 2
                                ),
                            )
                        ),
                        flush=True,
                    )
        assert pending == 0 and consumed == len(names)
        train_peak = torch.cuda.max_memory_allocated() / 2**30
        reserve = torch.cuda.max_memory_reserved() / 2**30
        result, _ = validate(fwd, dev, reference_mask)
        row = dict(
            epoch=epoch,
            loss=sum(losses) / steps,
            steps=steps,
            train_peak_gib=train_peak,
            reserved_gib=reserve,
            **result,
        )
        print(json.dumps(row), flush=True)
        with (out / "epochs.jsonl").open("a") as fp:
            fp.write(json.dumps(row) + "\n")
        name = out / f"epoch-{epoch:02}.pt"
        save(model, name)
        if min(result["dimension"] / baseline["dimension"], 1) >= 0.96 and result[
            "random_cosine"
        ] <= max(0.001, baseline["random_cosine"] + 0.0003):
            ranking = (result["uAP"], result["gap_p10"], result["dimension"])
            if best is None or ranking > best:
                best, chosen = ranking, name.name
                (out / "selected.txt").write_text(chosen + "\n")
        if epoch == max(1, args.epochs // 2):
            for group in optimizer.param_groups:
                group["lr"] *= 0.55
    if chosen is None:
        raise RuntimeError("No checkpoint passed the development geometry guard")


if __name__ == "__main__":
    main()
