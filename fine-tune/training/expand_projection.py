import copy
import json

import torch
from paths import PRETRAINED, RUN, SPLITS
from projection_loss import (
    cfg_batches,
    compare,
    geometry,
    samples,
    sscd_loss,
    unique_mask,
    unit,
)

from sscd.models.model import Model

OUT = RUN / "projection"
SEED = 7695
REG_ROWS = 6144
CONFIGS = (
    ("expanded6", 6.0, 0.7, 1.4e-4),
    ("expanded12", 12.0, 0.7, 1.4e-4),
)
EPOCHS = 35


def spread_loss(z):
    mean = z.mean(0)
    centered = z - mean
    cov = (centered.T @ centered) / len(centered)
    trace = cov.diagonal().sum()
    frame = len(cov) * cov.square().sum() / trace.square() - 1
    return frame, mean.square().sum()


def validation(head, ref, edited):
    pos = len(ref) - 600
    gallery = unit(head(ref[:pos]))
    query = unit(head(torch.cat((edited[:pos], edited[pos:]))))
    scores = query @ gallery.T
    top, index = scores.topk(10)
    expected = torch.arange(len(query), device="cuda")[:, None]
    tp = (index == expected) & (expected < pos)
    order = top.flatten().argsort(descending=True)
    hits = tp.flatten()[order].float()
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1, device="cuda")
    uap = float((precision * hits).sum() / pos)
    p90 = float(
        (hits.cumsum(0)[precision >= 0.90].max() / pos)
        if (precision >= 0.90).any()
        else 0
    )
    ret = compare(query, gallery, torch.arange(pos, device="cuda"))
    g = geometry(unit(head(ref)))
    return {
        "uAP": uap,
        "recall_p90": p90,
        "effective_dimension": g["effective_dimension"],
        "mean_norm": g["mean_direction_norm"],
        "top1": ret["topk"]["1"],
        "gap_p10": ret["positive_minus_hard_negative"]["p10"],
        "gap_median": ret["positive_minus_hard_negative"]["p50"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    original_state = torch.load(PRETRAINED, map_location="cpu", weights_only=True)
    model = Model("CV_RESNET50", 512, 3.0)
    model.load_state_dict(original_state)
    original = model.embeddings[1].cuda().eval().requires_grad_(False)
    names, _, clean_all, edit_all = samples("train", True)
    selected = set(json.loads((SPLITS / "selected-training-images.json").read_text()))
    rows = [i for i, name in enumerate(names) if name in selected]
    locate = {names[index]: i for i, index in enumerate(rows)}
    clean, edited = clean_all[rows], edit_all[rows]
    del clean_all, edit_all
    mixed = torch.load(RUN / "mixed-pairs.pt", map_location="cpu", weights_only=True)
    triples = [(locate[a], locate[b], i) for i, (a, b) in enumerate(mixed["pairs"])]
    pairs = torch.tensor(triples, device="cuda")
    endpoints = set(pairs[:, :2].flatten().cpu().tolist())
    singles = torch.tensor(
        [i for i in range(len(clean)) if i not in endpoints], device="cuda"
    )
    pasted = mixed["features"].cuda()
    train_a, train_b, train_m = (unit(original(x)) for x in (clean, edited, pasted))
    _, dev_sha, dev_ref, dev_edit = samples("dev", True)
    keep = unique_mask(dev_sha)
    dev_ref, dev_edit = dev_ref[keep], dev_edit[keep]
    extra_names, _, extra, _ = samples("regularize", False)
    selected_extra = set(
        json.loads((SPLITS / "regularization-selected.json").read_text())
    )
    keep = [i for i, name in enumerate(extra_names) if name in selected_extra]
    if len(keep) != len(selected_extra):
        raise RuntimeError("One or more fixed regularization images are missing")
    distribution = torch.cat((clean, extra[keep]))
    assert len(distribution) == 16944
    print(f"Uniformity uses {len(distribution)} distinct originals", flush=True)
    summary = json.loads((OUT / "validation.json").read_text())
    for name, weight, entropy, lr in CONFIGS:
        head = copy.deepcopy(original).requires_grad_(True)
        head.load_state_dict(
            torch.load(
                OUT / "extended12-epoch22.head.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-5)
        rng = torch.Generator(device="cuda").manual_seed(SEED)
        log = []
        for epoch in range(1, EPOCHS + 1):
            losses = []
            torch.set_float32_matmul_precision("high")
            if epoch in (24, 31):
                for group in opt.param_groups:
                    group["lr"] *= 0.5
            for step, (ii, mi) in enumerate(cfg_batches(pairs, singles, rng)):
                z = unit(head(torch.cat((clean[ii], edited[ii], pasted[mi]))))
                with torch.no_grad():
                    one = torch.eye(len(ii), device="cuda")
                    pair_labels = one[: 2 * len(mi)].reshape(len(mi), 2, len(ii)).sum(1)
                    labels = torch.cat((one, one, pair_labels))
                    old = torch.cat((train_a[ii], train_b[ii], train_m[mi]))
                    ignore = (old @ old.T) > 0.97
                copy_loss = sscd_loss(z, labels, ignore, entropy)
                loss = copy_loss
                if step % 2 == 0:
                    idx = torch.randperm(
                        len(distribution), generator=rng, device="cuda"
                    )[:14000]
                    # Unit vectors of clean originals determine deployment geometry.
                    # The target is the identity scaled to trace one.
                    uniformity, direction = spread_loss(unit(head(distribution[idx])))
                    loss += 2 * weight * uniformity + 20 * direction
                if not bool(loss.isfinite()):
                    raise RuntimeError(f"{name} diverged in epoch {epoch}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            torch.set_float32_matmul_precision("highest")
            with torch.no_grad():
                val = validation(head, dev_ref, dev_edit)
            record = {"epoch": epoch, "loss": sum(losses) / len(losses), **val}
            log.append(record)
            print(name, record, flush=True)
            state = {
                key: value.detach().cpu().clone()
                for key, value in head.state_dict().items()
            }
            torch.save(state, OUT / f"{name}-epoch{epoch:02}.head.pt")
        summary[name] = {
            "covariance_weight": weight,
            "entropy_weight": entropy,
            "initial_lr": lr,
            "epochs": log,
        }
        (OUT / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
