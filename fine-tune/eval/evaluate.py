"""Evaluate the matrix with SSCD DISC precision/recall and cosine retrieval."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from config import BASE_MODELS, add_config_argument, checkpoint_digests, load_settings
from geometry import geometry
from matrix import CELLS, SEED, VERSION

from sscd.datasets.isc.metrics import (
    average_precision,
    find_operating_point,
    precision_recall,
)

K = 10
PARTITION_SIM = 0.80


def write_json(file, data):
    temporary = file.with_suffix(".partial")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(file)


def summary(x):
    return {
        key: float(value)
        for key, value in zip(
            ("p05", "p10", "median", "p90", "p95"),
            np.quantile(x, [0.05, 0.1, 0.5, 0.9, 0.95]),
        )
    }


def official_pr(match, sim, positives):
    # This gives the official precision_recall ordering, including negative-first
    # tie breaking, without sorting millions of Python tuples.
    match, sim = match.ravel(), sim.ravel()
    order = np.lexsort((~match, sim))[::-1]
    hits = np.cumsum(match[order])
    return hits / np.arange(1, len(hits) + 1), hits / positives, sim[order]


def metrics(match, sim, positives, unmatched):
    p, r, thresholds = official_pr(match, sim, positives)
    _, recall, threshold = find_operating_point(p, r, thresholds, required_x=0.90)
    no_match_fpr = None
    if threshold is not None and unmatched.any():
        no_match_fpr = float((sim[unmatched, 0] >= threshold).mean())
    return {
        "uAP": float(average_precision(r, p)),
        "recall_at_90_precision": float(recall or 0),
        "score_threshold_at_90_precision": None
        if threshold is None
        else float(threshold),
        "unmatched_query_fpr_at_90_precision": no_match_fpr,
    }


def load_features(settings):
    dest, device = settings.output, settings.device
    meta = [
        json.loads((dest / f"{shard}-inventory.json").read_text())
        for shard in settings.sources
    ]
    expected_cells = json.loads(json.dumps(CELLS))
    assert all(m["version"] == VERSION and m["cells"] == expected_cells for m in meta)
    digests = checkpoint_digests(settings)
    if any(m.get("checkpoint_sha256") != digests for m in meta):
        raise ValueError("Cached inventory does not match the configured checkpoints")
    capacity = sum(m["members"] for m in meta)
    f = torch.empty((len(CELLS), capacity, 2048), device=device)
    candidates = {
        name: torch.empty((len(CELLS), capacity, 512)) for name in settings.checkpoints
    }
    pos, records, errors, coverage = 0, [], [], {}
    for m in meta:
        start, shard = pos, m["archive"]
        shard_errors = []
        for name in m["chunks"]:
            row = torch.load(dest / name, map_location="cpu", weights_only=True)
            assert row.get("checkpoint_sha256") == digests
            n = len(row["records"])
            assert row["features"].shape == (n, len(CELLS), 2048)
            f[:, pos : pos + n] = row["features"].transpose(0, 1).to(device)
            for label, feature in candidates.items():
                vectors = row["embeddings"][label]
                assert vectors.shape == (n, len(CELLS), 512)
                feature[:, pos : pos + n] = vectors.transpose(0, 1)
            for record in row["records"]:
                records.append(dict(shard=shard, **record))
            shard_errors.extend(dict(shard=shard, **error) for error in row["errors"])
            pos += n
        assert pos - start + len(shard_errors) == m["members"]
        errors.extend(shard_errors)
        coverage[shard] = {
            "members": m["members"],
            "decoded": pos - start,
            "unreadable": len(shard_errors),
        }
    assert len({(r["shard"], r["name"]) for r in records}) == pos
    write_json(
        dest / "coverage.json",
        {
            "archives": coverage,
            "errors": errors,
            "query_cells": len(CELLS),
            "total_queries": pos * len(CELLS),
        },
    )
    return (
        f[:, :pos],
        {name: value[:, :pos] for name, value in candidates.items()},
        records,
    )


def load_heads(settings):
    original = torch.load(settings.pretrained, map_location="cpu", weights_only=True)
    projection = torch.load(settings.projection, map_location="cpu", weights_only=True)
    keys = ("weight", "bias")
    layers = {
        "original": tuple(
            original[f"embeddings.1.{key}"].to(settings.device) for key in keys
        ),
        "linear_projection_optimized": tuple(projection[key].to(settings.device) for key in keys),
    }
    if any(
        left.shape != right.shape
        for left, right in zip(layers["original"], layers["linear_projection_optimized"])
    ):
        raise ValueError("Projection dimensions do not match the pretrained model")
    with np.load(settings.baselines, allow_pickle=False) as data:
        center, white_mean, whitening = (
            torch.as_tensor(data[key], dtype=torch.float32, device=settings.device)
            for key in ("production_mean", "white_mean", "whitening")
        )

    def project(name, x):
        projection = F.normalize(
            F.linear(x, *layers.get(name, layers["original"])), dim=1
        )
        if name == "production_center":
            return F.normalize(projection - center, dim=1)
        if name == "historical_whitening":
            return F.normalize((projection - white_mean) @ whitening, dim=1)
        return projection

    return project


def make_partitions(records, baseline, dest):
    device = baseline.device
    n = len(records)
    parent = list(range(n))
    exact_ids = {}
    digests = np.array([row["sha256"] for row in records])
    group = np.empty(n, dtype=np.int64)
    for i, digest in enumerate(digests):
        group[i] = exact_ids.setdefault(digest, i)
        parent[i] = group[i]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    suspect_edges = []
    for start in range(0, n, 256):
        scores = baseline[start : start + 256] @ baseline.T
        y, x = (scores >= PARTITION_SIM).nonzero(as_tuple=True)
        for a, b in zip((y + start).cpu().tolist(), x.cpu().tolist()):
            if a >= b or group[a] == group[b]:
                continue
            suspect_edges.append((a, b))
            aa, bb = root(a), root(b)
            if aa != bb:
                parent[max(aa, bb)] = min(aa, bb)
    components = defaultdict(list)
    for i in range(n):
        components[root(i)].append(i)
    pairs = sorted(
        components.values(),
        key=lambda items: (
            -len(items),
            hashlib.sha256(f"{SEED}:{digests[items[0]]}".encode()).digest(),
        ),
    )
    fold = np.empty(n, dtype=np.int64)
    lengths = [0, 0]
    for items in pairs:
        value = int(lengths[1] < lengths[0])
        fold[items] = value
        lengths[value] += len(items)
    assert all(fold[a] == fold[b] for a, b in suspect_edges)
    assert all(fold[i] == fold[e] for i, e in enumerate(group))
    assert min(lengths) > K
    for i, record in enumerate(records):
        record.update(
            index=i,
            reference_id=f"R{i:06d}",
            exact_group=int(group[i]),
            split_group=int(root(i)),
            fold=int(fold[i]),
        )
    write_json(
        dest / "manifest.json",
        {
            "version": VERSION,
            "seed": SEED,
            "cells": CELLS,
            "near_duplicate_threshold": PARTITION_SIM,
            "split_counts": lengths,
            "exact_groups": len(exact_ids),
            "near_duplicate_edges": len(suspect_edges),
            "records": records,
        },
    )
    near = torch.tensor([root(i) for i in range(n)], device=device)
    return group, fold, near


def scan(query, gallery, exact, folds, near):
    device = query.device
    n = len(query)
    side = [torch.nonzero(folds == value, as_tuple=True)[0] for value in (0, 1)]
    all_matches, all_scores, mixed_matches, mixed_scores = [], [], [], []
    positives, negative, conserv_negative, ranks, first_ref = [], [], [], [], []
    for start in range(0, n, 256):
        s = query[start : start + 256] @ gallery.T
        actual = torch.arange(start, start + len(s), device=device)
        match = exact[actual, None] == exact[None, :]
        s_pos = s.masked_fill(~match, -torch.inf).amax(1)
        known_neg = s.masked_fill(match, -torch.inf).amax(1)
        different = near[actual, None] != near[None, :]
        maybe_neg = s.masked_fill(~different, -torch.inf).amax(1)
        ranks.append((1 + ((s >= s_pos[:, None]) & ~match).sum(1)).cpu().numpy())
        positives.append(s_pos.cpu().numpy())
        negative.append(known_neg.cpu().numpy())
        conserv_negative.append(maybe_neg.cpu().numpy())
        s_all, j = s.topk(K, dim=1)
        all_matches.append(match.gather(1, j).cpu().numpy())
        all_scores.append(s_all.cpu().numpy())
        first_ref.append(j[:, 0].cpu().numpy())
        # Column 0 means same fold (matched), column 1 means the other fold (unmatched).
        split_s = torch.empty((len(s), 2, K), device=device)
        split_y = torch.empty((len(s), 2, K), dtype=torch.bool, device=device)
        for value, idx in enumerate(side):
            sv, jv = s.index_select(1, idx).topk(K, dim=1)
            index = idx[jv]
            column = (folds[actual] != value).long()
            internal = torch.arange(len(s), device=device)
            split_s[internal, column] = sv
            split_y[internal, column] = match.gather(1, index)
        mixed_matches.append(split_y.cpu().numpy())
        mixed_scores.append(split_s.cpu().numpy())
    return {
        key: np.concatenate(value)
        for key, value in dict(
            match=all_matches,
            scores=all_scores,
            mixed_match=mixed_matches,
            mixed_scores=mixed_scores,
            positive=positives,
            negative=negative,
            near_filtered_negative=conserv_negative,
            rank=ranks,
            best_reference=first_ref,
        ).items()
    }


def cell_scores(result, indices, gt):
    match, scores = result["match"][indices], result["scores"][indices]
    m_match, m_scores = result["mixed_match"][indices], result["mixed_scores"][indices]
    n = len(match)
    negatives = np.tile([False, True], n)
    pos, neg = result["positive"][indices], result["negative"][indices]
    return {
        "matched": metrics(match, scores, gt, np.zeros(n, dtype=bool)),
        "fold_mixed": metrics(
            m_match.reshape(-1, K), m_scores.reshape(-1, K), gt, negatives
        ),
        "topk": {
            str(k): float((result["rank"][indices] <= k).mean()) for k in (1, 5, 10)
        },
        "positive_cosine": summary(pos),
        "best_nonmatch_cosine": summary(neg),
        "positive_minus_best_nonmatch": summary(pos - neg),
        "positive_minus_best_other_group": summary(
            pos - result["near_filtered_negative"][indices]
        ),
    }


def reviewed_pairs(records, file, device):
    if file is None:
        return None
    lookup = {(row["shard"], row["name"]): index for index, row in enumerate(records)}
    anchors, negatives = [], []
    for row in csv.DictReader(file.open()):
        if row["review"] != "visually_distinct":
            continue
        a = lookup[(row["source_shard"], row["source_path"])]
        b = lookup[(row["candidate_shard"], row["candidate_path"])]
        anchors.extend((a, b))
        negatives.extend((b, a))
    if not anchors:
        return None
    return (
        torch.tensor(anchors, device=device),
        torch.tensor(negatives, device=device),
    )


def reviewed_margin(query, gallery, pairs):
    anchors, candidates = pairs
    positive = (query[anchors] * gallery[anchors]).sum(1).cpu().numpy()
    negative = (query[anchors] * gallery[candidates]).sum(1).cpu().numpy()
    return {
        "pairs": len(anchors) // 2,
        "positive": summary(positive),
        "negative": summary(negative),
        "margin": summary(positive - negative),
        "negative_wins": float((negative >= positive).mean()),
    }


def verify_scan(device):
    data = torch.eye(32, device=device)
    index = torch.arange(len(data), device=device)
    output = scan(data, data, index, index % 2, index)
    assert np.array_equal(output["rank"], np.ones(len(data)))
    assert np.all(output["mixed_match"][:, 0, 0])
    assert not output["mixed_match"][:, 1, :].any()
    assert (
        cell_scores(output, np.arange(len(data)), len(data))["fold_mixed"]["uAP"] == 1
    )


@torch.inference_mode()
def evaluate(settings):
    dest, device = settings.output, settings.device
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    pr_y = np.array([True, False, True, False, True])
    pr_s = np.array([0.1, 0.1, 0.2, 0.2, 0.2])
    assert all(
        np.array_equal(a, b)
        for a, b in zip(precision_recall(pr_y, pr_s, 3), official_pr(pr_y, pr_s, 3))
    )
    verify_scan(device)
    features, candidates, records = load_features(settings)
    n = len(records)
    project = load_heads(settings)
    baseline = project("original", features[0])
    group, fold, near = make_partitions(records, baseline, dest)
    exact, folds = (
        torch.as_tensor(group, device=device),
        torch.as_tensor(fold, device=device),
    )
    ground = np.bincount(group)[group]
    indices = np.arange(n)
    shard_indices = {
        name: np.asarray([i for i, row in enumerate(records) if row["shard"] == name])
        for name in settings.sources
    }
    subsets = shard_indices
    checked = reviewed_pairs(records, settings.review, device)
    methods = (*BASE_MODELS, *candidates)

    def embeddings(method, cell):
        if method in candidates:
            return candidates[method][cell].contiguous().to(device)
        return project(method, features[cell])

    out = {}
    csv_rows = []
    reviewed_rows = []
    for method in methods:
        gallery = embeddings(method, 0)
        g = {"all": geometry(gallery)}
        g.update({key: geometry(gallery[rows]) for key, rows in shard_indices.items()})
        results = []
        paired = []
        print(
            f"Processing {method} over {n} references, {len(CELLS) - 1} edit cells",
            flush=True,
        )
        for j, (family, params) in enumerate(CELLS):
            q = gallery if j == 0 else embeddings(method, j)
            row = scan(q, gallery, exact, folds, near)
            if checked is not None:
                r = reviewed_margin(q, gallery, checked)
                reviewed_rows.append(
                    dict(
                        model=method,
                        cell=j,
                        family=family,
                        params=json.dumps(params),
                        pairs=r["pairs"],
                        positive_median=r["positive"]["median"],
                        negative_p95=r["negative"]["p95"],
                        margin_median=r["margin"]["median"],
                        margin_p10=r["margin"]["p10"],
                        negative_wins=r["negative_wins"],
                    )
                )
            v = {
                "cell": j,
                "family": family,
                "params": params,
                "all": cell_scores(row, indices, int(ground.sum())),
            }
            v.update(
                {
                    shard: cell_scores(row, subset, int(ground[subset].sum()))
                    for shard, subset in subsets.items()
                }
            )
            paired.append(
                np.stack(
                    (
                        row["rank"],
                        row["positive"],
                        row["negative"],
                        row["near_filtered_negative"],
                        row["best_reference"],
                    ),
                    axis=0,
                )
            )
            results.append(v)
            for subset in ("all", *subsets):
                entry = v[subset]
                csv_rows.append(
                    dict(
                        model=method,
                        subset=subset,
                        cell=j,
                        family=family,
                        params=json.dumps(params),
                        matched_uAP=entry["matched"]["uAP"],
                        mixed_uAP=entry["fold_mixed"]["uAP"],
                        mixed_recall_at_p90=entry["fold_mixed"][
                            "recall_at_90_precision"
                        ],
                        unmatched_fpr_at_p90=entry["fold_mixed"][
                            "unmatched_query_fpr_at_90_precision"
                        ],
                        top1=entry["topk"]["1"],
                        top5=entry["topk"]["5"],
                        top10=entry["topk"]["10"],
                        median_gap=entry["positive_minus_best_nonmatch"]["median"],
                        p10_gap=entry["positive_minus_best_nonmatch"]["p10"],
                        hard_negative_p95=entry["best_nonmatch_cosine"]["p95"],
                    )
                )
            if (j + 1) % 10 == 0 or j + 1 == len(CELLS):
                print(f"{method}: {j + 1}/{len(CELLS)} cells", flush=True)
        values = [entry["all"] for entry in results[1:]]
        macro = dict(
            matched_uAP=float(np.mean([i["matched"]["uAP"] for i in values])),
            mixed_uAP=float(np.mean([i["fold_mixed"]["uAP"] for i in values])),
            recall_at_90_precision=float(
                np.mean([i["fold_mixed"]["recall_at_90_precision"] for i in values])
            ),
            **{
                f"top{k}": float(np.mean([i["topk"][str(k)] for i in values]))
                for k in (1, 5, 10)
            },
        )
        out[method] = {"geometry": g, "macro_edits": macro, "cells": results}
        np.savez_compressed(dest / f"{method}-per-source.npz", values=np.stack(paired))
        write_json(dest / "metrics.json", out)
    with (dest / "matrix-metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    if reviewed_rows:
        with (dest / "reviewed-hard-metrics.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(reviewed_rows[0]))
            writer.writeheader()
            writer.writerows(reviewed_rows)

    candidate = "linear_projection_optimized"
    with (dest / "head-deltas.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "cell",
                "family",
                "params",
                "baseline",
                "delta_mixed_uAP",
                "delta_top1",
                "delta_recall_at_90_precision",
                "delta_p10_margin",
                "delta_hard_negative_p95",
            ]
        )
        for j, (fam, args) in enumerate(CELLS):
            model = out[candidate]["cells"][j]["all"]
            for name in ("original", "production_center", "historical_whitening"):
                base = out[name]["cells"][j]["all"]
                writer.writerow(
                    [
                        j,
                        fam,
                        json.dumps(args),
                        name,
                        model["fold_mixed"]["uAP"] - base["fold_mixed"]["uAP"],
                        model["topk"]["1"] - base["topk"]["1"],
                        model["fold_mixed"]["recall_at_90_precision"]
                        - base["fold_mixed"]["recall_at_90_precision"],
                        model["positive_minus_best_nonmatch"]["p10"]
                        - base["positive_minus_best_nonmatch"]["p10"],
                        model["best_nonmatch_cosine"]["p95"]
                        - base["best_nonmatch_cosine"]["p95"],
                    ]
                )
    write_json(
        dest / "complete.json",
        {
            "sources": n,
            "edited_queries": n * (len(CELLS) - 1),
            "all_queries": n * len(CELLS),
            "models": list(methods),
            "csv_rows": len(csv_rows),
        },
    )
    print(
        json.dumps({key: value["macro_edits"] for key, value in out.items()}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    evaluate(load_settings(parser.parse_args().config))
