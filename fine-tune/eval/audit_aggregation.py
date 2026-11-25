import argparse
import json

import numpy as np
import torch
from config import add_config_argument, load_settings
from evaluate import CELLS, load_features, load_heads, metrics, scan, write_json


def main():
    parser = argparse.ArgumentParser(description="Compare macro and pooled uAP")
    add_config_argument(parser)
    settings = load_settings(parser.parse_args().config)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    features, _, raw = load_features(settings)
    records = json.loads((settings.output / "manifest.json").read_text())["records"]
    assert [r["sha256"] for r in raw] == [r["sha256"] for r in records]
    exact, folds, near = [
        torch.tensor([r[key] for r in records], device=settings.device)
        for key in ("exact_group", "fold", "split_group")
    ]
    exact_np = exact.cpu().numpy()
    weights = np.bincount(exact_np)[exact_np]
    project = load_heads(settings)
    rng = np.random.default_rng(72541)
    n = len(records)
    take = np.sort(rng.choice(n, n // 4, replace=False))
    full_gt = int(weights.sum())
    sampled_gt = int(weights[take].sum())
    old = json.loads((settings.output / "metrics.json").read_text())
    out = {}
    for name in ("original", "linear_projection_optimized"):
        gallery = project(name, features[0])
        matches = []
        scores = []
        for j in range(1, len(CELLS)):
            row = scan(project(name, features[j]), gallery, exact, folds, near)
            matches.append(row["mixed_match"])
            scores.append(row["mixed_scores"])
        y = np.stack(matches)
        s = np.stack(scores)
        cells = len(matches)
        ya = y.reshape(-1, y.shape[-1])
        sa = s.reshape(-1, s.shape[-1])
        mixed = metrics(ya, sa, cells * full_gt, np.tile([False, True], n * cells))
        sample_matches = np.concatenate(
            (y[:, take, 0, :], y[:, :, 1, :]), axis=1
        ).reshape(-1, y.shape[-1])
        sample_scores = np.concatenate(
            (s[:, take, 0, :], s[:, :, 1, :]), axis=1
        ).reshape(-1, s.shape[-1])
        is_unmatched = np.tile(
            np.r_[np.zeros(len(take), dtype=bool), np.ones(n, dtype=bool)], cells
        )
        minority = metrics(
            sample_matches, sample_scores, cells * sampled_gt, is_unmatched
        )
        out[name] = dict(
            macro_mix_50pct=old[name]["macro_edits"]["mixed_uAP"],
            pooled_50pct=mixed,
            pooled_20pct=minority,
            total_sources=n,
            positives_50pct=n * cells,
            positives_20pct=len(take) * cells,
            negatives=n * cells,
        )
        print(name, json.dumps(out[name]), flush=True)
    write_json(settings.output / "score-aggregation.json", out)


if __name__ == "__main__":
    main()
