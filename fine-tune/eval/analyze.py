import argparse
import csv
import json

import numpy as np
from config import add_config_argument, load_settings

HEAD = "linear_projection_optimized"
BASELINES = ("original", "production_center", "historical_whitening")
SEED = 10843


def avg(samples, key):
    return float(np.mean([row[key] for row in samples]))


def top_delta(dest, predictions, reference, manifest):
    left = np.load(dest / f"{predictions}-per-source.npz")["values"][:, 0]
    right = np.load(dest / f"{reference}-per-source.npz")["values"][:, 0]
    delta = (left <= 1).astype(np.int8) - (right <= 1).astype(np.int8)
    _, group = np.unique(
        [row["split_group"] for row in manifest["records"]], return_inverse=True
    )
    groups = np.bincount(group)
    by_group = np.vstack([np.bincount(group, weights=row) for row in delta])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(20):
        weights = rng.poisson(1, size=(len(groups), 20)).astype(np.float64)
        boot.append((by_group @ weights) / (groups @ weights))
    low, high = np.quantile(np.concatenate(boot, axis=1), [0.025, 0.975], axis=1)
    return delta, low, high


def crop_audit(manifest):
    output = {}
    for keep in ("80", "50", "25"):
        x, y, area = [], [], []
        for row in manifest["records"]:
            params = row["parameters"]
            w, h = params["work_size"]
            left, top, right, bottom = params["crop_boxes"][keep]
            assert 0 <= left < right <= w and 0 <= top < bottom <= h
            crop_width, crop_height = right - left, bottom - top
            sw, sh = w - crop_width, h - crop_height
            if sw:
                x.append(left / sw)
            if sh:
                y.append(top / sh)
            area.append(crop_width * crop_height / (w * h))
        output[keep] = {
            "x_locations": np.histogram(x, bins=np.linspace(0, 1, 11))[0].tolist(),
            "y_locations": np.histogram(y, bins=np.linspace(0, 1, 11))[0].tolist(),
            "actual_area_quantiles": np.quantile(area, [0.01, 0.50, 0.99]).tolist(),
        }
    return output


def analyze(dest):
    metrics = json.loads((dest / "metrics.json").read_text())
    manifest = json.loads((dest / "manifest.json").read_text())
    data = list(csv.DictReader((dest / "matrix-metrics.csv").open()))
    kept = [d for d in data if d["subset"] == "all" and d["family"] != "control"]
    families = sorted({d["family"] for d in kept})
    names = list(metrics)
    summary = {
        "models": {
            name: {
                "macro_edits": metrics[name]["macro_edits"],
                "geometry": {
                    k: metrics[name]["geometry"]["all"][k]
                    for k in (
                        "count",
                        "mean_direction_norm",
                        "random_pair_cosine_mean",
                        "effective_dimension",
                        "top_10_variance_fraction",
                    )
                },
            }
            for name in names
        },
        "worst_cells": {},
        "family_deltas": {},
        "crop_audit": crop_audit(manifest),
    }
    for ref in BASELINES:
        buckets = {family: [] for family in families}
        deltas = []
        diff, lo, hi = top_delta(dest, HEAD, ref, manifest)
        for i, m in enumerate(metrics[HEAD]["cells"][1:], 1):
            r = metrics[ref]["cells"][i]
            candidate = m["all"]
            baseline = r["all"]
            row = {
                "family": m["family"],
                "params": m["params"],
                "cell": i,
                "query_gain_top1": int((diff[i] > 0).sum()),
                "query_loss_top1": int((diff[i] < 0).sum()),
                "delta_top1": float(diff[i].mean()),
                "delta_top1_ci95": [float(lo[i]), float(hi[i])],
                "delta_mixed_uAP": candidate["fold_mixed"]["uAP"]
                - baseline["fold_mixed"]["uAP"],
                "delta_recall_at_90_precision": candidate["fold_mixed"][
                    "recall_at_90_precision"
                ]
                - baseline["fold_mixed"]["recall_at_90_precision"],
                "delta_p10_margin": candidate["positive_minus_best_nonmatch"]["p10"]
                - baseline["positive_minus_best_nonmatch"]["p10"],
            }
            buckets[m["family"]].append(row)
            deltas.append(row)
        summary["family_deltas"][ref] = {
            fam: {
                key: avg(rows, key)
                for key in (
                    "delta_top1",
                    "delta_mixed_uAP",
                    "delta_recall_at_90_precision",
                    "delta_p10_margin",
                )
            }
            for fam, rows in buckets.items()
        }
        summary["worst_cells"][ref] = {
            "top1": sorted(deltas, key=lambda row: row["delta_top1"])[:6],
            "mixed_uAP": sorted(deltas, key=lambda row: row["delta_mixed_uAP"])[:6],
        }
    output = dest / "head-analysis.json"
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize the evaluation matrix")
    add_config_argument(parser)
    analyze(load_settings(parser.parse_args().config).output)
