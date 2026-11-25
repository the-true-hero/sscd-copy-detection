import argparse
import csv
import json
from statistics import mean

from config import add_config_argument, load_settings

parser = argparse.ArgumentParser(
    description="Summarize retrieval and geometry across checkpoints"
)
add_config_argument(parser)
base = load_settings(parser.parse_args().config).output
items = json.loads((base / "metrics.json").read_text())
coverage = json.loads((base / "coverage.json").read_text())
review_path = base / "reviewed-hard-metrics.csv"
reviewed = []
if review_path.is_file():
    with review_path.open() as review_file:
        reviewed = list(csv.DictReader(review_file))
ref = items["linear_projection_optimized"]
report = {"coverage": coverage, "models": {}}
for name, trial in items.items():
    rows = [row["all"] for row in trial["cells"][1:]]
    other = [row for row in reviewed if row["model"] == name and int(row["cell"]) != 0]
    shape = {}
    for key, values in trial["geometry"].items():
        shape[key] = {
            name: value for name, value in values.items() if name != "eigenvalues"
        }
    metrics = dict(
        trial["macro_edits"],
        mean_cell_median_positive=mean(
            row["positive_cosine"]["median"] for row in rows
        ),
        mean_cell_p95_hard_negative=mean(
            row["best_nonmatch_cosine"]["p95"] for row in rows
        ),
        mean_cell_median_margin=mean(
            row["positive_minus_best_nonmatch"]["median"] for row in rows
        ),
        mean_cell_p10_margin=mean(
            row["positive_minus_best_nonmatch"]["p10"] for row in rows
        ),
        mean_reviewed_median_margin=mean(float(row["margin_median"]) for row in other)
        if other
        else None,
        mean_reviewed_fraction_negative_wins=mean(
            float(row["negative_wins"]) for row in other
        )
        if other
        else None,
    )
    delta = []
    for old, new in zip(ref["cells"][1:], trial["cells"][1:]):
        assert old["cell"] == new["cell"]
        delta.append(
            dict(
                family=new["family"],
                params=new["params"],
                cell=new["cell"],
                delta_uAP=new["all"]["fold_mixed"]["uAP"]
                - old["all"]["fold_mixed"]["uAP"],
                delta_top1=new["all"]["topk"]["1"] - old["all"]["topk"]["1"],
            )
        )
    report["models"][name] = dict(
        metrics=metrics,
        geometry=shape,
        weakest_uAP=sorted(delta, key=lambda x: x["delta_uAP"])[:5],
        strongest_uAP=sorted(delta, key=lambda x: -x["delta_uAP"])[:5],
    )
    print(
        name,
        metrics,
        {
            "dim": shape["all"]["effective_dimension"],
            "cosine": shape["all"]["random_pair_cosine_mean"],
        },
    )
(base / "backbone-comparison.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
)
