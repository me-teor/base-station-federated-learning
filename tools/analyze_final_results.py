"""Recompute the report's paired endpoint statistics from a local CSV export."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, stdev


SEEDS = (7211, 7213, 7219, 7229, 7237)
ARMS = ("B1", "B2")
METRICS = ("accuracy", "loss", "macro_f1", "worst_client_accuracy")
REQUIRED_COLUMNS = {"setting", "seed", "arm", "endpoint", "endpoint_axis", "opportunity", *METRICS}
PRIMARY = "op79"
BOOTSTRAP_SEED = 7319
BOOTSTRAP_DRAWS = 10_000


@dataclass(frozen=True)
class Endpoint:
    axis: str
    opportunity: int
    values: dict[str, float | None]


def _metric(value: str, name: str) -> float | None:
    if not value.strip():
        if name == "accuracy":
            raise ValueError("accuracy is required")
        return None
    number = float(value)
    if not isfinite(number) or number < 0 or (name != "loss" and number > 1):
        raise ValueError(f"invalid {name}: {value}")
    return number


def read_endpoints(path: Path) -> dict[tuple[str, str], dict[tuple[int, str], Endpoint]]:
    results = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = REQUIRED_COLUMNS.difference(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"Invalid CSV header; missing fields: {', '.join(sorted(missing)) or 'none'}")
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("row length differs from the header")
                setting, label, axis, arm = (row[key].strip() for key in
                                              ("setting", "endpoint", "endpoint_axis", "arm"))
                seed, opportunity = int(row["seed"]), int(row["opportunity"])
                if not setting or not label or axis not in ("opportunity", "seconds", "bytes"):
                    raise ValueError("invalid endpoint identity")
                if seed < 0 or arm not in ARMS or opportunity < 1:
                    raise ValueError("invalid seed, arm, or opportunity")
                if axis == "opportunity" and label != f"op{opportunity}":
                    raise ValueError("fixed-opportunity label does not match its opportunity")
                endpoints = results[setting, label]
                if (seed, arm) in endpoints:
                    raise ValueError(f"duplicate endpoint {setting}/{label}/{seed}/{arm}")
                endpoints[seed, arm] = Endpoint(axis, opportunity, {name: _metric(row[name], name) for name in METRICS})
            except ValueError as error:
                raise ValueError(f"{path.name}:{reader.line_num}: {error}") from error
    return dict(results)


def _percentile(ordered: list[float], quantile: float) -> float:
    index = quantile * (len(ordered) - 1)
    lower = int(index)
    return ordered[lower] + (index - lower) * (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower])


def summarize(values: list[float], expected_count: int) -> dict:
    low = high = None
    if len(values) == expected_count:
        random = Random(BOOTSTRAP_SEED)
        draws = sorted(mean(random.choices(values, k=expected_count)) for _ in range(BOOTSTRAP_DRAWS))
        low, high = _percentile(draws, .025), _percentile(draws, .975)
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "sample_sd": stdev(values) if len(values) > 1 else None,
        "descriptive_95": [low, high],
    }


def analyze(endpoints, seeds: tuple[int, ...]):
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("at least two unique, nonnegative seed values are required")
    roster = {(seed, arm) for seed in seeds for arm in ARMS}
    for (setting, label), rows in endpoints.items():
        if rows.keys() != roster or len({row.axis for row in rows.values()}) != 1:
            raise ValueError(f"{setting}/{label} must contain one B1/B2 pair per requested seed on one endpoint axis")
    for setting in ("A_iid", "A_label"):
        primary = endpoints.get((setting, PRIMARY), {})
        if not primary or any(value.axis != "opportunity" for value in primary.values()):
            raise ValueError(f"missing primary endpoint {setting}/{PRIMARY}")

    interactions = []
    for seed in seeds:
        iid_b1, iid_b2, label_b1, label_b2 = (
            100 * endpoints[setting, PRIMARY][seed, arm].values["accuracy"]
            for setting in ("A_iid", "A_label")
            for arm in ARMS
        )
        iid_difference, label_difference = iid_b2 - iid_b1, label_b2 - label_b1
        interactions.append({
            "seed": seed, "iid_b1_percent": iid_b1, "iid_b2_percent": iid_b2,
            "label_b1_percent": label_b1, "label_b2_percent": label_b2,
            "iid_difference_pp": iid_difference, "label_difference_pp": label_difference,
            "interaction_pp": iid_difference - label_difference,
        })
    primary_stats = {
        field: summarize([row[field] for row in interactions], len(seeds))
        for field in ("iid_difference_pp", "label_difference_pp", "interaction_pp")
    }

    pairs, summaries = [], []
    for (setting, label), observations in sorted(endpoints.items()):
        for metric in METRICS:
            scaled = metric.endswith("accuracy")
            unit, scale = ("pp", 100) if scaled else ("raw", 1)
            identity = {"setting": setting, "endpoint": label, "metric": metric, "unit": unit}
            arm_values = {arm: [] for arm in ARMS}
            differences = []
            for seed in seeds:
                before, after = (observations[seed, arm] for arm in ARMS)
                a, b = (value * scale if value is not None else None
                        for value in (before.values[metric], after.values[metric]))
                difference = b - a if a is not None and b is not None else None
                for arm, value in zip(ARMS, (a, b), strict=True):
                    if value is not None:
                        arm_values[arm].append(value)
                if difference is not None:
                    differences.append(difference)
                pairs.append(identity | {
                    "seed": seed, "endpoint_axis": before.axis,
                    "B1_op": before.opportunity, "B2_op": after.opportunity,
                    "B1": a, "B2": b, "B2_minus_B1": difference,
                })
            stats = summarize(differences, len(seeds))
            low, high = stats["descriptive_95"]
            summaries.append(identity | {
                "n_seeds": stats["n"], "expected_seeds": len(seeds),
                "B1_mean": mean(arm_values["B1"]) if arm_values["B1"] else None,
                "B2_mean": mean(arm_values["B2"]) if arm_values["B2"] else None,
                "B2_minus_B1_mean": stats["mean"], "sample_sd": stats["sample_sd"],
                "descriptive_p025": low, "descriptive_p975": high,
                "positive": sum(value > 1e-10 for value in differences),
                "negative": sum(value < -1e-10 for value in differences),
                "tied": sum(abs(value) <= 1e-10 for value in differences),
            })
    return interactions, primary_stats, pairs, summaries


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_plots(output: Path, interactions: list[dict], summaries: list[dict]) -> None:
    from matplotlib import pyplot

    fig, ax = pyplot.subplots(layout="constrained")
    ax.bar([str(row["seed"]) for row in interactions], [row["interaction_pp"] for row in interactions])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(xlabel="Paired seed", ylabel="Interaction (percentage points)",
           title="Opportunity 79 · IID vs. Label Skew")
    fig.savefig(output / "primary_interaction.png", dpi=160)
    pyplot.close(fig)

    selected = [row for row in summaries if row["metric"] == "accuracy" and row["endpoint"] in ("op79", "op95")]
    fig, ax = pyplot.subplots(figsize=(8, max(3, .48 * len(selected) + 1.5)), layout="constrained")
    positions = range(len(selected))
    ax.barh([i - .17 for i in positions], [row["B1_mean"] for row in selected], .34, label="B1")
    ax.barh([i + .17 for i in positions], [row["B2_mean"] for row in selected], .34, label="B2")
    ax.set_yticks(list(positions), [f"{row['setting']} · {row['endpoint']}" for row in selected])
    ax.set(xlabel="Mean pooled accuracy (%)", xlim=(0, 100))
    ax.legend()
    fig.savefig(output / "fixed_opportunity_accuracy.png", dpi=160)
    pyplot.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoints", type=Path, required=True, help="local model_comparison.csv export")
    parser.add_argument("--output-dir", type=Path, required=True, help="a new directory for the analysis")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="expected paired seeds")
    parser.add_argument("--plot", action="store_true", help="generate PNG plots with the optional plots dependency")
    args = parser.parse_args(argv)
    try:
        interactions, primary_stats, pairs, summaries = analyze(read_endpoints(args.endpoints), tuple(args.seeds))
        if args.plot:
            import matplotlib

            matplotlib.use("Agg")
        args.output_dir.mkdir()
        _write_csv(args.output_dir / "paired_interactions.csv", interactions)
        _write_csv(args.output_dir / "model_paired_seed_differences.csv", pairs)
        _write_csv(args.output_dir / "model_paired_summary.csv", summaries)
        with (args.output_dir / "primary_statistics.json").open("x", encoding="utf-8") as stream:
            json.dump(primary_stats, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if args.plot:
            _write_plots(args.output_dir, interactions, summaries)
    except (OSError, ValueError, ImportError, csv.Error) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
