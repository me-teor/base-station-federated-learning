"""Tabulate natural-gain coverage, local times, and figures from a completed diagnostic."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import yaml


def _read(root: Path, file: str) -> list[dict]:
    with (root / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(root: Path, file: str, rows: list[dict]) -> None:
    with (root / file).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def natural_coverage(reference: list[dict], price: float, epsilon: float) -> list[dict]:
    groups = defaultdict(list)
    previous = {}
    for row in reference:
        stage, split, cid = (row[key] for key in ("stage", "split", "client_id"))
        key = (stage, split, cid)
        prior = previous.get(key)
        previous[key] = row
        if prior is None:
            continue
        gain = float(prior["full_loss"]) - float(row["full_loss"]) - price * (
            float(row["drift_squared"]) - float(prior["drift_squared"]))
        for phase, distribution in ((stage, split), ("all", split), ("all", "all")):
            for scope in ("all_reference_transitions", "matched_decision_prefix"):
                if scope == "matched_decision_prefix" and int(prior["epoch"]) < 2:
                    continue
                groups[(scope, phase, distribution)].append(gain)
    return [
        {
            "scope": scope, "stage": stage, "split": split, "n": len(gains),
            "positive": sum(g > 0 for g in gains), "nonpositive": sum(g <= 0 for g in gains),
            "near_zero": sum(abs(g) <= epsilon for g in gains),
            "positive_outside_band": sum(g > epsilon for g in gains),
            "negative_outside_band": sum(g < -epsilon for g in gains),
            "min_gain": min(gains), "max_gain": max(gains),
        }
        for (scope, stage, split), gains in sorted(groups.items())
    ]


def _local_summary(arms: list[dict], epochs: list[dict]) -> list[dict]:
    metrics = ("mb_accumulate_cpu_seconds", "mb_accumulate_device_seconds", "mb_readback_wall_seconds",
               "boundary_eval_wall_seconds", "drift_wall_seconds", "predictor_and_control_wall_seconds",
               "snapshot_or_rollback_wall_seconds")
    operations = defaultdict(lambda: dict.fromkeys(metrics, 0.0))
    for row in epochs:
        if row["control_only"] == "True":
            continue
        key = tuple(row[field] for field in ("stage", "split", "client_id", "mode"))
        for field in metrics:
            operations[key][field] += float(row[field])
    groups = defaultdict(list)
    for row in arms:
        if row["control_only"] == "False":
            for stage, split in ((row["stage"], row["split"]), ("all", row["split"]), ("all", "all")):
                groups[stage, split, row["mode"]].append(row)
    result = []
    for (stage, split, mode), rows in sorted(groups.items()):
        op_costs = [operations[tuple(row[field] for field in ("stage", "split", "client_id", "mode"))]
                    for row in rows]
        result.append({
            "stage": stage, "split": split, "mode": mode, "runs": len(rows),
            "gain_stops": sum(row["stop_reason"] == "gain_stop" for row in rows),
            "budget_stops": sum(row["stop_reason"] == "budget_stop" for row in rows),
            "max_epoch_stops": sum(row["stop_reason"] == "max_epoch_stop" for row in rows),
            "predictor_failures": sum(row["stop_reason"] == "predictor_failure" for row in rows),
            "invalid_observations": sum(row["stop_reason"] == "invalid_observation" for row in rows),
            "mean_epochs": mean(int(row["executed_epochs"]) for row in rows),
            "median_local_wall_seconds": median(float(row["local_wall_seconds"]) for row in rows),
            "median_monitor_wall_seconds": median(float(row["monitor_wall_seconds"]) for row in rows),
            "median_monitor_share": median(float(row["monitor_share"]) for row in rows),
            "mean_final_full_local_loss": mean(float(row["final_full_local_loss"]) for row in rows),
            "mean_excess_local_loss_vs_M0": mean(float(row["excess_local_loss_vs_M0"]) for row in rows),
            "mean_final_squared_drift": mean(float(row["final_squared_drift"]) for row in rows),
            **{f"median_{field}": median(op[field] for op in op_costs) for field in metrics},
        })
    return result


def write_report_artifacts(root: Path) -> None:
    config = yaml.safe_load((root / "config.yaml").read_bytes())
    monitoring = config["monitoring"]
    arms = _read(root, "local_stopping_runs.csv")
    points = _read(root, "gain_prediction_points.csv")
    _write(root, "natural_gain_coverage.csv", natural_coverage(_read(root, "reference_trajectories.csv"),
                                                              monitoring["predictor"]["drift_price"],
                                                              monitoring["near_zero_epsilon"]))
    _write(root, "local_cost_summary.csv", _local_summary(arms, _read(root, "online_boundaries.csv")))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name: str):
        fig.tight_layout()
        with (root / name).open("xb") as stream:
            fig.savefig(stream, dpi=170, format="png")
        plt.close(fig)

    modes = ("M0", "MF", "MB", "MS")
    paired = [row for row in arms if row["control_only"] == "False"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, field, ylabel in ((axes[0], "executed_epochs", "Executed local epochs"),
                              (axes[1], "local_wall_seconds", "Local wall time (s)")):
        ax.boxplot([[float(row[field]) for row in paired if row["mode"] == mode] for mode in modes],
                   tick_labels=modes)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.2)
    save(fig, "stopping_and_local_time.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True, sharey=True)
    for split, ax in zip(("iid", "label_skew"), axes):
        for mode, marker in (("MF", "o"), ("MB", "^"), ("MS", "s")):
            rows = [row for row in points if row["scope"] == "common_fixed_prefix" and
                    row["split"] == split and row["mode"] == mode]
            ax.scatter([float(row["reference_gain"]) for row in rows], [float(row["predicted_gain"]) for row in rows],
                       marker=marker, alpha=.7, s=24, label=mode)
        ax.axhline(0, color="#8692a0", linewidth=1)
        ax.axvline(0, color="#8692a0", linewidth=1)
        ax.axvspan(-monitoring["near_zero_epsilon"], monitoring["near_zero_epsilon"], color="#dce4ee", alpha=.35)
        ax.set_title("IID" if split == "iid" else "Label Skew (alpha=0.5)")
        ax.set_xlabel("Observed next-epoch net gain")
    axes[0].set_ylabel("Predicted next-epoch net gain")
    axes[1].legend(frameon=False)
    save(fig, "net_gain_directions.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    write_report_artifacts(args.run_dir)


if __name__ == "__main__":
    main()
