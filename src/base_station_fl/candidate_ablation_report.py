"""Censoring, paired-seed summaries and plots for the 6B-5 development batches."""

import argparse
from pathlib import Path
import json
from statistics import mean, stdev

from .candidate_experiment import _read_csv, _write_tables


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _run_summary(path, batch, scenario, target):
    info = _json(path / "metadata.json")
    bounded = _json(path / "reporting_endpoint.json")
    end = bounded["final_within_budget_opportunity"]
    budget = bounded["budget_seconds"]
    opportunities = _read_csv(path / "opportunities.csv")
    clients = _read_csv(path / "clients.csv")
    fairness = _json(path / "fairness_summary.json")
    holdouts = _read_csv(path / "client_validation.csv")
    if info["status"] != "completed":
        raise ValueError(f"Cannot summarize an incomplete run {path}")

    def within(row):
        return budget is None or float(row["cumulative_simulated_seconds"]) <= budget

    accepted = [row for row in opportunities if within(row)]
    endpoint = next((row for row in accepted if int(row["opportunity_id"]) == end), None)
    hits = [row for row in accepted if row["status"] == "aggregated" and float(row["accuracy"]) >= target]
    reached = hits[0] if hits else None
    cost_ids = {int(row["opportunity_id"]) for row in accepted}
    included_costs = [row for row in clients if int(row["opportunity_id"]) in cost_ids]
    wait = [float(row["waiting_seconds"]) for row in included_costs]
    real_local = sum(float(row.get("training_wall_seconds") or 0) for row in included_costs)
    monitor = sum(float(row.get("monitor_wall_seconds") or 0) for row in included_costs)
    last_round_time = float(opportunities[-1]["cumulative_simulated_seconds"])
    worst = min(float(row["accuracy"]) for row in holdouts)
    weakest = [row for row in holdouts if float(row["accuracy"]) == worst]
    worst_loss = max(float(row["loss"]) for row in holdouts)
    covered = [row["aggregation_inclusions"] for row in fairness["clients"]]
    return {
        "batch": batch, "scenario": scenario, "seed": info["seed"], "arm": info["arm"], "policy": path.name.split("-")[0],
        "partition": info["partition"], "registered_opportunities": len(opportunities), "registered_clients": len(holdouts),
        "final_reporting_opportunity": end, "accuracy": bounded["validation"]["accuracy"], "loss": bounded["validation"]["loss"],
        "global_state_sha256": bounded["final_state_sha256"],
        "aggregation_count": int(endpoint["aggregation_count"]) if endpoint else 0,
        "successful_uploads": int(endpoint["successful_upload_count"]) if endpoint else 0,
        "training_steps_within_budget": sum(int(row.get("sgd_steps") or 0) for row in included_costs),
        "training_steps_observed": sum(int(row.get("sgd_steps") or 0) for row in clients),
        "last_aggregation_simulated_seconds": float(endpoint["cumulative_simulated_seconds"]) if endpoint else 0,
        "communication_at_last_aggregation_bytes": int(endpoint["cumulative_communication_bytes"]) if endpoint else 0,
        "communication_within_budget_bytes": int(accepted[-1]["cumulative_communication_bytes"]) if accepted else 0,
        "cumulative_simulated_seconds": last_round_time, "fixed_cumulative_budget_seconds": budget,
        "opportunities_outside_budget": len(opportunities) - len(accepted),
        "executions_outside_budget": sum(row["communication_round"] != "" for row in opportunities if not within(row)),
        "mean_synchronous_client_wait_seconds": mean(wait) if wait else None,
        "wait_denominator_client_paths": len(wait),
        "monitor_wall_seconds": monitor, "serial_local_wall_seconds": real_local,
        "monitor_share_of_serial_local": _ratio(monitor, real_local),
        "actual_run_wall_seconds": info["wall_seconds"], "monitor_cost_status": info["monitor_cost_status"],
        "worst_client_accuracy": worst, "worst_client_ids": [r["client_id"] for r in weakest],
        "worst_client_sample_counts": [int(r["validation_examples"]) for r in weakest],
        "worst_client_loss": worst_loss,
        "validation_client_examples": sum(int(row["validation_examples"]) for row in holdouts),
        "label_tv": fairness["label_total_variation"], "label_shift_status": fairness["label_shift_status"],
        "min_client_inclusions": min(covered), "max_client_inclusions": max(covered),
        "participation_range": max(covered) - min(covered),
        "max_client_exclusion_streak": max(row["longest_consecutive_exclusion"] for row in fairness["clients"]),
        "accuracy_target": target, "target_reached": reached is not None, "target_status": "reached" if reached else "right_censored",
        "time_to_accuracy_seconds": float(reached["cumulative_simulated_seconds"]) if reached else None,
        "communication_to_accuracy_bytes": int(reached["cumulative_communication_bytes"]) if reached else None,
        "target_censor_time_seconds": None if reached else min(last_round_time, budget) if budget is not None else last_round_time,
        "target_censor_bytes": None if reached else int(accepted[-1]["cumulative_communication_bytes"]) if accepted else 0,
    }


def _seed_summary(rows, batch):
    keys = ("accuracy", "loss", "training_steps_within_budget", "cumulative_simulated_seconds",
            "communication_within_budget_bytes", "worst_client_accuracy", "label_tv", "monitor_share_of_serial_local",
            "mean_synchronous_client_wait_seconds")
    data = [row for row in rows if row["batch"] == batch]
    output = []
    for arm in sorted({row["arm"] for row in data}):
        runs = [row for row in data if row["arm"] == arm]
        result = {"arm": arm, "seed_count": len(runs), "target_reached_count": sum(row["target_reached"] for row in runs)}
        for key in keys:
            bounded = [row[key] for row in runs if row[key] is not None]
            result.update({f"{key}_n": len(bounded), f"{key}_mean": mean(bounded) if bounded else None,
                           f"{key}_sd": stdev(bounded) if len(bounded) > 1 else None})
        output.append(result)
    return output


def summarize(root: Path):
    design = _json(root / "resolved_design.json")["manifest"]
    target = design["accuracy_target"]
    runs = []
    fair = []
    dynamic = []
    fixed = []
    for batch in ("02_screening", "04_fixed_budget", "05_dynamic"):
        for condition in sorted((root / batch).iterdir()):
            for directory in sorted(condition.iterdir()):
                summary = _run_summary(directory, batch, condition.name, target)
                runs.append(summary)
                fair.extend({"batch": batch, "condition": condition.name, "arm": directory.name, **row}
                            for row in _read_csv(directory / "participation_fairness.csv"))
                if batch == "05_dynamic":
                    dynamic.extend({
                        "scene": condition.name, "arm": directory.name,
                        **{k: row[k] for k in ("opportunity_id", "selected", "resource_version",
                                                     "round_seconds", "straggler", "mean_wait_seconds")},
                    } for row in _read_csv(directory / "rounds.csv"))
    for path in sorted((root / "03_fixed_work").iterdir()):
        clients = _read_csv(path / "clients.csv")
        outcomes = {row["mode"]: row for row in _read_csv(path / "validation.csv")}
        for cid in sorted({int(row["client_id"]) for row in clients}):
            m0, mb = (next(row for row in clients if int(row["client_id"]) == cid and row["mode"] == mode)
                      for mode in ("M0", "MB-Observe"))
            if m0["state_sha256"] != mb["state_sha256"] or m0["local_steps"] != mb["local_steps"]:
                raise ValueError(f"Fixed-work pair mismatch at seed {path.name}, client {cid}")
            if outcomes["M0"]["global_state_sha256"] != outcomes["MB-Observe"]["global_state_sha256"]:
                raise ValueError(f"Fixed-work aggregate mismatch at seed {path.name}")
            fixed.append({
                "seed": int(path.name), "client_id": cid, "local_steps_each": int(m0["local_steps"]),
                "paired_state_sha256": m0["state_sha256"],
                "m0_local_seconds": float(m0["local_wall_seconds"]), "mb_local_seconds": float(mb["local_wall_seconds"]),
                "paired_delta_seconds": float(mb["local_wall_seconds"]) - float(m0["local_wall_seconds"]),
                "mb_exclusive_monitor_seconds": float(mb["monitor_wall_seconds"]),
                "mb_accumulate_cpu_seconds": float(mb["mb_accumulate_cpu_seconds"]),
                "mb_accumulate_device_seconds": float(mb["mb_accumulate_device_seconds"]),
                "mb_predictor_and_control_seconds": float(mb["predictor_and_control_seconds"]),
                "paired_final_sha256": outcomes["M0"]["global_state_sha256"],
                "m0_final_loss": float(outcomes["M0"]["loss"]), "mb_final_loss": float(outcomes["MB-Observe"]["loss"]),
            })
    _write_tables(root, {"development_summary": runs, "screening_seed_summary": _seed_summary(runs, "02_screening"),
                         "fixed_budget_seed_summary": _seed_summary(runs, "04_fixed_budget"), "client_fairness_all": fair,
                         "fixed_work_pairing": fixed, "dynamic_rounds": dynamic})
    return runs, fixed, dynamic
def plot(root, runs, fixed, dynamic):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figures = root / "figures"
    figures.mkdir()
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})

    def save(fig, name):
        with (figures / f"{name}.png").open("xb") as stream:
            fig.savefig(stream, format="png", bbox_inches="tight", dpi=160)
        plt.close(fig)

    preflight = _read_csv(root / "01_preflight" / "precheck.csv")
    policies = ("R0", "RA", "RB")
    columns = [(monitor, agg) for monitor in ("M0", "MF", "MB", "MS") for agg in ("AVG", "NOVA")]
    by_cell = {(r["policy"], r["monitor"], r["aggregation"]): r for r in preflight}
    fig, ax = plt.subplots(figsize=(10, 3.1), layout="constrained")
    ax.imshow([[by_cell[(policy, *key)]["resource_feasible"] == "True" for key in columns]
               for policy in policies], cmap=matplotlib.colors.ListedColormap(["#f0cabf", "#a3d5bb"]), vmin=0, vmax=1)
    for y, policy in enumerate(policies):
        for x, key in enumerate(columns):
            row = by_cell[(policy, *key)]
            outcome = "Feasible" if row["resource_feasible"] == "True" else "Infeasible"
            ax.text(x, y, f"{outcome}\nK={row['participant_count']}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(columns)), [f"{m}\n{a}" for m, a in columns])
    ax.set_yticks(range(len(policies)), policies)
    ax.set_title("Analytical preflight | 10 registered clients | minimum 6")
    ax.grid(False)
    save(fig, "preflight_24_cells")

    screening = [r for r in runs if r["batch"] == "02_screening"]
    arms = list(dict.fromkeys(r["arm"] for r in screening))
    colors = dict(zip(arms, plt.get_cmap("tab10").colors))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for arm in arms:
        trajectories = [_read_csv(root / "02_screening" / str(row["seed"]) / arm / "opportunities.csv")
                        for row in screening if row["arm"] == arm]
        ticks = [int(r["opportunity_id"]) for r in trajectories[0]]
        for ax, metric in zip(axes, ("accuracy", "validation_loss")):
            for path in trajectories:
                ax.plot(ticks, [float(r[metric]) for r in path], color=colors[arm], alpha=0.15, linewidth=0.9)
            ax.plot(ticks, [mean(float(row[metric]) for row in point) for point in zip(*trajectories)],
                    color=colors[arm], label=arm)
            ax.set_xlabel("Opportunity")
    axes[0].set_ylabel("Validation accuracy")
    axes[1].set_ylabel("Validation loss")
    axes[1].legend(fontsize=8)
    fig.suptitle("IID screening | three development seeds")
    save(fig, "screening_accuracy_loss")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for arm in arms:
        trajectories = [_read_csv(root / "02_screening" / str(row["seed"]) / arm / "opportunities.csv")
                        for row in screening if row["arm"] == arm]
        for axis, key, scale in zip(axes, ("cumulative_simulated_seconds", "cumulative_communication_bytes"), (1, 1e9)):
            for index, path in enumerate(trajectories):
                axis.step([float(row[key]) / scale for row in path],
                          [float(row["accuracy"]) for row in path], where="post",
                          color=colors[arm], alpha=0.52, label=arm if index == 0 else None)
            axis.set_ylabel("Validation accuracy")
    axes[0].set_xlabel("Cumulative simulated time (s)")
    axes[1].set_xlabel("Cumulative communication (GB, decimal)")
    axes[1].legend(fontsize=8)
    fig.suptitle("IID screening | individual development seeds")
    save(fig, "screening_accuracy_system_cost")
    fair_all = _read_csv(root / "client_fairness_all.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, arm in zip(axes, ("RB-B1-M0-AVG", "RB-B2-M0-AVG")):
        rows = [r for r in fair_all if r["batch"] == "02_screening" and r["arm"] == arm]
        by_seed = sorted({int(r["condition"]) for r in rows})
        for seed in by_seed:
            data = sorted((r for r in rows if int(r["condition"]) == seed), key=lambda r: int(r["client_id"]))
            ax.plot([int(r["client_id"]) for r in data], [int(r["aggregation_inclusions"]) for r in data],
                    label=f"Seed {seed}", marker="o", markersize=4)
        ax.set(xlabel="Registered client", ylabel="Aggregation inclusions / 20 opportunities", title=arm, ylim=(0, 21))
        ax.set_xticks(range(10))
        ax.legend()
    save(fig, "screening_inclusions")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for row in fixed:
        axes[0].plot([0, 1], [1000 * row["m0_local_seconds"], 1000 * row["mb_local_seconds"]],
                     color="#4d6c9b", alpha=0.24)
    axes[0].set_xticks([0, 1], ["M0", "MB-Observe"])
    axes[0].set(ylabel="Actual local wall time (ms)", title=f"Matched fingerprints | {len(fixed)} client pairs")
    keys = ("mb_exclusive_monitor_seconds", "mb_accumulate_cpu_seconds", "mb_accumulate_device_seconds",
            "mb_predictor_and_control_seconds")
    axes[1].boxplot([[1000 * r[key] for r in fixed] for key in keys])
    axes[1].set_xticks(range(1, 5), ["Exclusive", "CPU adds", "CUDA intervals", "Predictor/control"])
    axes[1].set(ylabel="Measured time (ms)", title="MB timing components")
    save(fig, "fixed_work_wall_time")

    bounded = [r for r in runs if r["batch"] == "04_fixed_budget"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, metric, label in zip(axes, ("accuracy", "loss", "training_steps_within_budget"),
                                 ("Validation accuracy", "Validation loss", "Executed SGD steps")):
        for seed in sorted({row["seed"] for row in bounded}):
            pair = [next(r for r in bounded if r["seed"] == seed and r["arm"] == arm)
                    for arm in ("RA-M0-AVG", "RA-MB-Observe-AVG")]
            ax.plot([0, 1], [r[metric] for r in pair], marker="o", label=str(seed))
        ax.set_xticks([0, 1], ["M0", "MB-Observe"])
        ax.set_ylabel(label)
    axes[2].legend(title="Seed", fontsize=8)
    fig.suptitle("Fixed end-to-end simulated budget | 150 s")
    save(fig, "fixed_budget_outcomes")
    scenes = list(dict.fromkeys(row["scene"] for row in dynamic))
    scene_titles = {
        "bottleneck_uplink_drop": "Bottleneck uplink drops",
        "bottleneck_uplink_recovery": "Bottleneck uplink recovers",
        "non_bottleneck_uplink_improvement": "Non-bottleneck uplink improves",
        "bottleneck_compute_drop": "Bottleneck compute slows",
        "simultaneous_resource_changes": "Multiple resources change",
    }
    dynamic_arms = ("RA-M0-AVG", "RB-B1-M0-AVG", "RB-B2-M0-AVG")
    fig, axes = plt.subplots(len(scenes), 3, figsize=(12, 12), layout="constrained")
    for i, scene in enumerate(scenes):
        for arm, style in zip(dynamic_arms, ("o-", "s--", "^:")):
            rows = [r for r in dynamic if r["scene"] == scene and r["arm"] == arm]
            ticks = [int(r["opportunity_id"]) for r in rows]
            for ax, values in zip(axes[i], ([float(r["round_seconds"]) for r in rows],
                                            [_optional(r["mean_wait_seconds"]) for r in rows],
                                            [len(json.loads(r["selected"])) for r in rows])):
                ax.plot(ticks, values, style, label=arm)
        for ax in axes[i]:
            ax.axvline(2, alpha=0.4, color="#666666")
            if scene == "simultaneous_resource_changes":
                ax.axvline(4, alpha=0.4, color="#666666")
            ax.set_xticks(range(1, 5))
        axes[i, 0].set_ylabel(scene_titles[scene], fontsize=8)
        axes[i, 2].set_ylim(0, 3.3)
    for ax, title in zip(axes[0], ("Synchronous round (s)", "Mean waiting (s)", "Selected clients")):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("Opportunity")
    axes[0, 2].legend(fontsize=7, loc="lower left")
    save(fig, "dynamic_events")

    dynamic_runs = [r for r in runs if r["batch"] == "05_dynamic"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for i, arm in enumerate(dynamic_arms):
        rows = [next(r for r in dynamic_runs if r["scenario"] == scene and r["arm"] == arm) for scene in scenes]
        for ax, metric in zip(axes, ("label_tv", "worst_client_accuracy")):
            ax.scatter([idx + 0.13 * (i - 1) for idx in range(len(scenes))], [r[metric] for r in rows], label=arm)
    for ax, ylabel in zip(axes, ("Selected vs global training label TV", "Worst client holdout accuracy")):
        ax.set_xticks(range(len(scenes)), [scene_titles[scene] for scene in scenes], rotation=28, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
    axes[1].legend(fontsize=8)
    fig.suptitle("Label Skew alpha=0.5 | 20 held-out examples per client")
    save(fig, "dynamic_label_shift")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if (args.run_dir / "figures").exists() or (args.run_dir / "development_summary.csv").exists():
        parser.error("analysis outputs already exist")
    plot(args.run_dir, *summarize(args.run_dir))


if __name__ == "__main__":
    main()
