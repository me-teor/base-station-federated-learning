"""Render small-scale Candidate diagnostics from the preserved experiment tables."""

import argparse
import csv
from pathlib import Path
from statistics import median

import yaml


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot(root: Path, figure_dir: Path | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = yaml.safe_load((root / "config.yaml").read_bytes())
    scenarios = tuple(cfg["scenarios"])
    arms = tuple(cfg["arms"])
    mb_arms = ("RA-MB-Observe-AVG", "RB-B2-MB-Observe-AVG")
    figure_dir = figure_dir or root / "figures"
    figure_dir.mkdir(exist_ok=False)

    def save(fig, name):
        with (figure_dir / f"{name}.png").open("xb") as stream:
            fig.savefig(stream, format="png", dpi=155, bbox_inches="tight")
        plt.close(fig)

    def rows(scene, arm, table):
        return _read(root / scene / arm / f"{table}.csv")

    for x, label, mult, name in (
        ("opportunity_id", "Pre-registered opportunity", 1, "accuracy_opportunity"),
        ("cumulative_simulated_seconds", "Cumulative simulated time (s)", 1, "accuracy_simulated_time"),
        ("cumulative_communication_bytes", "Cumulative communication (GB)", 1e-9, "accuracy_communication"),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), sharey=True)
        for scene, ax in zip(scenarios, axes.flat):
            for arm in arms:
                records = rows(scene, arm, "opportunities")
                ax.plot([float(row[x]) * mult for row in records],
                        [100 * float(row["accuracy"]) for row in records], marker="o", ms=3, label=arm)
            ax.set_title(scene.replace("_", " "))
            if x == "opportunity_id":
                ax.set_xticks(range(1, cfg["opportunities"] + 1))
            ax.grid(alpha=.2)
        fig.supxlabel(label, y=.14)
        fig.supylabel("Validation accuracy (%)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False, fontsize=8)
        fig.subplots_adjust(bottom=.22, left=.085, hspace=.36)
        save(fig, name)

    scene = "temporary_unavailability"
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
    for arm, ax in zip(mb_arms, axes[0]):
        records = rows(scene, arm, "scheduler_decisions")
        for cid in range(3):
            points = [row for row in records if int(row["client_id"]) == cid]
            ax.plot([int(r["opportunity_id"]) for r in points],
                    [int(r["cap"]) if r["selected"] == "True" else 0 for r in points],
                    "o-", label=f"Client {cid}")
        ax.set_title(arm)
        ax.set_ylabel("Dispatched epochs")
        ax.legend(frameon=False)
    for arm, ax in zip(("RB-B1-M0-AVG", "RB-B2-M0-AVG"), axes[1]):
        records = rows(scene, arm, "scheduler_decisions")
        for cid in range(3):
            points = [row for row in records if int(row["client_id"]) == cid]
            ax.plot([int(r["opportunity_id"]) for r in points], [float(r["deficit_after"]) for r in points], "o-")
        ax.set_title(arm)
        ax.set_ylabel("Participation deficit")
        ax.set_xlabel("Opportunity")
        ax.set_xticks(range(1, cfg["opportunities"] + 1))
    fig.tight_layout()
    save(fig, "epochs_and_participation_deficit")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for arm, ax in zip(mb_arms, axes):
        for index, scene in enumerate(scenarios):
            records = rows(scene, arm, "communication_ledger")
            uploads = sum(int(r["successful_uploads_this_opportunity"]) for r in records)
            aggregates = sum(int(r["successful_aggregations_this_opportunity"]) for r in records)
            ax.barh(index-.15, uploads, height=.28, color="#2763a1", label="Uploads" if not index else None)
            ax.barh(index+.15, aggregates, height=.28, color="#bd5929", label="Aggregations" if not index else None)
        ax.set_yticks(range(len(scenarios)), [name.replace("_", " ") for name in scenarios])
        ax.set_title(arm)
        ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "successful_uploads_and_aggregations")

    dynamic = ("temporary_unavailability", "bottleneck_bandwidth_drop", "non_bottleneck_improvement")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.1), sharex=True)
    for scene, ax, dispatch in zip(dynamic, axes[0], axes[1]):
        ids = range(1, cfg["opportunities"] + 1)
        for label, arm, color in zip(("RA", "RB-B2"), mb_arms, ("#2763a1", "#23806f")):
            records = {int(row["opportunity_id"]): row for row in rows(scene, arm, "rounds")}
            # A preflight skip leaves an actual gap in the sequence of communication rounds.
            for field, style, series in (("round_seconds", "o-", "round"), ("max_wait_seconds", "x--", "max wait")):
                ax.plot(ids, [float(records[i][field]) if i in records else float("nan") for i in ids],
                        style, color=color, label=f"{label} {series}")
            decision = rows(scene, arm, "scheduler_decisions")
            for cid in range(3):
                points = [r for r in decision if int(r["client_id"]) == cid]
                dispatch.plot([int(r["opportunity_id"]) for r in points],
                              [int(r["cap"]) if r["selected"] == "True" else 0 for r in points],
                              marker="o", linestyle="-" if arm == mb_arms[0] else "--", color=f"C{cid}")
        ax.set_title(scene.replace("_", " "))
        ax.set_ylabel("Round / max wait (s)")
        dispatch.set_ylabel("Dispatched epochs")
        dispatch.set_xlabel("Opportunity")
        dispatch.set_xticks(range(1, cfg["opportunities"] + 1))
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.55, .8))
    axes[1, 0].text(.02, .98, "RA solid · RB-B2 dashed\nClients 0 / 1 / 2: blue / orange / green",
                    ha="left", va="top", fontsize=7, transform=axes[1, 0].transAxes,
                    bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
    fig.tight_layout()
    save(fig, "dynamic_dispatch_and_synchronous_wait")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    values = [row for scene in scenarios for arm in mb_arms for row in rows(scene, arm, "clients")
              if row.get("monitor_wall_seconds")]
    fields = ("monitor_wall_seconds", "mb_cpu_seconds", "mb_device_seconds")
    labels = ("Exclusive boundary wall", "CPU submission", "GPU accumulation")
    for index, (field, label) in enumerate(zip(fields, labels)):
        costs = [1000 * median(float(row[field]) for row in values if int(row["client_id"]) == cid)
                 for cid in range(3)]
        ax.bar([cid + (index-1)*.23 for cid in range(3)], costs, width=.22, label=label)
    ax.set_xticks(range(3), [f"Client {cid}" for cid in range(3)])
    ax.set_ylabel("Median real cost per participation (ms)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "mb_observe_actual_monitoring_cost")

    fig, ax = plt.subplots(figsize=(8.5, 2.65))
    ax.axis("off")
    headers = ("MB-Observe", "MB-GainStop")
    lines = (
        "Train within cap  →  record each path Loss  →  stop at cap\nExecuted in the paired CIFAR-10 diagnostic",
        "Finish epoch 2  →  causal gain check if budget remains  →  stop or continue\nController tested only. Natural nonpositive coverage insufficient.",
    )
    for i, (head, line) in enumerate(zip(headers, lines)):
        top = .89 - i*.45
        ax.text(.02, top, head, fontsize=12, fontweight="bold", transform=ax.transAxes)
        ax.text(.02, top-.1, line, fontsize=10, va="top", linespacing=1.5, transform=ax.transAxes)
    save(fig, "mb_observe_vs_gainstop_protocol")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    plot(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
