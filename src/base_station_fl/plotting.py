"""Plot validation curves from completed runs and their original CSV logs."""

import csv
import json
from collections import defaultdict
from pathlib import Path


def plot_run_curves(run_dirs: list[Path], output_dir: Path) -> None:
    """Plot validation and available drift metrics without overwriting existing PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[str, list[tuple[dict, list[dict]]]] = defaultdict(list)
    for run_dir in run_dirs:
        with (run_dir / "metadata.json").open(encoding="utf-8") as stream:
            info = json.load(stream)
        if info["status"] != "completed":
            raise ValueError(f"Cannot plot incomplete run {run_dir}")
        with (run_dir / "rounds.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != info["rounds"]:
            raise ValueError(f"Round log length does not match run metadata: {run_dir}")
        groups[info["group"]].append((info, rows))

    plots = (
        ("global_val_accuracy", "Validation accuracy (%)", "fedavg_accuracy_round.png", 100),
        ("global_val_loss", "Validation loss", "fedavg_loss_round.png", 1),
    )
    if all("mean_model_drift" in row for runs in groups.values() for _, rows in runs for row in rows):
        plots += (("mean_model_drift", "Mean client model drift (L2)", "model_drift_round.png", 1),)
    fedstop_logs = [run / "fedstop_epochs.csv" for run in run_dirs if (run / "fedstop_epochs.csv").is_file()]
    trace_plots = [
        (log, "" if len(fedstop_logs) == 1 else "_" + log.parent.name)
        for log in fedstop_logs
    ]
    filenames = [filename for _, _, filename, _ in plots] + [
        filename for _, suffix in trace_plots for filename in _trace_filenames(suffix)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        if (output_dir / filename).exists():
            raise FileExistsError(output_dir / filename)

    for field, ylabel, filename, scale in plots:
        fig, axes = plt.subplots(
            1, len(groups), figsize=(4.4 * len(groups), 3.8),
            sharey=True, squeeze=False, layout="constrained",
        )
        try:
            for axis, (group, runs) in zip(axes[0], groups.items()):
                for info, rows in sorted(runs, key=lambda run: run[0]["local_epochs"]):
                    axis.plot(
                        [int(row["round"]) for row in rows],
                        [float(row[field]) * scale for row in rows],
                        marker="o", markersize=3, label=info["algorithm"],
                    )
                axis.set(title=group, xlabel="Communication round")
                axis.set_xticks(sorted({int(row["round"]) for _, rows in runs for row in rows}))
                axis.grid(alpha=0.25)
                axis.legend()
            axes[0][0].set_ylabel(ylabel)
            with (output_dir / filename).open("xb") as stream:
                fig.savefig(stream, format="png", dpi=180)
        finally:
            plt.close(fig)

    for log, suffix in trace_plots:
        _plot_fedstop_trace(plt, log, output_dir, suffix)


def _trace_filenames(suffix: str) -> tuple[str, str]:
    return f"fedstop_stop_epochs{suffix}.png", f"fedstop_epoch_gain{suffix}.png"


def _plot_fedstop_trace(plt, log: Path, output_dir: Path, suffix: str) -> None:
    rows: dict[int, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with log.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows[int(row["client_id"])][int(row["round"])].append(row)
    if not rows:
        raise ValueError(f"FedStop epoch log is empty: {log}")
    for participations in rows.values():
        for trace in participations.values():
            trace.sort(key=lambda row: int(row["epoch"]))
            if trace[-1]["stop_reason"] == "continue":
                raise ValueError(f"FedStop epoch trace is incomplete: {log}")

    stop_name, gain_name = _trace_filenames(suffix)
    fig, axes = plt.subplots(
        1, len(rows), figsize=(max(6.8, 3.3 * len(rows)), 4),
        sharey=True, squeeze=False, layout="constrained",
    )
    try:
        rounds = sorted({r for participations in rows.values() for r in participations})
        cap = max(int(trace[-1]["epoch"]) for part in rows.values() for trace in part.values())
        for axis, (client, participations) in zip(axes[0], sorted(rows.items())):
            client_rounds = sorted(participations)
            axis.plot(client_rounds, [int(participations[r][-1]["epoch"]) for r in client_rounds],
                      marker="o")
            axis.set(title=f"Client {client}", xlabel="Communication round",
                     xticks=rounds, yticks=range(1, cap + 1), ylim=(0.8, cap + 0.2))
            axis.grid(alpha=0.25)
        axes[0][0].set_ylabel("Local epochs executed")
        with (output_dir / stop_name).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=180)
    finally:
        plt.close(fig)

    fig, axes = plt.subplots(
        2, len(rows), figsize=(max(7, 4.8 * len(rows)), 6.2),
        sharex="col", squeeze=False, layout="constrained",
    )
    try:
        for column, (client, participations) in enumerate(sorted(rows.items())):
            gains, drift = axes[:, column]
            for round_number, trace in sorted(participations.items()):
                epochs = [int(row["epoch"]) for row in trace]
                line, = gains.plot(epochs, [float(row["net_gain"]) for row in trace],
                                   marker="o", label=f"Round {round_number}")
                gains.plot([epoch + 1 for epoch in epochs],
                           [float(row["predicted_next_epoch_gain"]) for row in trace],
                           marker="x", linestyle="--", color=line.get_color())
                drift.plot(epochs, [float(row["drift_norm"]) for row in trace],
                           marker="o", color=line.get_color())
            maximum = max(int(trace[-1]["epoch"]) for trace in participations.values())
            gains.set_title(f"Client {client}")
            gains.axhline(0, color="gray", linewidth=0.8)
            gains.legend(title="Solid observed · Dashed expected", fontsize=8, title_fontsize=8)
            drift.set(xlabel="Local epoch", xticks=range(1, maximum + 2))
            gains.grid(alpha=0.25)
            drift.grid(alpha=0.25)
        axes[0][0].set_ylabel("Marginal net gain")
        axes[1][0].set_ylabel("Model drift (L2)")
        with (output_dir / gain_name).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=180)
    finally:
        plt.close(fig)
