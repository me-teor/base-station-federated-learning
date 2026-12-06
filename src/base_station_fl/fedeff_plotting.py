"""Figures for live closed-loop logs and separate analytical FedEff studies."""

import csv
import json
from pathlib import Path


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _save(plt, figure, path):
    try:
        with path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=160)
    finally:
        plt.close(figure)


def _load_run(path: Path) -> tuple[str, list[dict], list[dict]]:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata["status"] != "completed" or metadata.get("resource_mode") not in ("static", "dynamic", "fixed"):
        raise ValueError(f"Expected a completed resource-accounted training run: {path}")
    return metadata["algorithm"], _read(path / "rounds.csv"), _read(path / "clients.csv")


def plot_training(static: list[Path], dynamic: Path, output: Path) -> None:
    """Plot paired static runs, with the dynamic extension in its own figure."""
    plt = _matplotlib()
    runs = [_load_run(path) for path in static]
    if {label for label, _, _ in runs} != {"FedAvg-E1", "FedAvg-E3", "FedAvg-E5", "FedEff-Capped Static"}:
        raise ValueError("Provide the four paired static training configurations")
    dynamic_name, dynamic_rounds, dynamic_clients = _load_run(dynamic)
    if dynamic_name != "FedEff-Dynamic":
        raise ValueError("Provide FedEff-Dynamic as the dynamic run")
    output.mkdir(parents=True, exist_ok=False)
    curves = (
        ("round", "global_val_accuracy", "Communication round", "Validation accuracy (%)", 1, 100, "accuracy_round.png"),
        ("round", "global_val_loss", "Communication round", "Validation loss", 1, 1, "loss_round.png"),
        ("cumulative_simulated_time", "global_val_accuracy", "Cumulative simulated time (s)", "Validation accuracy (%)",
         1, 100, "accuracy_simulated_time.png"),
        ("cumulative_communication_bytes", "global_val_accuracy", "Cumulative model payload (GB)",
         "Validation accuracy (%)", 1e-9, 100, "accuracy_communication.png"),
    )
    for x, y, xlabel, ylabel, xscale, yscale, filename in curves:
        fig, axis = plt.subplots(figsize=(6.3, 4.1), layout="constrained")
        for name, rounds, _ in runs:
            axis.plot([float(row[x]) * xscale for row in rounds], [float(row[y]) * yscale for row in rounds],
                      marker="o", label=name)
        axis.set(xlabel=xlabel, ylabel=ylabel, title="CIFAR-10 static resource comparison")
        if x == "round":
            axis.set_xticks(sorted({int(row[x]) for _, rounds, _ in runs for row in rounds}))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        _save(plt, fig, output / filename)

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), constrained_layout=True)
    last = None
    limit = max(int(row["executed_epochs"]) for _, _, clients in runs for row in clients)
    for axis, (name, rounds, clients) in zip(axes.flat, runs, strict=True):
        ids = sorted({int(row["client_id"]) for row in clients})
        times = [int(row["round"]) for row in rounds]
        epochs = {(int(row["client_id"]), int(row["round"])): int(row["executed_epochs"]) for row in clients}
        last = axis.imshow([[epochs[i, r] for r in times] for i in ids], cmap="Blues", vmin=0, vmax=limit, aspect="auto")
        for j, cid in enumerate(ids):
            for k, r in enumerate(times):
                n = epochs[cid, r]
                axis.text(k, j, str(n), ha="center", va="center", color="white" if n > 0.6 * limit else "black")
        axis.set(title=name, xlabel="Communication round", ylabel="Client",
                 xticks=range(len(times)), xticklabels=times, yticks=range(len(ids)), yticklabels=ids)
    fig.colorbar(last, ax=axes, label="Executed epochs")
    _save(plt, fig, output / "static_client_epochs.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for axis, (column, ylabel) in zip(axes, (
        ("simulated_round_time", "Simulated round time (s)"),
        ("average_waiting_time", "Average barrier wait (s)"),
    )):
        for name, rounds, _ in runs:
            axis.plot([int(row["round"]) for row in rounds], [float(row[column]) for row in rounds],
                      marker="o", label=name)
        axis.set(xlabel="Communication round", ylabel=ylabel, xticks=[int(r["round"]) for r in runs[0][1]])
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    _save(plt, fig, output / "static_round_time_waiting.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    event_rounds = [
        int(now["round"]) for before, now in zip(dynamic_rounds, dynamic_rounds[1:])
        if before["resource_version"] != now["resource_version"]
    ]
    for axis, (field, ylabel) in zip(axes, (("executed_epochs", "Executed epochs"), ("local_steps", "Actual SGD steps"))):
        for cid in sorted({int(row["client_id"]) for row in dynamic_clients}):
            trace = [row for row in dynamic_clients if int(row["client_id"]) == cid]
            axis.plot([int(row["round"]) for row in trace], [int(row[field]) for row in trace],
                      marker="o", label=f"Client {cid}")
        for number in event_rounds:
            axis.axvline(number, color="gray", linestyle="--", alpha=0.65)
        axis.set(xlabel="Communication round", ylabel=ylabel, xticks=[int(row["round"]) for row in dynamic_rounds])
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    fig.suptitle("FedEff-Dynamic · dashed line marks a resource change")
    _save(plt, fig, output / "dynamic_epochs_steps.png")


def plot_analysis(rows: list[dict], output: Path) -> None:
    """Visualize budgets and feasibility without using training metrics."""
    plt = _matplotlib()
    output.mkdir(parents=True, exist_ok=False)
    scenarios = tuple(dict.fromkeys(row["scenario"] for row in rows))
    edfs = sorted({row["edf"] for row in rows})
    by = {(row["scenario"], row["edf"], row["client_id"]): row for row in rows}
    clients = sorted({row["client_id"] for row in rows})
    def series(scenario, field):
        return [by[(scenario, edf, clients[0])][field] for edf in edfs]

    for field, ylabel, filename in (
        ("ert", "Estimated round time (s)", "edf_ert.png"),
        ("infeasible_client_count", "Infeasible clients", "infeasible_clients.png"),
    ):
        fig, axis = plt.subplots(figsize=(6.2, 4.1), layout="constrained")
        for scenario in scenarios:
            axis.plot(edfs, series(scenario, field), marker="o", label=scenario.capitalize())
        axis.set(xlabel="EDF", ylabel=ylabel, xticks=edfs, title="Analytical resource study")
        if field == "infeasible_client_count":
            axis.set_yticks(range(len(clients) + 1))
        axis.grid(alpha=0.25)
        axis.legend()
        _save(plt, fig, output / filename)

    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.8 * len(scenarios), 3.8),
                             sharex=True, layout="constrained", squeeze=False)
    max_absolute = max(abs(row["raw_epochs"]) for row in rows)
    for axis, scenario in zip(axes[0], scenarios):
        matrix = [[by[(scenario, edf, cid)]["raw_epochs"] for edf in edfs] for cid in clients]
        mesh = axis.imshow(matrix, cmap="coolwarm", vmin=-max_absolute, vmax=max_absolute, aspect="auto")
        for i, cid in enumerate(clients):
            for j, edf in enumerate(edfs):
                row = by[(scenario, edf, cid)]
                raw, allowed = row["raw_epochs"], row["allowed_epochs"]
                caption = f"{raw} ×" if allowed is None else f"{raw}→{allowed}" if raw != allowed else str(raw)
                axis.text(j, i, caption, ha="center", va="center", fontsize=9,
                          color="white" if abs(raw) > max_absolute * 0.7 else "black")
        axis.set(title=scenario.capitalize(), xlabel="EDF", ylabel="Client",
                 xticks=range(len(edfs)), xticklabels=edfs, yticks=range(len(clients)), yticklabels=clients)
    fig.colorbar(mesh, ax=axes, label="Raw epochs")
    fig.suptitle("Raw → allowed epochs · × marks an infeasible assignment")
    _save(plt, fig, output / "edf_epoch_heatmap.png")

    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.6 * len(scenarios), 3.7),
                             layout="constrained", squeeze=False)
    for axis, scenario in zip(axes[0], scenarios):
        axis.plot(edfs, series(scenario, "ert"), marker="o", label="ERT")
        axis.plot(edfs, series(scenario, "t_feasible"), linestyle="--", label="Minimum feasible time")
        axis.set(title=scenario.capitalize(), xlabel="EDF", ylabel="Time (s)", xticks=edfs)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    _save(plt, fig, output / "ert_vs_feasible_time.png")
