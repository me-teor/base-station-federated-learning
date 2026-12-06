"""Plot the independent audit trajectory diagnostics and component timings."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median


COLORS = {"M0": "#697787", "MF": "#2763a1", "MB": "#bd5929", "MS": "#23806f"}


def plot_diagnostic(output: Path, traces: list[dict], costs: list[dict],
                    errors: list[dict], calibration: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    audit = [row for row in traces if row["role"] == "audit"]
    observed = [row for row in costs if row["role"] == "audit"]
    signed = [row for row in errors if row["role"] == "audit"]
    clients = sorted({row["client_id"] for row in audit})
    modes = ("MF", "MB", "MS")

    def save(fig, name: str) -> None:
        fig.tight_layout()
        with (output / name).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(clients), sharex=True, figsize=(10, 3.5), squeeze=False)
    for cid, ax in zip(clients, axes[0]):
        for mode in modes:
            points = [(row["epoch"], row["loss"]) for row in audit
                      if row["client_id"] == cid and row["mode"] == mode and row["loss"] is not None]
            if points:
                x, y = zip(*points)
                ax.plot(x, y, marker="o", color=COLORS[mode], label=mode)
        ax.set_title(f"Client {cid}")
        ax.set_xlabel("Epoch boundary")
    axes[0, 0].set_ylabel("Cross-entropy")
    axes[0, -1].legend(frameon=False)
    save(fig, "loss_trajectories.png")

    for metric, ylabel, name in (
        ("loss", "Signed error versus full boundary loss", "loss_bias.png"),
        ("marginal_loss_decrease", "Signed error in marginal loss decrease", "marginal_decrease_errors.png"),
    ):
        fig, ax = plt.subplots(figsize=(6, 3.8))
        groups = [[row["signed_error"] for row in signed if row["metric"] == metric and row["mode"] == mode]
                  for mode in modes]
        plot = ax.boxplot(groups, tick_labels=modes, patch_artist=True)
        for box, mode in zip(plot["boxes"], modes):
            box.set_facecolor(COLORS[mode])
            box.set_alpha(0.65)
        ax.axhline(0, color="#697787", linewidth=1)
        ax.set_ylabel(ylabel)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    all_modes = ("M0", *modes)
    groups = [[row["operation_wall_seconds"] * 1000 for row in observed
               if row["mode"] == mode and row["epoch"] > 0] for mode in all_modes]
    plot = ax.boxplot(groups, tick_labels=all_modes, patch_artist=True)
    for box, mode in zip(plot["boxes"], all_modes):
        box.set_facecolor(COLORS[mode])
        box.set_alpha(0.65)
    ax.set_yscale("log")
    ax.set_ylabel("Synchronized operation wall time (ms)")
    save(fig, "actual_monitoring_cost.png")

    blocks = defaultdict(float)
    for row in observed:
        blocks[row["client_id"], row["mode"], row["repeat"]] += row["monitor_wall_seconds"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for index, mode in enumerate(modes):
        vals = [median(val * 1000 for (client, m, _), val in blocks.items() if client == cid and m == mode)
                for cid in clients]
        ax.bar([cid + (index - 1) * .23 for cid in clients], vals, width=.22, color=COLORS[mode], label=mode)
    ax.set_xticks(clients, [f"Client {i}" for i in clients])
    ax.set_ylabel("Median cumulative RTX 4060 time (ms)")
    ax.legend(frameon=False)
    save(fig, "client_monitoring_cost.png")

    fig, axes = plt.subplots(1, len(clients), sharex=True, figsize=(11, 3.7), squeeze=False)
    for cid, ax in zip(clients, axes[0]):
        for mode in modes:
            rows = [row for row in calibration if row["client_id"] == cid and row["mode"] == mode]
            epochs = sorted({row["epoch"] for row in rows})
            for field, linestyle, label in (
                ("actual_modeled_monitor_seconds", "-", f"{mode} audit median"),
                ("monitor_budget_upper_seconds", "--", f"{mode} upper"),
            ):
                values = [[row[field] for row in rows if row["epoch"] == k and row[field] is not None] for k in epochs]
                ax.plot(epochs, [median(items) if items else float("nan") for items in values], linestyle,
                        color=COLORS[mode], label=label)
        ax.set_title(f"Client {cid} · simulated tier")
        ax.set_xlabel("Epoch boundary")
    axes[0, 0].set_ylabel("Cumulative modeled monitoring (s)")
    axes[0, -1].legend(frameon=False, fontsize=7)
    save(fig, "monitoring_prediction_vs_actual.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for mode in modes:
        records = [row for row in signed if row["metric"] == "loss" and row["mode"] == mode]
        epochs = sorted({row["epoch"] for row in records})
        vals = [mean(row["absolute_error"] for row in records if row["epoch"] == k) for k in epochs]
        ax.plot(epochs, vals, marker="o", label=mode, color=COLORS[mode])
    ax.set_xlabel("Epoch boundary")
    ax.set_ylabel("Loss MAE versus full boundary")
    ax.legend(frameon=False)
    save(fig, "error_by_epoch.png")
