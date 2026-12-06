"""Plot simulated timing and byte counters from the saved scenario CSVs."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from textwrap import fill


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _save(plt, figure, path: Path) -> None:
    try:
        with path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=155)
    finally:
        plt.close(figure)


def _round_caption(number: int, labels: dict) -> str:
    # JSON metadata stores YAML's integer round keys as strings.
    label = labels.get(str(number))
    return f"R{number}: {label}" if label else f"R{number}"


def plot_simulations(runs: list[Path], output_dir: Path) -> None:
    """Generate the seven stage-four figures without modifying the CSVs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    datasets = []
    for run in runs:
        with (run / "metadata.json").open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        datasets.append((metadata, _read_rows(run / "rounds.csv"), _read_rows(run / "clients.csv")))
    output_dir.mkdir(parents=True, exist_ok=False)
    components = (
        ("upload_time", "Uplink time (s)", "client_upload_time.png"),
        ("download_time", "Downlink time (s)", "client_download_time.png"),
        ("computation_time", "Simulated compute time (s)", "client_computation_time.png"),
    )
    columns = min(3, len(datasets))
    for field, ylabel, filename in components:
        rows = (len(datasets) + columns - 1) // columns
        figure, axes = plt.subplots(
            rows, columns, figsize=(4.2 * columns, 2.65 * rows),
            sharey=True, squeeze=False, layout="constrained",
        )
        for axis, (info, _, clients) in zip(axes.flat, datasets):
            number = info["representative_round"]
            rows_at_round = [row for row in clients if int(row["round"]) == number]
            ids = [int(row["client_id"]) for row in rows_at_round]
            axis.bar(ids, [float(row[field]) for row in rows_at_round])
            labels = info.get("plot_round_labels", {})
            caption = _round_caption(number, labels)
            title = f"{info['label']}\n{caption}" if str(number) in labels else f"{info['label']} ({caption})"
            axis.set(title=title, xlabel="Client ID", xticks=ids)
            axis.grid(axis="y", alpha=0.25)
        for axis in list(axes.flat)[len(datasets):]:
            axis.set_visible(False)
        figure.supylabel(ylabel)
        _save(plt, figure, output_dir / filename)

    tracks = (
        ("simulated_round_time", "Simulated round time (s)", "simulated_round_time.png", 1),
        ("average_waiting_time", "Average barrier wait (s)", "average_waiting_time.png", 1),
        ("cumulative_communication_bytes", "Cumulative payload (GB)", "cumulative_communication.png", 1e9),
    )
    longest = max(len(rounds) for _, rounds, _ in datasets)
    short = [data for data in datasets if len(data[1]) < longest / 3]
    long = [data for data in datasets if len(data[1]) >= longest / 3]
    horizon_groups = (short, long) if short else (long,)
    markers = ("o", "s", "^", "d", "v", "P", "X", "<", ">")
    for field, ylabel, filename, scale in tracks:
        figure, axes = plt.subplots(
            1, len(horizon_groups), figsize=(7.2 * len(horizon_groups), 4.1),
            squeeze=False, layout="constrained",
        )
        for axis, group in zip(axes[0], horizon_groups):
            shared = defaultdict(list)
            for info, rounds, _ in group:
                coordinates = tuple((int(row["round"]), float(row[field]) / scale) for row in rounds)
                shared[coordinates].append(info["label"])
            for index, (coordinates, labels) in enumerate(shared.items()):
                x, y = zip(*coordinates)
                axis.plot(
                    x, y, label=fill(" / ".join(labels), width=35), marker=markers[index % len(markers)],
                    markevery=max(1, len(x) // 12), linewidth=1.5, markersize=4,
                )
            axis.set(xlabel="Communication round", ylabel=ylabel)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=0.25)
            axis.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        _save(plt, figure, output_dir / filename)

    dynamic = [(info, clients) for info, _, clients in datasets if info["event_clients"]]
    if not dynamic:
        return
    figure, axes = plt.subplots(
        len(dynamic), 2, figsize=(11, 2.8 * len(dynamic)),
        squeeze=False, layout="constrained",
    )
    for (link_axis, compute_axis), (info, clients) in zip(axes, dynamic):
        for client_id in info["event_clients"]:
            trace = [row for row in clients if int(row["client_id"]) == client_id]
            if not trace:
                continue
            rounds = [int(row["round"]) for row in trace]
            line, = link_axis.step(
                rounds, [float(row["uplink_rate_mbps"]) if row["uplink_available"] == "True" else 0 for row in trace],
                where="post", label=f"C{client_id} uplink",
            )
            link_axis.step(
                rounds,
                [float(row["downlink_rate_mbps"]) if row["downlink_available"] == "True" else 0 for row in trace],
                where="post", linestyle="--", color=line.get_color(), label=f"C{client_id} downlink",
            )
            compute_axis.step(
                rounds, [float(row["speed_multiplier"]) / float(row["load_factor"]) for row in trace],
                where="post", label=f"C{client_id}",
            )
        labels = info.get("plot_round_labels", {})
        title = info["label"]
        if labels:
            captions = [_round_caption(number, labels) for number in sorted(map(int, labels))]
            title += "\n" + " · ".join(captions)
        link_axis.set(title=title, ylabel="Available rate (Mbps)", xlabel="Round")
        compute_axis.set(title=title, ylabel="Effective compute multiplier", xlabel="Round")
        for axis in (link_axis, compute_axis):
            axis.grid(alpha=0.25)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8)
    _save(plt, figure, output_dir / "dynamic_network.png")
