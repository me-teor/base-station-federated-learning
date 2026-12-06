"""Analyze only the complete authorized Stage 7B-1 stratum."""

import argparse
import json
import subprocess
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import yaml

from .candidate_experiment import _json, _write_tables
from .local_manual_approval import MODE, canonical
from .stage7b1 import ARMS, SEEDS, STAGE, _inputs, _read, _sha_file, _sheet, require, reviewed_scope
from .stage7b1_feasibility_report import append_seed_feasibility


SUMMARY_METRICS = (
    "accuracy", "loss", "macro_f1", "balanced_accuracy", "simulated_seconds", "communication_bytes",
    "sgd_steps", "successful_uploads", "aggregation_count", "worst_client_accuracy", "label_tv",
    "min_client_participation", "max_client_exclusion", "monitor_wall_seconds", "local_wall_seconds", "real_run_wall_seconds",
)


def _stats(values):
    values = [value for value in values if value is not None]
    return len(values), mean(values) if values else None, stdev(values) if len(values) > 1 else None


def _arm_summaries(records):
    summaries = []
    for arm in ARMS:
        subset = [row for row in records if row["arm"] == arm]
        hits = sum(row["target_status"] == "reached" for row in subset)
        summary = {"arm": arm, "seed_count": len(subset), "reached_count": hits,
                   "right_censored_count": len(subset) - hits, "right_censored_rate": (len(subset) - hits) / len(subset),
                   "protocol_terminal_count": sum(row["status"] == "protocol_infeasible" for row in subset)}
        for key in (*SUMMARY_METRICS, "time_to_accuracy_seconds", "communication_to_accuracy_bytes"):
            total, avg, sigma = _stats([row[key] for row in subset])
            summary.update({f"{key}_n": total, f"{key}_mean": avg, f"{key}_std": sigma})
        summaries.append(summary)
    return summaries


def _number(row, key):
    return float(row[key]) if row is not None and row.get(key) not in ("", None) else None


def _paired_endpoints(root, config):
    endpoints = {}
    for seed in SEEDS:
        for arm in ARMS:
            table = _sheet(root / f"seed_{seed}" / arm / "matched_endpoints.csv")
            endpoints[seed, arm] = {(row["axis"], float(row["target"])): row for row in table}
    registry = set(next(iter(endpoints.values())))
    require(all(set(table) == registry for table in endpoints.values()), "Missing registered endpoint coverage")
    detailed = []
    for left, right in combinations(ARMS, 2):
        for axis, target in sorted(registry):
            for seed in SEEDS:
                first, second = (endpoints[seed, arm][axis, target] for arm in (left, right))
                compared = first["status"] == second["status"] == "observed"
                acc_a, acc_b = _number(first, "accuracy"), _number(second, "accuracy")
                loss_a, loss_b = _number(first, "validation_loss"), _number(second, "validation_loss")
                f1_a, f1_b = _number(first, "macro_f1"), _number(second, "macro_f1")
                detailed.append({"seed": seed, "left_arm": left, "right_arm": right, "axis": axis, "target": target,
                                 "common_support": compared, "left_status": first["status"], "right_status": second["status"],
                                 "left_accuracy": acc_a, "right_accuracy": acc_b,
                                 "right_minus_left_accuracy": acc_b - acc_a if compared else None,
                                 "right_minus_left_loss": loss_b - loss_a if compared else None,
                                 "right_minus_left_macro_f1": f1_b - f1_a if compared else None})
    aggregate = []
    for left, right in combinations(ARMS, 2):
        for axis, target in sorted(registry):
            rows = [r for r in detailed if (r["left_arm"], r["right_arm"], r["axis"], r["target"]) == (left, right, axis, target)]
            summary = {"left_arm": left, "right_arm": right, "axis": axis, "target": target, "planned_seed_pairs": len(rows)}
            for metric in ("accuracy", "loss", "macro_f1"):
                n, avg, sigma = _stats([r[f"right_minus_left_{metric}"] for r in rows])
                summary.update({f"{metric}_n": n, f"{metric}_difference_mean": avg, f"{metric}_difference_std": sigma})
            aggregate.append(summary)
    primary = config["endpoints"]["primary"]
    b2, b1 = primary["pair"]
    matched = []
    for seed in SEEDS:
        first, second = (endpoints[seed, arm]["cumulative_simulated_seconds", primary["simulated_time_seconds"]]
                         for arm in (b1, b2))
        available = first["status"] == second["status"] == "observed"
        acc_1, acc_2 = _number(first, "accuracy"), _number(second, "accuracy")
        matched.append({"seed": seed, "b1_status": first["status"], "b2_status": second["status"], "common_support": available,
                        "b1_opportunity": first.get("opportunity_id"), "b2_opportunity": second.get("opportunity_id"),
                        "b1_accuracy": acc_1, "b2_accuracy": acc_2, "b2_minus_b1_accuracy": acc_2 - acc_1 if available else None})
    count, avg, sigma = _stats([r["b2_minus_b1_accuracy"] for r in matched])
    boot = config["statistics"]["paired_bootstrap"]
    interval = None
    if count == len(SEEDS):
        data = np.asarray([r["b2_minus_b1_accuracy"] for r in matched])
        sample = np.random.default_rng(boot["seed"]).choice(data, (boot["resamples"], count), replace=True).mean(axis=1)
        edge = (1 - boot["confidence"]) / 2
        interval = np.quantile(sample, [edge, 1 - edge]).tolist()
    return detailed, aggregate, matched, {"n": count, "mean": avg, "std": sigma, "bootstrap_interval": interval,
                                           "description": "Descriptive conditional paired-seed bootstrap"}


def _figures(root, records):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figures = root / "figures"
    figures.mkdir()
    colors = plt.get_cmap("tab10").colors

    def save(fig, name):
        with (figures / (name + ".png")).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=170)
        plt.close(fig)

    for key, label, scale in (
        ("cumulative_simulated_seconds", "Cumulative simulated seconds", 1.0),
        ("cumulative_communication_bytes", "Cumulative communication (GB, decimal)", 1e9),
    ):
        fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
        for n, arm in enumerate(ARMS):
            for j, seed in enumerate(SEEDS):
                observations = _sheet(root / f"seed_{seed}" / arm / "opportunities.csv")
                observed = [row for row in observations if row["status"] == "aggregated"]
                x = [float(row[key]) / scale for row in observed]
                y = [float(row["accuracy"]) for row in observed]
                ax.step(x, y, where="post", alpha=0.47, color=colors[n],
                        marker="o" if len(observed) <= 1 else None, label=arm if not j else None)
        ax.axhline(.25, linestyle="--", color="#555555", alpha=.7, label="Accuracy target (25%)")
        ax.set(xlabel=label, ylabel="Validation accuracy", title="Stage 7B-1 | Five paired seed trajectories")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        save(fig, f"accuracy_{key}")

    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    cells = []
    for arm in ARMS:
        per_seed = [_sheet(root / f"seed_{seed}" / arm / "fairness.csv") for seed in SEEDS]
        cells.append([mean(float(table[cid]["participation_rate_planned"]) for table in per_seed) for cid in range(10)])
    heatmap = ax.imshow(cells, vmin=0, vmax=1, cmap="cividis")
    for row, values in enumerate(cells):
        for cid, value in enumerate(values):
            ax.text(cid, row, f"{value:.0%}", color="white" if value < .48 else "black", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(10), [str(cid) for cid in range(10)])
    ax.set_yticks(range(len(ARMS)), ARMS)
    ax.set(xlabel="Registered client", title="Aggregation participation per 100 planned opportunities")
    fig.colorbar(heatmap, ax=ax, label="Mean participation rate across five seeds")
    save(fig, "client_fairness")

    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    for i, seed in enumerate(SEEDS):
        indexed = {r["arm"]: r for r in records if r["seed"] == seed}
        ax.scatter([j + .11 * (i - 2) for j in range(len(ARMS))],
                   [indexed[arm]["worst_client_accuracy"] for arm in ARMS], label=f"Seed {seed}",
                   color=colors[i], alpha=.9)
    ax.set_xticks(range(len(ARMS)), ARMS, rotation=23, ha="right")
    ax.set(ylabel="Worst-client validation accuracy", title="Last observed global model | 100 validation images per client")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.2)
    save(fig, "worst_client_accuracy")

def _endpoint_local_metrics(root, config):
    # Load only the official training cache, with the same digest checks as the runner.
    import pickle
    from torchvision.datasets import CIFAR10
    from torchvision.datasets.utils import check_integrity
    from .stage7b0 import _source_indices

    folder = Path(config["data"]["root"]) / CIFAR10.base_folder
    labels = []
    for name, digest in CIFAR10.train_list:
        path = folder / name
        require(check_integrity(str(path), digest), "Official training cache differs while auditing label contribution")
        with path.open("rb") as source:
            labels.extend(pickle.load(source, encoding="latin1")["labels"])
    labels = np.asarray(labels)
    registry_path = Path(config["data"]["split_indices_manifest"])
    indices = {row["seed"]: registry_path.parent / row["file"] for row in _read(registry_path)["files"]
               if row["role"] == "formal_indices_only" and row["partition"] == "label_skew"}
    results = []
    for seed in SEEDS:
        _, _, client_training, _ = _source_indices(indices[seed])
        population = np.stack([np.bincount(labels[ids], minlength=10) for ids in client_training]) / 500
        for arm in ARMS:
            location = root / f"seed_{seed}" / arm
            records = _sheet(location / "matched_endpoints.csv")
            checkpoints = _read(location / "checkpoint_manifest.json")
            per_op = {int(row["opportunity_id"]): tuple(json.loads(row["included"]))
                      for row in _sheet(location / "opportunities.csv")}
            participants = _sheet(location / "participation.csv")
            for row in records:
                entry = {"seed": seed, "arm": arm, "axis": row["axis"], "target": row["target"], "status": row["status"]}
                if row["status"] != "observed":
                    results.append(entry)
                    continue
                endpoint = int(row["opportunity_id"])
                version = int(row["aggregation_count"])
                local = checkpoints[str(version)]["client_validation"]
                worst = min(r["accuracy"] for r in local)
                contributions = np.zeros(10)
                streaks = np.zeros(10, dtype=int)
                longest = np.zeros(10, dtype=int)
                totals = np.zeros(10, dtype=int)
                for i in range(1, endpoint + 1):
                    accepted = per_op[i]
                    streaks += 1
                    if accepted:
                        indices_row = list(accepted)
                        contributions[indices_row] += 1 / len(accepted)
                        streaks[indices_row] = 0
                        totals[indices_row] += 1
                    longest = np.maximum(longest, streaks)
                eligibility = np.zeros(10, dtype=int)
                for r in participants:
                    if int(r["opportunity_id"]) <= endpoint and r["time_feasible"] == "True":
                        eligibility[int(r["client_id"])] += 1
                tv = float(.5 * np.abs((contributions @ population) / contributions.sum() -
                                        population.mean(axis=0)).sum()) if contributions.sum() else None
                results.append({**entry, "checkpoint": row["checkpoint"], "global_state_sha256": row["global_state_sha256"],
                                "matched_opportunity_id": endpoint, "worst_client_accuracy": worst,
                                "worst_client_ids": [r["client_id"] for r in local if r["accuracy"] == worst],
                                "worst_client_validation_examples_each": 100, "label_tv": tv,
                                "participation_rate_observed": (totals / endpoint).tolist() if endpoint else None,
                                "conditional_client_participation": [int(t) / int(e) if e else None
                                                                     for t, e in zip(totals, eligibility, strict=True)],
                                "longest_client_exclusion": longest.tolist()})
    return results


def _format(value, scale=1.0, decimals=4):
    return "缺失" if value is None else f"{value * scale:.{decimals}f}"


def _report(root, completed, summaries, primary, primary_stats):
    relative = root.as_posix()
    interval = primary_stats["bootstrap_interval"]
    text = ["# 阶段 7B-1 正式主实验报告", "",
            "**FORMAL_PERFORMANCE_EXPERIMENT**", "",
            "本报告覆盖强通信异构 × Label Skew α=0.5，五个正式种子和七个冻结实验臂。7B-0 接口核验、固定等步哨兵与其他资源场景均独立于本报告。", "",
            f"已处理 **{completed['formal_result_count']}／35** 个计划运行。完整执行 100 个机会的运行有 "
            f"**{completed['completed_training_runs']}** 个。FedEff 原生预算终止 "
            f"**{completed['protocol_infeasible_runs']}** 个，技术或完整性失败 **{completed['technical_or_integrity_failures']}** 个。"
            f"串行 GPU 作业阶段墙钟 **{completed['gpu_serial_wall_seconds']:.1f} 秒**。", "",
            "## 冻结主端点", "",
            "以下为 1,500 模拟秒内最后完整聚合的验证 Accuracy，配对差定义为 RB-B2-M0-AVG 减 RB-B1-M0-AVG。", "",
            "| 种子 | B1 完整机会 | B2 完整机会 | B1 Accuracy | B2 Accuracy | 差（百分点） |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in primary:
        text.append(f"| {row['seed']} | {row['b1_opportunity'] or '缺失'} | {row['b2_opportunity'] or '缺失'} "
                    f"| {_format(row['b1_accuracy'])} | {_format(row['b2_accuracy'])} "
                    f"| {_format(row['b2_minus_b1_accuracy'], 100)} |")
    text.extend(("", f"共同有效配对 **{primary_stats['n']}／5**，平均差 **{_format(primary_stats['mean'],100)} 个百分点**，"
                    f"样本标准差 **{_format(primary_stats['std'],100)} 个百分点**。"))
    if interval is not None:
        text.append(f"描述性配对 Bootstrap 95% 区间为 **[{100 * interval[0]:.4f}, {100 * interval[1]:.4f}] 个百分点**。"
                    "五个种子共享部分源图，该区间仅描述冻结设计条件下的变动。跨零仍使用同一主比较。")
    else:
        text.append("共同配对数未达到五，Bootstrap 区间留空。")
    text.extend(("", "## 七臂末次观测", "",
                 "| 实验臂 | Accuracy Mean ± Std | Loss Mean ± Std | Macro-F1 Mean ± Std | 最差客户端 Acc Mean ± Std | 达标 | 右截尾 |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"))
    for row in summaries:
        def value(key):
            return f"{_format(row[key + '_mean'])} ± {_format(row[key + '_std'])}"
        text.append(f"| {row['arm']} | {value('accuracy')} | {value('loss')} | {value('macro_f1')} "
                    f"| {value('worst_client_accuracy')} | {row['reached_count']}／5 | {row['right_censored_count']}／5 |")
    text.extend(("", "末次观测携带各臂实际工作量，包含原生 FedEff 初始化后终止的结果。资源、通信或时间等量比较使用共同支持内的配对端点表。达标时间和达到目标的通信字节从同一个完整聚合取值。", "",
                 "## 交付工件", ""))
    links = (("逐种子 35 臂原值", "run_summary.csv"), ("各臂 Mean ± Std 与成本", "arm_mean_std.csv"),
             ("逐种子配对差", "paired_endpoint_differences.csv"), ("配对汇总", "paired_endpoint_summary.csv"),
             ("主端点与 Bootstrap", "primary_statistics.json"), ("等量端点的客户端指标", "matched_endpoint_client_metrics.csv"),
             ("正式运行元数据", "metadata.json"), ("最终 Git 状态", "final_git_status.txt"), ("完整测试日志", "unit_test_results.txt"))
    text.extend(f"- [{label}](../{relative}/{name})" for label, name in links)
    text.extend(f"- [种子 {seed} 报告](../{relative}/seed_{seed}_report.md) · [完整性核验](../{relative}/seed_{seed}/integrity_report.json)"
                for seed in SEEDS)
    text.extend(f"- [{label}](../{relative}/figures/{name}.png)" for label, name in (
        ("Accuracy–Simulated Time", "accuracy_cumulative_simulated_seconds"),
        ("Accuracy–Communication", "accuracy_cumulative_communication_bytes"),
        ("客户端公平性", "client_fairness"), ("最差客户端性能", "worst_client_accuracy")))
    appendix = root / "recovery_appendix.md"
    if appendix.is_file():
        text.extend(("", appendix.read_text(encoding="utf-8").rstrip()))
    text.extend(("", "`formal_training_authorized` 仍为 `false`，程序只读取独立的 7B-1 授权。7B-2／7B-3／7B-4 等待后续明确授权。"))
    with Path("docs/STAGE7B1_REPORT.md").open("x", encoding="utf-8") as out:
        out.write("\n".join(text) + "\n")


def _check_archived_approval(root, completed, config):
    """Check provenance of completed records for reporting only."""
    scope = reviewed_scope(config)
    if completed.get("authorization_mode") == MODE:
        payload = completed["authorization_payload"]
        require(payload["stage"] == STAGE and payload["scope"] == scope
                and canonical(payload) == completed["authorization_sha256"],
                "The local approval provenance differs")
        return
    old = yaml.safe_load((root / "authorization.yaml").read_bytes())
    expected = {"stage": STAGE, "authorized": True,
                "scope": f"{scope['scenario']} × {scope['partition']}", "seeds": list(SEEDS),
                "arms": len(ARMS), "total_runs": len(scope["matrix"]),
                "stage_7b2_authorized": False, "stage_7b3_authorized": False, "stage_7b4_authorized": False}
    require(old == expected and old["authorized"] is True and all(
        old[key] is False for key in ("stage_7b2_authorized", "stage_7b3_authorized", "stage_7b4_authorized")
    ), "The historical approval record differs from the archived scope")


def run(root):
    completed = _read(root / "metadata.json")
    require(completed["status"] == "completed" and completed["formal_result_count"] == 35
            and completed["passed_seeds"] == list(SEEDS), "A complete validated 7B-1 matrix is required")
    config, _, _, _, _ = _inputs(Path("configs/stage7/formal.yaml"))
    _check_archived_approval(root, completed, config)
    require(yaml.safe_load((root / "formal_snapshot.yaml").read_bytes()) == config, "The formal snapshot differs")
    for seed in SEEDS:
        append_seed_feasibility(root, seed, config, ARMS)
    _json(root / "analysis_provenance.json", {
        "analysis_source_sha256": _sha_file(Path(__file__)),
        "run_metadata_sha256": _sha_file(root / "metadata.json"),
        "arm_summary_sha256": _sha_file(root / "run_summary.csv"),
        **({"recovery_appendix_sha256": _sha_file(root / "recovery_appendix.md")}
           if (root / "recovery_appendix.md").is_file() else {}),
    })
    git_status = subprocess.check_output(["git", "status", "--short", "--branch", "--untracked-files=all"], text=True, encoding="utf-8")
    with (root / "final_git_status.txt").open("x", encoding="utf-8") as out:
        out.write(git_status)
    records = [_read(root / f"seed_{seed}" / arm / "summary.json") for seed in SEEDS for arm in ARMS]
    summaries = _arm_summaries(records)
    detailed, paired, primary, primary_stats = _paired_endpoints(root, config)
    _write_tables(root, {"arm_mean_std": summaries, "paired_endpoint_differences": detailed, "paired_endpoint_summary": paired,
                         "primary_paired_differences": primary, "matched_endpoint_client_metrics": _endpoint_local_metrics(root, config)})
    _json(root / "primary_statistics.json", primary_stats)
    _figures(root, records)
    _report(root, completed, summaries, primary, primary_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    run(parser.parse_args().run_root)


if __name__ == "__main__":
    main()
