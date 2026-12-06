"""Add feasibility diagnostics to Stage 7B-1 reports from finalized ledgers."""

import csv
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import groupby
from math import ceil
from pathlib import Path

from .utils.fairness import _longest_run


RB_PAIR = ("RB-B1-M0-AVG", "RB-B2-M0-AVG")
SECTION = "## 资源可行性与结构性参与缺口"


@dataclass(frozen=True)
class OpportunityCoverage:
    opportunity: int
    resource_sha256: str
    feasible: tuple[int, ...]
    selected: tuple[int, ...]
    included: tuple[int, ...]

    @property
    def feasible_sha256(self) -> str:
        """Hash eligibility independently of selection order and resource snapshots."""
        ids = json.dumps(sorted(self.feasible), separators=(",", ":"))
        return sha256(ids.encode("ascii")).hexdigest()


def _read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _flag(row, field):
    value = row[field]
    if value not in ("True", "False"):
        raise ValueError(f"Invalid {field} in participation ledger: {value!r}")
    return value == "True"


def _opportunities(arm: Path, clients: tuple[int, ...]):
    observed = _read_csv(arm / "opportunities.csv")
    rows = sorted(_read_csv(arm / "participation.csv"),
                  key=lambda row: (int(row["opportunity_id"]), int(row["client_id"])))
    groups = {key: list(group) for key, group in groupby(rows, key=lambda row: int(row["opportunity_id"]))}
    if list(groups) != [int(row["opportunity_id"]) for row in observed] or list(groups) != list(range(1, len(groups) + 1)):
        raise ValueError(f"Opportunity and participation ledgers disagree: {arm.name}")
    result = []
    for opportunity, op in enumerate(observed, 1):
        batch = groups[opportunity]
        if (tuple(int(row["client_id"]) for row in batch) != clients
                or any(row["resource_sha256"] != op["resource_sha256"] for row in batch)):
            raise ValueError(f"Client roster or resource fingerprint differs: {arm.name}, opportunity {opportunity}")
        feasible, selected, included = (
            tuple(int(row["client_id"]) for row in batch if _flag(row, field))
            for field in ("time_feasible", "selected_client", "included_in_aggregation")
        )
        if not set(included) <= set(selected) <= set(feasible):
            raise ValueError(f"Participation bypassed eligibility: {arm.name}, opportunity {opportunity}")
        if (tuple(sorted(json.loads(op["selected"]))) != selected
                or tuple(sorted(json.loads(op["included"]))) != included):
            raise ValueError(f"Selected or aggregated roster differs: {arm.name}, opportunity {opportunity}")
        result.append(OpportunityCoverage(opportunity, op["resource_sha256"], feasible, selected, included))
    return result


def _rate(count, total):
    return f"{float(count / total):.2%}" if total else "N/A"


def _client_metrics(coverage, client, planned, target):
    feasible_flags = [client in op.feasible for op in coverage]
    eligible = sum(feasible_flags)
    included = sum(client in op.included for op in coverage)
    selected = sum(client in op.selected for op in coverage)
    longest = _longest_run(not flag for flag in feasible_flags)
    gap = max(0, target - eligible) if len(coverage) == planned else None
    realized_gap = max(0, target - included)
    return eligible, selected, included, longest, gap, realized_gap


def _paired_agreement(b1, b2):
    return len(b1) == len(b2) and all(
        (left.opportunity, left.resource_sha256, left.feasible, left.feasible_sha256)
        == (right.opportunity, right.resource_sha256, right.feasible, right.feasible_sha256)
        for left, right in zip(b1, b2)
    )


def _opportunity_ranges(coverage, key):
    for value, opportunities in groupby(coverage, key=key):
        group = list(opportunities)
        first, last = group[0].opportunity, group[-1].opportunity
        yield (str(first) if first == last else f"{first}–{last}"), value


def _display_roster(roster):
    return "、".join(map(str, roster)) if roster else "空集"


def _roster_ranges(coverage, client_count):
    for span, (feasible, selected) in _opportunity_ranges(coverage, lambda op: (op.feasible, op.selected)):
        yield (f"| {span} | {_display_roster(feasible)} | {_display_roster(selected)} "
               f"| {len(feasible)}/{client_count} ({_rate(len(feasible), client_count)}) |")


def _pair_fingerprint_rows(b1, b2):
    b2_by_id = {op.opportunity: op.feasible_sha256 for op in b2}
    key = lambda op: (op.feasible_sha256, b2_by_id[op.opportunity])
    for span, (left, right) in _opportunity_ranges(b1, key):
        yield f"| {span} | {left} | {right} |"


def _rb_exclusions(arm, coverage, clients):
    rows = _read_csv(arm / "scheduler_decisions.csv")
    reasons = Counter()
    seen = set()
    for row in rows:
        cid, opportunity = int(row["client_id"]), int(row["opportunity_id"])
        if not 1 <= opportunity <= len(coverage):
            raise ValueError(f"Scheduler opportunity outside finalized ledger: {arm.name}")
        op = coverage[opportunity - 1]
        if ((opportunity, cid) in seen or cid not in clients or row["resource_sha256"] != op.resource_sha256
                or _flag(row, "feasible") != (cid in op.feasible)):
            raise ValueError(f"Scheduler and participation feasibility differ: {arm.name}, opportunity {opportunity}")
        seen.add((opportunity, cid))
        if cid not in op.feasible:
            for reason in json.loads(row["excluded_reasons"]):
                reasons[cid, reason] += 1
    if len(seen) != len(coverage) * len(clients):
        raise ValueError(f"Missing scheduler rows: {arm.name}")
    return reasons


def _arm_lines(arm, coverage, clients, planned, target):
    observed = len(coverage)
    metrics = {cid: _client_metrics(coverage, cid, planned, target) for cid in clients}
    never = [cid for cid, values in metrics.items() if values[0] == 0]
    never_ids = "、".join(map(str, never)) or "无"
    lines = ["", f"### {arm.name}", "",
             f"已观测 {observed}/{planned} 个注册机会，从未进入已观测可行集合的客户端有 {len(never)} 个（{never_ids}）。"]
    if observed != planned:
        lines.append(f"其余 {planned-observed} 个机会未执行，资源可行性缺失。最长不可行连续段仅统计已观测前缀，结构性缺口记为不可判定。")
    conditional = [Fraction(included, eligible) for eligible, _, included, *_ in metrics.values() if eligible > 0]
    lines.append(f"客户端条件参与率算术平均为 {_rate(sum(conditional), len(conditional))}，"
                 f"有效客户端 {len(conditional)}/{len(clients)}。")
    lines.extend(("", "| 客户端 | 可行覆盖率（可行/已观测） | 资源不可行次数 | 最长连续不可行 | 派发时可行未选 | 无派发时可行 | 纳入次数 | 可行机会参与率 | 注册机会参与率 | 结构性覆盖缺口 | 实际参与缺口 |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
    for cid, (eligible, selected, included, longest, gap, realized_gap) in metrics.items():
        coverage_rate = f"{eligible}/{observed} ({_rate(eligible, observed)})"
        gap_display = str(gap) if gap is not None else "不可判定"
        dispatch_omissions = sum(bool(op.selected) and cid in op.feasible and cid not in op.selected for op in coverage)
        lines.append(f"| {cid} | {coverage_rate} | {observed - eligible} | {longest} | {dispatch_omissions} "
                     f"| {eligible - selected - dispatch_omissions} | {included} | {_rate(included, eligible)} "
                     f"| {_rate(included, planned)} | {gap_display} | {realized_gap} |")
    if arm.name.startswith("RB-"):
        reasons = _rb_exclusions(arm, coverage, clients)
        for cid in never:
            notes = "、".join(f"{reason}（{count} 次）" for (client, reason), count in sorted(reasons.items()) if client == cid)
            if notes:
                lines.append(f"\n- 客户端 {cid} 的调度前排除原因为 {notes}。")
    lines.extend(("", "| 机会编号（含两端） | 资源可行集合 | 实际选择集合 | 当次注册客户端覆盖率 |",
                  "| --- | --- | --- | ---: |", *_roster_ranges(coverage, len(clients))))
    return lines


def feasibility_section(directory: Path, config: dict, arms: tuple[str, ...]) -> str:
    """Render a lossless eligibility roster and aggregation-based participation rates."""
    clients = tuple(range(config["data"]["registered_clients"]))
    planned = config["training"]["opportunities"]
    target_rate = Fraction(str(config["budget"]["minimum_long_term_participation"]))
    target = ceil(target_rate * planned)
    coverage = {arm: _opportunities(directory / arm, clients) for arm in arms}
    lines = [SECTION, "",
             f"注册机会为 {planned} 次，长期参与目标为 {float(target_rate):.0%}（每客户端至少纳入 {target} 次）。",
             "可行机会参与率是成功纳入次数除以可行机会数。注册机会参与率的分母是全部预定机会。无可行机会时，条件参与率记为 N/A，计算客户端算术平均时排除。",
             "结构性覆盖缺口为目标纳入次数减可行机会数，最低为零。实际参与缺口按成功纳入次数计算。",
             "资源不可行发生在排序前。RB 已派发机会中可行但未获名额的情况列为派发时可行未选。无派发的机会单列。"]
    if all(arm in coverage for arm in RB_PAIR):
        b1, b2 = (coverage[arm] for arm in RB_PAIR)
        if not _paired_agreement(b1, b2):
            raise ValueError(f"B1/B2 feasibility or resource snapshots differ: {directory.name}")
        lines.append(f"B1/B2 的 M0-AVG 配对在全部 {len(b1)} 个已观测机会具有相同可行集合与资源指纹。此处比较调度前的资格。")
        lines.append("可行集合在排序前由资源预检确定。ert_window_insufficient 表示 ERT 窗口无法覆盖一个 Epoch 与双向通信。")
        lines.extend(("", "逐机会集合指纹为升序客户端 ID 的紧凑 JSON 进行 SHA-256 后得到的值。连续相同指纹合并显示。",
                      "", "| 机会编号（含两端） | B1 可行集合 SHA-256 | B2 可行集合 SHA-256 |",
                      "| --- | --- | --- |", *_pair_fingerprint_rows(b1, b2)))
    for arm, opportunities in coverage.items():
        if not 0 < len(opportunities) <= planned:
            raise ValueError(f"Unexpected coverage window length: {arm}")
        lines.extend(_arm_lines(directory / arm, opportunities, clients, planned, target))
    return "\n".join(lines) + "\n"


def append_seed_feasibility(root: Path, seed: int, config: dict, arms: tuple[str, ...]) -> None:
    """Append to the accepted seed report without rewriting its existing bytes."""
    directory = root / f"seed_{seed}"
    integrity = json.loads((directory / "integrity_report.json").read_bytes())
    if integrity["status"] != "passed":
        raise ValueError(f"Seed {seed} has not passed its integrity gate")
    path = root / f"seed_{seed}_report.md"
    section = feasibility_section(directory, config, arms)
    current = path.read_text(encoding="utf-8")
    if current.endswith(section):
        return
    if SECTION in current:
        raise ValueError(f"Existing feasibility report content differs: {path}")
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("\n" + section)
