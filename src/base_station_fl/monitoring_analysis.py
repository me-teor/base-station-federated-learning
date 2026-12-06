"""Aggregate paired fixed-trajectory estimator errors and timing block audits."""

from collections import defaultdict
from fractions import Fraction
from math import ceil, fsum, isfinite, sqrt
from statistics import median


def error_rows(traces: list[dict], drift_price: float) -> list[dict]:
    by_boundary = {(r["seed"], r["client_id"], r["epoch"], r["mode"]): r for r in traces}
    output = []
    for row in traces:
        seed, client, k, mode = (row[key] for key in ("seed", "client_id", "epoch", "mode"))
        if mode == "M0":
            continue
        full = by_boundary[(seed, client, k, "MF")]
        future = by_boundary.get((seed, client, k + 1, "MF"))
        pairs = [
            ("loss", row["loss"], full["loss"]),
            ("marginal_loss_decrease", row["marginal_loss_decrease"], full["marginal_loss_decrease"]),
        ]
        if future is not None:
            pairs.extend([
                ("next_loss_decrease", row["predicted_next_loss_decrease"], future["marginal_loss_decrease"]),
                ("next_net_gain", row["predicted_next_net_gain"],
                 future["marginal_loss_decrease"] - drift_price * (future["squared_drift"] - full["squared_drift"])),
            ])
        for metric, estimate, reference in pairs:
            if estimate is None or reference is None:
                continue
            err = estimate - reference
            output.append({
                "role": row["role"], "seed": seed, "client_id": client, "epoch": k, "mode": mode,
                "metric": metric, "estimate": estimate, "reference": reference,
                "signed_error": err, "absolute_error": abs(err), "squared_error": err * err,
                "absolute_relative_error": abs(err / reference) if abs(reference) > 1e-12 else None,
                "sign_mismatch": (estimate > 0) != (reference > 0),
            })
    return output


def error_summaries(rows: list[dict]) -> list[dict]:
    output = []
    for axis in ("all", "client_id", "seed", "epoch"):
        grouped = defaultdict(list)
        for row in rows:
            group = "all" if axis == "all" else row[axis]
            grouped[(row["role"], row["mode"], row["metric"], group)].append(row)
        for (role, mode, metric, group), items in sorted(grouped.items()):
            n = len(items)
            rel = [row["absolute_relative_error"] for row in items if row["absolute_relative_error"] is not None]
            output.append({
                "role": role, "mode": mode, "metric": metric, "axis": axis, "group": group, "count": n,
                "mae": fsum(row["absolute_error"] for row in items) / n,
                "rmse": sqrt(fsum(row["squared_error"] for row in items) / n),
                "bias": fsum(row["signed_error"] for row in items) / n,
                "mean_absolute_relative_error": fsum(rel) / len(rel) if rel else None,
                "sign_mismatch_rate": sum(row["sign_mismatch"] for row in items) / n,
            })
    return output


def cumulative_costs(points: list[dict], epochs: int) -> dict:
    """Pair technical repeats by seed and repeat ID, with initial cost included at epoch 1."""
    blocks = defaultdict(dict)
    for point in points:
        key = tuple(point[field] for field in ("role", "seed", "client_id", "tier", "mode", "repeat"))
        value = point["modeled_monitor_seconds"]
        k = point["epoch"]
        if not isfinite(value) or value < 0 or k in blocks[key]:
            raise ValueError("Timing blocks require finite nonnegative costs and a single point per epoch")
        blocks[key][k] = value
    result = {}
    for key, trace in blocks.items():
        if set(trace) != set(range(epochs + 1)):
            raise ValueError("Each timing block must include every boundary including epoch 0")
        result[key] = tuple(fsum(trace[j] for j in range(k + 1)) for k in range(1, epochs + 1))
    return result


def calibrate(points: list[dict], *, epochs: int, alpha: float, margin_fraction: float,
              margin_seconds: float, minimum_blocks: int) -> list[dict]:
    """Fit, calibrate and audit using disjoint roles and whole-curve max residuals."""
    if (not 0 < alpha < 1 or not all(isfinite(x) and x >= 0 for x in (margin_fraction, margin_seconds)) or
            type(minimum_blocks) is not int or minimum_blocks < 1):
        raise ValueError("Invalid cost calibration settings")
    roles_by_seed = defaultdict(set)
    groups = defaultdict(lambda: defaultdict(list))
    for (role, seed, cid, tier, mode, repeat), costs in cumulative_costs(points, epochs).items():
        roles_by_seed[seed].add(role)
        groups[(cid, tier, mode)][role].append((seed, repeat, costs))
    if any(len(roles) != 1 for roles in roles_by_seed.values()):
        raise ValueError("Fitting, calibration and audit seeds must be disjoint")
    output = []
    for (cid, tier, mode), pools in sorted(groups.items()):
        fit, calibration, audit = (pools[role] for role in ("fit", "calibration", "audit"))
        if not fit or not audit:
            raise ValueError("Each layer requires fitted and independently audited blocks")
        center = tuple(median(row[2][j] for row in fit) for j in range(epochs))
        residuals = sorted(max(a - b for a, b in zip(row[2], center)) for row in calibration)
        rank = ceil((len(residuals) + 1) * (1 - Fraction(str(alpha))))
        enough = len(residuals) >= minimum_blocks and rank <= len(residuals)
        margin = max(0, residuals[rank - 1]) if enough else None
        if mode == "M0":
            upper = (0.0,) * epochs  # Explicit no-monitoring policy; raw timer overhead is elsewhere.
        elif margin is not None:
            candidates = tuple((value + margin) * (1 + margin_fraction) + margin_seconds for value in center)
            upper = tuple(max(candidates[:k + 1]) for k in range(epochs))
        else:
            upper = (None,) * epochs
        for seed, repeat, actual in audit:
            block_under = None if upper[-1] is None else any(a > b for a, b in zip(actual, upper))
            for j, (observed, predicted, limit) in enumerate(zip(actual, center, upper), 1):
                output.append({
                    "client_id": cid, "tier": tier, "mode": mode, "audit_seed": seed, "repeat": repeat,
                    "epoch": j, "actual_modeled_monitor_seconds": observed,
                    "estimated_modeled_monitor_seconds": predicted, "monitor_budget_upper_seconds": limit,
                    "underestimated": None if limit is None else observed > limit,
                    "block_underestimated": block_under, "excess_seconds": None if limit is None else max(0, observed - limit),
                    "fit_blocks": len(fit), "calibration_blocks": len(calibration),
                    "audit_blocks": len(audit), "quantile_rank": rank, "max_residual_margin_seconds": margin,
                    "monitor_cost_status": "preliminary",
                })
    return output


def calibration_summaries(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["client_id"], row["tier"], row["mode"])].append(row)
    output = []
    for (cid, tier, mode), items in sorted(grouped.items()):
        epochs = sorted({row["epoch"] for row in items})
        for k in [None, *epochs]:
            flag = "block_underestimated" if k is None else "underestimated"
            points = [row for row in items if row["epoch"] == (epochs[-1] if k is None else k)]
            flags = [row[flag] for row in points if row[flag] is not None]
            worst = [row["excess_seconds"] for row in (items if k is None else points) if row["excess_seconds"] is not None]
            output.append({
                "client_id": cid, "tier": tier, "mode": mode, "epoch": k, "scope": "block" if k is None else "epoch",
                "underestimated": sum(flags) if flags else None, "audited": len(flags),
                "underestimation_rate": sum(flags) / len(flags) if flags else None,
                "max_excess_seconds": max(worst) if worst else None, "monitor_cost_status": "preliminary",
            })
    return output
