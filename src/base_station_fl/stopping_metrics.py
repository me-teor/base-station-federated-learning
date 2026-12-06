"""Reference-target pairing and explicit directional-error denominators."""

from collections import defaultdict
from math import sqrt
from statistics import mean


def prediction_rows(reference: list[dict], online: list[dict], *, drift_price: float, epsilon: float) -> list[dict]:
    if not 0 < epsilon:
        raise ValueError("Near-zero tolerance must be positive")
    keys = ("stage", "split", "client_id")
    index = {(*(row[key] for key in keys), row["epoch"]): row for row in reference}
    output = []
    for row in reference:
        pair = tuple(row[key] for key in keys)
        k = row["epoch"]
        if k < 2 or (*pair, k + 1) not in index:
            continue
        for mode in ("MF", "MB", "MS"):
            estimate = row[f"{mode}_predicted_next_gain"]
            if estimate is not None:
                output.append(_compare(row, index[(*pair, k + 1)], mode, estimate, "common_fixed_prefix",
                                       drift_price, epsilon))
    for row in online:
        estimate = row["predicted_next_gain"]
        pair = tuple(row[key] for key in keys)
        k = row["epoch"]
        if row["control_only"] or estimate is None or (*pair, k + 1) not in index:
            continue
        output.append(_compare(index[(*pair, k)], index[(*pair, k + 1)], row["mode"], estimate,
                               "observed_online_decision", drift_price, epsilon))
    return output


def _compare(row, future, mode, estimate, scope, drift_price, epsilon):
    gain = row["full_loss"] - future["full_loss"] - drift_price * (future["drift_squared"] - row["drift_squared"])
    error = estimate - gain
    loss = {"MF": row["full_loss"], "MB": row["path_loss"], "MS": row["subset_loss"]}[mode]
    return {
        **{key: row[key] for key in ("stage", "split", "client_id", "epoch")},
        "mode": mode, "scope": scope, "predicted_gain": estimate, "reference_gain": gain,
        "natural_category": "near_zero" if abs(gain) <= epsilon else "positive_outside_band" if gain > 0 else "negative_outside_band",
        "signed_error": error, "loss_error": loss - row["full_loss"],
        "reference_positive": gain > 0, "predicted_continue": estimate > 0,
        "false_stop": gain > 0 and estimate <= 0, "false_continue": gain <= 0 and estimate > 0,
        "sign_correct": (gain > 0) == (estimate > 0),
    }


def summarize_predictions(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        for stage, split in ((row["stage"], row["split"]), ("all", row["split"]), ("all", "all")):
            groups[(row["scope"], stage, split, row["mode"])].append(row)
    output = []
    for (scope, stage, split, mode), points in sorted(groups.items()):
        n = len(points)
        positive = sum(point["reference_positive"] for point in points)
        near = [point for point in points if point["natural_category"] == "near_zero"]
        stops = sum(point["false_stop"] for point in points)
        continues = sum(point["false_continue"] for point in points)
        output.append({
            "scope": scope, "stage": stage, "split": split, "mode": mode, "decision_points": n,
            "positive_reference_count": positive, "near_zero_reference_count": len(near),
            "nonpositive_reference_count": n - positive,
            "positive_outside_band_count": sum(p["natural_category"] == "positive_outside_band" for p in points),
            "negative_outside_band_count": sum(p["natural_category"] == "negative_outside_band" for p in points),
            "false_stop_count": stops, "false_stop_rate": stops / positive if positive else None,
            "false_continue_count": continues, "false_continue_rate": continues / (n - positive) if n > positive else None,
            "sign_accuracy": sum(point["sign_correct"] for point in points) / n,
            "near_zero_prediction_error": mean(abs(point["signed_error"]) for point in near) if near else None,
            "net_gain_mae": mean(abs(point["signed_error"]) for point in points),
            "net_gain_rmse": sqrt(mean(point["signed_error"] ** 2 for point in points)),
            "loss_mae": mean(abs(point["loss_error"]) for point in points),
        })
    return output
