"""Schema for new native and candidate communication-ledger exports."""

from collections.abc import Mapping

from .opportunity_ledger import OpportunityRecord
from .simulator import RoundTiming


NOT_RECORDED = "not_recorded"
NOT_APPLICABLE = "not_applicable"

COMMUNICATION_LEDGER_FIELDS = (
    "schema_version", "arm", "opportunity_id", "communication_round", "aggregation_count", "global_model_version",
    "phase", "status", "resource_version", "resource_sha256", "selected", "included",
    "initial_round_state_sha256", "global_state_sha256",
    "upload_bytes", "download_bytes", "model_attempted_bytes", "model_delivered_bytes", "complete_model_bytes",
    "control_attempted_bytes", "control_delivered_bytes", "attempted_bytes", "delivered_bytes", "budget_bytes",
    "cumulative_bytes", "successful_uploads_this_opportunity", "successful_downloads_this_opportunity",
    "successful_aggregations_this_opportunity",
)


def _known_sum(left: int | str, right: int | str) -> int | str:
    if left == NOT_RECORDED or right == NOT_RECORDED:
        return NOT_RECORDED
    return left + right


def _communication_row(context: Mapping[str, object], **traffic: int | str) -> dict:
    row = {**context, **traffic}
    row["schema_version"] = 1
    if row["communication_round"] is None:
        row["communication_round"] = NOT_APPLICABLE
    row.setdefault("model_attempted_bytes", NOT_RECORDED)
    row.setdefault("control_attempted_bytes", NOT_RECORDED)
    row["attempted_bytes"] = _known_sum(row["model_attempted_bytes"], row["control_attempted_bytes"])
    row["delivered_bytes"] = row["model_delivered_bytes"] + row["control_delivered_bytes"]
    row["budget_bytes"] = row["complete_model_bytes"] + row["control_delivered_bytes"]
    if set(row) != set(COMMUNICATION_LEDGER_FIELDS):
        raise ValueError("Unexpected communication ledger fields")
    for name, value in row.items():
        if name.endswith("_bytes") or name.endswith("_this_opportunity"):
            if name in ("attempted_bytes", "model_attempted_bytes", "control_attempted_bytes") and value == NOT_RECORDED:
                continue
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid nonnegative ledger count for {name}")
    if (row["model_delivered_bytes"] != row["upload_bytes"] + row["download_bytes"]
            or row["complete_model_bytes"] > row["model_delivered_bytes"]
            or row["budget_bytes"] > row["cumulative_bytes"]):
        raise ValueError("Inconsistent delivered, complete, or cumulative bytes")
    for name in ("model", "control"):
        attempted = row[f"{name}_attempted_bytes"]
        if type(attempted) is int and attempted < row[f"{name}_delivered_bytes"]:
            raise ValueError(f"Delivered {name} bytes exceed attempted bytes")
    aggregations = row["successful_aggregations_this_opportunity"]
    if (row["aggregation_count"] != row["global_model_version"] or aggregations not in (0, 1)
            or bool(aggregations) != bool(row["included"])
            or row["aggregation_count"] < aggregations):
        raise ValueError("Aggregation status, count, and global model version are inconsistent")
    if row["communication_round"] == NOT_APPLICABLE and (
            row["budget_bytes"] or row["attempted_bytes"] or aggregations):
        raise ValueError("A skipped communication round cannot transfer or aggregate")
    return {name: row[name] for name in COMMUNICATION_LEDGER_FIELDS}


def candidate_communication_row(context: Mapping[str, object], record: OpportunityRecord) -> dict:
    """Export committed transfer accounting, including partial model delivery."""
    comm = record.communication
    return _communication_row(
        context, model_attempted_bytes=comm.model_attempted_bytes, model_delivered_bytes=comm.model_delivered_bytes,
        complete_model_bytes=comm.complete_model_bytes, control_attempted_bytes=comm.control_attempted_bytes,
        control_delivered_bytes=comm.control_delivered_bytes, cumulative_bytes=record.cumulative_budget_bytes,
        upload_bytes=sum(item.upload.traffic.delivered_bytes for item in record.executions if item.upload is not None),
        download_bytes=sum(item.download.traffic.delivered_bytes for item in record.executions),
        successful_uploads_this_opportunity=sum(item.upload is not None and item.upload.complete for item in record.executions),
        successful_downloads_this_opportunity=sum(item.download.complete for item in record.executions),
        successful_aggregations_this_opportunity=int(bool(record.included_client_ids)),
    )


def native_communication_row(context: Mapping[str, object], timing: RoundTiming, *,
                             control_bytes: int, cumulative_control_bytes: int, sends_control: bool) -> dict:
    """The native simulator records full deliveries and timeouts, with no attempt-byte counter."""
    return _communication_row(
        context, model_delivered_bytes=timing.total_communication_bytes, complete_model_bytes=timing.total_communication_bytes,
        control_attempted_bytes=NOT_RECORDED if sends_control else 0, control_delivered_bytes=control_bytes,
        cumulative_bytes=timing.cumulative_communication_bytes + cumulative_control_bytes,
        upload_bytes=timing.total_upload_bytes, download_bytes=timing.total_download_bytes,
        successful_uploads_this_opportunity=timing.successful_uploads,
        successful_downloads_this_opportunity=timing.successful_downloads,
        successful_aggregations_this_opportunity=int(bool(context["included"])),
    )
