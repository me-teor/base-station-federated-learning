"""The fixed IID release with a live local Windows operator confirmation."""

import argparse
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

from .local_manual_approval import (
    ApprovalAudit, EXPERIMENT_ID, MODE, STAGE as MANUAL_STAGE, confirm,
    protect_audit_directory, require_console, validate_scope,
)
from .stage7b2_release import (
    PROJECT, SEEDS, ARMS, FORMAL, _provider, _verify_release_sources,
    canonical, digest, read, require, run_formal_jobs,
)


NAMESPACE = "stage7b3b-iid-a-v1"
ROOT = Path("outputs/experiments") / NAMESPACE
APPROVED_PROTOCOL = Path("docs/STAGE7B3B_PREREGISTRATION_APPROVED.md")
APPROVER_KEY = Path("configs/stage7b3b/approval_public_key.pem")
# Reviewer enrollment is deliberately empty. Enrollment must precede manifest
# sealing and signing. The mutable JSON authorization cannot enroll a key.
APPROVER_KEY_SHA256 = None
FORMAL_SHA256 = "bb6d1ba4af513b28703c5e56dbefdbbd94fca56241afb1af7d6a62fc090261f9"
INDEX_MANIFEST = Path("outputs/simulations/stage7a-20261201T045233Z-ee10/indices/manifest.json")
INDEX_SHA256 = "12fc17f7a74c235af9ccd1eb487703b9beb11e80792d6df2ea60cc5e0fed9acf"
TRACK = Path("outputs/verification/stage7b2-pf-20261204-cf75-r2/A_joint_recovery_candidate_trajectory.json")
TRACK_SHA256 = "94c27ea3a76ca44f92d8ee44eabd0044f74fdadb3390d04416edcbebbd8c6a03"
TRACK_CANONICAL = "91580aebe7894b1c111df202f50b03e3e3e441e4fa7c70931e4b49cbfaed75f2"
LEGACY_SOURCES = Path("outputs/verification/stage7b2-pf3-rg-20261204-cf75/release_sources.json")
LEGACY_SOURCES_SHA256 = "42b7e71a21626809cf3f7c3f39c171940f6e61ecb820797792ce6a81d1363fb1"
CURRENT_LEGACY_SOURCES = Path("outputs/verification/stage7b3c_final/stage7b2_gate_release_sources.json")
HISTORY_ROOT = Path("outputs/experiments/stage7b2/release-20261204-rg/A")
HISTORY_MANIFEST = Path("outputs/analysis/stage7b2a/source_sha256.json")
IID_MODULES = ("src/base_station_fl/stage7b3b_release.py", "src/base_station_fl/stage7b3b_runtime.py",
               "src/base_station_fl/local_manual_approval.py")
MANUAL_PREREGISTRATION_SHA256 = "96f2d198ba27727ab0a23ab368e8012fa2f8aa4ca3a0ac7bbf86a29161bfc5be"
MANUAL_DEPENDENCIES_SHA256 = "30e3fcab3152b7502bc36a050f57df70c53fc9e068b499a02673a79685f7ed23"
PRIMARY_ENDPOINT = "op:79:pooled_accuracy:partition_interaction"
BUDGET = 90_000_000_000


@dataclass(frozen=True)
class IidArm:
    seed: int
    arm: str
    index_path: Path

    def directory(self, root):
        return root / f"seed_{self.seed}" / self.arm


def reviewed_scope():
    return {"namespace": NAMESPACE, "scenario": "A", "partition": "iid",
            "matrix": [{"seed": seed, "arm": arm} for seed in SEEDS for arm in ARMS],
            "opportunities": 100, "clients_per_opportunity": 7, "sgd_steps_per_complete_opportunity": 560,
            "sgd_steps_per_complete_run": 56_000, "budget_bytes": BUDGET}


def verify_scope(record):
    require(canonical(record) == canonical(reviewed_scope()), "Expected the exact ordered Scenario A IID matrix and workload")


def frozen_metadata():
    """Load and verify metadata and index bytes, with no CIFAR image access."""
    import yaml

    require(digest(FORMAL) == FORMAL_SHA256 and digest(INDEX_MANIFEST) == INDEX_SHA256
            and digest(TRACK) == TRACK_SHA256, "A frozen formal file changed")
    cfg = yaml.safe_load(FORMAL.read_bytes())
    training = cfg["training"]
    require(cfg["formal_training_authorized"] is False and tuple(cfg["formal_seeds"]) == SEEDS
            and (training["model"], training["optimizer"], training["batch_size"], training["learning_rate"],
                 training["momentum"], training["weight_decay"], training["max_epochs"], training["opportunities"])
            == ("CIFAR-ResNet18", "SGD", 32, .01, 0, 0, 5, 100)
            and (cfg["budget"]["rb_k_max"], cfg["budget"]["communication_budget_bytes"]) == (7, BUDGET)
            and cfg["endpoints"]["accuracy_target"] == .25, "Frozen workload changed")
    entries = [f for f in read(INDEX_MANIFEST)["files"]
               if f["role"] == "formal_indices_only" and f["partition"] in ("iid", "label_skew")]
    indices = {}
    for row in entries:
        key = (row["partition"], row["seed"])
        path = INDEX_MANIFEST.parent / row["file"]
        require(key not in indices and path.resolve().parent == INDEX_MANIFEST.resolve().parent
                and digest(path) == row["sha256"], f"Frozen index mismatch for {key}")
        indices[key] = path
    require(set(indices) == {(p, s) for p in ("iid", "label_skew") for s in SEEDS}, "Frozen index roster differs")
    track = read(TRACK)
    require(canonical(track) == TRACK_CANONICAL and [r["opportunity_id"] for r in track] == list(range(1, 101)),
            "The sealed Scenario A trajectory changed")
    _provider(track)
    return cfg, indices, track


def release_sources():
    """Bind the new release closure to the previously audited dependency inventory."""
    require(digest(LEGACY_SOURCES) == LEGACY_SOURCES_SHA256, "Legacy dependency inventory differs")
    return {"namespace": NAMESPACE, "legacy_dependency_manifest_sha256": LEGACY_SOURCES_SHA256,
            "current_shared_release_manifest_sha256": digest(CURRENT_LEGACY_SOURCES),
            "approved_preregistration_sha256": digest(APPROVED_PROTOCOL),
            "iid_sources_sha256": {name: digest(Path(name)) for name in IID_MODULES},
            "formal_yaml_sha256": FORMAL_SHA256, "index_manifest_sha256": INDEX_SHA256,
            "scenario_a_sha256": TRACK_SHA256, "historical_reference_manifest_sha256": digest(HISTORY_MANIFEST)}


def verify_installed_release(manifest_path):
    manifest = read(manifest_path)
    require(manifest == release_sources(), "IID release sources, historical provenance or frozen inputs changed")
    _verify_release_sources(CURRENT_LEGACY_SOURCES)


def _openssl():
    runtime = read(LEGACY_SOURCES)["runtime"]["interpreter_payload_sha256"]
    relative = "Library/bin/openssl.exe"
    path = Path(sys.prefix) / relative
    require(runtime.get(relative) == digest(path), "The OpenSSL verifier differs from the sealed runtime")
    return path


def authorize(authority_path, signature_path, manifest_path):
    """Validate a historical signed record. The production launcher does not call this."""
    require(APPROVER_KEY_SHA256 is not None and APPROVER_KEY.is_file(),
            "No reviewer key is enrolled for this IID release")
    require(digest(LEGACY_SOURCES) == LEGACY_SOURCES_SHA256, "Legacy dependency inventory changed")
    require(digest(APPROVER_KEY) == APPROVER_KEY_SHA256, "Reviewer public key differs")
    require(APPROVED_PROTOCOL.is_file(), "The approved primary-endpoint protocol is missing")
    raw = authority_path.read_bytes()
    signature = subprocess.run([str(_openssl()), "dgst", "-sha256", "-verify", str(APPROVER_KEY),
                                "-signature", str(signature_path)], input=raw, capture_output=True)
    require(signature.returncode == 0, "IID independent authorization signature is invalid")
    authority = json.loads(raw)
    require(authority.get("stage") == "7B-3B" and authority.get("authorized") is True
            and authority.get("primary_endpoint") == PRIMARY_ENDPOINT
            and authority.get("approved_preregistration_sha256") == digest(APPROVED_PROTOCOL)
            and authority.get("release_sources_sha256") == digest(manifest_path)
            and authority.get("formal_training_authorized") is False
            and authority.get("stage_7b4_authorized") is False, "IID authorization identity or fingerprints differ")
    verify_scope(authority.get("scope"))
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", authority.get("experiment_id", "")) is not None,
            "Invalid IID run identifier")
    return authority


def check_capacity(directory):
    from .stage7b3b_runtime import storage_envelope

    minimum = storage_envelope()["launch_floor_bytes"]
    available = shutil.disk_usage(directory).free
    require(available >= minimum, f"Project volume below the IID startup threshold: {available} < {minimum}")
    return available


def history_for(item, expected_manifest):
    """Read sealed Scenario A comparison rows using an immutable, read-only handle."""
    path = HISTORY_ROOT / f"seed_{item.seed}" / item.arm / "run.sqlite3"
    expected = expected_manifest.get(path.as_posix())
    require(expected is not None and digest(path) == expected, "Historical reference database SHA differs")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        rows = db.execute("SELECT record, simulated_seconds, trace FROM commits JOIN details USING(id) ORDER BY id")
        events = [json.loads(record) | {"simulated_seconds": elapsed, "trace": json.loads(trace)}
                  for record, elapsed, trace in rows]
    require([e["opportunity_id"] for e in events] == list(range(1, 101))
            and all(e["status"] == "aggregated" and e["global_model_version"] == e["opportunity_id"]
                    for e in events), "The matched historical reference is incomplete")
    return events


def _validate_geometry(iid, label_skew):
    from .stage7b3b_runtime import CommonValidation

    groups = CommonValidation.from_files(iid, label_skew)
    require(len(groups.pooled_ids) == 1000 and all(len(g) == 100 for g in groups.label_skew_groups),
            "Common validation geometry differs")
    return groups.fingerprints()


def historical_group_scores(item, event, data, model, device):
    """Evaluate the sealed comparison model on the exact same held-out group mapping."""
    from hashlib import sha256
    import io
    import torch
    from .experiment import _hash_state

    number = event["opportunity_id"]
    path = HISTORY_ROOT / f"seed_{item.seed}" / item.arm / "run.sqlite3"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        parts = db.execute("SELECT ordinal, data FROM checkpoint_parts WHERE id=? ORDER BY ordinal", (number,)).fetchall()
    if not parts:
        return {"status": "missing", "reason": "historical_exact_checkpoint_unavailable", "opportunity_id": number}
    require([part[0] for part in parts] == [0, 1], "Historical checkpoint packaging is incomplete")
    payload = b"".join(part for _, part in parts)
    require(sha256(payload).hexdigest() == event["checkpoint_sha256"], "Historical checkpoint SHA differs")
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    require(_hash_state(saved["model"]) == event["model_sha256"]
            and saved["ledger_tail"][:4] == [number, event["communication_round"],
                                            event["aggregation_count"], event["global_model_version"]],
            "Historical checkpoint model or cursor differs")
    model.load_state_dict(saved["model"])
    from dataclasses import asdict
    from .server.server import evaluate

    scores = data.endpoint_groups(model, device)
    pooled = asdict(evaluate(model, data.validation, device))
    require(all(abs(pooled[k] - event["trace"]["validation"][k]) <= 1e-6 for k in pooled),
            "Historical pooled evaluation differs on the common ordered validation set")
    return {"status": "observed", "opportunity_id": number, "global_model_version": event["global_model_version"],
            "checkpoint_sha256": event["checkpoint_sha256"], "groups": scores["groups"],
            "common_label_skew": scores["common_label_skew"], "pooled": pooled}


def _execute_arm(directory, item, frozen, identity, old):
    import io
    import torch
    from .candidate import CandidateArm
    from .experiment import _hash_state
    from .models.resnet18 import cifar_resnet18
    from .stage7b1 import _compiled
    from .stage7b2_runtime import publish_views, read_published_generation
    from .stage7b3b_runtime import (
        IidData, IidTransactionalRunner, checkpoint_identity, exact_endpoint, iid_retention, write_evidence,
    )
    from .utils.reproducibility import seed_everything

    cfg, indices, track = frozen
    require(torch.cuda.is_available(), "IID formal execution requires CUDA")
    device = torch.device("cuda:0")
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    seed_everything(item.seed, seed_numpy=True, seed_torch=True, deterministic_torch=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32 = True, False
    torch.set_float32_matmul_precision("highest")
    data = IidData(cfg, item.index_path, indices["label_skew", item.seed], device, item.seed)
    model = cifar_resnet18().to(device)
    require(_hash_state(model.state_dict()) == old[0]["start_model_sha256"], "Initial model differs from paired reference")
    spec = cfg["arms"][item.arm]
    runner = IidTransactionalRunner(
        directory, model, data, device, _compiled(cfg, item.seed),
        CandidateArm(spec["dispatch"], spec["monitor"], spec["aggregation"]), _provider(track), iid_retention(),
        streams={"python_streams": {}, "numpy_streams": {}, "torch_streams": data.evaluation_rng_streams()},
        identity=identity | {"seed": item.seed, "arm": item.arm}, previous_partition=old,
    )
    write_evidence(directory / "run_contract.json", runner.manifest)
    cfg_path = directory / "frozen_config.yaml"
    if cfg_path.exists():
        require(digest(cfg_path) == FORMAL_SHA256, "Persisted formal YAML differs")
    else:
        from .stage7b2_runtime import _publish
        _publish(cfg_path, FORMAL.read_bytes(), None, "frozen_config")
    for number in range(runner.restored_from + 1, 101):
        runner.advance(number)
    progress = publish_views(runner.store, directory)
    _, events, communication = read_published_generation(directory)
    total = sum(row["trace"]["evidence"]["iid_work"]["included_sgd_steps"] for row in events)
    require(events == runner.store.snapshot() and len(events) == len(communication) == 100 and total == 56_000,
            "Completed run disagrees with the authoritative workload or publication")
    require(all(row["global_model_version"] == row["communication_round"] == row["opportunity_id"]
                for row in events), "Completed run model version chain differs")
    retained, pins = runner.store.retained()
    archives = {number: checkpoint_identity(runner.store, events[number - 1]) for number in retained}
    exact = [exact_endpoint(runner.store, number) for number in (79, 95)]
    budget = []
    for _, axis, target in runner.store.policy.pins:
        endpoint = runner.store.registered_endpoint(axis, target)
        if endpoint["endpoint_status"] == "observed":
            row = endpoint["observation"]
            number = row["opportunity_id"]
            endpoint = {k:v for k,v in endpoint.items() if k != "observation"} | {
                "opportunity_id": number, "archive": archives[number], "validation": row["trace"]["validation"],
                "simulated_seconds": row["simulated_seconds"], "cumulative_bytes": row["cumulative_bytes"]}
            earlier = next((value for value in exact if value["opportunity_id"] == number), None)
            if earlier and earlier["group_validation"] is not None:
                endpoint["group_validation"] = earlier["group_validation"]
            else:
                _, envelope = runner.store.read_checkpoint(number)
                saved = torch.load(io.BytesIO(envelope), map_location="cpu", weights_only=False)
                model.load_state_dict(saved["model"])
                endpoint["group_validation"] = data.endpoint_groups(model, device)
        budget.append(endpoint)
    needed = {point["opportunity_id"] for point in (*exact, *budget) if point["endpoint_status"] == "observed"}
    historical_groups = {number: historical_group_scores(item, old[number - 1], data, model, device)
                         for number in sorted(needed)}
    write_evidence(directory / "release_summary.json", {"progress": progress, "retained": archives, "pins": pins,
                   "direct_endpoints": exact, "budget_endpoints": budget, "actual_sgd_steps": total,
                   "historical_common_group_evaluations": historical_groups,
                   "status": "complete", "right_censored": False})


def certify_seed_pair(directory):
    from .stage7b2_runtime import read_published_generation
    from .stage7b3b_runtime import write_evidence

    left, right = (directory / arm for arm in ARMS)
    a, b = (read(p / "run_contract.json") for p in (left, right))
    require(all(a[k] == b[k] for k in ("config_sha256", "data", "resource_snapshot_hashes")),
            "Paired IID config, indices or resource snapshots differ")
    left_events, right_events = (read_published_generation(path)[1] for path in (left, right))
    require(len(left_events) == len(right_events) == 100
            and left_events[0]["start_model_sha256"] == right_events[0]["start_model_sha256"],
            "Paired IID initialization or opportunity coverage differs")
    schedules = []
    for x, y in zip(left_events, right_events, strict=True):
        require(all(x[k] == y[k] for k in ("opportunity_id", "resource_sha256", "accounted_bytes",
                                            "global_model_version", "cumulative_bytes")), "IID pair accounting differs")
        l, r = (row["trace"]["candidate_record"] for row in (x, y))
        feasible = l["plan"]["decision"]["feasible_client_ids"]
        require(feasible == r["plan"]["decision"]["feasible_client_ids"], "IID pair feasibility differs")
        require(all(e["trace"]["evidence"]["iid_work"]["included_sgd_steps"] == 560 for e in (x, y)),
                "IID pair effective workload differs")
        schedules.append({"opportunity_id": x["opportunity_id"], "feasible": feasible,
                          "B1": l["included_client_ids"], "B2": r["included_client_ids"]})
    write_evidence(directory / "pair_acceptance.json", {"variants": list(ARMS), "actual_sgd_steps_per_arm": 56_000,
                   "initial_model_sha256": left_events[0]["start_model_sha256"], "verified_opportunities": len(schedules),
                   "dispatch_sha256": canonical(schedules), "paired_validation_sha256": a["data"]["validation_indices_sha256"]})


def manual_payload(manifest_path):
    """Build a read-only, deterministic preview without creating authorization."""
    sources = release_sources()
    manifest_bytes = manifest_path.read_bytes()
    require(json.loads(manifest_bytes) == sources, "IID manual release manifest does not match installed sources")
    require(sources["approved_preregistration_sha256"] == MANUAL_PREREGISTRATION_SHA256
            and sources["current_shared_release_manifest_sha256"] == MANUAL_DEPENDENCIES_SHA256,
            "Approved preregistration or audited dependency manifest differs")
    _, indices, _ = frozen_metadata()
    payload = {
        "stage": MANUAL_STAGE,
        "authorization_mode": MODE,
        "experiment_id": EXPERIMENT_ID,
        "scope": reviewed_scope(),
        "seed_order": list(SEEDS),
        "arms": list(ARMS),
        "primary_endpoint": PRIMARY_ENDPOINT,
        "formal_training_authorized": False,
        "preregistration_sha256": MANUAL_PREREGISTRATION_SHA256,
        "dataset_index_sha256": INDEX_SHA256,
        "iid_index_bundles": [{"seed": seed, "file": indices["iid", seed].as_posix(),
                              "sha256": digest(indices["iid", seed])} for seed in SEEDS],
        "resource_trace_sha256": TRACK_SHA256,
        "resource_trace_canonical_sha256": TRACK_CANONICAL,
        "config_sha256": FORMAL_SHA256,
        "runtime_manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "runtime_fingerprints": sources,
    }
    validate_scope(payload, reviewed_scope())
    return payload


def launch(manifest_path):
    """Run only the fixed IID matrix after an operator confirms in this process."""
    require(Path.cwd().resolve() == PROJECT, "Start from the project root")
    require_console()
    payload = manual_payload(manifest_path)
    validate_scope(payload, reviewed_scope())
    approval = confirm(payload, lambda: manual_payload(manifest_path))
    expected = canonical(payload)
    require(approval.payload_sha256 == expected, "Local manual confirmation is for another payload")
    root = PROJECT / ROOT
    require(root.resolve() == root, "The IID matrix root cannot be redirected")
    output = root / EXPERIMENT_ID
    require(os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") == ":4096:8",
            "CUDA workspace differs from the verified deterministic environment")
    items = [IidArm(row["seed"], row["arm"], INDEX_MANIFEST.parent / f"seed-{row['seed']}-iid.npz")
             for row in payload["scope"]["matrix"]]
    identity = {"namespace": NAMESPACE, "scenario": "A", "partition": "iid", "authorization_mode": MODE,
                "authorization_payload_sha256": expected, "approved_preregistration_sha256": payload["preregistration_sha256"],
                "release_sources_sha256": payload["runtime_manifest_sha256"]}
    audit = None
    completed = False

    def check_current():
        current = manual_payload(manifest_path)
        validate_scope(current, reviewed_scope())
        require(canonical(current) == expected, "Authorization payload changed inside the writer locks")

    def prepare():
        nonlocal audit
        check_current()
        verify_installed_release(manifest_path)
        check_current()
        check_capacity(root)
        audit_directory = root / ".manual_approval"
        operator = protect_audit_directory(audit_directory)
        pending = ApprovalAudit(audit_directory / "authorization.sqlite3")
        pending.consume(approval, payload, operator)
        audit = pending

    def run(directory, item):
        nonlocal completed
        require(audit is not None, "Local manual approval has not been consumed")
        check_current()
        check_capacity(directory)
        frozen = frozen_metadata()
        require(frozen[1]["iid", item.seed] == item.index_path, "IID matrix bundle path differs")
        old = history_for(item, read(HISTORY_MANIFEST)["files"])
        _validate_geometry(item.index_path, frozen[1]["label_skew", item.seed])
        _execute_arm(directory, item, frozen, identity, old)
        if item.arm == ARMS[1]:
            certify_seed_pair(directory.parent)
        if item == items[-1]:
            audit.finish(approval, completed=True)
            completed = True

    try:
        run_formal_jobs(root, [(item.directory(output), lambda directory, item=item: run(directory, item))
                               for item in items], prepare=prepare)
    except BaseException:
        if audit is not None and not completed:
            try:
                audit.finish(approval, completed=False)
            except (OSError, sqlite3.Error) as audit_error:
                print(f"Could not append the interruption audit event: {audit_error}", file=sys.stderr)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        launch(args.release_manifest)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")

if __name__ == "__main__":
    main()
