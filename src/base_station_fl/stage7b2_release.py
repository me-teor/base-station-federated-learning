"""Scoped 7B-2 release entry with a matrix-wide OS lock.

Formal data and GPU work wait for the global GPU, matrix, and arm locks.
A separate positive authorization record is required; the sealed YAML stays false.
"""

import argparse
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys

from .formal_gpu_gate import formal_gpu_lease
from .local_manual_approval import MODE, approved_run, canonical, code_version, require


PROJECT = Path(__file__).resolve().parents[2]
PLAN = Path("outputs/verification/stage7b2-pf3-20261204-cf75/final_preregistration.json")
PLAN_SHA256 = "bea9c5236a082fe912a3d019e077baaabf4bc79ef590f8bfdee8a70d685b9a7f"
FORMAL = Path("configs/stage7/formal.yaml")
MATRIX_ROOT = Path("outputs/experiments/stage7b2")
MIN_FREE = 34_640_000_000
SEEDS = (7211,7213,7219,7229,7237)
ARMS = ("RB-B1-M0-AVG","RB-B2-M0-AVG")
OPPORTUNITIES = 100
STAGE = "7B-2"


class MatrixBusy(RuntimeError):
    """A different process already owns the shared matrix writer."""


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            result.update(block)
    return result.hexdigest()


def read(path: Path):
    return json.loads(path.read_bytes())


def run_serialized_jobs(matrix_root: Path, jobs: Iterable[tuple[Path,Callable]], *, prepare: Callable | None = None) -> None:
    """Hold one root lock across the matrix and one child lock during each job.

    prepare is for read-only release metadata. Only each job callback may open
    training input or start an output writer, once both locks have been acquired.
    """
    from .stage7b2_runner import single_writer

    requested_root = Path(os.path.abspath(matrix_root))
    work = []
    for directory,callback in jobs:
        requested = Path(os.path.abspath(directory))
        require(requested!=requested_root and requested.is_relative_to(requested_root),
                "Each job must be a child of the shared matrix root")
        work.append((requested.relative_to(requested_root),callback))
    paths = [relative for relative,_ in work]
    require(paths and len(paths)==len(set(paths)),"Jobs need unique child directories")
    # Canonicalize an existing root exactly once. Independent resolves of a
    # missing root and its children can straddle concurrent creation on Windows.
    requested_root.mkdir(parents=True,exist_ok=True)
    root = requested_root.resolve(strict=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(single_writer(root))
        except RuntimeError as exc:
            raise MatrixBusy("The shared matrix writer is busy") from exc
        if prepare is not None:
            prepare()
        for relative,callback in work:
            directory = root/relative
            # Resolve after the global lock so an existing link cannot route
            # an arm to a different root or to another arm directory.
            require(directory.resolve()==directory,"Arm directory changed while waiting for the matrix")
            with single_writer(directory):
                callback(directory)


def run_formal_jobs(matrix_root: Path, jobs: Iterable[tuple[Path, Callable]], *,
                    prepare: Callable | None = None) -> None:
    """Enter the common Windows GPU lease before any matrix writer exists."""
    with formal_gpu_lease():
        run_serialized_jobs(matrix_root, jobs, prepare=prepare)


@dataclass(frozen=True)
class ReleasedArm:
    scenario: str
    seed: int
    arm: str

    def directory(self, root: Path) -> Path:
        return root/self.scenario/f"seed_{self.seed}"/self.arm


def release_arms(plan: dict) -> tuple[ReleasedArm, ...]:
    """The approved subset is two scenarios by five seeds by two arms."""
    require(set(plan["scenarios"])=={"A","B"} and tuple(plan["seeds"])==SEEDS and tuple(plan["arms"])==ARMS,
            "Release scope must be exactly A/B with the five paired seeds")
    require(plan["formal_training_authorized"] is False and plan["planned_runs"]==20
            and plan["formal_runs_completed"]==0 and plan["stage_7b3_authorized"] is False
            and plan["stage_7b4_authorized"] is False,
            "Release metadata differs from the reviewed stage scope")
    require((plan["planned_opportunities_per_run"],plan["planned_clients_per_successful_opportunity"],
             plan["planned_sgd_steps_per_successful_opportunity"],plan["hard_communication_budget_bytes"])==
            (100,7,560,90_000_000_000),"Frozen work and communication budget differ")
    return tuple(ReleasedArm(scenario,seed,arm) for scenario in ("A","B") for seed in SEEDS for arm in ARMS)


def _reviewed_plan() -> dict:
    contents = PLAN.read_bytes()
    require(sha256(contents).hexdigest() == PLAN_SHA256, "The sealed PF3 preregistration differs")
    return json.loads(contents)


def _scope(plan: dict) -> dict:
    return {
        "partition": "label_skew", "opportunities": OPPORTUNITIES,
        "clients_per_opportunity": plan["planned_clients_per_successful_opportunity"],
        "steps_per_opportunity": plan["planned_sgd_steps_per_successful_opportunity"],
        "budget_bytes": plan["hard_communication_budget_bytes"],
        "matrix": [vars(arm) for arm in release_arms(plan)],
    }


def _approval_payload(experiment_id: str, release_manifest: Path) -> dict:
    require(Path.cwd().resolve() == PROJECT, "Start from the project root")
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", experiment_id) is not None,
            "Choose a release-specific output ID")
    root = PROJECT / MATRIX_ROOT
    output = root / experiment_id
    require(root.resolve() == root and output.resolve() == output,
            "The matrix or output root cannot be redirected through a link")
    plan = _reviewed_plan()
    scope = _scope(plan)
    formal_sha256 = digest(FORMAL)
    require(formal_sha256 == plan["frozen_formal_yaml_sha256"], "Formal YAML hash differs")
    return {
        "stage": STAGE, "experiment_id": experiment_id, "authorization_mode": MODE,
        "formal_training_authorized": False, "output": output.relative_to(PROJECT).as_posix(),
        "formal_config_sha256": formal_sha256, "preregistration_sha256": PLAN_SHA256,
        "dataset_index_sha256": plan["frozen_index_manifest_sha256"],
        "runtime_manifest_sha256": digest(release_manifest),
        "code_version": code_version(PROJECT), "scope": scope,
    }


def _record_digest(name: str) -> tuple[str,str]:
    dist = importlib.metadata.distribution(name)
    records = [f for f in dist.files or () if str(f).endswith(".dist-info/RECORD")]
    require(len(records)==1,f"Missing installed metadata RECORD for {name}")
    return dist.version,digest(Path(dist.locate_file(records[0])))


def _verify_release_sources(path: Path, *, expected_sha256: str | None = None) -> None:
    contents = path.read_bytes()
    if expected_sha256 is not None:
        require(sha256(contents).hexdigest() == expected_sha256, "Release source manifest changed after approval")
    sealed = json.loads(contents)
    require(sealed["preregistration_sha256"]==PLAN_SHA256,"Wrong source manifest protocol")
    expected_entry = Path(__file__).resolve().relative_to(PROJECT).as_posix()
    sources = sealed["project_source_sha256"]
    require(all(name in sources for name in (expected_entry,"src/base_station_fl/stage7b2_runner.py",
                                              "src/base_station_fl/stage7b2_runtime.py","src/base_station_fl/stage7b2_rng.py",
                                              "src/base_station_fl/stage7b0.py","src/base_station_fl/candidate.py",
                                              "src/base_station_fl/stage7b1.py","src/base_station_fl/formal_gpu_gate.py")),
            "Source manifest omits the formal entry or core dependencies")
    for name,value in sources.items():
        source = (PROJECT/name).resolve()
        require(source.is_relative_to(PROJECT/"src"/"base_station_fl") and digest(source)==value,f"Release source differs: {name}")
    runtime = sealed["runtime"]
    require(digest(Path(sys.executable))==runtime["python_executable_sha256"],"Python executable fingerprint differs")
    prefix = Path(sys.prefix).resolve()
    for relative,expected in runtime["interpreter_payload_sha256"].items():
        path = (prefix/relative).resolve()
        require(path.is_relative_to(prefix) and digest(path)==expected,f"Python runtime payload differs: {relative}")
    for name,entry in runtime["distributions"].items():
        require(_record_digest(name)==(entry["version"],entry["installed_record_sha256"]),
                f"Installed dependency differs: {name}")
        dist = importlib.metadata.distribution(name)
        for relative,expected in entry["payload_sha256"].items():
            path = Path(dist.locate_file(relative)).resolve()
            require(path.is_relative_to(prefix) and digest(path)==expected,
                    f"Installed dependency payload differs: {name}/{relative}")


def _read_frozen(plan: dict):
    import yaml

    formal = FORMAL.read_bytes()
    require(sha256(formal).hexdigest() == plan["frozen_formal_yaml_sha256"], "Formal YAML hash differs")
    cfg = yaml.safe_load(formal)
    require(cfg["formal_training_authorized"] is False,"The original formal authorization flag must stay false")
    require(tuple(cfg["formal_seeds"])==SEEDS and cfg["training"]["opportunities"]==OPPORTUNITIES
            and cfg["data"]["partitions"]["label_skew_05"]["alpha"]==.5
            and cfg["budget"]["communication_budget_bytes"]==90_000_000_000,"Formal config scope differs")
    index_path = Path(plan["frozen_index_manifest_path"])
    require(index_path==Path(cfg["data"]["split_indices_manifest"])
            and digest(index_path)==plan["frozen_index_manifest_sha256"],"Frozen index manifest differs")
    entries = [r for r in read(index_path)["files"] if r.get("role")=="formal_indices_only" and r.get("partition")=="label_skew"]
    require(sorted(r["seed"] for r in entries)==list(SEEDS),"Formal Label Skew bundles differ")
    index = {item["seed"]: index_path.parent/item["file"] for item in entries}
    for item in entries:
        require(digest(index[item["seed"]])==item["sha256"],"A formal index bundle differs")
    tracks = {}
    for name,scene in plan["scenarios"].items():
        track_file=Path(scene["path"])
        track=read(track_file)
        require(digest(track_file)==scene["file_sha256"] and canonical(track)==scene["canonical_sha256"],"Resource trajectory differs")
        require([item["opportunity_id"] for item in track]==list(range(1,OPPORTUNITIES+1)),"Incomplete trajectory")
        tracks[name]=track
    return cfg,index,tracks


def _provider(track):
    from .simulator.computation import ComputeProfile
    from .simulator.network import Link
    from .simulator.resources import ResourceSnapshot
    from .simulator.simulator import ClientResources

    snapshots = {}
    for row in track:
        raw=row["snapshot"]
        require(canonical(raw)==row["resource_sha256"],"Resource snapshot fingerprint differs")
        clients=tuple((cid,ClientResources(Link(**value["link"]),ComputeProfile(**value["compute"])))
                      for cid,value in raw["clients"])
        require(tuple(cid for cid,_ in clients)==tuple(range(10)),"Resource roster differs")
        snapshots[row["opportunity_id"]]=ResourceSnapshot(raw["version"],clients)

    class SealedProvider:
        def for_round(self, number):
            return snapshots[number]
    return SealedProvider()


def _verify_work(event):
    record=event["trace"]["candidate_record"]
    steps=sum(client["work"]["local_steps"] for client in record["executions"] if client["work"] is not None)
    require(event["status"]=="aggregated" and len(record["selected_client_ids"])==len(record["included_client_ids"])==7
            and steps==560,"Frozen successful-opportunity workload failed; pause and retain the ledger")


def _execute_arm(directory: Path, item: ReleasedArm, frozen, authority_identity):
    import torch
    from .candidate import CandidateArm
    from .models.resnet18 import cifar_resnet18
    from .stage7b0 import PairedData
    from .stage7b1 import _compiled
    from .stage7b2_runner import TransactionalCandidateRunner
    from .stage7b2_runtime import _publish, formal_storage_proposal, publish_views
    from .utils.reproducibility import seed_everything

    cfg,indices,tracks = frozen
    require(torch.cuda.is_available(),"Formal execution requires CUDA")
    device=torch.device("cuda:0")
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    seed_everything(item.seed,seed_numpy=True,seed_torch=True,deterministic_torch=cfg["training"]["deterministic"])
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    spec=cfg["arms"][item.arm]
    require(spec["monitor"]=="M0" and spec["aggregation"]=="AVG","Unexpected algorithm variant")
    data=PairedData(cfg,indices[item.seed],device,seed=item.seed,local_validation=True)
    model=cifar_resnet18().to(device)
    runner=TransactionalCandidateRunner(
        directory,model,data,device,_compiled(cfg,item.seed),CandidateArm(spec["dispatch"],spec["monitor"],spec["aggregation"]),
        _provider(tracks[item.scenario]),formal_storage_proposal(),
        streams={"python_streams":{},"numpy_streams":{},"torch_streams":{}},
        identity=authority_identity | {"scenario":item.scenario,"seed":item.seed,"arm":item.arm},
    )
    for event in runner.store.snapshot():
        _verify_work(event)
    for number in range(runner.restored_from+1,OPPORTUNITIES+1):
        runner.advance(number)
        _verify_work(runner.store.snapshot()[-1])
    progress=publish_views(runner.store,directory)
    points=[runner.store.registered_endpoint(axis,limit) for _,axis,limit in runner.store.policy.pins]
    summary={"progress":progress,"endpoints":points,"release_identity":authority_identity}
    destination=directory/"release_summary.json"
    if destination.exists():
        require(read(destination)==summary,"Existing arm summary differs")
    else:
        payload=(json.dumps(summary,sort_keys=True,allow_nan=False)+"\n").encode()
        _publish(destination,payload,None,"release_summary")


def run_formal_matrix(experiment_id: str, release_manifest: Path) -> None:
    """Run the fixed A/B matrix after consuming live local approval."""
    with approved_run(PROJECT, STAGE, lambda: _approval_payload(experiment_id, release_manifest)) as (payload, fingerprint):
        root = PROJECT / MATRIX_ROOT
        output = root / experiment_id
        require(root.resolve() == root and output.resolve() == output
                and output.relative_to(PROJECT).as_posix() == payload["output"],
                "The approved matrix or output directory changed")
        plan = _reviewed_plan()
        require(_scope(plan) == payload["scope"], "The matrix differs from the approved scope")
        _verify_release_sources(release_manifest, expected_sha256=payload["runtime_manifest_sha256"])
        require(shutil.disk_usage(root if root.exists() else PROJECT).free >= MIN_FREE,
                "Project volume below the 34.64 GB release threshold")
        workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        require(workspace == ":4096:8", "CUDA workspace differs from the verified deterministic environment")
        frozen = _read_frozen(plan)
        identity = {"authorization_sha256": fingerprint, "authorization_mode": MODE,
                    "preregistration_sha256": payload["preregistration_sha256"],
                    "release_sources_sha256": payload["runtime_manifest_sha256"]}

        def run(directory, item):
            _execute_arm(directory, item, frozen, identity)

        selected = release_arms(plan)
        run_serialized_jobs(root, [(item.directory(output), lambda directory, item=item: run(directory, item))
                                   for item in selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--release-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_formal_matrix(args.experiment_id, args.release_manifest)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
