"""Transactional wiring for the Stage 7B-2 CandidateLoop.

This module accepts already constructed data and schedules. It does not read
formal data, authorize a formal run, or expose a formal launcher.
"""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path

import torch

from .experiment import _hash_state
from .server.server import evaluate
from .simulator.opportunity_ledger import AggregationOutcome, ClientExecution, LocalInitialization, LocalWork, ModelTransfer, TransferBytes
from .stage7b0 import AuditedCandidate, _canonical_sha, _hashes
from .stage7b2_pf import Opportunity
from .stage7b2_rng import capture_rng, restore_rng
from .stage7b2_runtime import RetainedOpportunityStore, RetentionPolicy, publish_views
from .stage7b2_synthetic import fingerprint


def _json_value(value):
    return json.loads(json.dumps(value,allow_nan=False))


@contextmanager
def single_writer(directory: Path):
    """Use a process-owned local lock released by the OS on a crash."""
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"writer.lock").open("a+b") as handle:
        handle.seek(0,os.SEEK_END)
        if handle.tell()==0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:
                raise RuntimeError("Another process owns the opportunity writer") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another process owns the opportunity writer") from exc
            try:
                yield
            finally:
                fcntl.flock(handle,fcntl.LOCK_UN)


def model_fingerprints(model, state) -> dict:
    common = _hashes(model,state)
    bn_trainable = {f"{name}.{key}" for name,layer in model.named_modules()
                    if isinstance(layer,torch.nn.BatchNorm2d) for key,_ in layer.named_parameters(recurse=False)}
    return common | {
        "batchnorm_parameters_sha256":_hash_state({name:value for name,value in state.items() if name in bn_trainable}),
        "tensor_sha256":{name:_hash_state({name:value}) for name,value in state.items()},
    }


def _execution(row: Mapping) -> ClientExecution:
    def transfer(value):
        return ModelTransfer(value["start_seconds"],value["end_seconds"],TransferBytes(**value["traffic"]),value["complete"]) if value else None
    work = row["work"]
    if work is not None:
        work = LocalWork(**(work | {"initialization":LocalInitialization(**work["initialization"])}))
    return ClientExecution(row["client_id"],transfer(row["download"]),work,transfer(row["upload"]),row["update_valid"],
                           TransferBytes(**row["control"]))


def _progress_tuple(record) -> tuple:
    return (record.opportunity_id,record.cumulative_communication_rounds,record.aggregation_count,
            record.global_model_version,record.cumulative_budget_bytes,record.ended_at_seconds)


def _sqlite_tuple(row) -> tuple:
    return tuple(row[key] for key in ("opportunity_id","communication_round","aggregation_count",
                                      "global_model_version","cumulative_bytes","simulated_seconds"))


def _ledger_status(record) -> str:
    if record.status=="aggregated":
        return "aggregated"
    return "aggregation_failed" if record.communication_round is not None else "skipped"


def _verify_accounting(record, row) -> None:
    expected = (record.communication.attempted_bytes,record.communication.delivered_bytes,record.communication.budget_bytes)
    checked = tuple(row[k] for k in ("attempted_bytes","delivered_bytes","accounted_bytes"))
    if (_progress_tuple(record)!=_sqlite_tuple(row) or checked!=expected or row["status"]!=_ledger_status(record)
            or row["transfer_started"]!=(record.communication_round is not None)):
        raise ValueError("Candidate ledger disagrees with the committed SQLite generation")


class TransactionalCandidateRunner:
    """Connect real CandidateLoop local SGD and FedAvg to one durable boundary.

    Callers hold single_writer for the run. An exception poisons the in-memory
    cursor. Reopen from SQLite before trying to advance again.
    """

    def __init__(self, directory: Path, model, data, device, config, arm, provider,
                 retention: RetentionPolicy, *, streams: Mapping, identity: Mapping):
        self.directory = directory
        self.model = model
        self.device = device
        self.data = data
        self.provider = provider
        self.streams = streams
        self.journal = io.StringIO()
        self.loop = AuditedCandidate(model,data,device,config,arm,{},self.journal)
        self.opportunities = config["opportunities"]
        if arm.monitor!="M0" or arm.aggregation!="AVG" or arm.policy not in ("B1","B2"):
            raise ValueError("This release wiring only supports B1/B2 with M0 and AVG")
        resource_hashes = [_canonical_sha(asdict(provider.for_round(index))) for index in range(1,self.opportunities+1)]
        self.manifest = {"runner_version":"7B-2-PF3","identity":dict(identity),"arm":asdict(arm),
                         "config_sha256":_canonical_sha(config),"data":data.fingerprints,
                         "resource_snapshot_hashes":resource_hashes,
                         "sampler":"independent permutation seed = seed + 131 * opportunity + client",
                         "loader":"fixed order, generator seed 0, workers 0",
                         "local_optimizer":"fresh plain SGD for each client and opportunity"}
        initial = _hash_state(self.loop.global_state)
        self.payload = self.loop.payload
        self.poisoned = False
        self.restored_from = 0
        self.store = RetainedOpportunityStore(directory/"run.sqlite3",_canonical_sha(self.manifest),initial,retention)
        self._restore(initial)

    def _restore(self, initial_sha: str) -> None:
        prefix = self.store.snapshot()
        latest = self.store.resume_latest()
        if not prefix:
            if latest is not None:
                raise ValueError("Missing transaction details for the committed checkpoint")
            return
        if latest is None or latest[0]["opportunity_id"]!=len(prefix):
            raise ValueError("Checkpoint and replay prefix diverged")
        last_sha = initial_sha
        for index,row in enumerate(prefix,1):
            resource = self.provider.for_round(index)
            if (row["opportunity_id"]!=index or row["start_model_sha256"]!=last_sha
                    or row["resource_sha256"]!=self.manifest["resource_snapshot_hashes"][index-1]):
                raise ValueError("Replay sequence, resource, or model chain mismatch")
            saved_record = row["trace"]["candidate_record"]
            plan = self.loop._prepare(index,resource)
            report = self.loop.ledger.finalize(
                plan,executions=tuple(_execution(item) for item in saved_record["executions"]),
                aggregate=AggregationOutcome(**saved_record["aggregate"]) if saved_record["aggregate"] else None,
                shared_control=TransferBytes(**saved_record["shared_control"]),idle_seconds=saved_record["idle_seconds"],
                skip_reason=saved_record["reason"] if saved_record["status"]=="skipped" else None,
                terminal_reason=saved_record["reason"] if saved_record["status"]=="terminated" else None,
            )
            if _json_value(asdict(report))!=saved_record:
                raise ValueError("Replayed selection, transfers or participant histories differ")
            _verify_accounting(report,row)
            last_sha = row["model_sha256"]
        last, payload = latest
        # Trusted checkpoint generated by this bound SQLite run; SHA verified above.
        state = torch.load(io.BytesIO(payload),map_location="cpu",weights_only=False)
        self.restored_from = len(prefix)
        expected_manifest = self.manifest | {"next_opportunity":self.restored_from+1}
        if state["manifest"]!=expected_manifest or state["ledger_tail"]!=list(_sqlite_tuple(prefix[-1])):
            raise ValueError("Checkpoint cursor or run contract differs")
        expected_history = [asdict(item) for item in self.loop.ledger.states]
        if state["participation"]!=expected_history or _hash_state(state["model"])!=last["model_sha256"]:
            raise ValueError("Restored participation or global model differs")
        if fingerprint(state["rng"])!=prefix[-1]["trace"]["rng_sha256"]:
            raise ValueError("Restored RNG envelope differs from the transaction")
        self.model.load_state_dict(state["model"])
        self.loop.global_state = self.model.state_dict()
        # A detached independent copy survives the next client's in-place SGD.
        self.loop.global_state = {name:val.detach().clone() for name,val in self.loop.global_state.items()}
        restore_rng(state["rng"],stream_manifest=expected_manifest,**self.streams)

    def advance(self, number: int, *, before_commit_evidence: Callable | None = None, fault: Callable | None = None) -> bool:
        """Run exactly one real CandidateLoop opportunity or recognize durable replay."""
        if self.poisoned:
            raise RuntimeError("Reopen the runner after a failed advance")
        if type(number) is not int or not 1<=number<=self.opportunities:
            raise ValueError("Opportunity is outside its plan")
        if self.store.lookup(number) is not None:
            return False
        self.store.prepare()
        resource = self.provider.for_round(number)
        resource_sha = _canonical_sha(asdict(resource))
        if resource_sha!=self.manifest["resource_snapshot_hashes"][number-1]:
            raise ValueError("Resource schedule changed before dispatch")
        self.journal.seek(0)
        self.journal.truncate()
        self.loop.batch_evidence.clear()
        self.loop.hashes.clear()
        try:
            before = _hash_state(self.loop.global_state)
            result = self.loop.step(number,resource)
            record = result.record
            if record.cumulative_budget_bytes>self.loop.config["budget"]["communication_budget_bytes"]:
                raise ValueError("Simulation exceeded its hard communication budget")
            self.model.load_state_dict(self.loop.global_state)
            metrics = asdict(evaluate(self.model,self.data.validation,self.device))
            hashes = model_fingerprints(self.model,self.loop.global_state)
            evidence = before_commit_evidence(result) if before_commit_evidence is not None else {}
            checkpoint_manifest = self.manifest | {"next_opportunity":number+1}
            rng = capture_rng(include_cuda=self.device.type=="cuda",stream_manifest=checkpoint_manifest,**self.streams)
            checkpoint = io.BytesIO()
            torch.save({"manifest":checkpoint_manifest,"model":{k:v.detach().cpu() for k,v in self.loop.global_state.items()},
                        "ledger_tail":list(_progress_tuple(record)),"participation":[asdict(item) for item in self.loop.ledger.states],
                        "rng":rng},checkpoint)
            trace = {"candidate_record":asdict(record),"model":hashes,"validation":metrics,
                     "batch_order":self.loop.batch_evidence,"client_update_sha256":self.loop.hashes,
                     "rng_sha256":fingerprint(rng),"rng_components":{key:fingerprint(value) for key,value in rng.items()},
                     "runtime":rng["runtime"],"evidence":evidence,
                     "optimizer_checkpoint_boundary":"no live client optimizer; plain SGD is rebuilt on dispatch"}
            committed = self.store.commit(
                Opportunity(number,_ledger_status(record),before,hashes["state_sha256"],resource_sha,
                            record.communication_round is not None,record.communication.attempted_bytes,
                            record.communication.delivered_bytes,record.communication.budget_bytes),
                checkpoint.getvalue(),simulated_seconds=record.ended_at_seconds,trace=trace,fault=fault,
            )
            if not committed:
                raise RuntimeError("Unexpected competing writer after pre-dispatch replay check")
            _verify_accounting(record,self.store.snapshot()[-1])
            publish_views(self.store,self.directory,fault=fault)
            return True
        except BaseException:
            self.poisoned = True
            raise
