"""ResNet18 CUDA acceptance fixture. Formal data and formal launch are unavailable."""

import argparse
from dataclasses import replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
import yaml

from . import stopping_diagnostic
from .candidate import CandidateArm
from .experiment import _hash_state
from .models.resnet18 import cifar_resnet18
from .stage7_preflight import _resource_provider
from .stage7b0 import PairedData, _canonical_sha, _indices_sha, _loader
from .stage7b1 import _compiled
from .stage7b2_runner import TransactionalCandidateRunner, single_writer
from .stage7b2_runtime import formal_storage_proposal, publish_views, read_published_generation
from .stage7b2_synthetic import fingerprint


FORMAL_PATH = Path("configs/stage7/formal.yaml")
FORMAL_SHA = "bb6d1ba4af513b28703c5e56dbefdbbd94fca56241afb1af7d6a62fc090261f9"
SYNTHETIC_SEED = 36017
OPPORTUNITIES = 3
TRAIN_SAMPLES = 4
ROSTER = 10
FAULTS = ("during_checkpoint","before_commit","after_commit")


def require(condition,message):
    if not condition:
        raise ValueError(message)


class TracedShard(Dataset):
    """Record which synthetic IDs the real DataLoader actually reads."""

    def __init__(self, ids, data):
        self.ids = ids
        self.data = data
        self.reads = []

    def __getitem__(self,index):
        self.reads.append(int(self.ids[index]))
        return self.data[index]

    def __len__(self):
        return len(self.ids)


class SyntheticPairedData(PairedData):
    """Use PairedData.loaders unchanged with synthetic tensors in memory."""

    def __init__(self, cfg, device, generator):
        self.seed = SYNTHETIC_SEED
        self.batch = cfg["training"]["batch_size"]
        self.device = device
        self.source_clients = tuple(np.arange(i*TRAIN_SAMPLES,(i+1)*TRAIN_SAMPLES) for i in range(ROSTER))
        total = ROSTER*TRAIN_SAMPLES
        images = torch.randn(total+10,3,32,32,generator=generator)
        labels = torch.arange(total+10) % 10
        self.shards = tuple(TracedShard(indices,TensorDataset(images[indices],labels[indices])) for indices in self.source_clients)
        self.validation = _loader(TensorDataset(images[total:],labels[total:]),self.batch,device)
        self.loader_sources = {}
        self.fingerprints = {"origin":"synthetic_tensors_in_memory","sample_fixture_sha256":fingerprint([images,labels]),
                             "train_indices_sha256":_indices_sha(range(total)),"validation_indices_sha256":_indices_sha(range(total,total+10)),
                             "client_indices_sha256":[_indices_sha(ids) for ids in self.source_clients]}

    def loaders(self, opportunity,cid,count,journal,evidence):
        exact = super().loaders(opportunity,cid,count,journal,evidence)
        self.loader_sources[cid] = [(loader.generator,fingerprint(loader.generator.get_state())) for loader in exact]
        return exact

    def reset_trace(self):
        self.loader_sources.clear()
        for shard in self.shards:
            shard.reads.clear()

    def recorded_batches(self):
        actual = {}
        for cid, sources in self.loader_sources.items():
            ids = self.shards[cid].reads
            size = len(self.shards[cid])
            require(len(ids)==size*len(sources),"DataLoader read count differs from planned epochs")
            epochs = [ids[i:i+size] for i in range(0,len(ids),size)]
            actual[str(cid)] = {"epoch_order_sha256":[_indices_sha(indices) for indices in epochs],
                "batches":[[indices[i:i+self.batch] for i in range(0,len(indices),self.batch)] for indices in epochs],
                "loader_generator_before":[state for _,state in sources],
                "loader_generator_after":[fingerprint(gen.get_state()) for gen,_ in sources]}
        return actual


def _optimizer_observer(kind, captures):
    def observe(model,config):
        optimizer = kind(model,config)
        state = optimizer.state_dict()
        group = state["param_groups"][0]
        require(type(optimizer) is torch.optim.SGD and not state["state"] and len(state["param_groups"])==1,
                "Expected fresh plain client SGD")
        require((group["lr"],group["momentum"],group["weight_decay"])==(.01,0,0),"Frozen optimizer differs")
        facts = {"type":"torch.optim.SGD","lr":group["lr"],"momentum":group["momentum"],"weight_decay":group["weight_decay"],
                 "initial_state_entries":len(state["state"]),"steps":0,"final_state_entries":None}
        captures.append(facts)

        def stepped(opt,args,kwargs):
            facts["steps"] += 1
            facts["final_state_entries"] = len(opt.state)

        optimizer.register_step_post_hook(stepped)
        return optimizer
    return observe


def locked_config():
    contents = FORMAL_PATH.read_bytes()
    cfg = yaml.safe_load(contents)
    require(sha256(contents).hexdigest()==FORMAL_SHA and cfg["formal_training_authorized"] is False,
            "Frozen YAML or training authorization differs")
    require(SYNTHETIC_SEED not in cfg["formal_seeds"],"Synthetic fixture unexpectedly uses a formal seed")
    return cfg


def _storage_policy():
    # Keep the real space/WAL/envelope limits, use cutoffs inside the fixture.
    return replace(formal_storage_proposal(),time_targets=(50,85),byte_targets=(800_000_000,1_500_000_000),
                   boundary_opportunities=(2,3))


def run_fixture(directory: Path, policy: str, through: int, *, fault_at=0, phase=None):
    require(policy in ("B1","B2") and 1<=through<=OPPORTUNITIES,"Outside the small synthetic fixture")
    verification = Path("outputs/verification").resolve()
    resolved = directory.resolve()
    require(resolved.is_relative_to(verification) and resolved.relative_to(verification).parts[0].startswith("stage7b2-pf3-"),
            "Synthetic outputs must be in an independent PF3 verification directory")
    cfg = locked_config()
    device = torch.device("cuda:0")
    require(torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8",
            "An explicitly configured deterministic CUDA process is required")
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    torch.use_deterministic_algorithms(cfg["training"]["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    random.seed(SYNTHETIC_SEED)
    np.random.seed(SYNTHETIC_SEED)
    torch.manual_seed(SYNTHETIC_SEED)
    generator = torch.Generator().manual_seed(SYNTHETIC_SEED+1)
    streams = {"python_streams":{"audit_probe":random.Random(SYNTHETIC_SEED+2)},
               "numpy_streams":{"audit_probe":np.random.default_rng(SYNTHETIC_SEED+3)},
               "torch_streams":{"synthetic_data":generator,
                   "audit_cuda_probe":torch.Generator(device=device).manual_seed(SYNTHETIC_SEED+4)}}
    data = SyntheticPairedData(cfg,device,generator)
    model = cifar_resnet18().to(device)
    config = _compiled(cfg,SYNTHETIC_SEED)
    config["opportunities"] = OPPORTUNITIES
    provider = _resource_provider(cfg,cfg["scenarios"]["strong_communication"])
    arm = CandidateArm(policy,"M0","AVG")
    with single_writer(directory):
        runner = TransactionalCandidateRunner(directory,model,data,device,config,arm,provider,_storage_policy(),streams=streams,
                                               identity={"fixture_only":True,"formal_yaml_sha256":FORMAL_SHA})
        handled = []
        sizes = []
        for number in range(1,through+1):
            data.reset_trace()
            captures = []

            def evidence(result):
                optimizer_rows = []
                for client,seen in zip(result.clients,captures,strict=True):
                    require(seen["steps"]==client.sgd_steps and seen["final_state_entries"]==0,
                            "Actual plain SGD steps or optimizer state differ")
                    optimizer_rows.append({"client_id":client.client_id,**seen})
                actual = data.recorded_batches()
                for cid,entry in actual.items():
                    require(entry["epoch_order_sha256"]==runner.loop.batch_evidence[int(cid)]["epoch_order_sha256"],
                            "Actual sampled order differs from PairedData plan")
                probe = {"python":[random.random(),streams["python_streams"]["audit_probe"].random()],
                         "numpy":[np.random.random(),streams["numpy_streams"]["audit_probe"].random()],
                         "torch_cpu":fingerprint(torch.rand(5)),
                         "torch_cuda_all":[fingerprint(torch.rand(5,device=f"cuda:{i}")) for i in range(torch.cuda.device_count())],
                         "explicit_cuda":fingerprint(torch.rand(5,device=device,generator=streams["torch_streams"]["audit_cuda_probe"]))}
                return {"local_optimizer":optimizer_rows,"data_loader":actual,"rng_probe":probe}

            def fault(label):
                if fault_at==number and phase==label:
                    os._exit(77)

            with patch.object(stopping_diagnostic,"_optimizer",_optimizer_observer(stopping_diagnostic._optimizer,captures)):
                if runner.advance(number,before_commit_evidence=evidence,fault=fault):
                    handled.append(number)
                    sizes.append(runner.store.last_commit_sizes | {"opportunity_id":number})
        progress = publish_views(runner.store,directory)
        endpoints = []
        for _,axis,target in runner.store.policy.pins:
            value = runner.store.registered_endpoint(axis,target)
            item = {k:v for k,v in value.items() if k!="observation"}
            if value["endpoint_status"]=="observed":
                saved = value["observation"]
                item.update(opportunity_id=saved["opportunity_id"],global_model_version=saved["global_model_version"],
                            model_sha256=saved["model_sha256"])
            endpoints.append(item)
        retained,_ = runner.store.retained()
        checkpoint_files = []
        for number in retained:
            state_record,payload = runner.store.read_checkpoint(number)
            state = torch.load(io.BytesIO(payload),map_location="cpu",weights_only=False)
            require(_hash_state(state["model"])==state_record["model_sha256"],"Pinned checkpoint model hash differs")
            require(len(payload)<=runner.store.policy.max_envelope_bytes,"ResNet18 checkpoint envelope is oversized")
            path = directory/f"accepted-op{number:03d}.pt"
            # Export only the final recovery checkpoint, retaining the stage's SQLite sources.
            if number==through and not path.exists():
                with path.open("xb") as output:
                    output.write(payload)
            if path.is_file():
                require(sha256(path.read_bytes()).hexdigest()==state_record["checkpoint_sha256"],"Exported checkpoint SHA differs")
            checkpoint_files.append({"opportunity_id":number,"envelope_bytes":len(payload),"checkpoint_sha256":state_record["checkpoint_sha256"],
                                     "model_sha256":state_record["model_sha256"],"exported_file":path.name if path.exists() else None})
        return {"synthetic_only":True,"formal_training_authorized":False,"pid":os.getpid(),"arm":policy,
                "restored_from_opportunity":runner.restored_from,"executed_opportunities":handled,
                "payload_bytes":runner.payload,"progress":progress,"endpoints":endpoints,"storage_measurements":sizes,
                "verified_checkpoints":checkpoint_files}


def invoke_worker(directory: Path, policy: str, through: int, *, fault_at=0, phase=None):
    args = [sys.executable,"-B","-m","base_station_fl.stage7b2_pf3_fixture","--directory",str(directory),
            "--policy",policy,"--through",str(through)]
    if phase:
        args.extend(("--fault-at",str(fault_at),"--phase",phase))
    env = os.environ | {"CUBLAS_WORKSPACE_CONFIG":":4096:8","PYTHONHASHSEED":str(SYNTHETIC_SEED),"PYTHONDONTWRITEBYTECODE":"1",
                        "PYTHONIOENCODING":"utf-8"}
    return subprocess.run(args,env=env,capture_output=True,encoding="utf-8",errors="replace",timeout=600)


def compare_fixture(root: Path) -> dict:
    a,b,c = (root/name for name in ("continuous_b2","interrupted_b2","b1_smoke"))
    require(not any(p.exists() for p in (a,b,c)),"Fixture outputs already exist")
    uninterrupted = invoke_worker(a,"B2",3)
    require(uninterrupted.returncode==0,uninterrupted.stderr)
    crash = invoke_worker(b,"B2",3,fault_at=1,phase="after_commit")
    require(crash.returncode==77,crash.stderr or "After-commit interruption did not occur")
    had_progress = (b/"progress.json").is_file()
    resumed = invoke_worker(b,"B2",3)
    require(resumed.returncode==0,resumed.stderr)
    b1 = invoke_worker(c,"B1",1)
    require(b1.returncode==0,b1.stderr)
    continuous, restart, b1_result = (json.loads(r.stdout) for r in (uninterrupted,resumed,b1))
    require(not had_progress and restart["restored_from_opportunity"]==1 and restart["executed_opportunities"]==[2,3]
            and continuous["pid"]!=restart["pid"],"Restore must use a new process and the committed unexported boundary")
    views_a,events_a,comm_a = read_published_generation(a)
    views_b,events_b,comm_b = read_published_generation(b)
    diffs = []
    compared = []
    for x,y in zip(events_a,events_b,strict=True):
        changed = [k for k in sorted(x["trace"].keys()|y["trace"].keys()) if x["trace"].get(k)!=y["trace"].get(k)]
        ledger = [k for k in sorted(x.keys()|y.keys()) if k not in ("trace","checkpoint_sha256") and x.get(k)!=y.get(k)]
        if changed or ledger:
            model_a,model_b = (row["trace"]["model"]["tensor_sha256"] for row in (x,y))
            diff_keys = [key for key in sorted(model_a.keys()|model_b.keys()) if model_a.get(key)!=model_b.get(key)]
            diffs.append({"opportunity_id":x["opportunity_id"],"mismatched_trace_fields":changed,"mismatched_ledger_fields":ledger,
                          "affected_tensor_keys":diff_keys,"continuous_validation":x["trace"]["validation"],
                          "resumed_validation":y["trace"]["validation"]})
        step_count = sum(r["steps"] for r in x["trace"]["evidence"]["local_optimizer"])
        require(step_count==35,"Expected 35 synthetic steps at each opportunity")
        compared.append({"opportunity_id":x["opportunity_id"],"global_model_version":x["global_model_version"],
                         "synthetic_sgd_steps":step_count,"cumulative_communication_bytes":x["cumulative_bytes"],
                         "checkpoint_sha256_continuous":x["checkpoint_sha256"],"checkpoint_sha256_resumed":y["checkpoint_sha256"],
                         "model":x["trace"]["model"],"rng_components":x["trace"]["rng_components"],
                         "actual_batch_order":x["trace"]["evidence"]["data_loader"]})
    pins_equal = [{k:v for k,v in r.items() if k!="checkpoint_sha256"} for r in continuous["endpoints"]]==[
        {k:v for k,v in r.items() if k!="checkpoint_sha256"} for r in restart["endpoints"]]
    require(len(compared)==3 and all(p["endpoint_status"]=="observed" for p in restart["endpoints"]),"ResNet18 pinned endpoint evidence is incomplete")
    return {"synthetic_only":True,"formal_training_authorized":False,"level":"bitwise_synthetic_resnet18" if not diffs and comm_a==comm_b and pins_equal
            else "synthetic_resnet18_divergence","differences":diffs,"communication_rows_equal":comm_a==comm_b,
            "endpoint_models_equal":pins_equal,"crash_returncode":crash.returncode,
            "progress_existed_before_reopening":had_progress,"continuous":continuous,"resumed":restart,
            "b1_smoke":b1_result,"compared_opportunities":compared,"cuda_runtime":events_b[-1]["trace"]["runtime"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--policy",choices=("B1","B2"),required=True)
    parser.add_argument("--through",type=int,required=True)
    parser.add_argument("--fault-at",type=int,default=0)
    parser.add_argument("--phase",choices=FAULTS)
    args = parser.parse_args()
    print(json.dumps(run_fixture(args.directory,args.policy,args.through,fault_at=args.fault_at,phase=args.phase),allow_nan=False))


if __name__=="__main__":
    main()
