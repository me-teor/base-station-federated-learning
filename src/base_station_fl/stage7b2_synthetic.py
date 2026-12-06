"""Independent PF2 runner for fixed synthetic data; no formal entry point."""

import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .stage7b2_pf import Opportunity
from .stage7b2_rng import capture_rng, restore_rng
from .stage7b2_runtime import MIB, RetainedOpportunityStore, RetentionPolicy, publish_views, read_published_generation


SYNTHETIC_SEED = 901
OPPORTUNITIES = 4
SAMPLES = 16
BATCH = 4
MANIFEST = {"synthetic_seed": SYNTHETIC_SEED, "samples": SAMPLES, "batch_size": BATCH, "num_workers": 0,
            "sampler":"explicit CPU permutation generator","data":"fixed synthetic tensors"}
RESOURCE_SHA = sha256(b"PF2 synthetic resource v1").hexdigest()
FAULTS = ("during_checkpoint", "before_commit", "after_commit", "replace_events.jsonl",
          "replace_communication.csv", "replace_progress.json")


def fingerprint(value):
    """Hash tensor bytes with type/shape and recursively hash semantic state."""
    def encode(obj):
        if isinstance(obj, torch.Tensor):
            buf = obj.detach().cpu().contiguous()
            return ["tensor",str(buf.dtype),list(buf.shape),sha256(buf.numpy().tobytes()).hexdigest()]
        if isinstance(obj, np.ndarray):
            return ["array",str(obj.dtype),list(obj.shape),sha256(obj.tobytes()).hexdigest()]
        if isinstance(obj, np.generic):
            return encode(obj.item())
        if isinstance(obj, dict):
            return ["dict",[[str(key),encode(obj[key])] for key in sorted(obj,key=str)]]
        if isinstance(obj, (tuple,list)):
            return [encode(item) for item in obj]
        return obj
    return sha256(json.dumps(encode(value),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def synthetic_policy():
    return RetentionPolicy((3.0,), (350,), (2,), MIB, 8*MIB, 16*MIB, 64*MIB)


def initialize(device):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    random.seed(SYNTHETIC_SEED)
    np.random.seed(SYNTHETIC_SEED)
    torch.manual_seed(SYNTHETIC_SEED)
    model = nn.Sequential(nn.Conv2d(2,3,3,padding=1), nn.BatchNorm2d(3), nn.ReLU(),
                          nn.Dropout(.2), nn.Flatten(),nn.Linear(3*4*4,3)).to(device)
    # Momentum is intentional for testing nonempty optimizer state; the
    # formal configuration remains fixed SGD without momentum.
    opt = torch.optim.SGD(model.parameters(),lr=.03,momentum=.5,foreach=False)
    data_rng = torch.Generator().manual_seed(SYNTHETIC_SEED+1)
    images = torch.randn((SAMPLES,2,4,4),generator=data_rng)
    labels = torch.randint(3,(SAMPLES,),generator=data_rng)
    named = {"python_streams":{"augment":random.Random(SYNTHETIC_SEED+2)},
             "numpy_streams":{"augment":np.random.default_rng(SYNTHETIC_SEED+3)},
             "torch_streams":{name:torch.Generator(device=dev).manual_seed(SYNTHETIC_SEED+offset)
                               for name,dev,offset in (("sampler","cpu",4),("loader","cpu",5),("noise",device,6))}}
    return model,opt,images,labels,named


def exercise_opportunity(model,opt,images,labels,named,device):
    perm = torch.randperm(SAMPLES,generator=named["torch_streams"]["sampler"])
    dataset = TensorDataset(perm,images[perm],labels[perm])
    batches = DataLoader(dataset,batch_size=BATCH,shuffle=False,num_workers=0,generator=named["torch_streams"]["loader"])
    losses, orders, steps = [], [], []
    model.train()
    for ids,x,y in batches:
        orders.append(ids.tolist())
        offset = (random.random()+named["python_streams"]["augment"].random()
                  + np.random.random()+named["numpy_streams"]["augment"].random()+float(torch.rand(()))) * .02
        x = x.to(device)
        noise = torch.rand(x.shape,device=device,generator=named["torch_streams"]["noise"])
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x+offset+.01*noise),y.to(device))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()).hex())
        steps.append(fingerprint(model.state_dict()))
    if device.type=="cuda":
        # Exercise default streams on every visible device; compare their states.
        cuda_draws = [fingerprint(torch.rand(4,device=f"cuda:{i}")) for i in range(torch.cuda.device_count())]
    else:
        cuda_draws = []
    return losses,orders,steps,cuda_draws


def saved_envelope(model,opt,named,device,next_opportunity):
    parameters = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    rng = capture_rng(include_cuda=device.type=="cuda",stream_manifest=MANIFEST | {"next_opportunity":next_opportunity},**named)
    stream = io.BytesIO()
    torch.save({"model":parameters,"optimizer":opt.state_dict(),"rng":rng},stream)
    return stream.getvalue(),rng


def train_synthetic(directory: Path, device_name: str, through: int, *, fault_at: int = 0, phase: str | None = None) -> dict:
    """Train only a tiny fixed fixture, with the DB as the restart authority."""
    if not 1 <= through <= OPPORTUNITIES or device_name not in ("cpu","cuda"):
        raise ValueError("Synthetic runner allows only four small opportunities")
    device = torch.device("cuda:0" if device_name=="cuda" else "cpu")
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the cross-process proof")
    if device.type=="cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Deterministic CUDA environment must be set before startup")
    directory.mkdir(parents=True,exist_ok=True)
    model,opt,images,labels,named = initialize(device)
    initial = fingerprint(model.state_dict())
    data_hash = fingerprint([images,labels])
    run_hash = fingerprint([MANIFEST,device_name,initial,data_hash])
    store = RetainedOpportunityStore(directory/"synthetic.sqlite3",run_hash,initial,synthetic_policy())
    saved = store.resume_latest()
    stored_op = 0
    if saved is not None:
        row, payload = saved
        stored_op = row["opportunity_id"]
        # Trusted bytes from this runner's own store, verified by SHA above.
        state = torch.load(io.BytesIO(payload),map_location="cpu",weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if fingerprint(model.state_dict()) != row["model_sha256"]:
            raise ValueError("Restored model differs from the ledger")
        restore_rng(state["rng"],stream_manifest=MANIFEST | {"next_opportunity":stored_op+1},**named)
        last = store.snapshot()[-1]["trace"]
        if fingerprint(opt.state_dict())!=last["optimizer_sha256"] or fingerprint(state["rng"])!=last["rng_sha256"]:
            raise ValueError("Restored optimizer or RNG differs from the trace")
    pid = os.getpid()
    actions = []
    for opportunity_id in range(1,through+1):
        if store.lookup(opportunity_id):
            continue
        store.prepare()

        def inject(name):
            if opportunity_id==fault_at and name==phase:
                os._exit(77)

        before = fingerprint(model.state_dict())
        losses,orders,steps,cuda_draws = exercise_opportunity(model,opt,images,labels,named,device)
        payload,rng = saved_envelope(model,opt,named,device,opportunity_id+1)
        final = fingerprint(model.state_dict())
        state = model.state_dict()
        parameter_names = dict(model.named_parameters())
        bn_keys = tuple(k for k in state if k.startswith("1."))
        trace = {"model_sha256":final,"tensor_sha256":{k:fingerprint(v) for k,v in state.items()},
                 "trainable_sha256":fingerprint({k:state[k] for k in parameter_names}),
                 "bn_parameters_sha256":fingerprint({k:state[k] for k in bn_keys if k in parameter_names}),
                 "bn_buffers_sha256":fingerprint({k:state[k] for k in bn_keys if k not in parameter_names}),
                 "optimizer_sha256":fingerprint(opt.state_dict()),"rng_sha256":fingerprint(rng),
                 "rng_components":{k:fingerprint(v) for k,v in rng.items()},
                 "batch_order_sha256":fingerprint(orders),"batch_order":orders,
                 "batch_loss_ieee_hex":losses,"per_step_model_sha256":steps,"cuda_default_draws":cuda_draws,
                 "initial_model_sha256":initial,"synthetic_data_sha256":data_hash,"runtime":rng["runtime"]}
        committed = store.commit(Opportunity(opportunity_id,"aggregated",before,final,RESOURCE_SHA,True,200,200,200),
                                 payload,simulated_seconds=2.0*opportunity_id,trace=trace,fault=inject)
        if not committed:
            raise RuntimeError("An unexpected competing writer ran this synthetic opportunity")
        publish_views(store,directory,fault=inject)
        actions.append(opportunity_id)
    progress = publish_views(store,directory)
    return {"synthetic_only":True,"pid":pid,"restored_from_opportunity":stored_op,"executed_opportunities":actions,
            "gpu_count":torch.cuda.device_count() if device.type=="cuda" else 0,
            "device":device_name,"initial_model_sha256":initial,"data_sha256":data_hash,"progress":progress}



def invoke_worker(directory: Path, device: str, through: int, *, fault_at=0, phase=None):
    """Launch only the synthetic fixture in a clean Python interpreter."""
    command = [sys.executable,"-B","-m","base_station_fl.stage7b2_synthetic","--directory",str(directory),
               "--device",device,"--through",str(through)]
    if phase:
        command.extend(("--fault-at",str(fault_at),"--phase",phase))
    env = os.environ | {"CUBLAS_WORKSPACE_CONFIG":":4096:8","PYTHONHASHSEED":str(SYNTHETIC_SEED),
                        "PYTHONDONTWRITEBYTECODE":"1","PYTHONIOENCODING":"utf-8"}
    return subprocess.run(command,env=env,capture_output=True,encoding="utf-8",errors="replace",timeout=120)


def compare_cuda_processes(root: Path) -> dict:
    """Compare an uninterrupted process with a process exit/restart after op 2."""
    baseline, restarted = root/"continuous", root/"restarted"
    if baseline.exists() or restarted.exists():
        raise ValueError("CUDA evidence requires new run directories")
    processes = []
    for path,through in ((baseline,OPPORTUNITIES),(restarted,2),(restarted,OPPORTUNITIES)):
        worker = invoke_worker(path,"cuda",through)
        if worker.returncode:
            raise RuntimeError(f"Synthetic CUDA worker exited with {worker.returncode}: {worker.stderr}")
        processes.append(json.loads(worker.stdout))
    uninterrupted, prefix, resumed = processes
    if (len({row["pid"] for row in processes})!=3 or resumed["restored_from_opportunity"]!=2
            or resumed["executed_opportunities"]!=[3,4] or prefix["executed_opportunities"]!=[1,2]
            or uninterrupted["executed_opportunities"]!=[1,2,3,4]):
        raise RuntimeError("The interrupted treatment did not use an independent resumed process")
    _, events_a, _ = read_published_generation(baseline)
    _, events_b, _ = read_published_generation(restarted)
    differing = []
    checked = []
    for row_a,row_b in zip(events_a,events_b,strict=True):
        trace_a, trace_b = row_a["trace"],row_b["trace"]
        changes = {name:{"continuous":trace_a.get(name),"restarted":trace_b.get(name)}
                   for name in sorted(trace_a.keys()|trace_b.keys()) if trace_a.get(name)!=trace_b.get(name)}
        ledger = {name:{"continuous":row_a.get(name),"restarted":row_b.get(name)}
                  for name in sorted(row_a.keys()|row_b.keys()) if name not in ("checkpoint_sha256","trace")
                  and row_a.get(name)!=row_b.get(name)}
        if changes or ledger:
            differing.append({"opportunity_id":row_a["opportunity_id"],"trace_differences":changes,"ledger_differences":ledger})
        checked.append({"opportunity_id":row_a["opportunity_id"],"batches_checked":len(trace_a["batch_order"]),
                        "continuous_checkpoint_sha256":row_a["checkpoint_sha256"],
                        "restarted_checkpoint_sha256":row_b["checkpoint_sha256"],
                        "model_state_sha256":trace_a["model_sha256"],"optimizer_sha256":trace_a["optimizer_sha256"],
                        "rng_sha256":trace_a["rng_sha256"]})
    return {"synthetic_only":True,"formal_training_started":False,"different_opportunities":differing,
            "level":"bitwise_synthetic" if not differing else "synthetic_divergence",
            "source_data_sha256":uninterrupted["data_sha256"],"synthetic_seed":SYNTHETIC_SEED,
            "runtime":events_b[-1]["trace"]["runtime"],"process_runs":processes,"opportunities":checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),required=True)
    parser.add_argument("--through",type=int,required=True)
    parser.add_argument("--fault-at",type=int,default=0)
    parser.add_argument("--phase",choices=FAULTS)
    args = parser.parse_args()
    print(json.dumps(train_synthetic(args.directory,args.device,args.through,fault_at=args.fault_at,phase=args.phase)))


if __name__=="__main__":
    main()
