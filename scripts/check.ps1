[CmdletBinding()]
param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$interpreter = (Get-Command $Python -CommandType Application).Source
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$previousPythonPath = $env:PYTHONPATH
$previousDevices = $env:CUDA_VISIBLE_DEVICES
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$env:CUDA_VISIBLE_DEVICES = '-1'
Push-Location -LiteralPath $projectRoot
try {
    @'
import os
import sys
import unittest
from pathlib import Path

import torch

if sys.version_info < (3, 10):
    raise SystemExit("Use Python 3.10 or newer.")
if torch.cuda.is_available():
    raise SystemExit("CPU self-check requires CUDA to be hidden from this interpreter.")
for variable in ("STAGE7B2_RG_LOCK_EVIDENCE_DIR", "STAGE7B3C_GATE_EVIDENCE"):
    os.environ.pop(variable, None)

sys.path.insert(0, str(Path("tests").resolve()))
names = [
    "test_candidate_ablation_report",
    "test_cli",
    "test_communication_export",
    "test_config",
    "test_fedavg.AggregationTests",
    "test_fedeff.FedEffMathTests",
    "test_fednova.FedNovaMathTests",
    "test_fedstop.FedStopPolicyTests",
    "test_formal_gpu_gate",
    "test_local_manual_approval",
    "test_opportunity_ledger",
    "test_participation",
    "test_partitions",
    "test_resource_feasibility",
    "test_simulator",
    "test_stage7_final_review",
    "test_stage7_preregistration",
    "test_stage7b0",
    "test_stage7b1",
    "test_stage7b1_feasibility_report",
    "test_stage7b2_preflight",
    "test_stage7b2_release_gate",
    "test_stage7b2_runtime.StorageTests",
    "test_stage7b3b_release",
    "test_stopping.StopControllerTests",
    "test_stopping.PredictionAuditTests",
    "test_utilities",
]
tests = unittest.defaultTestLoader.loadTestsFromNames(names)
result = unittest.TextTestRunner(verbosity=2).run(tests)
raise SystemExit(0 if result.wasSuccessful() else 1)
'@ | & $interpreter -B -
    if ($LASTEXITCODE -ne 0) { throw "CPU safety tests failed ($LASTEXITCODE)." }

    & $interpreter -B -m base_station_fl run --config configs/iid.yaml --dry-run
    if ($LASTEXITCODE -ne 0) { throw "CLI dry-run failed ($LASTEXITCODE)." }
}
finally {
    Pop-Location
    $env:PYTHONPATH = $previousPythonPath
    $env:CUDA_VISIBLE_DEVICES = $previousDevices
}
