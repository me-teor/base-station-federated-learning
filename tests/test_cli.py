"""Exercise the experiment entry points in subprocesses."""

import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_package_cli_prints_resolved_yaml(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "base_station_fl", "run",
             "--config", "configs/heterogeneous.yaml", "--dry-run", "--show-config"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            yaml.safe_load(result.stdout)["experiment"]["name"], "fedavg-heterogeneous"
        )

    def test_script_entry_point_and_training_guard(self):
        command = [sys.executable, "-B", "experiments/run.py", "run",
                   "--config", "configs/base.yaml"]
        result = subprocess.run(
            [*command, "--dry-run"], capture_output=True, text=True, cwd=ROOT, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Training is not enabled", result.stderr)
