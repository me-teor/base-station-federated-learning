"""Limit the interface harness and its analytical dispatch to the two approved opportunities."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from base_station_fl.stage7b0 import ARMS, _frozen, _plan, _provider


class Stage7B0Tests(unittest.TestCase):
    def test_static_preflight_has_fourteen_expected_dispatches(self):
        config = yaml.safe_load(Path("configs/stage7/formal.yaml").read_bytes())
        provider = _provider(config)
        curves = {(speed, k): k * 0.002 / speed for speed in (1, 2, 4) for k in range(1, 6)}
        plan = _plan(config, provider, curves, 44_734_408)
        self.assertEqual(set(plan), {(arm, i) for arm in ARMS for i in (1, 2)})
        self.assertEqual({row["resource_sha256"] for row in plan.values()},
                         {plan["FedAvg", 1]["resource_sha256"]})
        self.assertEqual([plan["FedAvg", i]["cap"] for i in (1, 2)], [3, 3])
        self.assertEqual([plan["FedEff-Capped", i]["cap"] for i in (1, 2)], [1, 2])
        self.assertEqual([plan["RB-B2-MB-Observe-NOVA", i]["participants"] for i in (1, 2)], [7, 7])
        with self.assertRaises(ValueError):
            provider.for_round(3)

    def test_wrong_manifest_bytes_are_refused_before_file_lookup(self):
        with TemporaryDirectory() as temp:
            altered = Path(temp) / "altered.yaml"
            altered.write_text("formal_training_authorized: false\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "formal YAML SHA-256"):
                _frozen(altered)
