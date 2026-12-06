"""Checks for the supplied configurations and inheritance error handling."""

import tempfile
import unittest
from pathlib import Path

from base_station_fl.utils.config import ConfigError, configured_partition_kind, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class ConfigTests(unittest.TestCase):
    def test_all_project_configs_load(self):
        partition_types = {
            "base": "iid",
            "iid": "iid",
            "label_skew": "label_skew",
            "quantity_skew": "quantity_skew",
            "non_iid": "joint_skew",
            "heterogeneous": "joint_skew",
            "dynamic_network": "joint_skew",
        }
        for name, partition_type in partition_types.items():
            with self.subTest(config=name):
                config = load_config(CONFIGS / f"{name}.yaml")
                self.assertEqual(config["data"]["partition"]["kind"], partition_type)
                self.assertEqual(config["training"]["batch_size"], 32)
                self.assertFalse(config["data"]["download"])
                self.assertNotIn("extends", config)


    def test_partition_versions_keep_stage_two_replay_and_enable_balanced_iid(self):
        self.assertEqual(configured_partition_kind({"kind": "iid"}), "iid_random")
        self.assertEqual(configured_partition_kind({"kind": "dirichlet"}), "joint_skew")
        current = load_config(CONFIGS / "iid.yaml")
        self.assertEqual(configured_partition_kind(current["data"]["partition"]), "iid")
        for name in ("a_synthetic", "b_cifar_smoke", "c_iid_e3", "d_iid_e5"):
            with self.subTest(config=name):
                historical = load_config(CONFIGS / "stage2" / f"{name}.yaml")
                self.assertEqual(configured_partition_kind(historical["data"]["partition"]), "iid_random")
        joint = load_config(CONFIGS / "stage2" / "d_noniid_e5.yaml")
        self.assertEqual(configured_partition_kind(joint["data"]["partition"]), "joint_skew")
        self.assertIn("Joint Skew", joint["experiment"]["group"])

    def test_partition_config_rejects_invalid_version_and_mismatched_quantity_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "base.yaml").write_bytes((CONFIGS / "base.yaml").read_bytes())
            derived = root / "invalid.yaml"
            for override, message in (
                ("{kind: iid, version: 3}", "version must be 1 or 2"),
                ("{kind: quantity_skew, client_weights: [1, 2]}", "one finite positive weight"),
                ("{kind: label_skew, alpha: 0.5, client_weights: [1, 2]}", "only valid"),
            ):
                with self.subTest(override=override):
                    derived.write_text(
                        f"extends: base.yaml\ndata:\n  partition: {override}\n", encoding="utf-8"
                    )
                    with self.assertRaisesRegex(ConfigError, message):
                        load_config(derived)

    def test_recursive_merge_preserves_sibling_values(self):
        config = load_config(CONFIGS / "dynamic_network.yaml")
        self.assertEqual(config["data"]["partition"]["alpha"], 0.5)
        self.assertEqual(config["simulation"]["compute"]["profile"], "heterogeneous")
        self.assertEqual(config["simulation"]["communication"]["profile"], "heterogeneous")
        self.assertGreater(config["simulation"]["communication"]["uplink_mbps"]["high"], 0)
        self.assertEqual(config["simulation"]["dynamics"], {"bandwidth": True, "compute": True})

    def test_invalid_yaml_or_inheritance_is_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "config.yaml"
            for content, expected in (
                ("[", "Cannot read"),
                ("- value", "must contain a mapping"),
                ("extends: config.yaml", "inheritance cycle"),
                ("extends: missing.yaml", "Cannot read"),
            ):
                with self.subTest(content=content):
                    config.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ConfigError, expected):
                        load_config(config)

    def test_invalid_alpha_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "base.yaml"
            base.write_bytes((CONFIGS / "base.yaml").read_bytes())
            config = Path(temp) / "invalid.yaml"
            config.write_text(
                "extends: base.yaml\ndata:\n  partition: {kind: dirichlet, alpha: 0}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ConfigError, "finite, positive alpha"):
                load_config(config)
