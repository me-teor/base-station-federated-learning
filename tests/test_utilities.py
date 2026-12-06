"""Check module imports, seed reproducibility, logging, and CSV records."""

import csv
import importlib
import logging
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from base_station_fl.utils.logging import configure_logging
from base_station_fl.utils.records import CsvRecordWriter
from base_station_fl.utils.reproducibility import seed_everything


class ImportTests(unittest.TestCase):
    def test_package_modules_import(self):
        for module in ("data", "models", "clients", "server", "algorithms", "simulator", "utils"):
            with self.subTest(module=module):
                self.assertIsNotNone(importlib.import_module(f"base_station_fl.{module}"))


class SeedTests(unittest.TestCase):
    def test_python_numpy_and_torch_cpu_draws_reproduce(self):
        def draws(seed):
            seed_everything(seed, seed_numpy=True, seed_torch=True)
            return random.random(), np.random.random(4).tolist(), torch.rand(4).tolist()

        first = draws(42)
        self.assertEqual(first, draws(42))
        self.assertNotEqual(first, draws(43))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_torch_cuda_draws_reproduce(self):
        seed_everything(42, seed_torch=True)
        first = torch.rand(4, device="cuda")
        seed_everything(42, seed_torch=True)
        self.assertTrue(torch.equal(first, torch.rand(4, device="cuda")))

    def test_invalid_seed_rejected(self):
        for seed in (True, -1, 2**32):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                seed_everything(seed)


class LoggingTests(unittest.TestCase):
    def test_project_logger_uses_file_and_replaces_handlers(self):
        with tempfile.TemporaryDirectory() as temp:
            log_file = Path(temp) / "run.log"
            logger = configure_logging("WARNING", log_file=log_file)
            try:
                logger.info("filtered message")
                logger.warning("recorded message")
                self.assertEqual(len(logger.handlers), 2)
                self.assertIs(logger, configure_logging("INFO"))
                self.assertEqual(len(logger.handlers), 1)
                content = log_file.read_text(encoding="utf-8")
                self.assertIn("WARNING base_station_fl | recorded message", content)
                self.assertNotIn("filtered message", content)
            finally:
                for handler in list(logger.handlers):
                    logger.removeHandler(handler)
                    handler.close()
                logger.setLevel(logging.NOTSET)


class CsvRecordTests(unittest.TestCase):
    def test_csv_columns_values_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rounds.csv"
            with CsvRecordWriter(path, ("round", "loss")) as writer:
                writer.write({"round": 1, "loss": 1.2})
                with self.assertRaisesRegex(ValueError, "schema mismatch"):
                    writer.write({"round": 2, "accuracy": 0.5})
            with self.assertRaises(FileExistsError):
                with CsvRecordWriter(path, ("round", "loss")):
                    self.fail("An existing experiment file must not be replaced.")
            with path.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [{"round": "1", "loss": "1.2"}])
