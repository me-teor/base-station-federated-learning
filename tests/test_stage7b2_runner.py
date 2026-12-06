"""PF3 wiring tests. ResNet18 CUDA process evidence is collected separately."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from base_station_fl.candidate import CandidateArm
from base_station_fl.stage7_preflight import _resource_provider
from base_station_fl.stage7b1 import _compiled
from base_station_fl.stage7b2_pf3_fixture import SyntheticPairedData, locked_config, run_fixture
from base_station_fl.stage7b2_runner import TransactionalCandidateRunner, single_writer
from base_station_fl.stage7b2_runtime import formal_storage_proposal, publish_views, read_published_generation


class InjectedStop(RuntimeError):
    pass


class TransactionalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        self.cfg = locked_config()
        self.policy = replace(formal_storage_proposal(),time_targets=(.15,),byte_targets=(800_000_000,),
                              boundary_opportunities=(2,))
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads,threads)

    def runner(self, *, budget_changes=None, device="cpu"):
        random.seed(15)
        np.random.seed(15)
        torch.manual_seed(15)
        target = torch.device(device)
        generator = torch.Generator().manual_seed(19)
        config = _compiled(deepcopy(self.cfg),15)
        config["opportunities"] = 3
        config["training"]["max_epochs"] = 1
        config["budget"].update(budget_changes or {})
        data = SyntheticPairedData(self.cfg,target,generator)
        model = nn.Sequential(nn.Conv2d(3,2,1),nn.BatchNorm2d(2),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(2,10))
        provider = _resource_provider(self.cfg,self.cfg["scenarios"]["strong_communication"])
        return TransactionalCandidateRunner(self.path,model,data,target,config,CandidateArm("B2","M0","AVG"),provider,
                    self.policy,streams={"python_streams":{},"numpy_streams":{},"torch_streams":{"fixture_data":generator}},
                    identity={"fixture_only":True,"test":"CPU replay contract"})

    def interruption(self, phase, after_commit):
        with single_writer(self.path):
            first = self.runner()
            self.assertTrue(first.advance(1))
            def stop(boundary):
                if boundary==phase:
                    raise InjectedStop(phase)
            with self.assertRaises(InjectedStop):
                first.advance(2,fault=stop)
            with self.assertRaisesRegex(RuntimeError,"Reopen"):
                first.advance(2)
            self.assertEqual(read_published_generation(self.path)[0]["opportunity_id"],1)
        with single_writer(self.path):
            reopened = self.runner()
            self.assertEqual(reopened.restored_from,2 if after_commit else 1)
            self.assertEqual(reopened.advance(2),not after_commit)
            self.assertFalse(reopened.advance(2))
            self.assertTrue(reopened.advance(3))
            publish_views(reopened.store,self.path)
            progress,events,communication = read_published_generation(self.path)
            self.assertEqual([x["global_model_version"] for x in events],[1,2,3])
            self.assertEqual(progress["cumulative_bytes"],3*14*reopened.payload)
            self.assertEqual(communication[-1]["opportunity_id"],"3")
            self.assertEqual(sum(c.aggregation_inclusion_count for c in reopened.loop.ledger.states),21)
            self.assertEqual(events[-1]["trace"]["candidate_record"]["after"],
                             reopened.store.snapshot()[-1]["trace"]["candidate_record"]["after"])
            self.assertEqual(reopened.store.registered_endpoint("simulated_seconds",.15)["endpoint_status"],"observed")

    def test_fault_while_checkpoint_transaction_is_in_progress(self):
        self.interruption("during_checkpoint",False)

    def test_fault_before_commit(self):
        self.interruption("before_commit",False)

    def test_fault_after_commit_before_view_publication(self):
        self.interruption("after_commit",True)

    def test_skip_replay_keeps_participation_debt_and_unchanged_model(self):
        with single_writer(self.path):
            writer = self.runner(budget_changes={"communication_budget_bytes":0})
            self.assertTrue(writer.advance(1))
        with single_writer(self.path):
            resumed = self.runner(budget_changes={"communication_budget_bytes":0})
            self.assertEqual(resumed.restored_from,1)
            self.assertEqual(resumed.store.snapshot()[0]["status"],"skipped")
            self.assertEqual({c.participation_deficit for c in resumed.loop.ledger.states},{.3})
            self.assertTrue(resumed.advance(2))
            self.assertEqual(resumed.store.snapshot()[-1]["cumulative_bytes"],0)
            self.assertEqual(resumed.store.snapshot()[-1]["global_model_version"],0)

    def test_rejects_resume_under_different_run_contract(self):
        with single_writer(self.path):
            writer = self.runner()
            writer.advance(1)
        with single_writer(self.path), self.assertRaisesRegex(ValueError,"identity mismatch"):
            self.runner(budget_changes={"communication_budget_bytes":80_000_000_000})

    def test_writer_lock_rejects_second_owner(self):
        with single_writer(self.path):
            with self.assertRaisesRegex(RuntimeError,"owns the opportunity writer"):
                with single_writer(self.path):
                    self.fail("Second writer lock unexpectedly acquired")
        with single_writer(self.path):
            self.assertTrue((self.path/"writer.lock").is_file())

    def test_fixture_guard_rejects_output_outside_pf3_before_cuda_setup(self):
        with self.assertRaisesRegex(ValueError,"independent PF3"):
            run_fixture(self.path,"B2",1)
