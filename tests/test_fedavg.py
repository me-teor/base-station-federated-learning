"""Check model geometry, synchronous initialization, local SGD, and aggregation."""

import math
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from base_station_fl.algorithms.fedavg import aggregate_fedavg
from base_station_fl.clients.client import SgdSettings, train_client
from base_station_fl.models.resnet18 import cifar_resnet18
from base_station_fl.server.server import FedAvgServer


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)


def tearDownModule():
    torch.set_num_threads(previous_threads)


class ResNetTests(unittest.TestCase):
    def check_forward_backward(self, device):
        model = cifar_resnet18().to(device)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 11_173_962)
        self.assertEqual(model.conv1.kernel_size, (3, 3))
        self.assertEqual(model.conv1.stride, (1, 1))
        self.assertIsInstance(model.maxpool, nn.Identity)
        self.assertIsInstance(model.bn1, nn.BatchNorm2d)
        images = torch.randn(2, 3, 32, 32, device=device)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 10))
        logits.square().mean().backward()
        gradient = model.conv1.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_cpu_forward_backward(self):
        self.check_forward_backward(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_forward_backward(self):
        self.check_forward_backward(torch.device("cuda"))


class AggregationTests(unittest.TestCase):
    def test_sample_weighted_floats_and_integer_batchnorm_counter(self):
        first = {"weight": torch.tensor([1., 5.]), "bn.running_mean": torch.tensor([0.]),
                 "bn.num_batches_tracked": torch.tensor(2)}
        second = {"weight": torch.tensor([9., 1.]), "bn.running_mean": torch.tensor([8.]),
                  "bn.num_batches_tracked": torch.tensor(9)}
        result = aggregate_fedavg(iter(((first, 1), (second, 3))))
        torch.testing.assert_close(result["weight"], torch.tensor([7., 2.]))
        torch.testing.assert_close(result["bn.running_mean"], torch.tensor([6.]))
        self.assertEqual(result["bn.num_batches_tracked"].item(), 9)
        self.assertEqual(result["bn.num_batches_tracked"].dtype, torch.int64)
        torch.testing.assert_close(first["weight"], torch.tensor([1., 5.]))

    def test_reject_incompatible_buffers(self):
        with self.assertRaisesRegex(ValueError, "no merge policy"):
            aggregate_fedavg([({"buffer": torch.tensor(1)}, 1), ({"buffer": torch.tensor(3)}, 1)])
        with self.assertRaisesRegex(ValueError, "at least one"):
            aggregate_fedavg([])


class TrainingTests(unittest.TestCase):
    def test_optimizer_steps_and_loss_include_short_last_batch(self):
        model = nn.Linear(4, 10, bias=False)
        dataset = TensorDataset(torch.zeros(5, 4), torch.arange(5))
        state = {key: value.clone() for key, value in model.state_dict().items()}
        settings = SgdSettings(2, 2, 0, 0.01, 0., 0.)
        original_step = torch.optim.SGD.step
        with patch.object(torch.optim.SGD, "step", autospec=True, side_effect=original_step) as step:
            update = train_client(
                model, state, dataset, list(range(5)), settings, torch.device("cpu"), loader_seed=7,
            )
        stats = update.stats
        self.assertEqual((stats.local_epochs, stats.num_samples, stats.samples_processed), (2, 5, 10))
        self.assertEqual(stats.local_steps, 6)
        self.assertEqual(stats.local_steps, step.call_count)
        self.assertAlmostEqual(stats.train_loss, math.log(10), places=6)
        self.assertGreater(stats.compute_time, 0)

    def test_local_loader_seed_controls_order_and_training_result(self):
        model = nn.Linear(4, 10)
        state = {key: value.clone() for key, value in model.state_dict().items()}
        dataset = TensorDataset(torch.arange(24).reshape(6, 4).float() / 24, torch.arange(6))
        settings = SgdSettings(2, 2, 0, 0.1, 0., 0.)
        args = model, state, dataset, list(range(6)), settings, torch.device("cpu")
        first = train_client(*args, loader_seed=4)
        second = train_client(*args, loader_seed=4)
        torch.testing.assert_close(first.state, second.state, rtol=0, atol=0)
        self.assertEqual(first.stats.train_loss, second.stats.train_loss)

    def test_round_resets_every_client_to_same_global_state_and_updates_global(self):
        model = nn.Linear(4, 10)
        initial = model.weight.detach().clone()
        starting_weights = []
        dataset = TensorDataset(torch.eye(4), torch.arange(4))
        validation = TensorDataset(torch.ones(2, 4), torch.tensor([0, 1]))
        server = FedAvgServer(
            model, dataset, validation, [[0, 1], [2, 3]],
            SgdSettings(1, 2, 0, 0.1, 0., 0.), torch.device("cpu"), seed=31,
        )

        def capture(module, _inputs):
            if module.training:
                starting_weights.append(module.weight.detach().clone())

        hook = model.register_forward_pre_hook(capture)
        try:
            result = server.run_round(1)
        finally:
            hook.remove()
        self.assertEqual(len(starting_weights), 2)
        for captured in starting_weights:
            torch.testing.assert_close(captured, initial, rtol=0, atol=0)
        self.assertFalse(torch.equal(model.weight, initial))
        self.assertEqual([client.local_steps for client in result.clients], [1, 1])
        self.assertEqual(result.model_payload_bytes, sum(
            tensor.numel() * tensor.element_size() for tensor in model.state_dict().values()
        ))
        self.assertTrue(math.isfinite(result.validation.loss))
