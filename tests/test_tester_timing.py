"""Checks shared model-forward timing behavior for tester classes."""

import unittest

import torch
from torch import nn

from testing.base_tester import BaseTester


class CountingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, edge_index, edge_attr):
        self.calls += 1
        return x, edge_attr


class TimingStats:
    def __init__(self):
        self.forward_times = []

    def add_model_forward_time(self, elapsed_seconds):
        self.forward_times.append(elapsed_seconds)


class TesterTimingTests(unittest.TestCase):
    def test_warmup_is_discarded_and_each_real_forward_is_recorded(self):
        tester = object.__new__(BaseTester)
        tester.model = CountingModel()
        tester.device = "cpu"
        stats = TimingStats()
        values = torch.ones((2, 1))
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        edge_attr = torch.ones((1, 1))

        (node_output, edge_output), warmed = tester._forward_model_timed(
            values, edge_index, edge_attr, None, stats, model_warmed_up=False
        )
        self.assertTrue(warmed)
        self.assertEqual(tester.model.calls, 2)  # one discarded warm-up plus one timed call
        self.assertEqual(len(stats.forward_times), 1)
        torch.testing.assert_close(node_output, values)
        torch.testing.assert_close(edge_output, edge_attr)

        _, warmed = tester._forward_model_timed(
            values, edge_index, edge_attr, None, stats, model_warmed_up=warmed
        )
        self.assertTrue(warmed)
        self.assertEqual(tester.model.calls, 3)
        self.assertEqual(len(stats.forward_times), 2)


if __name__ == "__main__":
    unittest.main()
