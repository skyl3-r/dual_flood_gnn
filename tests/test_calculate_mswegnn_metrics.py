"""Checks compatibility with missing optional timing fields in metric files."""

import unittest

import numpy as np

from calculate_mswegnn_metrics import optional_metric_float, optional_metric_sum


class FakeNpz:
    def __init__(self, **values):
        self.values = values
        self.files = list(values)

    def __getitem__(self, key):
        return np.asarray(self.values[key])


class OptionalMetricFloatTests(unittest.TestCase):
    def test_none_timing_is_nan(self):
        data = FakeNpz(model_forward_time_s_per_timestep=None)
        self.assertTrue(np.isnan(optional_metric_float(data, "model_forward_time_s_per_timestep")))

    def test_uses_legacy_evaluation_time_when_new_field_is_none(self):
        data = FakeNpz(evaluation_time_per_timestep=None, inference_time=2.5)
        self.assertEqual(
            optional_metric_float(data, "evaluation_time_per_timestep", "inference_time"),
            2.5,
        )

    def test_missing_timing_is_nan(self):
        data = FakeNpz()
        self.assertTrue(np.isnan(optional_metric_float(data, "model_forward_time_s_per_timestep")))

    def test_model_forward_time_is_summed_per_event(self):
        data = FakeNpz(model_forward_times=[0.1, 0.2, 0.3])
        self.assertAlmostEqual(optional_metric_sum(data, "model_forward_times"), 0.6)

    def test_empty_model_forward_times_are_nan(self):
        data = FakeNpz(model_forward_times=[])
        self.assertTrue(np.isnan(optional_metric_sum(data, "model_forward_times")))


if __name__ == "__main__":
    unittest.main()
