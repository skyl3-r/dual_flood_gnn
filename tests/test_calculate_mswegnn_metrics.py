"""Checks compatibility with missing optional timing fields in metric files."""

import unittest

import numpy as np

from calculate_mswegnn_metrics import optional_metric_float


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


if __name__ == "__main__":
    unittest.main()
