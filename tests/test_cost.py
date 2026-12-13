import unittest

import numpy as np

from dpcache.cost import build_cost_tensor, linear_predictor
from dpcache.synthetic import make_calibration_set


class TestCostTensor(unittest.TestCase):
    def test_shape_monotonicity_and_finiteness(self):
        T = 6
        features = make_calibration_set(T, dim=3, n_samples=2, seed=0)
        cost = build_cost_tensor(features, linear_predictor)
        self.assertEqual(cost.shape, (T + 1, T + 1, T + 1))
        for i in range(T + 1):
            for j in range(i):
                for k in range(j):
                    self.assertTrue(np.isfinite(cost[i, j, k]))
                    self.assertGreaterEqual(cost[i, j, k], 0.0)
                    if k + 1 < j:
                        self.assertGreaterEqual(cost[i, j, k] + 1e-12, cost[i, j, k + 1])
        self.assertTrue(np.isinf(cost[0, 0, 0]))
        self.assertTrue(np.isinf(cost[3, 3, 3]))

    def test_calibration_set_shape(self):
        features = make_calibration_set(6, dim=3, n_samples=2, seed=1)
        self.assertEqual(features.shape, (2, 7, 3))
        self.assertTrue(np.all(np.isfinite(features)))

    def test_linear_predictor_endpoints(self):
        h_i = np.array([1.0, 2.0])
        h_j = np.array([3.0, 4.0])
        np.testing.assert_allclose(linear_predictor(h_i, h_j, 5, 3, 3), h_j)
        np.testing.assert_allclose(linear_predictor(h_i, h_j, 5, 3, 5), h_i)
