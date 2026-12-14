import unittest

import numpy as np

from dpcache.baselines import brute_force_schedule, greedy_schedule, uniform_schedule
from dpcache.dp import select_key_steps_exact, select_key_steps_paper


def blank_cost(T, fill=1000.0):
    cost = np.full((T + 1, T + 1, T + 1), np.inf)
    for i in range(T + 1):
        for j in range(i):
            for k in range(j):
                cost[i, j, k] = fill
    return cost


def random_monotone_cost(T, rng):
    cost = np.full((T + 1, T + 1, T + 1), np.inf)
    for i in range(T + 1):
        for j in range(i):
            acc = 0.0
            for k in range(j - 1, -1, -1):
                acc += float(rng.random())
                cost[i, j, k] = acc
    return cost


class TestHandExample(unittest.TestCase):
    def test_hand_example(self):
        T, K, M = 6, 4, 2
        cost = blank_cost(T)
        cost[6, 5, 4] = 1.0
        cost[5, 4, 3] = 0.0
        cost[5, 4, 2] = 4.0
        cost[4, 2, 1] = 0.0
        cost[4, 2, 0] = 3.0
        cost[6, 5, 3] = 2.0
        cost[5, 3, 2] = 1.0
        cost[3, 2, 1] = 0.0
        cost[3, 2, 0] = 1.0
        for method in (select_key_steps_paper, select_key_steps_exact, brute_force_schedule):
            schedule = method(cost, T, K, M)
            self.assertEqual(schedule.steps, [6, 5, 3, 2])
            self.assertAlmostEqual(schedule.cost, 4.0)


class TestCounterexample(unittest.TestCase):
    def test_paper_dp_is_not_globally_optimal(self):
        T, K, M = 6, 4, 2
        cost = blank_cost(T)
        cost[6, 5, 4] = 0.0
        cost[6, 5, 3] = 0.0
        cost[5, 4, 3] = 0.0
        cost[5, 4, 2] = 0.0
        cost[5, 3, 2] = 1.0
        cost[4, 2, 1] = 50.0
        cost[4, 2, 0] = 100.0
        cost[3, 2, 1] = 0.0
        cost[3, 2, 0] = 0.0
        paper = select_key_steps_paper(cost, T, K, M)
        exact = select_key_steps_exact(cost, T, K, M)
        brute = brute_force_schedule(cost, T, K, M)
        self.assertEqual(paper.steps, [6, 5, 4, 2])
        self.assertAlmostEqual(paper.cost, 100.0)
        self.assertEqual(exact.steps, [6, 5, 3, 2])
        self.assertAlmostEqual(exact.cost, 1.0)
        self.assertEqual(brute.steps, [6, 5, 3, 2])
        self.assertAlmostEqual(brute.cost, 1.0)


class TestExactAgainstBruteForce(unittest.TestCase):
    def test_random_monotone_instances(self):
        rng = np.random.default_rng(2026)
        for T, K, M in ((7, 4, 2), (8, 4, 2), (8, 5, 3), (7, 5, 2)):
            for _ in range(10):
                cost = random_monotone_cost(T, rng)
                exact = select_key_steps_exact(cost, T, K, M)
                brute = brute_force_schedule(cost, T, K, M)
                self.assertAlmostEqual(exact.cost, brute.cost)
                paper = select_key_steps_paper(cost, T, K, M)
                self.assertGreaterEqual(paper.cost + 1e-9, exact.cost)


class TestScheduleValidity(unittest.TestCase):
    def test_steps_are_valid(self):
        rng = np.random.default_rng(7)
        cost = random_monotone_cost(8, rng)
        for method in (uniform_schedule, greedy_schedule, select_key_steps_paper, select_key_steps_exact):
            schedule = method(cost, 8, 5, 3)
            self.assertEqual(len(schedule.steps), 5)
            self.assertEqual(schedule.steps[0], 8)
            for m in range(1, 4):
                self.assertEqual(schedule.steps[m - 1], 8 - m + 1)
            for index in range(4):
                self.assertGreater(schedule.steps[index], schedule.steps[index + 1])
            self.assertGreater(schedule.steps[-1], 0)


class TestUniformSchedule(unittest.TestCase):
    def test_steps_are_evenly_spaced(self):
        rng = np.random.default_rng(11)
        cost = random_monotone_cost(20, rng)
        schedule = uniform_schedule(cost, 20, 8, 3)
        self.assertEqual(schedule.steps, [20, 19, 18, 15, 12, 9, 6, 3])


class TestParameterValidation(unittest.TestCase):
    def test_invalid_parameters(self):
        cost = blank_cost(6)
        for T, K, M in ((6, 6, 2), (6, 4, 4), (6, 4, 1)):
            with self.assertRaises(ValueError):
                select_key_steps_exact(cost, T, K, M)

    def test_invalid_cost_shape(self):
        cost = np.zeros((6, 6, 6))
        with self.assertRaises(ValueError):
            select_key_steps_exact(cost, 6, 4, 2)
