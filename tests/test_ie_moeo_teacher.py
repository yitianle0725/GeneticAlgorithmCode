import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ie_moeo_experiment.algorithm import optimize_teacher
from ie_moeo_experiment.cli import build_parser, task_plan
from ie_moeo_experiment.config import TeacherConfig
from ie_moeo_experiment.operators import combination_sources
from ie_moeo_experiment.problems import ToyProblem
from ie_moeo_experiment.selection import first_front


class CountedToy(ToyProblem):
    def __init__(self):
        super().__init__()
        self.evaluations = 0

    def _evaluate(self, X, out, *args, **kwargs):
        self.evaluations += len(X)
        if np.any(X < self.xl) or np.any(X > self.xu):
            raise AssertionError("Decision outside the problem bounds")
        super()._evaluate(X, out, *args, **kwargs)


class TeacherAlgorithmTests(unittest.TestCase):
    def test_three_local_rounds_and_one_cartesian_pass(self):
        events = []
        problem = CountedToy()
        settings = TeacherConfig(max_evaluations=936, local_rounds=3)

        def observe(stage, details, decisions, objectives):
            events.append((stage, details, decisions))

        result = optimize_teacher(problem, settings, seed=15, observe=observe)
        counts = Counter(stage for stage, _, _ in events)
        self.assertEqual(counts, {"initialization": 1, "island_start": 18, "local_round": 3,
                                  "combination_start": 1, "combination": 1})
        local_rounds = [(info, decisions) for stage, info, decisions in events if stage == "local_round"]
        self.assertEqual([info["fe"] for info, _ in local_rounds], [246, 486, 726])
        stage, details, final = events[-1]
        self.assertEqual(stage, "combination")
        self.assertEqual(details["source_combinations"], 216)
        self.assertEqual(problem.evaluations, result.evaluations)
        self.assertEqual(result.evaluations, 726 + details["combination_evaluations"])
        self.assertLessEqual(result.evaluations, 936)
        last_representatives = local_rounds[-1][1]
        for coordinate in range(problem.n_var):
            self.assertTrue(np.isin(final[:, coordinate], last_representatives[:, coordinate]).all())
        self.assertEqual(len(first_front(result.objectives)), len(final))

    def test_high_dimension_sampling_is_reproducible_and_keeps_original_sources(self):
        first = combination_sources(6, 24, 216, np.random.default_rng(3))
        second = combination_sources(6, 24, 216, np.random.default_rng(3))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (216, 24))
        self.assertEqual(len(np.unique(first, axis=0)), 216)
        np.testing.assert_array_equal(first[:6], np.repeat(np.arange(6)[:, None], 24, axis=1))

    def test_baseline_cache_identity_excludes_teacher_only_parameters(self):
        parser = build_parser()
        command = ["run", "--suite", "standard", "--problems", "dtlz2", "--batch", "test",
                   "--algorithms", "teacher_v1", "nsga2"]
        original, _ = task_plan(parser.parse_args(command))
        modified, _ = task_plan(parser.parse_args(command + ["--local-rounds", "3"]))
        self.assertNotEqual(original[0]["id"], modified[0]["id"])
        self.assertEqual(original[1]["id"], modified[1]["id"])
