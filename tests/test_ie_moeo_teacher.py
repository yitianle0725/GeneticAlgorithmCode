import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pymoo.core.problem import Problem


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

    def test_v2_retains_founder_in_parent_and_replacement_pools(self):
        class MonotonicProblem(Problem):
            def _evaluate(self, decisions, out, *args, **kwargs):
                out["F"] = np.repeat(decisions[:, :1], 2, axis=1)

        problem = MonotonicProblem(n_var=3, n_obj=2, xl=-1., xu=1.)
        settings = TeacherConfig(max_evaluations=450, local_rounds=1)
        founders = np.random.default_rng(15).uniform(-1, 1, size=(6, 3))
        observed = {}

        def observe(stage, details, decisions, objectives):
            if stage == "local_round":
                observed.update(details=details, decisions=decisions)

        def expand(founder, size, radius, rng):
            self.assertEqual(size, 19)
            return np.ones((size, 3))

        def breed(problem, parents, objectives, size, crossover, mutation, rng):
            self.assertEqual(len(parents), 20)
            self.assertEqual(size, 20)
            self.assertTrue(np.any(np.all(founders == parents[0], axis=1)))
            np.testing.assert_array_equal(objectives[0], [parents[0, 0]] * 2)
            return np.ones((size, 3))

        with patch("ie_moeo_experiment.algorithm.expand_founder", side_effect=expand), patch(
            "ie_moeo_experiment.algorithm.breed_island", side_effect=breed
        ):
            optimize_teacher(problem, settings, seed=15, observe=observe, keep_founder=True)

        np.testing.assert_array_equal(observed["decisions"], founders)
        self.assertEqual(observed["details"]["fe"], 240)
        self.assertEqual(observed["details"]["selection_candidates"], 240)

    def test_v2_partial_round_reuses_founder_evaluations(self):
        problem = CountedToy()
        settings = TeacherConfig(max_evaluations=469)
        rounds = []

        def observe(stage, details, decisions, objectives):
            if stage == "local_round":
                rounds.append(details)

        result = optimize_teacher(problem, settings, seed=15, observe=observe, keep_founder=True)
        self.assertEqual([row["fe"] for row in rounds], [240, 259])
        self.assertEqual([row["expansion_evaluations"] for row in rounds], [114, 6])
        self.assertEqual([row["offspring_evaluations"] for row in rounds], [120, 13])
        self.assertEqual([row["partial"] for row in rounds], [False, True])
        self.assertEqual(problem.evaluations, result.evaluations)
        self.assertLessEqual(result.evaluations, settings.max_evaluations)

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
