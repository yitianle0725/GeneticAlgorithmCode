from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from pymoo.core.problem import Problem
from pymoo.problems import get_problem
from scipy.optimize import brentq

from .cec2020 import CASES, CECProblem, load_reference
from .selection import first_front


STANDARD_NAMES = tuple(f"dtlz{i}" for i in range(1, 8)) + tuple(f"wfg{i}" for i in range(1, 10))


def standard_dimension(name, objectives):
    if name.startswith("wfg"):
        return 2 * (objectives - 1) + 20
    return objectives - 1 + {"dtlz1": 5, "dtlz7": 20}.get(name, 10)


class ToyProblem(Problem):
    def __init__(self):
        super().__init__(n_var=3, n_obj=2, xl=-1., xu=1.)

    def _evaluate(self, X, out, *args, **kwargs):
        offset = np.sum(X[:, 1:] ** 2, axis=1)
        out["F"] = np.column_stack((X[:, 0] ** 2 + offset, (X[:, 0] - 1) ** 2 + offset))


@dataclass
class Benchmark:
    problem: Problem
    reference_ps: np.ndarray
    reference_pf: np.ndarray
    hv_reference: np.ndarray
    official_cec: bool = False


def dtlz_reference(problem, name, points, rng):
    width = problem.n_obj - 1
    position = rng.uniform(0., 1., size=(points, width))
    tail = .5
    if name == "dtlz6":
        tail = 0.
    elif name == "dtlz4":
        position = position ** (1 / problem.alpha)
    elif name == "dtlz7":
        # Each free coordinate lies in one of the two increasing record regions.
        def shape(value):
            return value * (1 + np.sin(3 * np.pi * value))

        def derivative(value):
            return 1 + np.sin(3 * np.pi * value) + 3 * np.pi * value * np.cos(3 * np.pi * value)

        upper_first = brentq(derivative, .2, .3)
        lower_second = brentq(lambda value: shape(value) - shape(upper_first), .6, .7)
        upper_second = brentq(derivative, .8, .9)
        distance = position * (upper_first + upper_second - lower_second)
        position = np.where(distance <= upper_first, distance, distance - upper_first + lower_second)
        tail = 0.
    return np.column_stack((position, np.full((points, problem.n_var - width), tail)))


@cache
def make_benchmark(name: str, objectives: int, reference_points: int, cec_archive: Path | None):
    if name in CASES:
        if cec_archive is None or not cec_archive.is_file():
            raise ValueError("CEC2020 需要通过 --cec-archive 指定官方 ZIP")
        problem = CECProblem(name)
        ps, pf = load_reference(cec_archive, name)
        point = np.asarray(CASES[name][2])
        if ps.shape[1] != problem.n_var or pf.shape[1] != problem.n_obj:
            raise ValueError(f"{name} 参考 PS/PF 的维度与官方实例不一致")
        return Benchmark(problem, ps, pf, point, official_cec=True)
    rng = np.random.default_rng(1)
    if name == "toy":
        problem = ToyProblem()
        ps = np.column_stack((np.linspace(0, 1, reference_points), np.zeros((reference_points, 2))))
    elif name in STANDARD_NAMES and name.startswith("dtlz"):
        problem = get_problem(name, n_obj=objectives, n_var=standard_dimension(name, objectives))
        ps = dtlz_reference(problem, name, reference_points, rng)
    elif name in STANDARD_NAMES:
        k = 2 * (objectives - 1)
        problem = get_problem(name, n_obj=objectives, n_var=standard_dimension(name, objectives), k=k)
        # WFG2 needs extra samples before nondominated filtering.
        count = reference_points * (4 if name == "wfg2" else 1)
        ps = problem._positional_to_optimal(problem._rand_optimal_position(count, random_state=rng))
    else:
        raise ValueError(f"未知问题 {name}")
    pf = problem.evaluate(ps)
    selected = first_front(pf)
    if len(selected) > reference_points:
        selected = np.sort(rng.choice(selected, reference_points, replace=False))
    ps, pf = ps[selected], pf[selected]
    return Benchmark(problem, ps, pf, np.full(problem.n_obj, 1.1))
