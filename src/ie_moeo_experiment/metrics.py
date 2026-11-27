import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.indicators.igd_plus import IGDPlus


METRICS = ("igdx", "igdf", "igd_plus", "inverse_psp", "inverse_hv")


def coverage_rate(decisions, reference, name):
    low, high = reference.min(axis=0), reference.max(axis=0)
    width = high - low
    overlap = np.minimum(high, decisions.max(axis=0)) - np.maximum(low, decisions.min(axis=0))
    proportions = np.ones(reference.shape[1])
    active = width > 0
    # CEC2020 CR_calculation.m also exempts these problem-specific dimensions.
    if name in {"mmf10", "mmf11", "mmf12", "mmf14", "mmf15"}:
        active[-1] = False
    proportions[active] = np.clip(overlap[active] / width[active], 0, 1)
    return float(np.prod(proportions) ** (1 / len(proportions)))


class Metrics:
    def __init__(self, benchmark):
        self.benchmark = benchmark
        self.reference_pf = benchmark.reference_pf
        self.minimum = self.reference_pf.min(axis=0)
        self.scale = np.maximum(self.reference_pf.max(axis=0) - self.minimum, 1e-12)
        self.igdf = IGD(self.objective_space(self.reference_pf))
        self.igd_plus = IGDPlus(self.objective_space(self.reference_pf))
        self.igdx = IGD(benchmark.reference_ps)
        self.hv = HV(ref_point=benchmark.hv_reference)

    def objective_space(self, objectives):
        if self.benchmark.official_cec:
            return objectives
        return (objectives - self.minimum) / self.scale

    def convergence(self, objectives):
        return float(self.igd_plus(self.objective_space(objectives)))

    def calculate(self, decisions, objectives):
        values = self.objective_space(objectives)
        hv = float(self.hv(values))
        igdx = float(self.igdx(decisions))
        coverage = None
        if self.benchmark.official_cec:
            coverage = coverage_rate(decisions, self.benchmark.reference_ps,
                                     self.benchmark.problem.problem_name)
        return {
            "igdx": igdx,
            "igdf": float(self.igdf(values)),
            "igd_plus": float(self.igd_plus(values)),
            "inverse_psp": igdx / coverage if coverage else None,
            "inverse_hv": 1 / hv if hv > 0 else None,
            "coverage_rate": coverage,
            "hv": hv,
            "hv_reference_point": self.benchmark.hv_reference.tolist(),
        }
