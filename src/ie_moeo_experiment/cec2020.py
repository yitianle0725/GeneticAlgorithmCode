"""Continuous CEC2020 MMOP instances, following the official MATLAB example."""
from functools import cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from pymoo.core.problem import Problem
from scipy.io import loadmat


# (lower bounds, upper bounds, HV reference point, number of target PSs)
CASES = {
    "mmf1": ((1, -1), (3, 1), (1.1, 1.1), 2),
    "mmf2": ((0, 0), (1, 2), (1.1, 1.1), 2),
    "mmf4": ((-1, 0), (1, 2), (1.1, 1.1), 2),
    "mmf5": ((1, -1), (3, 3), (1.1, 1.1), 2),
    "mmf7": ((1, -1), (3, 1), (1.1, 1.1), 2),
    "mmf8": ((-np.pi, 0), (np.pi, 9), (1.1, 1.1), 2),
    "mmf10": ((.1, .1), (1.1, 1.1), (1.21, 13.2), 1),
    "mmf11": ((.1, .1), (1.1, 1.1), (1.21, 15.4), 1),
    "mmf12": ((0, 0), (1, 1), (1.54, 1.1), 1),
    "mmf13": ((.1, .1, .1), (1.1, 1.1, 1.1), (1.54, 15.4), 1),
    "mmf14": ((0, 0, 0), (1, 1, 1), (2.2, 2.2, 2.2), 2),
    "mmf15": ((0, 0, 0), (1, 1, 1), (2.5, 2.5, 2.5), 1),
    "mmf1_e": ((1, -20), (3, 20), (1.1, 1.1), 2),
    "mmf14_a": ((0, 0, 0), (1, 1, 1), (2.2, 2.2, 2.2), 2),
    "mmf15_a": ((0, 0, 0), (1, 1, 1), (2.5, 2.5, 2.5), 1),
}
for base in ("mmf10", "mmf11", "mmf12", "mmf13", "mmf15", "mmf15_a"):
    CASES[base + "_l"] = (*CASES[base][:3], 2)
for name, ps_count in (("mmf16_l1", 3), ("mmf16_l2", 3), ("mmf16_l3", 4)):
    CASES[name] = (*CASES["mmf15"][:3], ps_count)


def peak_envelope(x):
    return np.exp(-2 * np.log10(2.) * ((x - .1) / .8) ** 2)


def mmf_objectives(name, decisions):
    kind = name.removesuffix("_l")
    x, y = decisions[:, :2].T
    if kind in {"mmf1", "mmf1_e", "mmf5", "mmf7"}:
        first = np.abs(x - 2)
        center = np.sin(6 * np.pi * first + np.pi)
        coefficient = 2
        if kind == "mmf1_e":
            center = np.where(x < 2, center, np.exp(x) * center)
        if kind == "mmf5":
            y = np.where(y > 1, y - 2, y)
        if kind == "mmf7":
            center *= .3 * first**2 * np.cos(24 * np.pi * first + 4 * np.pi) + .6 * first
            coefficient = 1
        return np.column_stack((first, 1 - np.sqrt(first) + coefficient * (y - center) ** 2))
    if kind == "mmf2":
        offset = np.where(y > 1, y - 1, y) - np.sqrt(x)
        return np.column_stack((x, 1 - np.sqrt(x) + 2 * (4 * offset**2 - 2 * np.cos(20 * offset * np.pi / np.sqrt(2)) + 2)))
    if kind == "mmf4":
        y = np.where(y > 1, y - 1, y)
        return np.column_stack((np.abs(x), 1 - x**2 + 2 * (y - np.sin(np.pi * np.abs(x))) ** 2))
    if kind == "mmf8":
        first = np.sin(np.abs(x))
        y = np.where(y > 4, y - 4, y)
        return np.column_stack((first, np.sqrt(1 - first**2) + 2 * (y - first - np.abs(x)) ** 2))
    if kind == "mmf10":
        g = 2 - np.exp(-((y - .2) / .004) ** 2) - .8 * np.exp(-((y - .6) / .4) ** 2)
        return np.column_stack((x, g / x))
    if kind in {"mmf11", "mmf12", "mmf13"}:
        position = y + np.sqrt(decisions[:, 2]) if kind == "mmf13" else y
        g = 2 - peak_envelope(position) * np.sin(2 * np.pi * position) ** 6
        second = g / x if kind != "mmf12" else g * (1 - (x / g) ** 2 - (x / g) * np.sin(8 * np.pi * x))
        return np.column_stack((x, second))

    position = decisions[:, 2]
    if kind.endswith("_a"):
        position = position - .5 * np.sin(np.pi * y) + .25
    if kind.startswith("mmf16"):
        global_peaks, local_peaks = {"mmf16_l1": (2, 1), "mmf16_l2": (1, 2), "mmf16_l3": (2, 2)}[kind]
        g = np.where(position < .5,
                     2 - np.sin(2 * global_peaks * np.pi * position)**2,
                     2 - peak_envelope(position) * np.sin(2 * local_peaks * np.pi * position)**2)
    else:
        envelope = peak_envelope(position) if kind.startswith("mmf15") else 1
        g = 2 - envelope * np.sin(2 * np.pi * position)**2
    a, b = x * np.pi / 2, y * np.pi / 2
    return (1 + g[:, None]) * np.column_stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))


class CECProblem(Problem):
    def __init__(self, name):
        self.problem_name = name
        lower, upper, reference_point, _ = CASES[name]
        super().__init__(n_var=len(lower), n_obj=len(reference_point), xl=np.array(lower), xu=np.array(upper))

    def _evaluate(self, X, out, *args, **kwargs):
        out["F"] = mmf_objectives(self.problem_name, X)


@cache
def load_reference(archive, name):
    filename = f"{name}_Reference_PSPF_data.mat"
    with ZipFile(archive) as zipped:
        key = next((key for key in zipped.namelist() if key.lower() ==
                    f"mm_testfunctions/reference_pspf_data/{filename.lower()}"), None)
        if key is None:
            raise ValueError(f"官方 ZIP 缺少参考文件：{filename}")
        result = loadmat(BytesIO(zipped.read(key)))
    return result["PS"], result["PF"]
