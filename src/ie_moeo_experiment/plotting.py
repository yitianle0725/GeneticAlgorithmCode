import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .problems import make_benchmark
from .reporting import load_batch
from .result_store import file_sha256, write_rows


def representative_run(runs, metric):
    median = np.median([values[metric] for _, values, _ in runs])
    return min(runs, key=lambda run: (abs(run[1][metric] - median), run[0]["seed"]))


def draw_points(axis, reference, values, limits, prefix, local_mask=None):
    dimensions = values.shape[1]
    if dimensions <= 3:
        if local_mask is None:
            axis.scatter(*reference.T, s=6, c="#a2a8b0", alpha=.55, label="Reference")
        else:
            axis.scatter(*reference[~local_mask].T, s=6, c="#a2a8b0", alpha=.55, label="Global reference")
            axis.scatter(*reference[local_mask].T, s=9, c="#db7541", alpha=.55, marker="^", label="Local reference")
        axis.scatter(*values.T, s=15, c="#136ba4", alpha=.78, label="Obtained")
        axis.set(xlabel=f"{prefix}1", ylabel=f"{prefix}2", xlim=limits[0], ylim=limits[1])
        if dimensions == 3:
            axis.set_zlim(limits[2])
            axis.set_zlabel(f"{prefix}3", labelpad=5)
            axis.view_init(25, -60)
        return
    scale = np.maximum(limits[:, 1] - limits[:, 0], 1e-12)
    indices = np.arange(1, dimensions + 1)
    axis.plot(indices, ((reference - limits[:, 0]) / scale).T, color="#9ca3af", alpha=.12, linewidth=.6)
    axis.plot(indices, ((values - limits[:, 0]) / scale).T, color="#136ba4", alpha=.36, linewidth=.8)
    axis.plot([], [], color="#9ca3af", label="Reference")
    axis.plot([], [], color="#136ba4", label="Obtained")
    ticks = np.linspace(1, dimensions, min(dimensions, 12), dtype=int)
    axis.set(xticks=ticks, ylim=(0, 1), ylabel="Shared axis scale", xlabel=f"{prefix} coordinate")


def plot_batch(root, batch, selected, cec_archive):
    directory, grouped = load_batch(root, batch)
    preferred = {"toy_m2_d3", "dtlz2_m3_d12", "wfg4_m3_d24", "mmf1_m2_d2", "mmf10_l_m2_d2",
                 "mmf14_m3_d3", "mmf16_l1_m3_d3"}
    instances = selected or [name for name in grouped if name in preferred] or list(grouped)[:1]
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    records = []
    for instance in instances:
        if instance not in grouped:
            raise ValueError(f"批次中没有实例 {instance}")
        names = sorted(grouped[instance], key=lambda name: (name != "teacher_v2", name != "teacher_v1", name))
        task = grouped[instance][names[0]][0][0]
        expected = task["cec_reference_sha256"]
        if expected and file_sha256(cec_archive) != expected:
            raise ValueError("绘图使用的 CEC ZIP 与原运行不一致")
        benchmark = make_benchmark(task["problem"], task["n_obj"], task["reference_points"], cec_archive)
        metric = "igdx" if expected else "igd_plus"
        reference = (benchmark.reference_ps, benchmark.reference_pf)
        runs, points = [], []
        for name in names:
            chosen = representative_run(grouped[instance][name], metric)
            run, values, path = chosen
            data = np.loadtxt(path / "final_solutions.csv", delimiter=",", skiprows=1, ndmin=2)
            points.append((data[:, :run["n_var"]], data[:, run["n_var"]:]))
            runs.append(run)
            records.append({"instance": instance, "algorithm": name, "seed": run["seed"], "metric": metric,
                            "value": values[metric], "solution_path": str(path / "final_solutions.csv")})
        figure = plt.figure(figsize=(max(5, 3.7 * len(names)), 7), layout="constrained")
        for row, space in enumerate(("PS", "PF")):
            all_points = np.vstack([reference[row], *[pair[row] for pair in points]])
            low, high = all_points.min(axis=0), all_points.max(axis=0)
            margin = .04 * np.maximum(high - low, 1e-6)
            limits = np.column_stack((low - margin, high + margin))
            local_mask = None
            if task["problem"] in {"mmf10_l", "mmf16_l1"}:
                # These official data files use aligned PS and PF rows.
                if len(reference[0]) == len(reference[1]) and np.allclose(
                    benchmark.problem.evaluate(reference[0]), reference[1], atol=1e-5, rtol=1e-4
                ):
                    local_mask = reference[0][:, -1] >= (.4 if task["problem"] == "mmf10_l" else .5)
            for col, (run, point) in enumerate(zip(runs, points)):
                axis = figure.add_subplot(2, len(names), row * len(names) + col + 1,
                                          projection="3d" if point[row].shape[1] == 3 else None)
                draw_points(axis, reference[row], point[row], limits, "x" if row == 0 else "f", local_mask)
                axis.set_title(f"{space} | {run['algorithm']} | seed {run['seed']}")
                if col == 0:
                    axis.legend(loc="best", fontsize=7)
        figure.suptitle(f"{instance} | representative runs by {metric}")
        for suffix in ("svg", "pdf", "png"):
            figure.savefig(output / f"{instance}_ps_pf.{suffix}", dpi=160, bbox_inches="tight", pad_inches=.2)
        plt.close(figure)
    write_rows(output / "representative_runs.csv", records)
    print(f"已绘制 {len(instances)} 个实例的 PS/PF：{output}")
