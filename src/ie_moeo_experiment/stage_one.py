import numpy as np
from scipy.stats import wilcoxon

from .reporting import holm_adjust, load_batch
from .result_store import read_rows, write_rows


ARMS = ("teacher_v2", "teacher_v2_late_radius")
MEASURES = {"history": "stage_one_history_igd_plus", "representatives": "igd_plus"}


def load_stage_one_curve(directory):
    rows = read_rows(directory / "history.csv")
    endpoints = [row for row in rows if row["stage"] == "combination_start"]
    if len(endpoints) != 1 or not endpoints[0].get(MEASURES["history"]):
        raise ValueError(f"缺少组合前的阶段一检查点，请用 --phase-one-trace 运行：{directory}")
    curve = {int(row["fe"]): row for row in rows if row["stage"] in ("initialization", "local_round", "combination_start")}
    return curve, endpoints[0]


def report_stage_one(root, batch):
    directory, grouped = load_batch(root, batch)
    checkpoint_rows, endpoint_rows = [], []
    for instance, algorithms in sorted(grouped.items()):
        if any(arm not in algorithms for arm in ARMS):
            raise ValueError(f"{instance} 缺少固定半径或递减半径对照")
        by_seed = [{task["seed"]: (task, run_dir) for task, _, run_dir in algorithms[arm]} for arm in ARMS]
        if by_seed[0].keys() != by_seed[1].keys():
            raise ValueError(f"{instance} 的两组随机种子无法配对")

        checkpoints = None
        curves = {arm: {measure: [] for measure in MEASURES} for arm in ARMS}
        for seed in sorted(by_seed[0]):
            fixed, tapered = [runs[seed] for runs in by_seed]
            if any(fixed[0][field] != tapered[0][field] for field in ("settings", "reference_points", "implementation")):
                raise ValueError(f"{instance} seed={seed} 的实验配置不一致")
            for arm, (task, run_dir) in zip(ARMS, (fixed, tapered)):
                curve, endpoint = load_stage_one_curve(run_dir)
                if checkpoints is None:
                    checkpoints = tuple(curve)
                    stage_one_fe = int(endpoint["fe"])
                    initial_fe = task["settings"]["founder_count"]
                if tuple(curve) != checkpoints or int(endpoint["fe"]) != stage_one_fe:
                    raise ValueError(f"{instance} seed={seed} 的阶段一实际 FE 或检查点不一致")
                for measure, column in MEASURES.items():
                    curves[arm][measure].append([float(row[column]) for row in curve.values()])

        taper_fe = initial_fe + .70 * (stage_one_fe - initial_fe)
        for measure in MEASURES:
            fixed_values, tapered_values = [np.asarray(curves[arm][measure]) for arm in ARMS]
            fixed_end, tapered_end = fixed_values[:, -1], tapered_values[:, -1]
            differences = tapered_end - fixed_end
            positive = fixed_end > 0
            relative = 100 * differences[positive] / fixed_end[positive]
            p_value = float(wilcoxon(differences).pvalue) if np.any(differences) else 1.
            endpoint_rows.append({"instance": instance, "measure": measure, "pairs": len(differences),
                                  "stage_one_fe": stage_one_fe, "fixed_median": np.median(fixed_end),
                                  "tapered_median": np.median(tapered_end),
                                  "median_relative_change_pct": np.median(relative) if len(relative) else None,
                                  "improved": int(np.sum(differences < 0)), "worse": int(np.sum(differences > 0)),
                                  "ties": int(np.sum(differences == 0)), "p_value": p_value})
            for arm, values in zip(ARMS, (fixed_values, tapered_values)):
                quantiles = np.quantile(values, [.25, .5, .75], axis=0).T
                for fe, (q25, median, q75) in zip(checkpoints, quantiles):
                    checkpoint_rows.append({"instance": instance, "measure": measure, "algorithm": arm,
                                            "fe": fe, "taper_fe": taper_fe,
                                            "q25": q25, "median": median, "q75": q75})

    adjusted = holm_adjust([row["p_value"] for row in endpoint_rows])
    for row, p_holm in zip(endpoint_rows, adjusted):
        row["p_holm"] = p_holm
    output = directory / "stage_one"
    output.mkdir(exist_ok=True)
    write_rows(output / "paired_summary.csv", endpoint_rows)
    write_rows(output / "convergence.csv", checkpoint_rows)
    plot_stage_one(output, list(sorted(grouped)), checkpoint_rows)
    print(f"已生成 {len(grouped)} 个场景的阶段一汇总及曲线：{output}")


def plot_stage_one(output, instances, rows):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    colors = {ARMS[0]: "#235590", ARMS[1]: "#ac4b1d"}
    styles = {"history": "-", "representatives": "--"}
    columns = min(3, len(instances))
    row_count = (len(instances) + columns - 1) // columns
    fig = Figure(figsize=(4 * columns, 3 * row_count + 0.5), layout="constrained")
    axes = fig.subplots(row_count, columns, squeeze=False).ravel()
    for axis, instance in zip(axes, instances):
        records = [row for row in rows if row["instance"] == instance]
        for measure, style in styles.items():
            for arm, color in colors.items():
                trend = [row for row in records if row["measure"] == measure and row["algorithm"] == arm]
                fe = [row["fe"] for row in trend]
                if measure == "history":
                    axis.fill_between(fe, [row["q25"] for row in trend], [row["q75"] for row in trend],
                                      color=color, alpha=.12, linewidth=0)
                axis.plot(fe, [row["median"] for row in trend], linestyle=style, color=color, linewidth=1.5)
        axis.axvline(records[0]["taper_fe"], color="#818181", linewidth=1, linestyle=":")
        if all(row["q25"] > 0 for row in records):
            axis.set_yscale("log")
        axis.set(title=instance, xlabel="Stage-one evaluations", ylabel="IGD+")
        axis.grid(alpha=.2)
    for axis in axes[len(instances):]:
        axis.set_visible(False)
    legend = [Line2D([0], [0], color=color, label=label)
              for color, label in zip(colors.values(), ("Fixed radius", "Shrinking radius"))]
    legend.extend(Line2D([0], [0], color="#333333", linestyle=style, label=label)
                  for style, label in zip(styles.values(), ("All evaluated solutions", "Current representatives")))
    legend.append(Line2D([0], [0], color="#818181", linestyle=":", label="70% of local budget"))
    fig.legend(handles=legend, loc="outside upper center", ncol=3)
    fig.savefig(output / "igd_plus.png", dpi=170)
