from collections import defaultdict
import json
import re

import numpy as np
from scipy.stats import friedmanchisquare, mannwhitneyu, rankdata

from .metrics import METRICS
from .result_store import is_complete, run_directory, write_rows


def load_batch(root, batch):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", batch):
        raise ValueError("批次名不合法")
    directory = root / "batches" / batch
    tasks = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["tasks"]
    grouped = defaultdict(lambda: defaultdict(list))
    for task in tasks:
        run_dir = run_directory(root, task)
        if not is_complete(run_dir, task["id"]):
            raise ValueError(f"批次尚未完成，任务缺失或失败：{run_dir}")
        values = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        grouped[task["instance"]][task["algorithm"]].append((task, values, run_dir))
    return directory, grouped


def holm_adjust(p_values):
    running_max = 0.
    adjusted = np.empty(len(p_values))
    for rank, index in enumerate(np.argsort(p_values)):
        running_max = max(running_max, min(1., (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running_max
    return adjusted


def metric_summary(grouped):
    summaries = {}
    for instance, algorithms in grouped.items():
        for name, runs in algorithms.items():
            for metric in METRICS:
                values = np.asarray([row[metric] for _, row, _ in runs if row[metric] is not None], dtype=float)
                summary = {"instance": instance, "algorithm": name, "metric": metric,
                           "n_valid": len(values), "n_total": len(runs)}
                if len(values):
                    summary.update(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.,
                                   median=float(np.median(values)), best=float(np.min(values)), worst=float(np.max(values)))
                summaries[instance, name, metric] = summary, values
    return summaries


def report_batch(root, batch):
    directory, grouped = load_batch(root, batch)
    summaries = metric_summary(grouped)
    algorithm_names = {name for algorithms in grouped.values() for name in algorithms}
    target_name = next((name for name in ("teacher_v2_late_radius", "teacher_v2") if name in algorithm_names),
                       "teacher_v1")
    names = sorted(algorithm_names, key=lambda name: (name == target_name, name))
    tests = []
    for (instance, name, metric), (summary, values) in summaries.items():
        target = summaries.get((instance, target_name, metric))
        if name == target_name or target is None:
            continue
        target_summary, target_values = target
        if len(values) != summary["n_total"] or len(target_values) != target_summary["n_total"]:
            continue
        if min(len(values), len(target_values)) < 2:
            continue
        statistic, p_value = mannwhitneyu(target_values, values, alternative="two-sided", method="asymptotic")
        tests.append({"instance": instance, "algorithm": name, "metric": metric,
                      "statistic_u": float(statistic), "null_center": len(values) * len(target_values) / 2,
                      "p_value": float(p_value)})
    symbols = {}
    for test, p_value in zip(tests, holm_adjust([test["p_value"] for test in tests])):
        symbol = "~" if p_value >= .05 else "+" if test["statistic_u"] < test["null_center"] else "−"
        test.update(p_holm=float(p_value), teacher_result=symbol)
        symbols[test["instance"], test["algorithm"], test["metric"]] = symbol

    output = directory / "report"
    output.mkdir(exist_ok=True)
    write_rows(output / "summary.csv", [row for row, _ in summaries.values()])
    write_rows(output / "wilcoxon_holm.csv", tests)
    if any("cec_native" in task for group in grouped.values() for runs in group.values() for task, _, _ in runs):
        budget_rows = []
        for instance, algorithms in sorted(grouped.items()):
            for name, runs in sorted(algorithms.items()):
                actual = [row["n_eval"] for _, row, _ in runs]
                budget_rows.append({"instance": instance, "algorithm": name,
                                    "fe_min": min(actual), "fe_mean": float(np.mean(actual)), "fe_max": max(actual),
                                    "fe_cap": runs[0][1]["max_evaluations"],
                                    "runs_below_cap": sum(row["n_eval"] < row["max_evaluations"] for _, row, _ in runs),
                                    "runs": len(runs)})
        write_rows(output / "evaluation_budget.csv", budget_rows)
    rankings = []
    for metric in METRICS:
        title = {"inverse_hv": "1/HV", "inverse_psp": "1/PSP", "igd_plus": "IGD+"}.get(metric, metric.upper())
        lines = [f"# {title}", "", "均值（样本标准差）。粗体表示完整样本中的最低均值。",
                 f"符号从 {target_name} 视角解读，+ 为显著胜，− 为显著负，~ 为未检出显著差异。",
                 "使用独立样本秩和检验，整个批次的可检验项统一 Holm 校正。",
                 "N/A 表示指标不可用。标注有效次数的单元格仅汇总已定义值。", "",
                 "| 实例 | " + " | ".join(names) + " |",
                 "|" + "---|" * (1 + len(names))]
        means = []
        for instance in sorted(grouped):
            cells = [summaries.get((instance, name, metric), ({}, None))[0] for name in names]
            complete = [cell["mean"] for cell in cells if cell.get("n_valid", 0) > 0 and cell["n_valid"] == cell["n_total"]]
            if len(complete) == len(names):
                means.append(complete)
            best = min(complete, default=None)
            formatted = []
            for name, cell in zip(names, cells):
                if not cell.get("n_valid"):
                    formatted.append("N/A")
                    continue
                display = f"{cell['mean']:.4e} ({cell['std']:.2e})"
                if cell["n_valid"] < cell["n_total"]:
                    display += f" [{cell['n_valid']}/{cell['n_total']}]"
                elif cell["mean"] == best:
                    display = f"**{display}**"
                formatted.append((display + " " + symbols.get((instance, name, metric), "")).rstrip())
            lines.append("| " + " | ".join([instance, *formatted]) + " |")
        totals = []
        for name in names:
            signs = [symbols[instance, name, metric] for instance in grouped if (instance, name, metric) in symbols]
            totals.append("/".join(str(signs.count(sign)) for sign in ("+", "−", "~")) if signs else "—")
        lines.append("| +/−/~ | " + " | ".join(totals) + " |")
        (output / f"{metric}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if means:
            average_rank = rankdata(means, axis=1).mean(axis=0)
            p_value = None
            if len(names) >= 3 and len(means) >= 2 and not np.all(np.ptp(means, axis=1) == 0):
                p_value = float(friedmanchisquare(*np.asarray(means).T).pvalue)
            for name, rank in zip(names, average_rank):
                rankings.append({"metric": metric, "algorithm": name, "mean_rank": float(rank),
                                 "complete_instances": len(means), "friedman_p_value": p_value})
    write_rows(output / "rankings.csv", rankings)
    print(f"已输出 {sum(len(runs) for group in grouped.values() for runs in group.values())} 项结果：{output}")
