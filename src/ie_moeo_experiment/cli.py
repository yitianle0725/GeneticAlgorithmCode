import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import re
import sys

from .batch import run_batch
from .cec_baselines import prepare_native_methods
from .cec2020 import CASES
from .config import TeacherConfig
from .problems import STANDARD_NAMES, standard_dimension
from .result_store import file_sha256, identity
from .runner import ALGORITHMS, BASELINE_ALGORITHMS, TEACHER_ALGORITHMS


# 仅在源码与已验证的版本完全匹配时复用 v1 和基线的历史缓存键。
LEGACY_SOURCE_ALIASES = {
    "algorithm": {
        "272d1a6888491e392fad5431784ba41d78a06d60cddd40452db9325ebd4f2dbe":
            "78b3e947d83326b9ff84b2e829464906d1ea51bb972b765ee41df2a04855697e",
        "7b510ca82224a97c87fc06e2e20c474d71c03f117f587a697d59166a40a63064":
            "78b3e947d83326b9ff84b2e829464906d1ea51bb972b765ee41df2a04855697e",
    },
    "config": {
        "26c33054ebf0879dd87531a3c2da07ac74f7d70be767c0555cc59671dd0185dc":
            "3247be4ee286ea7b0cdd16498b4a6c5ddc19b7d3eee70963aea8522451963f57",
    },
    "runner": {
        "830e2e308629b46a53da7c6b5de2bcf3fc4440d8f8e5887d15da08e12dda4378":
            "bbc22993e9c7a17ce9fb9dbc661ae6204c3ff14a92ba657f1c2e6aa9d946131f",
        "9ceffa01c6aac2a6b9e4df02f2c4501069b0c9a8a5783d543516a5481b905599":
            "bbc22993e9c7a17ce9fb9dbc661ae6204c3ff14a92ba657f1c2e6aa9d946131f",
        "c2bc330a68589b5b4d5ad2db1727a3a90b9f237301ebda22e2ff967a4767f60c":
            "bbc22993e9c7a17ce9fb9dbc661ae6204c3ff14a92ba657f1c2e6aa9d946131f",
    },
}

# 固定半径且未开启阶段一追踪时，沿用已核对的 v2 正式结果。
FIXED_V2_SOURCE_ALIASES = {
    "7b510ca82224a97c87fc06e2e20c474d71c03f117f587a697d59166a40a63064":
        "272d1a6888491e392fad5431784ba41d78a06d60cddd40452db9325ebd4f2dbe",
    "c2bc330a68589b5b4d5ad2db1727a3a90b9f237301ebda22e2ff967a4767f60c":
        "9ceffa01c6aac2a6b9e4df02f2c4501069b0c9a8a5783d543516a5481b905599",
}

# The native dispatch only adds new CEC methods. Existing methods keep their cache keys.
NATIVE_WIRING_RUNNER = "43c322edddcce550f69a662c00d1254660098e79ccd4d83eeb0159a19accce98"
PRE_NATIVE_RUNNER = "c2bc330a68589b5b4d5ad2db1727a3a90b9f237301ebda22e2ff967a4767f60c"

# Engine selection and progress messages do not change a run within the same engine.
NATIVE_BRIDGE_ALIASES = {
    "d362b5b4d1e89fb5aed4616c457a0be0981e44f8ebb69cde9d12c69206be6672":
        "55f5a8e5740e13c765d139dffc309e3d3c6b033e6b2adc9bb6ab36195d40b338",
}


def parse_seeds(value):
    seeds = set()
    for part in value.split(","):
        first, separator, last = part.partition("-")
        start, end = int(first), int(last if separator else first)
        if not 0 <= start <= end < 2**32:
            raise ValueError("种子必须是有效的非负32位整数或递增区间")
        seeds.update(range(start, end + 1))
    return sorted(seeds)


def task_plan(args):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.batch):
        raise ValueError("批次名只能使用字母、数字、下划线或短横线")
    if args.workers < 1 or args.reference_points < 20:
        raise ValueError("workers 必须至少为1，reference_points 必须至少为20")
    archive = args.cec_archive.resolve()
    archive_digest = None
    if args.suite == "cec2020":
        if not archive.is_file():
            raise ValueError(f"缺少 CEC2020 官方 ZIP：{archive}")
        archive_digest = file_sha256(archive)
    elif args.cec_protocol != "official":
        raise ValueError("--cec-protocol 仅用于 cec2020")
    cec_population_per_ps = 400 if args.cec_protocol == "rhea" else 200
    package = Path(__file__).parent
    source_names = ("algorithm", "cec2020", "config", "metrics", "operators", "problems", "selection", "runner")
    sources = {name: file_sha256(package / (name + ".py")) for name in source_names}
    native_sources = sources.copy()
    runner_text = (package / "runner.py").read_text(encoding="utf-8")
    if sha256(runner_text.encode("utf-8")).hexdigest() == NATIVE_WIRING_RUNNER:
        sources["runner"] = PRE_NATIVE_RUNNER
    legacy_sources = sources.copy()
    fixed_v2_sources = sources.copy()
    for name, aliases in LEGACY_SOURCE_ALIASES.items():
        normalized = (package / (name + ".py")).read_text(encoding="utf-8")
        fingerprint = sha256(normalized.encode("utf-8")).hexdigest()
        if name == "runner" and fingerprint == NATIVE_WIRING_RUNNER:
            fingerprint = PRE_NATIVE_RUNNER
        legacy_sources[name] = aliases.get(fingerprint, sources[name])
        fixed_v2_sources[name] = FIXED_V2_SOURCE_ALIASES.get(fingerprint, sources[name])
    implementation = {
        "source": sources,
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "pymoo")},
        "python": sys.version.split()[0],
    }
    legacy_implementation = {**implementation, "source": legacy_sources}
    baseline_implementation = {**implementation, "source": {
        key: digest for key, digest in legacy_sources.items() if key != "algorithm"
    }}
    implementations = {name: baseline_implementation for name in BASELINE_ALGORITHMS}
    implementations.update(teacher_v1=legacy_implementation,
                           teacher_v2={**implementation, "source": fixed_v2_sources},
                           teacher_v2_late_radius=implementation)
    traced_implementation = {**implementation, "dependencies": {**implementation["dependencies"],
                                                                 "moocore": version("moocore")}}
    presets = {
        "smoke": ("1", (3,), 20),
        "pilot": ("1-5", (3, 4, 5), 200),
        "formal": ("1001-1021", (3, 4, 5), 400),
    }
    seed_spec, default_objectives, evaluations_per_population = presets[args.preset]
    seeds = parse_seeds(args.seeds or seed_spec)
    objectives = args.objectives or default_objectives
    if args.suite == "toy":
        known, default = ("toy",), ("toy",)
    elif args.suite == "standard":
        known = STANDARD_NAMES
        default = {"smoke": ("dtlz2", "wfg4"), "pilot": ("dtlz2", "dtlz7", "wfg4", "wfg9"),
                   "formal": known}[args.preset]
    else:
        known = tuple(CASES)
        default = known if args.preset == "formal" else ("mmf1", "mmf10_l", "mmf14", "mmf16_l1")
    problems = list(dict.fromkeys(name.lower() for name in (args.problems or default)))
    if any(name not in known for name in problems):
        raise ValueError(f"--problems 必须属于 {args.suite} 问题集")
    if args.objectives and args.suite != "standard":
        raise ValueError("CEC2020 与 toy 使用定义中的目标数。--objectives 用于 standard")
    default_algorithms = {"toy": ("teacher_v1",), "cec2020": ("teacher_v1", "nsga2"),
                          "standard": ("teacher_v1", *BASELINE_ALGORITHMS)}
    algorithms = tuple(dict.fromkeys(args.algorithms or default_algorithms[args.suite]))
    native_methods = prepare_native_methods(algorithms, args, archive)
    for native in native_methods.values():
        fingerprint = native["fingerprint"]
        digest = fingerprint["bridge"]
        fingerprint["bridge"] = NATIVE_BRIDGE_ALIASES.get(digest, digest)
    has_generation_baseline = any(name in (*BASELINE_ALGORITHMS, "mo_ring_pso_scd") for name in algorithms)
    tasks = []
    for name in problems:
        dimensions = objectives
        if name in CASES:
            dimensions = (len(CASES[name][2]),)
        elif name == "toy":
            dimensions = (2,)
        for n_obj in sorted(set(dimensions)):
            population = args.population_size if args.population_size is not None else (
                cec_population_per_ps * CASES[name][3] if name in CASES else 120
            )
            budget = args.max_evaluations if args.max_evaluations is not None else (
                10000 * CASES[name][3] if name in CASES else population * evaluations_per_population
            )
            if population < 2 or budget < population:
                raise ValueError("种群至少两个个体，预算必须容纳基线初始化")
            if has_generation_baseline and budget % population:
                raise ValueError("包含基线时，预算必须是共同种群规模的整数倍")
            decision_count = (len(CASES[name][0]) if name in CASES else 3 if name == "toy"
                              else standard_dimension(name, n_obj))
            settings = TeacherConfig(
                population_size=population, founder_count=args.founder_count, max_evaluations=budget,
                local_rounds=args.local_rounds, expansion_radius=args.expansion_radius,
                crossover_probability=args.crossover_probability, crossover_eta=args.crossover_eta,
                mutation_probability_per_variable=args.mutation_probability_per_variable,
                mutation_eta=args.mutation_eta, max_combination_candidates=args.max_combination_candidates,
            )
            teacher_settings = asdict(settings)
            baseline_settings = teacher_settings.copy()
            for key in ("founder_count", "local_rounds", "expansion_radius", "max_combination_candidates"):
                del baseline_settings[key]
            for algorithm in algorithms:
                is_teacher = algorithm in TEACHER_ALGORITHMS
                native = native_methods.get(algorithm)
                if is_teacher:
                    settings.validate(decision_count, keep_founder=algorithm != "teacher_v1")
                if algorithm in ("mo_ring_pso_scd", "dneal", "mmoea_dc") and population % 2:
                    raise ValueError(f"{algorithm} requires an even population size")
                if algorithm == "cpdea" and (population < 4 or budget < population + 1):
                    raise ValueError("cpdea requires N >= 4 and at least N+1 evaluations")
                if algorithm == "trimoeatar":
                    probes = 20 * decision_count + population + 9 * decision_count * (decision_count - 1)
                    if budget < probes + population:
                        raise ValueError(f"trimoeatar requires at least {probes + population} FE for analysis and initialization")
                for seed in seeds:
                    task = {"suite": args.suite, "algorithm": algorithm, "problem": name,
                            "instance": f"{name}_m{n_obj}_d{decision_count}", "n_obj": n_obj,
                            "n_var": decision_count, "seed": seed,
                            "settings": (teacher_settings if is_teacher else
                                         {"population_size": population, "max_evaluations": budget}
                                         if native else baseline_settings),
                            "reference_points": args.reference_points, "cec_reference_sha256": archive_digest,
                            "implementation": ({**implementation, "source": native_sources,
                                                "native": native["fingerprint"]}
                                               if native else implementations[algorithm])}
                    if is_teacher and args.phase_one_trace:
                        task.update(phase_one_trace=True, implementation=traced_implementation)
                    task["id"] = identity(task)
                    if native:
                        task["cec_native"] = {key: native[key] for key in ("executable", "kind", "native_source")}
                    tasks.append(task)
    return tasks, archive if archive_digest else None


def build_parser():
    parser = argparse.ArgumentParser(description="独立 IE-MOEO 两阶段实验")
    parser.add_argument("--output-root", type=Path, default=Path("results/ie_moeo"))
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="登记并运行实验，复用已完成任务")
    run.add_argument("--suite", choices=("toy", "standard", "cec2020"), default="toy")
    run.add_argument("--preset", choices=("smoke", "pilot", "formal"), default="smoke")
    run.add_argument("--algorithms", nargs="+", choices=ALGORITHMS)
    run.add_argument("--problems", nargs="+")
    run.add_argument("--objectives", nargs="+", type=int, choices=(3, 4, 5, 8, 10))
    run.add_argument("--seeds", help="例如 1001-1021 或 1,3,5")
    run.add_argument("--batch", required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--population-size", type=int)
    run.add_argument("--founder-count", type=int, default=6)
    run.add_argument("--max-evaluations", type=int)
    run.add_argument("--local-rounds", type=int, help="显式限制局部轮数，默认按 FE 自动安排")
    run.add_argument("--expansion-radius", type=float, default=1 / 6)
    run.add_argument("--crossover-probability", type=float, default=1.0)
    run.add_argument("--crossover-eta", type=float, default=30.0)
    run.add_argument("--mutation-probability-per-variable", type=float)
    run.add_argument("--mutation-eta", type=float, default=20.0)
    run.add_argument("--max-combination-candidates", type=int, default=216)
    run.add_argument("--reference-points", type=int, default=1000)
    run.add_argument("--cec-protocol", choices=("official", "rhea"), default="official",
                     help="CEC 种群规模取 200×Nps 或 RHEA 的 400×Nps，FE 均为 10000×Nps")
    run.add_argument("--cec-archive", type=Path, default=Path("data/cec2020/CEC2020 MMO test problems.zip"))
    run.add_argument("--cec-source-root", type=Path, default=Path("data/cec2020"),
                     help="directory containing PlatEMO and author source checkouts")
    run.add_argument("--cec-matlab", help="MATLAB executable for CEC native methods, including Ring PSO")
    run.add_argument("--cec-octave", help="explicit GNU Octave override for Ring PSO only")
    run.add_argument("--debug", action="store_true")
    run.add_argument("--phase-one-trace", action="store_true", help="记录组合前的代表和阶段一累计评价解的 IGD+")
    run.add_argument("--dry-run", action="store_true")
    report = actions.add_parser("report", help="生成论文式结果表")
    report.add_argument("--batch", required=True)
    stage_one = actions.add_parser("stage-one", help="汇总固定与递减半径的阶段一配对结果和收敛曲线")
    stage_one.add_argument("--batch", required=True)
    plot = actions.add_parser("plot", help="绘制代表运行的 PS/PF 分布")
    plot.add_argument("--batch", required=True)
    plot.add_argument("--instances", nargs="+")
    plot.add_argument("--cec-archive", type=Path, default=Path("data/cec2020/CEC2020 MMO test problems.zip"))
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.action == "report":
            from .reporting import report_batch

            report_batch(args.output_root.resolve(), args.batch)
            return 0
        if args.action == "stage-one":
            from .stage_one import report_stage_one

            report_stage_one(args.output_root.resolve(), args.batch)
            return 0
        if args.action == "plot":
            from .plotting import plot_batch

            plot_batch(args.output_root.resolve(), args.batch, args.instances, args.cec_archive.resolve())
            return 0
        tasks, archive = task_plan(args)
        if args.dry_run:
            print(f"批次 {args.batch} | {len(tasks)} 项 | {len({task['instance'] for task in tasks})} 个实例")
            for task in tasks[:8]:
                print(task["algorithm"], task["instance"], task["seed"], "FE", task["settings"]["max_evaluations"])
            engines = {(task["algorithm"], task["cec_native"]["kind"], task["cec_native"]["executable"])
                       for task in tasks if "cec_native" in task}
            for name, kind, executable in sorted(engines):
                print(name, kind, executable)
            return 0
        return run_batch(args.output_root.resolve(), args.batch, tasks, args.workers, archive, args.debug)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
