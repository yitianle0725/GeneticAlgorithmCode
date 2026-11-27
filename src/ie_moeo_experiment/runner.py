from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.rvea import RVEA
from pymoo.core.callback import Callback
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

from .algorithm import OptimizationResult, optimize_teacher
from .config import TeacherConfig
from .logging_setup import file_logger
from .metrics import Metrics
from .operators import variation_operators
from .problems import make_benchmark
from .result_store import atomic_json, is_complete, run_directory, write_rows, writer_lock
from .selection import first_front


ALGORITHMS = ("teacher_v1", "nsga2", "nsga3", "rvea")


class RunRecorder:
    def __init__(self, metrics, logger, budget):
        self.metrics = metrics
        self.logger = logger
        self.history = []
        self.diagnostics = []
        self.interval = max(1, budget // 20)
        self.next_checkpoint = 0
        self.last_event = "setup"
        self.last_details = {}

    def __call__(self, event, details, decisions, objectives):
        self.last_event, self.last_details = event, details
        if event == "island_start":
            self.logger.debug("%s %s", event, details)
            return
        if event != "generation":
            self.logger.info("%s %s", event, details)
            self.diagnostics.append({"stage": event, **details})
        fe = details["fe"]
        if objectives is not None and (fe >= self.next_checkpoint or event in ("combination", "final")):
            fronts = objectives[first_front(objectives)]
            self.history.append({"stage": event, "fe": fe, "solutions": len(fronts),
                                 "igd_plus": self.metrics.convergence(fronts)})
            self.next_checkpoint = (fe // self.interval + 1) * self.interval


class BaselineCallback(Callback):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def notify(self, algorithm):
        self.recorder("generation", {"generation": int(algorithm.n_gen),
                                     "fe": int(algorithm.evaluator.n_eval)},
                      None, algorithm.pop.get("F"))


def optimize_baseline(name, problem, config, seed, recorder):
    crossover, mutation = variation_operators(config, problem.n_var)
    options = dict(pop_size=config.population_size, crossover=crossover, mutation=mutation)
    if name == "nsga2":
        algorithm = NSGA2(**options)
    else:
        method = "uniform" if problem.n_obj == 2 else "energy"
        directions = get_reference_directions(method, problem.n_obj, config.population_size, seed=1)
        algorithm = {"nsga3": NSGA3, "rvea": RVEA}[name](ref_dirs=directions, **options)
    # The supplied experiment budgets are whole multiples of the baseline population.
    generations = config.max_evaluations // config.population_size
    result = minimize(problem, algorithm, ("n_gen", generations), seed=seed,
                      callback=BaselineCallback(recorder), verbose=False, save_history=False,
                      copy_algorithm=False)
    population = result.pop
    if population is None:
        raise RuntimeError("pymoo 没有返回最终种群")
    decisions, objectives = population.get("X", "F")
    final = first_front(objectives)
    evaluations = int(result.algorithm.evaluator.n_eval)
    if evaluations > config.max_evaluations:
        raise RuntimeError(f"基线实际 FE {evaluations} 超过上限 {config.max_evaluations}")
    recorder("final", {"fe": evaluations}, decisions[final], objectives[final])
    return OptimizationResult(decisions[final], objectives[final], evaluations, "generation_budget")


def save_solutions(path, result):
    x, f = result.decisions, result.objectives
    columns = [f"x{i + 1}" for i in range(x.shape[1])] + [f"f{i + 1}" for i in range(f.shape[1])]
    np.savetxt(path, np.column_stack((x, f)), delimiter=",", header=",".join(columns), comments="")


def run_task(root, task, cec_archive, debug):
    directory = run_directory(root, task)
    directory.mkdir(parents=True, exist_ok=True)
    with writer_lock(directory / ".writer.lock"):
        if is_complete(directory, task["id"]):
            return "reused", directory, ""
        with file_logger("run", directory / "run.log", debug) as logger:
            atomic_json(directory / "run_status.json", {"status": "running", "id": task["id"]})
            atomic_json(directory / "config.json", task)
            recorder = None
            try:
                logger.info("start algorithm=%s instance=%s seed=%s id=%s", task["algorithm"],
                            task["instance"], task["seed"], task["id"])
                benchmark = make_benchmark(task["problem"], task["n_obj"], task["reference_points"], cec_archive)
                config = TeacherConfig(**task["settings"])
                metrics = Metrics(benchmark)
                recorder = RunRecorder(metrics, logger, config.max_evaluations)
                started = perf_counter()
                if task["algorithm"] == "teacher_v1":
                    result = optimize_teacher(benchmark.problem, config, task["seed"], recorder)
                else:
                    result = optimize_baseline(task["algorithm"], benchmark.problem, config, task["seed"], recorder)
                runtime = perf_counter() - started
                recorder.last_event, recorder.last_details = "metrics", {"fe": result.evaluations}
                values = metrics.calculate(result.decisions, result.objectives)
                values.update(n_eval=result.evaluations, max_evaluations=config.max_evaluations,
                              final_solution_count=len(result.decisions), runtime_seconds=runtime)
                recorder.last_event = "saving"
                atomic_json(directory / "metrics.json", values)
                save_solutions(directory / "final_solutions.csv", result)
                write_rows(directory / "history.csv", recorder.history)
                write_rows(directory / "round_diagnostics.csv", recorder.diagnostics)
                atomic_json(directory / "run_status.json", {
                    "status": "completed", "id": task["id"], "termination_reason": result.termination_reason,
                    "n_eval": result.evaluations, "max_evaluations": config.max_evaluations,
                    "combination_passes": sum(row["stage"] == "combination" for row in recorder.diagnostics),
                })
                logger.info("completed fe=%d/%d solutions=%d seconds=%.3f", result.evaluations,
                            config.max_evaluations, len(result.decisions), runtime)
                return "completed", directory, ""
            except Exception as exc:
                stage = recorder.last_event if recorder else "setup"
                details = recorder.last_details if recorder else {}
                logger.exception("failed stage=%s details=%s", stage, details)
                if recorder is not None and recorder.diagnostics:
                    write_rows(directory / "round_diagnostics.csv", recorder.diagnostics)
                atomic_json(directory / "run_status.json", {"status": "failed", "id": task["id"],
                            "stage": stage, "details": details, "error": str(exc)})
                return "failed", directory, str(exc)


def run_batch(root: Path, batch, tasks, workers, cec_archive, debug):
    batch_dir = root / "batches" / batch
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "tasks": tasks}
    manifest_path = batch_dir / "manifest.json"
    with writer_lock(batch_dir / ".writer.lock"):
        if manifest_path.exists():
            import json

            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("同名批次已登记不同任务，请使用新的 --batch")
        else:
            atomic_json(manifest_path, manifest)
        with file_logger("batch", batch_dir / "batch.log", debug) as logger:
            pending = [task for task in tasks if not is_complete(run_directory(root, task), task["id"])]
            reused = len(tasks) - len(pending)
            failures = []
            logger.info("batch start tasks=%d reused=%d pending=%d workers=%d", len(tasks), reused, len(pending), workers)
            print(f"任务 {len(tasks)} | 复用 {reused} | 待运行 {len(pending)}", flush=True)

            def report(index, task, outcome):
                status, directory, error = outcome
                label = {"completed": "完成", "failed": "失败", "reused": "复用"}[status]
                message = f"[{index}/{len(tasks)}][{label}] {task['algorithm']} {task['instance']} seed={task['seed']}"
                if status == "failed":
                    failures.append({"id": task["id"], "path": str(directory), "error": error})
                    message += f" | {error} | {directory / 'run.log'}"
                logger.log(40 if status == "failed" else 20, "%s", message)
                print(message, flush=True)

            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_task, root, task, cec_archive, debug): task for task in pending}
                for index, future in enumerate(as_completed(futures), start=reused + 1):
                    task = futures[future]
                    try:
                        outcome = future.result()
                    except Exception as exc:
                        logger.exception("worker failed id=%s", task["id"])
                        outcome = "failed", run_directory(root, task), str(exc)
                    report(index, task, outcome)
            atomic_json(batch_dir / "failures.json", failures)
            summary = f"完成={len(pending) - len(failures)} 复用={reused} 失败={len(failures)} | {batch_dir}"
            logger.info("%s", summary)
            print(summary, flush=True)
    return 1 if failures else 0
