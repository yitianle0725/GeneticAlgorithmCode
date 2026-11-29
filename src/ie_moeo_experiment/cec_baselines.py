from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat, savemat

from .algorithm import OptimizationResult
from .result_store import file_sha256


PLATEMO_ALGORITHMS = Path("platemo/PlatEMO/Algorithms/Multi-objective optimization")
CEC_METHODS = {
    "mo_ring_pso_scd": ("MO_Ring_PSO_SCD", None),
    "trimoeatar": ("TriMOEATAR", PLATEMO_ALGORITHMS / "TriMOEA-TA&R"),
    "cpdea": ("CPDEA", Path("cpdea/CPDEA")),
    "dneal": ("DNEAL", Path("dneal/DNEAL")),
    "mmoea_dc": ("MMOEAC", Path("mmoea_dc/Algorithm")),
    "cea_les": ("CEA_LES", Path("cea_les")),
    "hrea": ("HREA", PLATEMO_ALGORITHMS / "HREA"),
    "rhea": ("RHEA", Path("rhea")),
}
CEC_BASELINE_ALGORITHMS = tuple(CEC_METHODS)
BRIDGE = Path(__file__).with_name("matlab")
OFFICIAL_FUNCTIONS = "MM_testfunctions/functions/"
OFFICIAL_RING = "An example to use these MMO test problems/MO_Ring_PSO_SCD.m"


def source_digest(files):
    entries = [f"{path.name} {file_sha256(path)}" for path in sorted(files)]
    return sha256("\n".join(entries).encode("utf-8")).hexdigest()


def prepare_native_methods(algorithms, args, archive):
    names = [name for name in algorithms if name in CEC_METHODS]
    if not names:
        return {}
    if args.suite != "cec2020":
        raise ValueError("MMOP 对照算法仅用于 --suite cec2020")

    root = args.cec_source_root.resolve()
    platemo = root / "platemo/PlatEMO"
    core = platemo / "Problems/PROBLEM.m"
    matlab = shutil.which(args.cec_matlab or "matlab")
    if args.cec_matlab and not matlab:
        raise ValueError(f"--cec-matlab 指定的 MATLAB 不可执行：{args.cec_matlab}")
    octave = None
    if "mo_ring_pso_scd" in names:
        if args.cec_octave:
            octave = shutil.which(args.cec_octave)
            if not octave:
                raise ValueError(f"--cec-octave 指定的 Octave 不可执行：{args.cec_octave}")
        elif not matlab:
            octave = shutil.which("octave-cli") or shutil.which("octave")
            if not octave:
                octave = next(iter(sorted((root / "tools").glob("**/bin/octave-cli.exe"))), None)

    methods = {}
    errors = []
    with ZipFile(archive) as official:
        if "mo_ring_pso_scd" in names and OFFICIAL_RING not in official.namelist():
            errors.append(f"官方 ZIP 缺少 {OFFICIAL_RING}")
    for name in names:
        entry, relative = CEC_METHODS[name]
        if relative is None:
            if not octave and not matlab:
                errors.append(f"{name} 需要 MATLAB 或 GNU Octave（--cec-matlab / --cec-octave）")
                continue
            kind, engine = ("octave", octave) if octave else ("matlab", matlab)
            sources = {}
        else:
            folder = root / relative
            entry_point = folder / f"{entry}.m"
            if not entry_point.is_file():
                errors.append(f"{name} 缺少源码入口 {entry_point}")
                continue
            if not matlab or not core.is_file():
                errors.append(f"{name} 需要 MATLAB（含 Statistics and Machine Learning Toolbox）及 {core}")
                continue
            kind, engine = "matlab", matlab
            sources = {
                "algorithm": source_digest(folder.rglob("*.m")),
                "platemo": source_digest([core, *list((platemo / "Problems").glob("*.m")),
                                          platemo / "Algorithms/ALGORITHM.m",
                                          *(platemo / "Algorithms/Utility functions").glob("*.m")]),
            }
        executable = Path(engine).resolve()
        methods[name] = {
            "kind": kind, "native_source": str(root), "executable": str(executable),
            "fingerprint": {**sources, "runtime": file_sha256(executable),
                            "bridge": source_digest([Path(__file__), *BRIDGE.glob("*.m")])},
        }
    if errors:
        raise ValueError("CEC2020 对照预检失败\n" + "\n".join(errors))
    return methods


def stage_algorithm(name, folder, workspace):
    # These author releases predate the explicit Problem argument in PlatEMO.
    operator = {"cpdea": "OperatorGAhalf", "dneal": "OperatorGA"}.get(name)
    if not operator and name not in ("mmoea_dc", "trimoeatar"):
        return folder
    target = workspace / "algorithm"
    shutil.copytree(folder, target)
    entry = target / f"{CEC_METHODS[name][0]}.m"
    code = entry.read_bytes()
    if operator:
        old = f"= {operator}(".encode("ascii")
        count = 2 if name == "cpdea" else 1
        if code.count(old) != count:
            raise RuntimeError(f"{name} 源码与已接入的旧版 API 不匹配")
        code = code.replace(old, f"= {operator}(Problem,".encode("ascii"))
    elif name == "trimoeatar":
        condition = b"if Problem.FE >= Problem.maxFE && sum(Xic) > 0"
        evaluation = b"AD = Problem.Evaluation(FS);"
        if code.count(condition) != 1 or code.count(evaluation) != 1:
            raise RuntimeError("TriMOEATAR 源码与已接入的 FE 控制不匹配")
        # Leave room for the published final recombination after counting analysis probes.
        code = code.replace(condition, b"if Problem.actual_fe + 2*Problem.N > Problem.maxFE && any(Xic)")
        code = code.replace(evaluation, b"""remaining = Problem.maxFE - Problem.actual_fe;
                    if size(FS,1) > remaining
                        FS = FS(randperm(size(FS,1), remaining), :);
                    end
                    if ~isempty(FS)
                        AD = Problem.Evaluation(FS);
                    end
                    fprintf('Final recombination evaluated %d candidates\\n', size(FS,1));
                    Algorithm.NotTerminated(AD);
                    break;""")
    elif not (target / "Environmental_Selection_C.m").exists():
        old = b"Environmental_Selection_C(Union,Global.N,delta,gen)"
        if code.count(old) != 1 or not (target / "Environmental_Selection.m").is_file():
            raise RuntimeError("MMOEA/DC 源码缺少环境选择函数")
        # The author archive ships this three-argument helper under its original name.
        code = code.replace(old, b"Environmental_Selection(Union,Global.N,delta)")
    entry.write_bytes(code)
    return target


def read_native_result(path, problem, budget):
    result = loadmat(path, variable_names=("X", "F", "actual_fe", "termination"))
    decisions = np.asarray(result["X"], dtype=float)
    objectives = np.asarray(result["F"], dtype=float)
    evaluations = int(result["actual_fe"].item())
    termination = str(result["termination"].item())
    if (not len(decisions) or decisions.shape != (len(decisions), problem.n_var)
            or objectives.shape != (len(decisions), problem.n_obj)
            or not np.isfinite(decisions).all() or not np.isfinite(objectives).all()):
        raise RuntimeError("CEC 对照算法返回了空解集或无效的 X/F")
    if not 0 < evaluations <= budget:
        raise RuntimeError(f"CEC 对照算法返回无效 FE：{evaluations}/{budget}")
    if np.any(decisions < problem.xl - 1e-10) or np.any(decisions > problem.xu + 1e-10):
        raise RuntimeError("CEC 对照算法输出越过官方决策边界")
    validated = problem.evaluate(decisions)
    if not np.allclose(objectives, validated, rtol=1e-8, atol=1e-10):
        raise RuntimeError("官方 MATLAB 和 Python CEC 目标值不一致，请检查 native.log")
    return OptimizationResult(decisions, validated, evaluations, termination)


def optimize_cec_baseline(task, problem, cec_archive, directory, recorder):
    name = task["algorithm"]
    settings = task["settings"]
    native = task["cec_native"]
    root = Path(native["native_source"])
    entry, relative = CEC_METHODS[name]
    population, budget = settings["population_size"], settings["max_evaluations"]
    log = directory / "native.log"
    recorder.last_event = "native_solver"
    with TemporaryDirectory(prefix="cec-", dir=directory) as temp:
        workspace = Path(temp)
        with ZipFile(cec_archive) as official:
            candidates = [member for member in official.namelist() if member.startswith(OFFICIAL_FUNCTIONS)
                          and PurePosixPath(member).name.lower() == task["problem"] + ".m"]
            if len(candidates) != 1:
                raise RuntimeError(f"官方 ZIP 无法唯一定位函数 {task['problem']}")
            filename = PurePosixPath(candidates[0]).name
            (workspace / filename).write_bytes(official.read(candidates[0]))
            if relative is None:
                (workspace / f"{entry}.m").write_bytes(official.read(OFFICIAL_RING))
        folder = workspace if relative is None else stage_algorithm(name, root / relative, workspace)
        savemat(workspace / "request.mat", {
            "algorithm": name, "entry": entry, "objective": Path(filename).stem,
            "seed": task["seed"], "population": population, "budget": budget, "objectives": problem.n_obj,
            "lower": problem.xl, "upper": problem.xu, "algorithm_dir": str(folder),
            "platemo_dir": str(root / "platemo/PlatEMO"),
        })
        bridge_path = BRIDGE.resolve().as_posix().replace("'", "''")
        script = f"addpath('{bridge_path}'); ie_run_baseline"
        command = [native["executable"]]
        if native["kind"] == "octave":
            command.extend(["--no-gui", "--quiet", "--eval", script])
        else:
            if os.name == "nt":
                command.append("-wait")
            command.extend(["-sd", str(workspace)])
            command.extend(["-batch", script])
        with log.open("wb") as output:
            output.write(f"engine={native['kind']} executable={native['executable']}\n".encode("utf-8"))
            output.flush()
            process = subprocess.run(command, cwd=workspace, stdout=output, stderr=subprocess.STDOUT, check=False)
        if process.returncode or not (workspace / "result.mat").is_file():
            raise RuntimeError(f"{name} 运行失败（退出码 {process.returncode}），详见 {log}")
        result = read_native_result(workspace / "result.mat", problem, budget)
    recorder("final", {"fe": result.evaluations, "native_output_size": len(result.decisions),
                       "native_termination": result.termination_reason}, result.decisions, result.objectives)
    return result
