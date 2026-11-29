from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ie_moeo_experiment.cec2020 import CECProblem
from ie_moeo_experiment.cec_baselines import OFFICIAL_RING, prepare_native_methods, read_native_result
from ie_moeo_experiment.cli import build_parser, task_plan


class CECBaselineTests(unittest.TestCase):
    def test_native_output_preserves_dominated_local_candidates(self):
        problem = CECProblem("mmf14")
        decisions = np.array([[0.2, 0.4, 0.25], [0.2, 0.4, 0.50]])
        objectives = problem.evaluate(decisions)
        self.assertTrue(np.all(objectives[0] < objectives[1]))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "result.mat"
            savemat(path, {"X": decisions, "F": objectives, "actual_fe": 400, "termination": "evaluation_budget"})
            result = read_native_result(path, problem, 400)
            np.testing.assert_array_equal(result.decisions, decisions)
            self.assertEqual(result.evaluations, 400)
            with self.assertRaisesRegex(RuntimeError, "400/399"):
                read_native_result(path, problem, 399)

    def test_ring_task_keys_use_budget_and_source_but_not_teacher_settings(self):
        with TemporaryDirectory() as temp:
            archive = Path(temp) / "cec.zip"
            with ZipFile(archive, "w") as data:
                data.writestr(OFFICIAL_RING, "test fixture")
            raw_args = ["run", "--suite", "cec2020", "--batch", "fixture", "--problems", "mmf1",
                        "--algorithms", "mo_ring_pso_scd", "--cec-archive", str(archive)]
            parser = build_parser()
            with patch("ie_moeo_experiment.cec_baselines.shutil.which", return_value=sys.executable):
                tasks, _ = task_plan(parser.parse_args(raw_args))
                changed, _ = task_plan(parser.parse_args([*raw_args, "--expansion-radius", "0.5"]))
                self.assertEqual(tasks[0]["id"], changed[0]["id"])
                with self.assertRaisesRegex(ValueError, "源码入口.*CEA_LES.m"):
                    task_plan(parser.parse_args([*raw_args, "--algorithms", "cea_les", "--cec-source-root", temp]))

    def test_explicit_matlab_takes_priority_over_portable_octave(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "cec.zip"
            with ZipFile(archive, "w") as data:
                data.writestr(OFFICIAL_RING, "test fixture")
            octave = root / "tools" / "bin" / "octave-cli.exe"
            octave.parent.mkdir(parents=True)
            octave.write_bytes(b"octave fixture")
            parser = build_parser()
            options = ["run", "--suite", "cec2020", "--batch", "fixture", "--cec-source-root", temp]
            found = {sys.executable: sys.executable, str(octave): str(octave)}
            algorithms = ("mo_ring_pso_scd",)
            with patch("ie_moeo_experiment.cec_baselines.shutil.which", side_effect=found.get):
                args = parser.parse_args([*options, "--cec-matlab", sys.executable])
                native = prepare_native_methods(algorithms, args, archive)[algorithms[0]]
                self.assertEqual(native["kind"], "matlab")
                self.assertEqual(native["executable"], str(Path(sys.executable).resolve()))
                with self.assertRaisesRegex(ValueError, "--cec-matlab"):
                    prepare_native_methods(algorithms, parser.parse_args([*options, "--cec-matlab", "missing"]), archive)
                args.cec_octave = str(octave)
                self.assertEqual(prepare_native_methods(algorithms, args, archive)[algorithms[0]]["kind"], "octave")


if __name__ == "__main__":
    unittest.main()
