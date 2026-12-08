"""Comparison inputs must match the updated composites and selected members."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from SimulationAnalysis.Composite import DailyState, heating_phase_rotation, reconstruct_centered_fields


def cells(name):
    path = ROOT / "v0.1.0_Analysis/two_way" / f"{name}.ipynb"
    return json.loads(path.read_text())["cells"]


def load_helpers():
    namespace = {"np": np, "h5py": h5py, "coordinate_names": {"x", "z", "time", "x_relative"},
                 "heating_phase_rotation": heating_phase_rotation}
    notebook = cells("Exp_Compare")
    for index in (4, 19):
        tree = ast.parse("".join(notebook[index]["source"]))
        functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)],
                               type_ignores=[])
        exec(compile(functions, f"Exp_Compare.ipynb cell {index}", "exec"), namespace)
    return namespace


def literal_assignments(source):
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name):
                try:
                    result[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    return result


class ExperimentComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        z = np.arange(0., 14001., 1000.)
        base = np.array([[1., 2., 3.], [2., 3., 4.]]) * np.exp(0.7j)
        coefficients = {name: base.copy() for name in ("J1", "J2", "T1", "T2", "w1", "w2")}
        coefficients["J2"] *= 0.3j
        self.state = DailyState(
            self.root, self.root / "Metadata.h5", {},
            {"g": 9.81, "cp": 1004., "GammaT": 0.0065, "Tmean": 300 - 0.0065 * z,
             "rho": np.linspace(1.2, 0.25, z.size)},
            coefficients, np.linspace(-2e7, 2e7, 401), z, np.array([19.375, 20.375, 21.375]),
            np.array([1, 4]), 5.086342229199372, 4320000., "w", 1., 1., 1.,
        )
        centered = reconstruct_centered_fields(self.state)
        self.result = {name: value[:, 1:].mean(axis=(0, 1)) for name, value in centered.items()}
        for name in ("J", "T", "w"):
            self.result[name] = self.result[name + "1"] + self.result[name + "2"]
        for name in ("N2", "N2_anom"):
            self.result[name] = np.zeros((self.state.x.size, z.size))
        for diagnostic, t, j in (
            ("conv_gen", centered["T1"] + centered["T2"], centered["J1"] + centered["J2"]),
            ("conv_gen_T2_J2", centered["T2"], centered["J2"]),
        ):
            self.result[diagnostic] = (t[:, 1:] * j[:, 1:]).mean(axis=(0, 1))
        background = self.state.background
        factor = 1 / ((1 - background["cp"] * background["GammaT"] / background["g"])
                      * background["Tmean"])
        self.result["eape_gen"] = self.result["conv_gen"] * factor
        self.result["eape_gen_T2_J2"] = self.result["conv_gen_T2_J2"] * factor
        self.result.update(x=self.state.x, z=z, x_relative=self.state.x_relative, time=self.state.time[1:])
        self.namespace = load_helpers()

    def test_run_ids_and_time_selection_match_composite_configuration(self):
        composite = literal_assignments("".join(cells("Composite")[4]["source"]))
        comparison = literal_assignments("".join(cells("Exp_Compare")[4]["source"]))
        self.assertEqual(comparison["experiment_runs"], dict(zip(composite["EXPS"], composite["FILES"], strict=True)))
        self.assertEqual(comparison["skip_days"], composite["skip_days"])
        self.assertEqual((comparison["reference_exp"], comparison["radiation_exp"]), ("NoRad", "Rad/w"))

    def test_loads_nested_updated_archive_and_ignores_legacy_rad(self):
        paths = {exp: self.root / f"{exp}.npz" for exp in ("NoRad", "Rad/w")}
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **self.result)
        np.savez(self.root / "Rad.npz", J=np.array([-999.]))
        loaded = self.namespace["load_comparison_composites"](
            paths, {exp: self.state for exp in paths}, 20.,
        )
        self.assertEqual(set(loaded), {"NoRad", "Rad/w"})
        assert_allclose(loaded["Rad/w"]["J"], self.result["J"])

    def test_missing_updated_archive_does_not_fall_back_to_old_rad(self):
        np.savez(self.root / "Rad.npz", **self.result)
        with self.assertRaisesRegex(FileNotFoundError, "Rad/w"):
            self.namespace["load_comparison_composites"](
                {"Rad/w": self.root / "Rad/w.npz"}, {"Rad/w": self.state}, 20.,
            )

    def test_rejects_stale_heating_even_when_grid_and_time_match(self):
        stale = deepcopy(self.result)
        stale["J"] *= 0.8
        with self.assertRaisesRegex(ValueError, "phase-centered run"):
            self.namespace["validate_composite_against_state"](stale, self.state, 20.)

    def test_rejects_changed_window_or_missing_generation(self):
        with self.assertRaisesRegex(ValueError, "Composite time"):
            self.namespace["validate_composite_against_state"](self.result, self.state, 19.)
        incomplete = dict(self.result)
        del incomplete["eape_gen"]
        with self.assertRaisesRegex(ValueError, "eape_gen"):
            self.namespace["validate_composite_against_state"](incomplete, self.state, 20.)

    def test_rejects_former_energy_units_for_either_generation_field(self):
        for name in ("eape_gen", "eape_gen_T2_J2"):
            with self.subTest(name=name):
                stale = deepcopy(self.result)
                stale[name] *= self.state.background["cp"] / 86400
                with self.assertRaisesRegex(ValueError, f"{name} must use heating in K/day"):
                    self.namespace["validate_composite_against_state"](stale, self.state, 20.)

    def test_fourier_amplitudes_use_the_same_members_and_avoid_phase_cancellation(self):
        paths = {exp: self.root / f"{exp}/State.h5" for exp in ("NoRad", "Rad/w")}
        for path in paths.values():
            path.parent.mkdir(parents=True)
            with h5py.File(path, "w") as state:
                state.attrs.update(complete=True, reference_length_m=self.state.reference_length_m)
                state.create_dataset("time", data=[0., 0.25, 0.5])
                state.create_dataset("ensemble_indices", data=self.state.ensemble_indices)
                state.create_dataset("k", data=self.state.k)
                state.create_dataset("q", data=[[1j, 2j, 3j], [-1j, -2j, -3j]])
                state.create_dataset("J2", data=[[2j, 4j, 6j], [-2j, -4j, -6j]])
        self.namespace.update(fourier_state_paths=paths, daily_states={exp: self.state for exp in paths})
        for variable, factor in (("q", 1), ("J2", 2)):
            states, statistics = self.namespace["load_fourier_amplitude"](variable)
            self.assertEqual(set(states), {"NoRad", "Rad/w"})
            assert_allclose(statistics["Rad/w"]["mean"], factor * np.array([1., 2., 3.]))
            assert_allclose(statistics["NoRad"]["time"], [0., 0.25, 0.5])
        with h5py.File(paths["Rad/w"], "r+") as state:
            state["ensemble_indices"][:] = [4, 1]
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            self.namespace["load_fourier_amplitude"]("q")


if __name__ == "__main__":
    unittest.main()
