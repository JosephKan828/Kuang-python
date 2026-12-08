"""Scientific regression checks for phase translation and saved-run radiation."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from API import Domain, ModelConfig, run_simulation
from SimulationAnalysis.Composite import (
    CENTERING, heating_phase_rotation, load_daily_state, radiation_coefficients,
    reconstruct_centered_fields, reconstruct_coefficient, save_radiation_profiles,
    validate_radiation_profiles,
)


def notebook_cells(*indices):
    notebook = json.loads((ROOT / "v0.1.0_Analysis/two_way/Composite.ipynb").read_text())
    namespace = {"np": np, "CENTERING": CENTERING}
    for index in indices:
        exec(compile("".join(notebook["cells"][index]["source"]),
                     f"Composite.ipynb cell {index}", "exec"), namespace)
    return namespace


class CompositeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        domain = Domain()
        domain.Tmax, domain.dt, domain.Ens = 2.0, 0.25, 3
        domain.dx, domain.dz = domain.Xmax / 100, 3500
        domain.nondim_k = [7.5]
        self.original = self.root / "original"
        run_simulation(ModelConfig(domain=domain, seed=17, rad_scheme="q",
                                   rad_scaling=0.1, lw_weight=0.35, sw_weight=1.2), self.original)
        self.selected = self.root / "selected"
        self.selected.mkdir()
        with h5py.File(self.original / "Metadata.h5") as metadata, \
                h5py.File(self.original / "State.h5") as source, \
                h5py.File(self.selected / "State.h5", "w") as selected:
            selected.attrs.update(dict(source.attrs))
            selected.attrs.update(source_directory=str(self.original),
                                  reference_length_m=metadata.attrs["reference_length_m"])
            selected.create_dataset("time", data=metadata["time"][:])
            selected.create_dataset("k", data=metadata["k"][0])
            selected.create_dataset("ensemble_indices", data=[2, 0])
            for name in source:
                selected.create_dataset(name, data=source[name][:, :, 0][[2, 0]])
        self.state = load_daily_state(self.selected)

    def test_daily_means_members_and_partial_tail_match_reconstruction(self):
        assert_array_equal(self.state.ensemble_indices, [2, 0])
        assert_array_equal(self.state.time, [0.375, 1.375])
        with h5py.File(self.original / "State.h5") as original:
            for name in self.state.coefficients:
                expected = original[name][:, :8, 0][[2, 0]].reshape(2, 2, 4).mean(axis=-1)
                assert_array_equal(self.state.coefficients[name], expected)
        self.assertEqual(self.state.rad_scheme, "q")
        self.assertEqual(self.state.rad_scaling, 0.1)

    def test_fractional_wavelength_translation_is_exact_and_preserves_modal_phase(self):
        phase = np.array([[0.27, 2.1], [-1.7, 0.8]])
        amplitude = np.array([[1.0, 2.0], [3.0, 4.0]])
        base = amplitude * np.exp(1j * phase)
        coefficients = {name: base.copy() for name in self.state.coefficients}
        coefficients["J2"] = np.zeros_like(base)
        coefficients["T1"] = 0.5j * base
        state = replace(self.state, coefficients=coefficients)
        rotation = heating_phase_rotation(state)
        assert_allclose(rotation, np.exp(-1j * phase), atol=1e-15)
        fields = reconstruct_centered_fields(state)
        angle = state.k * state.x_relative / state.reference_length_m
        expected_j = amplitude[..., None, None] * np.cos(angle)[None, None, :, None]
        expected_j = expected_j * state.vertical_basis(1)
        assert_allclose(fields["J1"], expected_j, atol=2e-17)
        expected_t = -0.5 * amplitude[..., None, None] * np.sin(angle)[None, None, :, None]
        expected_t = expected_t * state.vertical_basis(1)
        assert_allclose(fields["T1"], expected_t, atol=2e-17)
        center = np.argmin(np.abs(state.x))
        column = np.trapz(fields["J1"], state.z, axis=-1)
        assert_allclose(column[:, :, center], column.max(axis=-1), atol=1e-15)
        # Analytic extension includes 7.5 wavelengths: the two endpoints have
        # opposite signs, and neither is replaced by a wrapped domain edge.
        cycles = state.k * np.ptp(state.x) / (2 * np.pi * state.reference_length_m)
        self.assertAlmostEqual(cycles, 7.5)
        assert_allclose(fields["T1"][:, :, 0], -fields["T1"][:, :, -1], atol=1e-15)

    def test_quadratic_product_is_formed_before_composite_averaging(self):
        base = np.array([[1.0, 2.0], [3.0, 4.0]]) * np.exp(0.7j)
        coefficients = {name: base.copy() for name in self.state.coefficients}
        coefficients["J2"] = np.zeros_like(base)
        coefficients["T1"] = 2 * base
        state = replace(self.state, coefficients=coefficients)
        fields = reconstruct_centered_fields(state)
        fields["conv_gen"] = fields["J1"] * fields["T1"]
        namespace = notebook_cells(6, 11)
        result = namespace["composite_experiment"](
            "test", fields,
            {"x": state.x, "z": state.z, "t": state.time, "centering": CENTERING,
             "phase_rotation": heating_phase_rotation(state)}, skip_days=0,
        )
        angle = state.k * state.x_relative / state.reference_length_m
        expected = 2 * np.mean(np.abs(base) ** 2) * np.cos(angle)[:, None] ** 2
        expected = expected * state.vertical_basis(1) ** 2
        assert_allclose(result["fields"]["conv_gen"], expected, atol=1e-17)
        self.assertFalse(np.allclose(result["fields"]["conv_gen"],
                                     result["fields"]["J1"] * result["fields"]["T1"], atol=1e-12))

    def test_undefined_heating_phase_excludes_the_whole_snapshot(self):
        coefficients = {name: value.copy() for name, value in self.state.coefficients.items()}
        coefficients["J1"][0, 0] = coefficients["J2"][0, 0] = 0
        state = replace(self.state, coefficients=coefficients)
        rotation = heating_phase_rotation(state)
        self.assertFalse(np.isfinite(rotation[0, 0]))
        fields = reconstruct_centered_fields(state)
        for field in fields.values():
            self.assertTrue(np.all(np.isnan(field[0, 0])))
        namespace = notebook_cells(6, 11)
        coordinates = {"x": state.x, "z": state.z, "t": state.time,
                       "centering": CENTERING, "phase_rotation": rotation}
        result = namespace["composite_experiment"]("test", fields, coordinates, skip_days=0)
        self.assertEqual(result["valid_samples"], 3)
        assert_allclose(result["fields"]["J1"], np.nanmean(fields["J1"], axis=(0, 1)))
        coordinates["phase_rotation"] = np.full(rotation.shape, np.nan)
        with self.assertRaisesRegex(ValueError, "defined heating phase"):
            namespace["composite_experiment"]("test", fields, coordinates, skip_days=0)
        with self.assertRaisesRegex(ValueError, "phase-centered"):
            namespace["composite_experiment"]("test", fields,
                                                {k: v for k, v in coordinates.items() if k != "centering"})

    def test_radiation_uses_saved_coefficients_for_both_schemes_and_all_weights(self):
        configuration = deepcopy(self.state.configuration)
        params = configuration["parameters"]["Radiation"]
        # Deliberately disagree with today's defaults to expose accidental imports.
        params.update(alpha11_LW=7.125, alpha12_LW=-3.25, beta2_SW=-8.75)
        for scheme in ("w", "q"):
            for lw, sw, scaling in ((0.35, 1.2, 0.1), (1, 0, 0.5), (0, 1, 1), (1, 1, 0)):
                with self.subTest(scheme=scheme, lw=lw, sw=sw, scaling=scaling):
                    state = replace(self.state, configuration=configuration, rad_scheme=scheme,
                                    rad_scaling=scaling, lw_weight=lw, sw_weight=sw)
                    result = radiation_coefficients(state)
                    for band, weight in (("LW", lw), ("SW", sw)):
                        for mode in (1, 2):
                            if scheme == "w":
                                expected = (params[f"alpha{mode}1_{band}"] * state.coefficients["w1"]
                                            + params[f"alpha{mode}2_{band}"] * state.coefficients["w2"])
                            else:
                                expected = params[f"beta{mode}_{band}"] * state.coefficients["q"]
                            assert_allclose(result[f"{band}{mode}"], scaling * weight * expected)

    def test_legacy_w_metadata_uses_saved_coefficients_and_historical_weights(self):
        with h5py.File(self.original / "Metadata.h5", "r+") as metadata, \
                h5py.File(self.selected / "State.h5", "r+") as selected:
            configuration = json.loads(metadata.attrs["configuration"])
            for name in ("rad_scheme", "lw_weight", "sw_weight"):
                del metadata.attrs[name]
                del selected.attrs[name]
                del configuration[name]
            for name in list(configuration["parameters"]["Radiation"]):
                if name.startswith("beta"):
                    del configuration["parameters"]["Radiation"][name]
            configuration["parameters"]["Radiation"]["alpha11_LW"] = 7.125
            metadata.attrs["configuration"] = json.dumps(configuration)
        state = load_daily_state(self.selected)
        self.assertEqual((state.rad_scheme, state.lw_weight, state.sw_weight), ("w", 1, 1))
        self.assertEqual(state.configuration["parameters"]["Radiation"]["alpha11_LW"], 7.125)
        self.assertNotIn("q", state.coefficients)
        self.assertTrue(np.all(np.isfinite(radiation_coefficients(state)["LW1"])))

    def test_saved_background_controls_vertical_reconstruction(self):
        background = dict(self.state.background, rho=2 * self.state.background["rho"],
                          GammaT=self.state.background["GammaT"] - 0.001)
        state = replace(self.state, background=background)
        expected = np.pi / 2 * np.sin(np.pi * state.z / state.z[-1])
        expected *= (background["g"] / background["cp"] - background["GammaT"]) / background["rho"]
        assert_allclose(state.vertical_basis(1), expected)
        self.assertFalse(np.allclose(state.vertical_basis(1), self.state.vertical_basis(1)))

    def test_radiation_profiles_share_centering_units_and_member_identity(self):
        output = self.root / "Radiation/Rad/q_test.h5"
        save_radiation_profiles(self.state, output)
        with h5py.File(output) as file:
            validate_radiation_profiles(file, self.state)
            self.assertEqual(file.attrs["centering"], CENTERING)
            self.assertEqual(file.attrs["rad_scaling"], 0.1)
            assert_array_equal(file["ensemble_indices"][:], [2, 0])
            for name, coefficient in radiation_coefficients(self.state).items():
                self.assertEqual(file[name].attrs["units"], "K/day")
                assert_allclose(file[name][:], reconstruct_coefficient(self.state, coefficient, int(name[-1])))
        self.assertFalse(output.with_suffix(".h5.tmp").exists())
        with h5py.File(output, "r+") as file:
            file["ensemble_indices"][:] = [0, 2]
        with h5py.File(output) as file, self.assertRaisesRegex(ValueError, "ensemble_indices"):
            validate_radiation_profiles(file, self.state)
        with h5py.File(output, "r+") as file:
            del file.attrs["centering"]
        with h5py.File(output) as file, self.assertRaisesRegex(ValueError, "Rerun CalcRadiation"):
            validate_radiation_profiles(file, self.state)

    def test_invalid_saved_settings_and_multimode_input_are_rejected(self):
        with h5py.File(self.selected / "State.h5", "r+") as selected:
            selected.attrs["rad_scaling"] = 1.0
        with self.assertRaisesRegex(ValueError, "rad_scaling"):
            load_daily_state(self.selected)
        with h5py.File(self.selected / "State.h5", "r+") as selected:
            selected.attrs["rad_scaling"] = 0.1
            del selected["k"]
            selected.create_dataset("k", data=[1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "selected wavenumber"):
            load_daily_state(self.selected)

    def test_failed_radiation_write_preserves_the_previous_output(self):
        output = self.root / "radiation.h5"
        save_radiation_profiles(self.state, output)
        previous = output.read_bytes()
        configuration = deepcopy(self.state.configuration)
        del configuration["parameters"]["Radiation"]["beta1_LW"]
        with self.assertRaises(KeyError):
            save_radiation_profiles(replace(self.state, configuration=configuration), output)
        self.assertEqual(output.read_bytes(), previous)
        with h5py.File(output) as file:
            validate_radiation_profiles(file, self.state)

    def test_notebook_diagnostics_use_centered_radiation_and_preserve_npz_fields(self):
        # Execute the notebook's loading, background, N2, generation and composite
        # cells together. No old GalerkinState.h5 or FourierState.h5 is available.
        notebook = json.loads((ROOT / "v0.1.0_Analysis/two_way/Composite.ipynb").read_text())
        namespace = {
            "np": np, "h5py": h5py, "Path": Path, "CENTERING": CENTERING,
            "load_daily_state": load_daily_state,
            "reconstruct_centered_fields": reconstruct_centered_fields,
            "heating_phase_rotation": heating_phase_rotation,
            "radiation_coefficients": radiation_coefficients,
            "reconstruct_coefficient": reconstruct_coefficient,
            "validate_radiation_profiles": validate_radiation_profiles,
            "active_exps": ["Rad/q_test"], "radiation_exps": ["Rad/q_test"],
            "run_paths": {"Rad/q_test": self.selected},
            "radiation_path": self.root / "Radiation", "skip_days": 0,
        }
        output = self.root / "Radiation/Rad/q_test" / f"{self.selected.name}_Radiation.h5"
        # Identify_Eastward exports states without a separate radiation cache.
        for index in (6, 9, 11, 13, 15, 18, 20, 22, 24):
            exec(compile("".join(notebook["cells"][index]["source"]),
                         f"Composite.ipynb cell {index}", "exec"), namespace)
        self.assertFalse(output.exists())
        result = namespace["composite_results"]["Rad/q_test"]
        self.assertEqual(result["valid_samples"], 4)
        for name in ("J", "T", "w", "N2", "N2_anom", "eape_gen", "eape_gen_T2_J2", "LW", "SW"):
            self.assertEqual(result["fields"][name].shape, (self.state.x.size, self.state.z.size))
            self.assertTrue(np.all(np.isfinite(result["fields"][name])))
        # APE generation retains K/day heating and the prescribed dry stability.
        # The expected value uses the member/day product, including cross modes.
        centered = namespace["data"]["Rad/q_test"]
        background = self.state.background
        stability = 1 - background["cp"] * background["GammaT"] / background["g"]
        for diagnostic, t, j in (
            ("eape_gen", centered["T1"] + centered["T2"], centered["J1"] + centered["J2"]),
            ("eape_gen_T2_J2", centered["T2"], centered["J2"]),
        ):
            expected = (t * j).mean(axis=(0, 1)) / (stability * background["Tmean"])
            self.assertGreater(np.max(np.abs(expected)), 0)
            assert_allclose(result["fields"][diagnostic], expected, rtol=1e-12, atol=0)
        # A cache generated later must produce the same radiation and composites.
        radiation = {name: namespace["data"]["Rad/q_test"][name].copy()
                     for name in ("LW1", "LW2", "SW1", "SW2")}
        save_radiation_profiles(self.state, output)
        for index in (15, 24):
            exec(compile("".join(notebook["cells"][index]["source"]),
                         f"Composite.ipynb cell {index}", "exec"), namespace)
        for name, expected in radiation.items():
            assert_allclose(namespace["data"]["Rad/q_test"][name], expected)
        for name, expected in result["fields"].items():
            assert_allclose(namespace["composite_results"]["Rad/q_test"]["fields"][name], expected)
        # Only the output destination is changed when executing the save cell.
        save_code = "".join(notebook["cells"][30]["source"]).replace(
            '/home/b11209013/Kuang-python/v0.1.0_Analysis/output/v0.1.0', str(self.root / "composites"),
        )
        exec(compile(save_code, "Composite.ipynb output cell", "exec"), namespace)
        with np.load(self.root / "composites/Rad/q_test.npz", allow_pickle=False) as archive:
            for name in ("J", "T", "eape_gen", "LW", "SW", "x", "z", "time", "x_relative"):
                self.assertIn(name, archive.files)


if __name__ == "__main__":
    unittest.main()
