"""Reconstruct a selected Fourier mode in a heating-centered reference frame.

Daily averaging follows Reconstruction.py. Translation acts on the complex
coefficients before physical reconstruction and nonlinear diagnostics, so a
fractional number of wavelengths in the saved x domain needs no wrapping.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np


CENTERING = "column_heating_phase_v1"
MODAL_FIELDS = ("w1", "w2", "T1", "T2", "J1", "J2")


@dataclass
class DailyState:
    run_path: Path
    metadata_path: Path
    configuration: dict
    background: dict
    coefficients: dict[str, np.ndarray]
    x: np.ndarray
    z: np.ndarray
    time: np.ndarray
    ensemble_indices: np.ndarray
    k: float
    reference_length_m: float
    rad_scheme: str
    rad_scaling: float
    lw_weight: float
    sw_weight: float

    @property
    def x_relative(self):
        return self.x - self.x[np.argmin(np.abs(self.x))]

    def vertical_basis(self, mode, *, heating=True):
        basis = np.pi / 2 * np.sin(mode * np.pi * self.z / self.z[-1])
        if heating:
            basis *= self.background["g"] / self.background["cp"] - self.background["GammaT"]
        return basis / self.background["rho"]


def load_daily_state(run_path):
    """Read an eastward-export State.h5 and its original, saved run metadata.

    Require one selected k and a full saved time history. As in the model's
    reconstruction, average consecutive 1/dt samples and omit the partial tail.
    Legacy runs predate scheme/weight attributes and mean w feedback, LW+SW.
    Coefficients and background profiles always come from the saved run.
    """
    run_path = Path(run_path).resolve()
    with h5py.File(run_path / "State.h5", "r") as state:
        if not state.attrs.get("complete", False):
            raise ValueError(f"{run_path}: State.h5 is incomplete.")
        if "source_directory" not in state.attrs:
            raise ValueError("Use the selected-member State.h5 from Identify_Eastward.ipynb.")
        metadata_path = Path(state.attrs["source_directory"]) / "Metadata.h5"
        with h5py.File(metadata_path, "r") as metadata:
            if not metadata.attrs.get("complete", False):
                raise ValueError(f"Incomplete metadata: {metadata_path}")
            configuration = json.loads(metadata.attrs["configuration"])
            x, z, original_time, rho, tmean = (
                metadata[name][:] for name in ("x", "z", "time", "rho", "Tmean")
            )
            for name, values in (("x", x), ("z", z), ("time", original_time)):
                if (values.ndim != 1 or values.size < 2
                        or not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0)):
                    raise ValueError(f"{name} must be finite and strictly increasing.")
            if (z[0] != 0 or rho.shape != z.shape or tmean.shape != z.shape
                    or not np.all(np.isfinite(rho)) or np.any(rho <= 0)
                    or not np.all(np.isfinite(tmean)) or np.any(tmean <= 0)):
                raise ValueError("Saved height and background profiles are inconsistent.")
            background = {"rho": rho, "Tmean": tmean}
            background.update({name: float(metadata.attrs[name]) for name in ("g", "cp", "GammaT")})
            if any(not np.isfinite(background[name]) or background[name] <= 0 for name in ("g", "cp")):
                raise ValueError("Saved g and cp must be positive and finite.")
            stratification = background["g"] / background["cp"] - background["GammaT"]
            if not np.isfinite(stratification) or stratification <= 0:
                raise ValueError("Heating reconstruction requires stable saved stratification.")
            dt = float(metadata.attrs["dt"])
            if not np.isfinite(dt) or not 0 < dt <= 1:
                raise ValueError("Daily reconstruction requires dt in (0, 1] days.")
            samples = int(round(1 / dt))
            if (not np.isclose(samples * dt, 1, rtol=1e-12, atol=0)
                    or not np.allclose(np.diff(original_time), dt, rtol=1e-12, atol=1e-12)):
                raise ValueError("Saved dt must divide one day and agree with the saved times.")
            time = state["time"][:]
            if not np.array_equal(time, original_time):
                raise ValueError("Selected State.h5 and original metadata times differ.")
            selected_k = np.asarray(state["k"][()])
            if selected_k.ndim != 0 or not np.isfinite(selected_k) or selected_k == 0:
                raise ValueError("Expected one finite nonzero selected wavenumber.")
            k = float(selected_k)
            if np.count_nonzero(np.isclose(metadata["k"][:], k, rtol=1e-10, atol=0)) != 1:
                raise ValueError("Selected wavenumber does not match the saved run.")
            length = float(metadata.attrs["reference_length_m"])
            if (not np.isfinite(length) or length <= 0
                    or not np.isclose(float(state.attrs["reference_length_m"]), length)):
                raise ValueError("Selected State.h5 and metadata reference lengths differ.")
            indices = state["ensemble_indices"][:]
            if (indices.ndim != 1 or not indices.size or not np.issubdtype(indices.dtype, np.integer)
                    or np.unique(indices).size != indices.size
                    or np.any((indices < 0) | (indices >= int(metadata["nEnsemble"][()])))):
                raise ValueError("Expected nonempty, unique original ensemble indices.")
            settings = {
                name: metadata.attrs.get(name, configuration.get(name, default))
                for name, default in (("rad_scheme", "w"), ("lw_weight", 1.0), ("sw_weight", 1.0))
            }
            settings["rad_scaling"] = float(metadata.attrs["rad_scaling"])
            if settings["rad_scheme"] not in ("w", "q"):
                raise ValueError("Saved rad_scheme must be 'w' or 'q'.")
            for name in ("lw_weight", "sw_weight", "rad_scaling"):
                settings[name] = float(settings[name])
                if not np.isfinite(settings[name]):
                    raise ValueError(f"Saved {name} must be finite.")
            # Modern selected exports retain these settings. Check them when present.
            for name, value in settings.items():
                if name in state.attrs and state.attrs[name] != value:
                    raise ValueError(f"Selected State.h5 and metadata differ in {name}.")
        ndays = time.size // samples
        if ndays == 0:
            raise ValueError("No complete daily averaging interval is available.")
        coefficients = {}
        names = (*MODAL_FIELDS, "q") if settings["rad_scheme"] == "q" else MODAL_FIELDS
        for name in names:
            dataset = state[name]
            if dataset.shape != (indices.size, time.size):
                raise ValueError(f"{name}: expected selected axes (ensemble, time).")
            values = dataset[:, :ndays * samples]
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains nonfinite coefficients.")
            coefficients[name] = values.reshape(indices.size, ndays, samples).mean(axis=-1)
    return DailyState(
        run_path, metadata_path, configuration, background, coefficients, x, z,
        time[:ndays * samples].reshape(ndays, samples).mean(axis=1), indices,
        k, length, **settings,
    )


def heating_phase_rotation(state, *, amplitude_rtol=1e-12):
    """Rotate the complex column J1+J2 coefficient to its positive real maximum.

    Zero or cancelling column heating has undefined phase. Return NaN for that
    entire snapshot so every composited field uses the same valid samples.
    """
    if not np.isfinite(amplitude_rtol) or not 0 <= amplitude_rtol < 1:
        raise ValueError("amplitude_rtol must be in [0, 1).")
    terms = [state.coefficients[f"J{mode}"] * np.trapz(state.vertical_basis(mode), state.z)
             for mode in (1, 2)]
    column = (terms[0] + terms[1]) / (state.z[-1] - state.z[0])
    scale = (np.abs(terms[0]) + np.abs(terms[1])) / (state.z[-1] - state.z[0])
    valid = np.isfinite(column) & (np.abs(column) > amplitude_rtol * scale) & (np.abs(column) > 0)
    rotation = np.full(column.shape, complex(np.nan, np.nan))
    np.divide(np.conj(column), np.abs(column), out=rotation, where=valid)
    return rotation


def reconstruct_coefficient(state, coefficient, mode, *, rotation=None, heating=True):
    """Reconstruct (ensemble, day, x, z); all variables share one phase rotation."""
    if rotation is None:
        rotation = heating_phase_rotation(state)
    if coefficient.shape != rotation.shape or coefficient.shape != state.coefficients["J1"].shape:
        raise ValueError("Coefficients and rotation must share axes (ensemble, day).")
    horizontal = np.exp(1j * state.k * state.x_relative / state.reference_length_m)
    values = (coefficient[..., None] * rotation[..., None] * horizontal).real
    return np.einsum("etx,z->etxz", values, state.vertical_basis(mode, heating=heating))


def reconstruct_centered_fields(state):
    rotation = heating_phase_rotation(state)
    return {name: reconstruct_coefficient(state, state.coefficients[name], int(name[-1]),
                                         rotation=rotation, heating=not name.startswith("w"))
            for name in MODAL_FIELDS}


def radiation_coefficients(state):
    """Return weighted modal LW/SW heating using only saved regression settings."""
    params = state.configuration["parameters"]["Radiation"]
    result = {}
    for band, weight in (("LW", state.lw_weight), ("SW", state.sw_weight)):
        for mode in (1, 2):
            if state.rad_scaling == 0 or weight == 0:
                coefficient = np.zeros_like(state.coefficients["J1"])
            elif state.rad_scheme == "w":
                coefficient = (params[f"alpha{mode}1_{band}"] * state.coefficients["w1"]
                               + params[f"alpha{mode}2_{band}"] * state.coefficients["w2"])
            else:
                coefficient = params[f"beta{mode}_{band}"] * state.coefficients["q"]
            result[f"{band}{mode}"] = state.rad_scaling * weight * coefficient
    return result


def save_radiation_profiles(state, output_file):
    """Write centered K/day profiles one day at a time, then replace the output."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(output_file.suffix + ".tmp")
    rotation = heating_phase_rotation(state)
    horizontal = np.exp(1j * state.k * state.x_relative / state.reference_length_m)
    with h5py.File(temporary, "w") as file:
        file.attrs.update(complete=False, centering=CENTERING,
                          source_directory=str(state.run_path), metadata_path=str(state.metadata_path),
                          configuration=json.dumps(state.configuration), rad_scheme=state.rad_scheme,
                          rad_scaling=state.rad_scaling, lw_weight=state.lw_weight,
                          sw_weight=state.sw_weight, reference_length_m=state.reference_length_m,
                          axis_order="ensemble, time, x, z")
        for name, values in (("x", state.x), ("z", state.z), ("time", state.time),
                             ("ensemble_indices", state.ensemble_indices), ("k", state.k),
                             ("phase_rotation", rotation)):
            dataset = file.create_dataset(name, data=values)
            if name in ("x", "z", "time"):
                dataset.attrs["units"] = "day" if name == "time" else "m"
        for name, coefficients in radiation_coefficients(state).items():
            dataset = file.create_dataset(
                name, shape=(*coefficients.shape, state.x.size, state.z.size), dtype=float,
                chunks=(min(16, coefficients.shape[0]), 1, min(64, state.x.size), state.z.size),
                compression="gzip", compression_opts=1, shuffle=True,
            )
            dataset.attrs.update(units="K/day", axis_order="ensemble, time, x, z")
            vertical = state.vertical_basis(int(name[-1]))
            for day in range(state.time.size):
                values = (coefficients[:, day, None] * rotation[:, day, None] * horizontal).real
                dataset[:, day] = np.einsum("ex,z->exz", values, vertical)
        file.attrs["complete"] = True
    temporary.replace(output_file)
    return output_file


def validate_radiation_profiles(file, state):
    """Reject old, uncentered, or differently selected radiation profiles."""
    if not file.attrs.get("complete", False) or file.attrs.get("centering") != CENTERING:
        raise ValueError("Rerun CalcRadiation.ipynb: complete phase-centered radiation profiles are required.")
    if Path(file.attrs["source_directory"]).resolve() != state.run_path:
        raise ValueError("Radiation profiles belong to a different selected run.")
    if json.loads(file.attrs["configuration"]) != state.configuration:
        raise ValueError("Radiation profiles use a different saved configuration.")
    for name in ("rad_scheme", "rad_scaling", "lw_weight", "sw_weight", "reference_length_m"):
        if file.attrs.get(name) != getattr(state, name):
            raise ValueError(f"Radiation profiles differ in {name}.")
    for name, expected in (("x", state.x), ("z", state.z), ("time", state.time),
                           ("ensemble_indices", state.ensemble_indices), ("k", state.k)):
        if not np.array_equal(file[name][()], expected):
            raise ValueError(f"Radiation profiles differ in {name}.")
    if not np.allclose(file["phase_rotation"][:], heating_phase_rotation(state),
                       rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError("Radiation profiles use a different heating-phase alignment.")
    shape = (*state.coefficients["J1"].shape, state.x.size, state.z.size)
    for name in ("LW1", "LW2", "SW1", "SW2"):
        if (file[name].shape != shape
                or file[name].attrs.get("axis_order") != "ensemble, time, x, z"
                or file[name].attrs.get("units") != "K/day"):
            raise ValueError(f"{name}: radiation profile dimensions differ.")
