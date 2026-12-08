# Two-way composites and radiation

`Composite.ipynb` and `CalcRadiation.ipynb` share the reconstruction functions in
`src/SimulationAnalysis/Composite.py`. They read the selected-member `State.h5`
exported by `Identify_Eastward.ipynb` and its original `Metadata.h5`. The original
simulation files and selected exports are not changed.

## Run the analysis

1. Export the intended runs with `Identify_Eastward.ipynb`.
2. In `Composite.ipynb`, set `EXPS` and `FILES` to those selected exports. The
   current defaults match `Identify_Eastward.ipynb`: `NoRad` run
   `2026-12-07-09-28-23-005657222-178492` and `Rad/w` run
   `2026-12-07-10-27-31-480694295-3101609`.
3. Run `Composite.ipynb` from the first cell through the output cell. It reads
   the selected `State.h5` exports and reconstructs both the modal fields and
   radiation using the saved run settings. The
   current archives are `output/v0.1.0/NoRad.npz` and
   `output/v0.1.0/Rad/w.npz`; experiment subdirectories are preserved.
4. Run `Exp_Compare.ipynb` to compare `NoRad` with `Rad/w` from the same December 7
   runs. Its first configuration cell lists the run IDs and `skip_days`; keep
   these synchronized with Composite when changing experiments. It loads only
   `NoRad.npz` and `Rad/w.npz`, validates their grids, retained times and centered
   column heating against the selected states, and uses those same State files
   for both Fourier amplitude plots. Figure and CSV names use `NoRad_Rad_w` to
   distinguish these comparisons from older `NoRad_Rad` exports.

`Identify_Eastward.ipynb` exports `State.h5`, `FourierState.h5`, and
`GalerkinState.h5` for each selected run. A separate radiation-profile file is
optional. To cache radiation profiles, set `experiment` and `data_path` in
`CalcRadiation.ipynb` to match the composite configuration, then run all cells.
Its defaults match the current `Rad/w` run. The saved run controls the radiation
scheme, strength, LW/SW weights, coefficients, grid, and density. Profiles are
saved as `Radiation/<experiment>/<run_id>_Radiation.h5`, preserving the full
experiment path, including `Rad/w`.

Existing cached profiles are validated before loading; files without matching
phase-centering and selection metadata must be regenerated. When no cache is
present, `Composite.ipynb` calculates radiation directly from the selected states.
Radiation cache writing uses a temporary file and replaces the prior output after
completion. Composite NPZ field names are preserved. The EAPE generation fields
now retain the original heating units, K/day; regenerate older W/kg archives
before comparing them. The comparison notebook validates this scaling.

## EAPE generation units

`eape_gen` is `Gamma_d / (Gamma_d - GammaT) * T_prime * J_prime / Tmean`,
where `Gamma_d = g / cp`, `T_prime = T1 + T2` is in K, and
`J_prime = J1 + J2` is the original convective-heating tendency in K/day.
`eape_gen_T2_J2` uses only `T2 * J2` with the same normalization. Both diagnostics
are in K/day and express EAPE generation normalized by heat capacity. They
include convective heating only. Multiplying by `cp / 86400` converts them to
W/kg. The unnormalized `conv_gen` products remain in K²/day.

## Centering convention

Daily coefficients are means of consecutive `1/dt` saved samples, matching the
model reconstruction; an incomplete final group is omitted. Let `H` be the
complex column-mean convective-heating coefficient, including the saved vertical
bases, stratification, and density. Every coefficient in a member/day snapshot
is multiplied by `conj(H) / abs(H)`. Reconstructing on relative x puts the heating
maximum at zero without wrapping the horizontal domain or rounding to a grid
point. This also works for the selected 7.5 wavelengths across the domain.

Reconstruct all variables using this common rotation before calculating nonlinear
diagnostics. Calculate `J × T`, EAPE generation, and N² per centered snapshot,
then average members and retained days. The N² anomaly reference is the member's
mean over all saved days and x points in this centered frame. Snapshots with zero
or numerically cancelling column heating have undefined phase and are excluded
from all fields; the relative cancellation tolerance is `1e-12`.

Radiation uses saved alpha coefficients and w1/w2 for the `w` scheme, or saved
beta coefficients and q for the `q` scheme. The saved overall scaling and the
appropriate LW/SW weight multiply each contribution. Moisture is read from
`State.h5` and does not require a reconstructed q dataset. Each heating mode is
converted to K/day using the original run's vertical basis. Historical runs
without scheme/weight attributes retain the historical `w`, LW=1, SW=1 convention;
their saved coefficients are still required.

Focused regression checks:

```bash
python -m unittest discover -s tests -p test_composite.py -v
```
