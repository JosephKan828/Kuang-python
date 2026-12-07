# Two-way composites and radiation

`Composite.ipynb` and `CalcRadiation.ipynb` share the reconstruction functions in
`src/SimulationAnalysis/Composite.py`. They read the selected-member `State.h5`
exported by `Identify_Eastward.ipynb` and its original `Metadata.h5`. The original
simulation files and selected exports are not changed.

## Run the analysis

1. Export the intended runs with `Identify_Eastward.ipynb`.
2. In `Composite.ipynb`, set `EXPS` and `FILES` to those selected exports. The
   existing configured run IDs are retained; select the regenerated IDs explicitly.
3. For each radiation experiment, set `experiment` and `data_path` in
   `CalcRadiation.ipynb` to match the composite configuration, then run all cells.
   Labels such as `Rad/w` and `Rad/q_0_1` are supported. The saved run controls the
   radiation scheme, strength, LW/SW weights, coefficients, grid, and density.
4. Run `Composite.ipynb` from the first cell through the output cell.
5. Reload the resulting NPZ archives in `Exp_Compare.ipynb`. Its existing `NoRad`
   and `Rad` comparison configuration is retained; comparing other labels also
   requires updating that notebook's experiment choices and input paths.

Old radiation profiles must be regenerated: the composite loader rejects files
without the matching phase-centering and selection metadata. Radiation writing
uses a temporary file and replaces the prior output after completion. Composite
NPZ field names and units remain unchanged. Old embedded outputs in the two
modified notebooks have been cleared because they show the previous method.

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
