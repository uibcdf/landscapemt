# What survives a window restart?

Use the [saved weights lesson](../../cookbook/saved_weights.ipynb)
to reproduce the workflow. The [periodic reference](periodic_umbrellas.md)
supplies independent samples of two angles under eight overlapping windows.

## Join before fitting

`reweighting.join_multistate_segments` accepts ordered
`MultistateSamples` parts sharing a global clock per replica, state
order and physical protocol. One record per replica can repeat at a
boundary if its source ID, generating state, evaluated energies, masks,
target energies and structure row agree. The join keeps its first copy.
`metadata["segment_sources"]` maps output columns to input part and
local column. Preserve global structure IDs and verify the actual
Hamiltonians and ensemble before joining. The protocol description alone
cannot prove compatibility.

We split the periodic sample at each window's midpoint, repeating the
boundary observation. Restoring source order after joining recovered
the original 10,800 samples. Binless WHAM from
[BUSSILab](https://github.com/bussilab/py-bussilab) and PyMBAR 4.2.0
used the same reduced bias energies and unequal window counts. The
maximum absolute weight difference was 3.33 × 10⁻¹⁴. The overlap
statistic was 0.1351. This comparison concerns a common target and fixed
temperature.

The probability of $\cos(\psi-\phi)>0$ is $1/2+0.8/\pi=0.754648$.
We obtained 0.755541. With 5, 10 and 20 blocks per window, deleting the
same block number in every window and refitting gave jackknife standard
errors 0.00408, 0.00400 and 0.00432. The minimum overlap across all
omissions was 0.1348.

Use `reweighting.mbar_jackknife` for a dimensionless observable in
independent fixed windows with a regularly sampled frame sequence per
replica. Exchange trajectories require a different resampling design.
An unsupported omission fails the analysis. Inspect all overlap values.

## Repeat the interval experiment

Download {download}`all 128 interval checks <window_coverage.csv>`.
A separate discrete circle has 32 equally spaced midpoint angles with
probability proportional to $1+0.6\cos(2\phi)+0.2\sin(\phi)$.
Four springs at ±45° and ±135° generated 160 observations per window at
300 K. Repetition length eight means 20 independent draws copied eight
times each. This is a stress test for correlated data. For each independent
set, form a two-sided 95% t interval with seven degrees of freedom from
eight jackknife blocks for the mass above zero.

| Spring (kJ/mol/rad²) | Repetition | Mean minimum overlap | Mean standard error | Intervals covering truth |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 0.613 | 0.021 | 31/32 |
| 2 | 8 | 0.607 | 0.053 | 30/32 |
| 10 | 1 | 0.079 | 0.035 | 31/32 |
| 10 | 8 | 0.072 | 0.099 | 31/32 |

All 128 sets yielded estimates. At comparable overlap, repeated
observations increased uncertainty. With 32 sets per condition the
coverage fractions provide a coarse check only. Repeat with the
relevant correlation scales and window layout before transferring
the uncertainty estimate to a molecular problem.

```bash
python -m devtools.studies.check_window_refits
python -m devtools.studies.check_window_coverage fresh.csv
```

The first command also needs `bussilab.wham` on the import path.
For a saved replica-exchange analysis, see the [NetCDF reader](saved_multistate.md).
