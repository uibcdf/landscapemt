# Uncertainty after replica exchanges

A walker may change thermodynamic state. Define blocks on the common
iteration clock. Omit a whole interval across every walker, repeat the
PyMBAR fit and evaluate the same target observable. See the
[exchange lesson](../../cookbook/exchange_intervals.ipynb).

`reweighting.exchange_jackknife` expects one permutation of sampled
states per iteration. Give it equilibrated `MultistateSamples` and the
actual `stride` in iteration numbers. Each interval must contain the
same number of saved iterations. When joining restarts, first verify
global IDs with `join_multistate_segments`. Preserve all unsampled
target rows. Check overlap in every fit. The jackknife standard error
is the population standard deviation of the omission estimates times
the square root of the number of blocks minus one.

## Known target

Download {download}`exchange_blocks.csv`. Each pair of harmonic states
has unit variance and centers −0.75 and +0.75. Start in stationarity,
perform a Gaussian update with persistence ρ followed by a Metropolis
exchange and save 256 iterations. Target the mean of the centered unit
Gaussian. Its exact value is zero. Use a two-sided Student interval
with one fewer degree of freedom than blocks.

| ρ | Saved iterations per block | Mean standard error | Intervals covering zero |
| ---: | ---: | ---: | ---: |
| 0 | 64 | 0.0485 | 31/32 |
| 0 | 16 | 0.0465 | 29/32 |
| 0.95 | 64 | 0.2012 | 30/32 |
| 0.95 | 16 | 0.1442 | 24/32 |

The two block counts reuse each run. There are 64 independent runs.
Short blocks underestimate uncertainty in the persistent example.
This small check cannot establish calibration in molecular campaigns.

## Molecular indexing check

The OpenMMTools check uses two replicas at 300 and 340 K and a 320 K
target. One fresh run had nine exchanges and 18 saved structures. After
removing the two launches we omitted two checkpoint iterations at a
time (every third iteration saved). For cos(φ), all four omissions
matched separate fits. The mean was −0.87735 and the standard error
0.02974. The maximum independent reduced energy error was 4.86 × 10⁻⁵.
This short run checks indexing only. OpenMM chooses fresh seeds, so
the trajectories and estimates can vary.

```bash
python -m devtools.studies.check_exchange_blocks new_results.csv
python -m devtools.studies.check_exchange_frames
```

The molecular test additionally needs OpenMMTools, OpenMM, MDTraj and
MolSysMT. See [reading multistate data](saved_multistate.md).
