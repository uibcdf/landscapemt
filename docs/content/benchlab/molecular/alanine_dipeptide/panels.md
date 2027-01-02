# When independent alanine panels agree

**The answer depends on the partition.** At 100 ps the distance between
the panels was 0.001 using the signs of φ and ψ. Changing to 30° cells
gave 0.140. Neither panel visited positive φ.

Run the [sampling lesson](../../../cookbook/sampling_support.ipynb)
with {download}`panels.npz <panels.npz>`. The file contains all 4,000
sets of 22 Cartesian positions in nm, the quartet indices, angles,
initial ψ choices, step numbers, seeds, temperature and timestep.
The [matched reference](matched_reference.ipynb) checks another calculation
on the same observations. Here we compare independent realizations.

## Experiment

MolSysMT supplied capped alanine dipeptide and identified the two
backbone quartets. Before minimization we set φ to −75° and drew ψ
from −45° and 135° with equal probability using NumPy seed 725. OpenMM
8.6.1 Reference used ff14SB in vacuum without a cutoff, hydrogen bond
length constraints and a Langevin middle integrator at 300 K, friction
1 ps⁻¹, timestep 2 fs. For path `i` starting at zero the integrator
seed was `720101 + 10*i` and the velocity seed was one higher.
After 20 ps of relaxation we recorded a frame every 0.2 ps for 100 ps.
The first and last four runs formed separate panels. MDTraj and
MolSysMT agreed to within 8.2 × 10⁻⁷ rad after circular wrapping.

We compared the probabilities on the same partition with
$D=\frac12\sum_i |p_i-q_i|$. The 95% percentile intervals use
2,000 independent whole-run resamples of **each** panel. Their
precision is limited by the four runs in each panel.

| Time per run | Four quadrants, D | 95% interval | 12 × 12 grid, D | 95% interval | Occupied grid cells A / B |
| --- | ---: | --- | ---: | --- | --- |
| 20 ps | 0.010 | 0–0.0375 | 0.2825 | 0.1575–0.5375 | 24 / 29 |
| 50 ps | 0.004 | 0–0.0160 | 0.1930 | 0.0780–0.4202 | 30 / 30 |
| 100 ps | 0.001 | 0.0005–0.0170 | 0.1400 | 0.0485–0.3840 | 33 / 30 |

The planned upper limit of 0.10 was met for the four quadrants. The
finer partition is a follow-up sensitivity check. At the largest budget
the populations of the negative φ, negative ψ quadrant were 0.025 and
0.026. Relative to the negative φ, positive ψ quadrant the corresponding
free energies were 9.14 and 9.04 kJ/mol. These are finite-run estimates.
An independent initialization protocol or longer reference would help
test the missing support.

## Which diagnostics apply?

Use `diagnostics.sampling_quality` on a `basin_populations` result.
Supply `target_masses` as a complete probability mapping for an exact
law, another independent result for an estimated law, or omit it.
Check coordinate definitions and conditions before comparing results.
The last column (`None`) always represents unassigned mass. An exact
target defaults to zero there. The signed error is estimate minus
target. A missing target leaves that error and the absolute distance
undefined.

For the known A/B law (0.75, 0.25) consider four 16-frame runs.
Each letter denotes an entire trapped run.

| Starts | Distance to target | Largest pairwise run distance | Unvisited |
| --- | ---: | ---: | --- |
| AAAA | 0.25 | 0 | B |
| BBBB | 0.75 | 0 | A |
| AAAB | 0 | 1 | None |

Every row has 64 equally weighted observations and zero changes. The
weight effective count measures concentration. The temporal estimate
uses unweighted membership indicators within each regular segment and
truncates the correlation sum at the first nonpositive lag. A constant
indicator gives an undefined temporal count. These diagnostics describe
different sources of uncertainty. Use `discard` for sensitivity to a
transient, `basin_convergence` for prefixes and blocks, and `ordered=False`
for an unordered ensemble. Only declare `independent_runs=True` for
independent, exchangeable segments. Splitting a trajectory into blocks
cannot establish independence.

Keep exclusions separate, as in the [pocket example](../pocket_observations.md).
If a third declared basin of known probability 0.25 is entirely missed,
its error is −0.25 even when all observations have a valid assignment.

From a checkout, reproduce both comparisons with the command below.
Adding `--generate` with a fresh output path also generates the paths.

```bash
python -m devtools.studies.check_alanine_panels docs/content/benchlab/molecular/alanine_dipeptide/panels.npz
```
