# When does a bias update take effect?

The [worked notebook](../../cookbook/bias_updates.ipynb) checks work,
deposition order and restart behavior with the public bias API.

## Pulling at fixed configuration

For each change of a harmonic center `bias.pulling_work` uses
$V(x_i,c_{i+1})-V(x_i,c_i)$ before the next propagation. We compared
every change with OpenMM Reference by switching the parameter at fixed
coordinates. The largest difference was 5.6 × 10⁻¹⁷ kJ/mol. A stationary
center gives zero work. Moving the time series of the cumulative work
by one observation invalidates the alignment check.

For [Hummer–Szabo reconstruction](https://doi.org/10.1073/pnas.071034098)
we drew 1,024 independent starts from the exact restrained distribution
at 300 K. The underlying and moving springs had stiffnesses of 30 and
50 kJ/mol/nm². The center moved from −0.45 to +0.45 nm. Each update
was followed by an exact Ornstein–Uhlenbeck transition retaining 75%
of the displacement from the current mean.

`bias.pulling_profile` normalizes exponential work weights separately at
each time, combines those histograms and divides by the sum of the
Boltzmann biases at the bin center divided by mean exponential work at
each time. We used 80 uniform bins over ±1.6 nm, 100 whole-pull bootstrap
draws, and the integrated unrestrained normal law as reference.

| Updates | Final weight effective count | Total variation | Mass of the first bin above zero | 95% interval |
| ---: | ---: | ---: | ---: | --- |
| 8 | 1.92 | 0.4454 | 0.0272 | 0.0117–0.0577 |
| 32 | 126.55 | 0.0334 | 0.0551 | 0.0510–0.0594 |
| 128 | 586.52 | 0.0109 | 0.0541 | 0.0526–0.0561 |

The fastest schedule concentrates weight on a few rare pulls. Resampling
can only represent pulls that actually occurred. Repeat with finer bins
and a suitable equilibrium initialization before interpreting a profile.

## Depositing a hill

At 300 K and bias factor 6, `bias.well_tempered_history` multiplies the
initial height by $\exp[-V_{\rm before}/(5RT)]$. Two deposits at the same
coordinate with first height $RT$ therefore have ratio 0.818731.
We evaluated all steps, including launch at zero, applied the first
deposit at step 3 and repeated it every three steps. The function
returns generalized force and bias before the update, the energy after
it and the actual applied heights. The optional history requires the
shared boundary exactly once in the continuation input. Replays before,
at and after deposition recovered the uninterrupted series.

For the engine test we supplied 13 two-particle configurations 0.001 ps
apart with separation $0.3+0.04\sin(i)$ nm. The nominal hill was
0.4 kJ/mol with width 0.05 nm. GROMACS double precision evaluated
the saved configurations using PLUMED 2.10.3. We selected the ungridded
[stretched Gaussian](https://github.com/plumed/plumed2/blob/v2.10.3/src/tools/Tools.h)
with half squared distance cutoff 6.25 and multiplied the
[reported HILLS heights](https://www.plumed.org/doc-v2.10/user-doc/html/_m_e_t_a_d.html)
by 5/6 before comparison. OpenMM 8.6.1 Reference used an independent
custom bond expression with those prescribed updates.

| Check | Maximum absolute discrepancy |
| --- | ---: |
| GROMACS with PLUMED, applied heights | 1.81 × 10⁻⁹ kJ/mol |
| PLUMED bias before deposition | 1.73 × 10⁻⁹ kJ/mol |
| GROMACS atomic forces | 2.33 × 10⁻⁸ kJ/mol/nm |
| OpenMM before and after deposition | 2.23 × 10⁻¹⁶ kJ/mol |
| OpenMM atomic forces | 5.33 × 10⁻¹⁵ kJ/mol/nm |

## Restarting a running engine

A second test ran 12 actual steps with two particles initially at
(0.8, 0.8, 0.8) and (1.1, 0.8, 0.8) nm, generated velocities at 300 K
and seed 42. We stopped GROMACS after step 5, 6 or 7 and resumed each
case with `-cpi state.cpt -append`. The coordinate and force tables
matched the uninterrupted calculation. The four hills were identical.

Each restart added one repeated boundary time to `COLVAR`. At steps
5 and 7 the bias was unchanged. At step 6 the first row held the
pre-deposition bias and the second held the updated value. Their
difference was the applied hill. Verify both records against the
event sequence before using the first for a pre-deposition observable.
Keeping the last row would shift the observable in this experiment.
The measured change at step 6 was 0.38737459 kJ/mol.

A negative control placed the first point at the periodic box edge.
The nonperiodic distance then jumped when the restart changed the
periodic image. Check the coordinate convention and boundary value
before joining trajectories. This compact experiment leaves periodic
torsions, grid interpolation, multiple walkers and time-dependent
normalization for molecular reweighting open.

An independent reduced-unit double-well check ran three PLUMED paths
of 20,000 steps with seeds 42, 43 and 44. Including the time-dependent
offset with the correct clock reproduced the stored histograms to
within 5 × 10⁻¹⁵ per bin. A one-row shift gave errors up to 7.28 × 10⁻⁵.
The estimated left populations ranged from 0.758 to 0.908 against
0.748 by quadrature. Reproducing an engine histogram alone leaves
sampling error unchecked.

```bash
python -m devtools.studies.check_bias_history
python -m devtools.studies.check_bias_history --gmx /path/to/gmx_d
python -m devtools.studies.check_plumed_metad --plumed /path/to/plumed --steps 20000
```

The second command also needs a compatible PLUMED kernel. Use a fresh
working directory for simulation output.

## Periodic torsion and reweighting

Replay ψ for the first 80 observations of alanine path 5 (zero-based)
from the [panel archive](../molecular/alanine_dipeptide/panels.md).
The trace crosses the angle seam twice. Translate each observed quartet
as one unit into a GROMACS box, then replay the four points without
other interactions. The rerun step is 0.001 ps. It indexes the prescribed
sequence of frames, originally saved every 0.2 ps. The deposited bias
never acted on the source trajectory. Use this experiment to test
numerical reconstruction only.

Use 300 K, a bias factor of 6, a width of 0.25 rad, initial applied
height of 0.4 kJ/mol and a hill every third step. PLUMED 2.10.3
evaluates a periodic grid with 4,096 bins. LandscapeMT uses the
nearest-image displacement for each stretched hill and integrates
the offset over the full turn following
[Tiwary and Parrinello](https://doi.org/10.1021/jp504920s).
The [lesson](../../cookbook/torsion_replay.ipynb) uses the same values.

At each observation `bias.torsion_log_weights` returns
$\beta[V(\psi,t)-c(t)]$ with the bias and normalization before
deposition. With $b=\beta V/(\gamma-1)$, compute $\beta c$ as
the log sum of $\exp(\gamma b)$ minus the log sum of $\exp(b)$
on the same periodic grid. Check the quadrature at finer resolution.
Every deposition and step zero must appear, even in sparse records.
Use a shared boundary for restarts. Select the intended observation
cadence before normalizing the weights.

In this GROMACS rerun, PLUMED printed `m.rct` **after** the update.
The difference `m.bias - m.rbias` uses the earlier normalization.
Mixing these values creates a discrepancy up to 0.0652 kJ/mol. Compare
`offset_after` to the former and `offset` to the latter.

| Observable | Maximum absolute discrepancy |
| --- | ---: |
| Torsion | 1.77 × 10⁻¹² rad |
| Applied hill height | 3.91 × 10⁻⁹ kJ/mol |
| Bias before deposition | 1.26 × 10⁻⁸ kJ/mol |
| Normalization at either phase | 9.19 × 10⁻⁹ kJ/mol |
| Log weight from `REWEIGHT_METAD` | 3.46 × 10⁻⁸ |

Run `python -m devtools.studies.check_torsion_history --gmx /path/to/gmx_d`
with a compatible PLUMED kernel. Reconstructing weights does not establish
that a biased trajectory is quasi-stationary or covers the desired ensemble.
