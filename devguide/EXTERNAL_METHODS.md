# External methods for LandscapeMT

This inventory covers the external libraries selected for equilibrium,
kinetics, reweighting, path sampling and ensemble refinement. The
[scientific plan](SCIENTIFIC_PLAN.md) describes the objectives. The
[optional engine review](optional_engine_review.md) records actual
runtime integrations. LandscapeMT calls PyMBAR to fit equilibrium weights
and uses netCDF4 to read saved OpenMMTools data. The other comparisons
run in developer studies.

## Study inventory

Review of 2026-12-28. Each row tracks a specific operation. A local
experiment covers only the stated inputs and platform. The inventory
stays in the developer guide as studies progress. Individual implementation
decisions and defects belong in the [component tracker](reporting_protocol.md).

**Priorities.** Preserve frame identity and the sampling protocol when
reading saved runs. Keep PyMBAR as the reference after the
[molecular refits](#molecular-umbrella-refits). Compare independent runs
before drawing equilibrium conclusions from short metadynamics simulations.
Verify complete time coverage before using any reported WESTPA flux.
Then compare rare-event observables with OpenPathSampling, coordinate
TRAM with Metabasis and test maximum-entropy refinement on held-out data.

The [molecular study](optional_engine_review.md#molsysmt) covers the
OpenMM and MDTraj reference calculations. The scientific plan tracks
[BioEmu](SCIENTIFIC_PLAN.md#phase-5-generative-ensembles-and-exploratory-projections)
and the separate [research pilots](SCIENTIFIC_PLAN.md#research-pilots).
For live simulations, see the [review of bias implementations](#bias-implementations-in-molecular-engines)
and the [enhanced sampling plan](ENHANCED_SAMPLING_PLAN.md).

### Equilibrium and saved multistate data

| Library and operation | Evidence so far | Next comparison |
| --- | --- | --- |
| [PyMBAR 4.2.0](https://github.com/choderalab/pymbar/blob/cf12100f8fc42fcdcda4f00c3a5094d530de5f2f/pymbar/mbar.py) | Reference provider for [umbrella MBAR](#umbrella-sampling). Target weights, overlap and block refits tested. | Compare [timeseries](https://github.com/choderalab/pymbar/blob/cf12100f8fc42fcdcda4f00c3a5094d530de5f2f/pymbar/timeseries.py) and [FES](https://github.com/choderalab/pymbar/blob/cf12100f8fc42fcdcda4f00c3a5094d530de5f2f/pymbar/fes.py) with preprocessing and periodic profiles on independent runs. |
| [bussilab 0.0.52](https://github.com/bussilab/py-bussilab/blob/7197df2b86c84d53bb6b80b807f70f2b04b39913/bussilab/wham.py) | Binless WHAM tested with equal and unequal counts. With unit frame weights, set `traj_weight` to the counts. | Compare minimization with fixed-point iteration at low overlap. Check uncertainty across independent repeats. |
| [Grossfield WHAM 2.1.1](https://github.com/agrossfield/wham/blob/b9a17f34396af72448119745adb3b0b639e8e255/wham/wham.c) | [Compared with GROMACS](#histogram-wham-in-two-programs) on five grids. Sum reported bin probabilities for basin masses. | Test periodic windows and matched autocorrelation treatment. |
| [ThermoLIB v1.8.0](https://github.com/molmod/ThermoLIB/blob/21e1b7767c0659b5426448fd497b9b1ccdc28c55/thermolib/thermodynamics/histogram.py) | Source inspected. Version and usage questions remain below. | Check 1D and 2D WHAM, uniform grids, atomic units, bias integration within bins, convergence reporting and NumPy error policy. |
| [FastMBAR 1.4.6](https://github.com/BrooksResearchGroup-UM/FastMBAR/blob/de1a24f21a79c336a97cf0c45f298e55a2ff594d/FastMBAR/fastmbar.py) | [Harmonic fits](#fastmbar-and-pymbar-on-cpu) met the weight tolerance. Six [molecular fits](#molecular-umbrella-refits) missed it. | Compare stopping criteria as overlap changes. Measure peak memory and CPU versus GPU costs including transfer. |
| [OpenMMTools MultiStateReporter](https://github.com/choderalab/openmmtools/blob/f6fe77ad09a1122ffe87e29e5b76a4c2761b5be2/openmmtools/multistate/multistatereporter.py) | [Saved-file reader](../landscapemt/reweighting/openmmtools.py) verified against [evaluation masks](#multistate-inputs-and-target-weights) and [sparse molecular checkpoints](#molecular-exchange-and-sparse-checkpoints). | Test restarts, partial atom storage and gaps across files. |
| [alchemlyb 2.5.0](https://github.com/alchemistry/alchemlyb/blob/0f178085e391e2ea2e8b57ba96a822535f3df7d5/src/alchemlyb/parsing/gmx.py) | [GROMACS XVG study](#multistate-inputs-and-target-weights) with known units and source labels. Its [MBAR estimator](https://alchemlyb.readthedocs.io/en/latest/estimators/alchemlyb.estimators.MBAR.html) uses PyMBAR. | Check real windows with multiple lambda components and preserve file, time and row identity when filtering. |
| [GROMACS gmx wham](https://manual.gromacs.org/current/onlinehelp/gmx-wham.html) | [2026.4 source](https://gitlab.com/gromacs/gromacs/-/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/gmxana/gmx_wham.cpp) inspected. [2026.3 executable](#histogram-wham-in-two-programs) tested with equal and unequal window lengths. | Compare pull coordinates and pull forces from the same molecular run. |
| [PLUMED REWEIGHT_METAD](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_w_e_i_g_h_t__m_e_t_a_d.html) | [Well-tempered runs](#well-tempered-metadynamics) reproduced the engine histogram with saved `rbias`. | Check physical units and alignment under sparse output, restarts and different deposition schedules. |
| OpenMM and GROMACS with native forces, PLUMED or Colvars | Five routes passed the [pair](#static-distance-control) and [dihedral](#periodic-dihedral-and-molecular-mapping) checks. Four passed the [difference of distances](#difference-of-distances). The [window study](#periodic-window-selection) includes a short OpenMM run. | Compare independent molecular windows and starting basins. Retest the [GROMACS transformation step](#gromacs-transformation-step) on a new build. |

### Rare events, kinetics and experimental refinement

| Library and operation | Evidence so far | Next comparison |
| --- | --- | --- |
| [HTMD](https://software.acellera.com/htmd/explanation/adaptive-sampling.html) and [PlayMolecule](https://software.acellera.com/playmolecule/index.html) | The [De Fabritiis review](ADAPTIVE_SAMPLING_PLAN.md#gianni-de-fabritiis-htmd-and-playmolecule) maps four documented HTMD protocols, the PlayMolecule catalogues and the terms for use. No external simulations were submitted. | Replay one round, then evaluate goal allocation and bandit decisions against observed outcomes. Distinguish learned state populations from observation counts. |
| [AdaptivePy](https://github.com/ShuklaGroup/AdaptivePy), REAP, MA-REAP and EASE | The [literature inventory](ADAPTIVE_SAMPLING_PLAN.md#papers-and-implementations-to-study) identifies candidate methods, implementations and controls. | Compare selections on a shared candidate table, then test the effect of uninformative coordinates and policy switching at a common budget. |
| [WESTPA 2022.16](https://github.com/westpa/westpa/blob/ba24cf1095aaf52bd3264f9ef84cfe16eb267871/src/westpa/analysis/core.py) | Tested [lineage](#weighted-ensemble), [flux coverage](#recycling-and-missing-iterations) and [exact first passage](#first-passage-with-immediate-recycling). | Test changing targets, incomplete archives and run-to-run uncertainty. Recheck [WESTPA #630](https://github.com/westpa/westpa/issues/630) on upgrade. |
| [OpenPathSampling](https://github.com/openpathsampling/openpathsampling) | Candidate for transition path and interface sampling. | Compare with weighted ensemble at matched source, sink and dynamics. Keep path weights and selection criteria explicit. |
| [deeptime TRAM](https://deeptime-ml.github.io/latest/api/generated/deeptime.markov.msm.TRAM.html) | Reference for the [Metabasis workflow](SCIENTIFIC_PLAN.md#metabasis-as-an-optional-provider). | Coordinate a known multiensemble example with Metabasis. Check thermodynamic overlap and transition support separately. General kinetic estimators belong in Metabasis. |
| [bussilab.maxent](https://github.com/bussilab/py-bussilab/blob/7197df2b86c84d53bb6b80b807f70f2b04b39913/bussilab/maxent.py) | Candidate for [ensemble refinement](SCIENTIFIC_PLAN.md#experimental-comparison-and-ensemble-refinement). | Recover synthetic averages from a known prior. Check held-out observables and effective sample size across regularization strengths. |

### Enhanced sampling research priorities

These are studies to design under the
[enhanced sampling plan](ENHANCED_SAMPLING_PLAN.md#development-sequence).
The references describe methods. Availability in a particular engine,
a working installation and a validated LandscapeMT result are separate
questions. Record those findings by method, engine, build and observable
as the comparisons proceed.

**First comparisons after the fixed-window and metadynamics controls**

| Candidate | Question for the first experiment |
| --- | --- |
| [Adaptive biasing force](https://doi.org/10.1021/jp506633n) and [extended-system ABF](https://doi.org/10.1021/acs.jpcb.6b10055) | Can the mean force reproduce a known one-dimensional profile? Vary bin width, the number of force samples and, for eABF, coupling to the auxiliary coordinate. |
| [Accelerated weight histogram](https://doi.org/10.1103/PhysRevE.85.056708) (AWH) | In GROMACS, compare coverage and profile error with fixed windows at the same cost. Track changes to the target and weight updates. |
| [On-the-fly probability enhanced sampling](https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__m_e_t_a_d.html) (OPES) | On the asymmetric well, vary kernel compression and the barrier parameter. Compare populations with quadrature and with well-tempered metadynamics. |
| [Multiple-walker metadynamics](https://doi.org/10.1021/jp054359r) | Compare independent and shared biases at equal aggregate simulation time. Measure the effect of communication delay and a walker restart. |
| [Replica-exchange umbrella sampling](https://doi.org/10.1063/1.1308516) | Relative to the same windows without exchange, do visits to the slow regions improve? Verify swaps, retained counts and target estimates. |
| [Bias-exchange metadynamics](https://doi.org/10.1021/jp067873l) | Exchange between biases on different coordinates. Recompute each acceptance decision with the bias histories available at the attempt. |

**Further comparisons when the reference problem calls for them**

| Candidate | First comparison and reason to pursue it |
| --- | --- |
| [Variationally enhanced sampling](https://doi.org/10.1103/PhysRevLett.113.090601) | Fit a prescribed target on a periodic potential. Compare basis truncation and optimizer error against quadrature. |
| [Gaussian accelerated MD](https://doi.org/10.1021/acs.jctc.5b00436) | Study a barrier poorly described by a single CV. Check boost statistics and the sensitivity of reweighting to the approximation used. |
| [Integrated tempering sampling](https://doi.org/10.1063/1.2825614) | Compare energy coverage with temperature exchange and evaluate reconstruction at a specified temperature. |
| [String method in collective variables](https://doi.org/10.1063/1.2212942) and [path CVs](https://doi.org/10.1063/1.2432340) | On a surface with competing routes, vary the initial string, image spacing and path metric. Check whether biasing progress hides alternative routes. |
| [Adaptive biasing potential](https://doi.org/10.1021/jp100926h) | Measure the effect of smoothing on profile resolution and cost on a periodic landscape with narrow basins. |

For optimized or learned variables, the [coordinate discovery study](ENHANCED_SAMPLING_PLAN.md#coordinate-discovery)
sets out the data split, molecular tests and comparison with simple
physical coordinates. Compare each method with the least expensive
validated alternative that answers the same question.

### Source and distribution notes

Two details affect reproducibility. ThermoLIB's [setup metadata](https://github.com/molmod/ThermoLIB/blob/21e1b7767c0659b5426448fd497b9b1ccdc28c55/setup.py)
reports 1.7.3 at the 1.8.0 tag. Its [README](https://github.com/molmod/ThermoLIB/blob/21e1b7767c0659b5426448fd497b9b1ccdc28c55/README.md)
asks users to contact the author and the repository includes a
[GPLv3 license](https://github.com/molmod/ThermoLIB/blob/21e1b7767c0659b5426448fd497b9b1ccdc28c55/LICENSE).
Clarify the intended use with the authors before selecting that route.
Grossfield's [manual](https://github.com/agrossfield/wham/blob/b9a17f34396af72448119745adb3b0b639e8e255/doc/doc.tex)
identifies separate terms for bundled numerical routines. The study uses a
locally built executable and distributes no provider source or binaries.

## Umbrella sampling

The [comparison script](../devtools/studies/compare_umbrella_estimators.py)
repeats the [BenchLab double well](../docs/content/benchlab/benchmarks/umbrella_mbar.ipynb)
with seven harmonic restraints and reduced thermal energy 1. All methods
use the same observations. Independent quadrature gives a left population
of 0.74777709. The second row truncates the same runs to 1000, 1200, …,
2200 observations to isolate the effect of unequal counts.

| Samples | Raw fraction | PyMBAR | Binless WHAM | WHAM, 18 bins | WHAM, 288 bins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15400 | 0.52090909 | 0.75831717 | 0.75831717 | 0.76013600 | 0.75826355 |
| 11200 | 0.41455357 | 0.75783046 | 0.75783046 | 0.76473724 | 0.75782645 |

Subtracting the target potential gives a reduced bias matrix of shape
`(windows, samples)`. PyMBAR receives this matrix and a zero target row.
Bussi's implementation receives its transpose with `T=1.0`. It returns
normalized log weights. The maximum absolute per-sample weight difference
after exponentiation was below 3 × 10⁻¹³. These methods solve equivalent
weighting problems here. Agreement checks implementation and conventions.
Quadrature checks sampling accuracy. Histogram WHAM also depends on the grid.

**Negative control.** Omitting the unequal window counts in binless WHAM
gave 0.01030492. Supplying seven incorrect counts of 1600 to PyMBAR
reproduced those weights. Both inputs sum to the right number of samples.
Derive counts from the retained frames of each window and verify the
sample-to-window mapping after every filter and resample.

### Correct marginals and incorrect joint probabilities

The [umbrella recipe](../docs/content/cookbook/umbrella_reweighting.ipynb)
works through this example using the public restraint and reweighting APIs.

This discrete [sampling control](ENHANCED_SAMPLING_PLAN.md#a-joint-distribution-with-known-probabilities)
uses binary coordinates $x$ and $y$. The unbiased target assigns probability
1/4 to each pair. Two equal-size equilibrium windows would favor opposite
values of $x$ by 3 to 1, leaving the conditional distribution of $y$
uniform. The second input deliberately violates that condition. Both
inputs preserve each window's counts along $x$ and visit all four cells.

Reproduce the comparison from the development checkout with NumPy,
LandscapeMT and PyMBAR. The columns of each count table are ordered
$(0,0),(0,1),(1,0),(1,1)$. Rows identify windows. The recorded order
within a window is arbitrary and carries no kinetic information.

```python
import numpy as np
import landscapemt as lmt

cells = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
reference = np.full((2, 2), 0.25)
cases = [
    ([[15, 15, 5, 5], [5, 5, 15, 15]], reference, 0.0),
    ([[27, 3, 1, 9], [9, 1, 3, 27]], [[0.45, 0.05], [0.05, 0.45]], 0.4),
]
for counts, expected, expected_tv in cases:
    xy = np.repeat(np.tile(cells, (2, 1)), np.ravel(counts), axis=0)
    x = xy[:, 0]
    samples = lmt.reweighting.MultistateSamples(
        reduced_potentials=np.log(3.0) * np.stack((x, 1 - x)),
        state_indices=np.repeat([0, 1], 40),
        source_indices=[(window, i) for window in range(2) for i in range(40)],
    )
    fit = lmt.reweighting.multistate_weights(
        samples, target_reduced_potential=np.zeros(len(xy))
    )
    result = lmt.equilibrium.free_energy_profile(
        xy,
        kT=1.0,
        bins=(2, 2),
        range=[(-0.5, 1.5), (-0.5, 1.5)],
        weights=fit.weights,
        weight_source=fit.metadata["weight_source"],
        source_indices=fit.samples.source_indices,
        uncertainty=None,
    )
    mass = result.density  # Each cell has unit area.
    tv = 0.5 * np.abs(mass - reference).sum()
    np.testing.assert_allclose(mass, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose([mass.sum(0), mass.sum(1)], 0.5, atol=1e-12, rtol=0)
    np.testing.assert_allclose([fit.overlap, fit.effective_sample_size, tv],
                               [0.75, 80, expected_tv], atol=1e-12, rtol=0)
```

On 2026-12-27, CPython 3.14.10 and PyMBAR 4.2.0 gave the following results.

| Input | Overlap | Weight-based effective sample size | Each marginal | Joint total variation |
| --- | ---: | ---: | --- | ---: |
| Exact window counts | 0.75 | 80 | (0.5, 0.5) | 0 |
| Distorted conditional counts | 0.75 | 80 | (0.5, 0.5) | 0.40 |

The fitted weights depend only on $x$. In the distorted input, 90% of
the mass has $x=y$, compared with 50% in the target. Each window has
the same conditional distortion, so checking agreement between windows
can also miss it. Withholding the known target removes the basis for
assigning an absolute error. This example complements the trapped
trajectories in [LandscapeMT #7](https://git.uibcdf.org/MolI/landscapemt/issues/7).
See [Zhu and Hummer](https://doi.org/10.1002/jcc.21989) for diagnostics
of inadequate sampling across umbrella windows.

### Histogram WHAM in two programs

The [GROMACS input generator](../devtools/studies/_gromacs_wham.py) maps
the same double-well observations to distances `d = (x + 2) nm`. It shifts
each center by the same amount and converts the reduced spring constant
to 12 RT per nm² at 300 K. Two points suffice for `gmx grompp` to create
the pull metadata. All coordinates still come from BenchLab. The time
column only indexes rows. Both programs use every observation, a fixed
nonperiodic grid and unit statistical inefficiency. Set `-b 0` explicitly
to retain the first 50 rows in GROMACS.

The study checked the histogram of **each** input window against NumPy
before comparing the normalized bin masses from `gmx wham -nolog` and
Grossfield. Each row reports the left population at 288 bins and the
largest sum of absolute bin mass differences over 18, 36, 72, 144 and
288 bins.

| Observations | Grossfield | GROMACS | Largest sum |
| ---: | ---: | ---: | ---: |
| 15400 | 0.75826355 | 0.75826477 | 5.09 × 10⁻⁵ |
| 11200 | 0.75782645 | 0.75782531 | 5.20 × 10⁻⁵ |

Across all ten comparisons the largest absolute difference in the left
population was below 3 × 10⁻⁶. Grossfield reports bin masses to six
decimal places. Grid dependence and the discrepancy with quadrature
exceed the difference between programs.

### Speed and limits

Local process CPU times for 15400 observations, in milliseconds. Each pair
ran once to verify outputs, then 12 times each in alternating order on one
Intel Xeon E5-2630 v4 CPU with one numerical thread and no JAX. The timer
excludes simulation, file I/O and imports.

| Returned quantities | Call | Median | Interquartile range |
| --- | --- | ---: | ---: |
| Weights, overlap and effective sample size | Direct PyMBAR | 348.96 | 344.21–356.09 |
| Same quantities plus validation and provenance | LandscapeMT with PyMBAR | 355.88 | 348.66–362.16 |
| Target weights only | Direct PyMBAR | 343.97 | 328.75–362.91 |
| Target weights only | Bussi, explicit `method="substitute"` | 39.91 | 38.46–40.44 |

The adapter and direct timings overlap. The weights-only result motivates
another comparison at larger sizes. The two solvers use different stopping
criteria. Bussi's default method is minimization. This timing used fixed-point
iteration and checked the returned residual.

| Restraint stiffness | PyMBAR overlap | Bussi `nit` | Bussi `eps` |
| ---: | ---: | ---: | ---: |
| 12 | 0.085307 | 236 | 8.97 × 10⁻²¹ |
| 48 | 0.021667 | 900 | 9.67 × 10⁻²¹ |
| 108 | 0.005188 | 999 | 2.93 × 10⁻⁹ |

At 108, fixed-point iteration exhausted its 1000-step budget without
reaching 10⁻²⁰. LandscapeMT rejected that case with the study's 0.01
overlap threshold. For production, keep numerical convergence, target
coverage and uncertainty from correlated samples as separate checks.

Before considering a native solver, measure peak memory and complete refit
time as the numbers of states and observations grow. PyMBAR stores dense
potential and log-weight arrays and materializes weights for overlap.
Compare alternative providers on the same hardware with matched output
requirements, including the disconnected-window control. A local kernel
would need a demonstrated gap, independent validation and a measurable
benefit after input conversion and diagnostics.

## Well-tempered metadynamics

The [PLUMED study](../devtools/studies/check_plumed_metad.py) runs
[pesmd](https://www.plumed.org/doc-v2.10/user-doc/html/pesmd.html) on
the same asymmetric well in natural units with kT = 1. It checks every
saved potential energy against BenchLab. The thermostat uses friction 2
and time step 0.005. Each run starts at −1. The periodic simulation box
ends at ±3. All sampled points stay inside the nonperiodic bias grid
at ±2.5. Hills have initial height 0.25, width 0.15 and a 100-step
deposition interval. The bias factor is 6.

PLUMED accumulates the weighted histogram over steps 1 through N. The
input prints every step including zero. Normalize the weights from
`rbias / kT` with a softmax over the retained rows. Multiplying
LandscapeMT's density by the bin width gives the same 20 bin masses
as the normalized PLUMED histogram to within 10⁻¹¹.

**Timing of the offset.** At deposition steps in PLUMED 2.10.3 the
printed `rct` already reflects the new hill. The printed `bias` and the
weight applied to that frame precede the update. Subtracting `rct` on
the same row caused a maximum bin error of up to 7.28 × 10⁻⁵. Omitting
the offset gave errors up to 0.0875. In these runs the preceding row's
offset reproduced `rbias`. Save `rbias` or the log weight directly.
A one-row shift depends on output stride, restart history and update
order. Do not infer it for an arbitrary file.

**Use PLUMED for reference runs and study its update order.** In 2.10.3,
[MetaD::calculate](https://github.com/plumed/plumed2/blob/v2.10.3/src/bias/MetaD.cpp#L2198-L2245)
sets `rbias` with the current correction. [MetaD::update](https://github.com/plumed/plumed2/blob/v2.10.3/src/bias/MetaD.cpp#L2434-L2437)
can then [replace the printed offset](https://github.com/plumed/plumed2/blob/v2.10.3/src/bias/MetaD.cpp#L2548-L2567).
[ReweightMetad](https://github.com/plumed/plumed2/blob/v2.10.3/src/bias/ReweightMetad.cpp#L80-L96)
uses the selected bias contributions and the thermal energy. That ordering
explains the deposition-step control. PLUMED generates the bias and
reference histogram in this study. LandscapeMT uses the resulting frame
weights for observables. Treat a time-dependent bias separately from the
equilibrium states supplied to PyMBAR.

| Seed | Raw at 20000 steps | Reweighted | Raw at 200000 steps | Reweighted |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 0.709850 | 0.907803 | 0.555690 | 0.747880 |
| 43 | 0.506450 | 0.757678 | 0.550185 | 0.711098 |
| 44 | 0.622150 | 0.887360 | 0.546320 | 0.711339 |

These are left populations. The runs at each length use the same three
seeds, so the two columns for a given estimator are paired. The longer
runs are closer to the quadrature value of 0.74777709. Two still differ
by about 0.037. Histogram agreement validates weight handling. A
convergence study needs independent repeats and sensitivity to the
initial transient. Empty outer bins remain flagged by `LMT-W010`.

## Bias implementations in molecular engines

The [enhanced sampling plan](ENHANCED_SAMPLING_PLAN.md) builds on
the source review of 2026-12-27 and the fixed-coordinate comparisons
of 2026-12-28. The double-well experiment above ran in PLUMED's `pesmd`.
The following study measures the forces delivered to molecular engines.

### Static distance control

The [study script](../devtools/studies/check_bias_forces.py) and
[BenchLab results](../docs/content/benchlab/benchmarks/bias_forces.md)
cover 12 poses and 432 displacements per route. All five passed on
the [recorded builds](#running-the-static-force-study). The comparison
uses fixed input coordinates. It gives no evidence for the evolution
of a bias, restart fidelity or convergence of an umbrella simulation.

**Energy and force sources.** For the two OpenMM routes, request
the energy and both forces from the same context at integration step
zero. For the three GROMACS routes, use
[`mdrun -rerun`](https://manual.gromacs.org/2026.4/user-guide/mdrun-features.html)
on GRO coordinates with thirteen decimal places in nm. Read the full TRR
forces with `gmx traj -fp` and `Potential` with `gmx energy -dp`.
Frame $i$ has the synthetic time $0.001i$ ps. Check the exact row
count and order, finite values and times within 10⁻⁹ ps in each stream.

- The [OpenMM plugin](https://github.com/openmm/openmm-plumed/blob/295e1880a9b24ba18a12a1841f4559b118b4a256/openmmapi/src/PlumedForceImpl.cpp#L94-L136)
  consults the system's periodicity flag before forwarding the box.
  With only the plugin and the default box vectors set to 2 nm, a
  separation of 2.35 nm gave 2101.25 kJ/mol. Adding an empty periodic
  `HarmonicBondForce` gave the expected 1.25 kJ/mol. Only the native
  OpenMM route puts a bond in that force.
- Both PLUMED inputs use ångströms. PyUnitWizard converts the center
  to 3 Å and the stiffness to 10 kJ mol⁻¹ Å⁻². In GROMACS with PLUMED,
  `Potential` was zero on all 444 frames despite nonzero forces away
  from the center. Use `b.bias` from `COLVAR` for this derivative.
  Recheck the contribution to `Potential` before combining energy
  terms in another build or protocol.
- Native GROMACS pull groups use all three axes. For the
  [Colvars harmonic restraint](https://colvars.github.io/gromacs-2026/colvars-refman-gromacs.html),
  `width` is 0.1 nm and `forceConstant` is $k\,\mathrm{width}^2=10$
  kJ/mol. In both cases `Potential` equals the bias for this pair.

**Numerical acceptance.** OpenMM Reference and double-precision GROMACS
use $|a-b|\leq a_{\mathrm{tol}}+10^{-10}|b|$. The absolute limits
are 10⁻⁹ kJ/mol for energy and 10⁻⁷ kJ/mol/nm for a force component,
including periodicity, net and transverse checks. For central differences
at 10⁻⁴, 10⁻⁵ and 10⁻⁶ nm the respective absolute limits are
5 × 10⁻⁵, 2 × 10⁻⁶ and 3 × 10⁻⁶ kJ/mol/nm. The coarsest step allows
for truncation. At the finest step, rounding two XVG energies to 12
decimal places alone can shift a component by 5 × 10⁻⁷ kJ/mol/nm.

The [error table](../docs/content/benchlab/benchmarks/bias_forces.md#comparing-forces-with-energy-differences)
reports the maxima. To locate an input, use the zero-based frame in
`configurations()`. Each block contains the six unshifted pairs followed
by their images. After the original block come pairs of blocks for
negative and positive displacements, ordered by decreasing step size,
particle and axis. For all five routes the largest finite-difference
error occurred at $h=10^{-4}$ nm on frame 3, along z on particle 1.
The largest direct errors were first observed on the following frames.

| Route | Energy frame | Force frame | Force component |
| --- | ---: | ---: | --- |
| OpenMM | All equal | 314 | Particle 1, x |
| OpenMM with PLUMED | 26 | 319 | Particle 1, x |
| GROMACS pull | 63 | 379 | Particle 1, x |
| GROMACS with PLUMED | 26 | 319 | Particle 1, x |
| GROMACS with Colvars | 63 | 91 | Particle 1, x |

The script prints zero-based NumPy indices for every measured maximum.
Particle 1 has index 0. The net force was zero throughout.
The largest transverse component was below
2 × 10⁻¹² kJ/mol/nm. Translation changed energies by less than
2 × 10⁻¹⁴ kJ/mol and forces by less than 4 × 10⁻¹³ kJ/mol/nm.

#### Earlier axial check

On 2026-12-27 the OpenMM Reference platform reproduced the
[three analytic energies and force pairs](ENHANCED_SAMPLING_PLAN.md#one-harmonic-restraint)
at integration step zero. This check used the Linux x86-64 Conda build
`openmm 8.6.1 py314h9eae95d_1` (runtime `8.6.1.dev-b399af4`) with
CPython 3.14.10 in `MolI_dev@3.14`.

To repeat, create two 12 Da particles in a 2 nm cubic cell. Add one
`HarmonicBondForce` with the parameters in the table and enable periodic
distances. Create a context with a 1 fs Verlet integrator. Set positions
and request energy and forces at each separation, then repeat with the
second particle translated by +2 nm along x. Displace each particle
independently along x by ±10⁻⁴, ±10⁻⁵ and ±10⁻⁶ nm to estimate the
negative energy gradient by central differences.

| Quantity over the six configurations | Maximum absolute error against the analytic result |
| --- | ---: |
| Potential energy | 5.11 × 10⁻¹⁵ kJ/mol |
| Cartesian force component | 1.67 × 10⁻¹³ kJ/mol/nm |
| Force along x from central differences | 7.10 × 10⁻⁹ kJ/mol/nm |

These errors characterize the small Reference calculation. Set tolerances
independently for other precisions and engines before comparing results.

### Difference of distances

The [second BenchLab study](../docs/content/benchlab/benchmarks/distance_difference.md)
used the [same builds](#running-the-static-force-study), units, precision
and tolerances as the pair. The [reference](../devtools/studies/_bias_reference.py)
also checks rotation of the force vectors and zero torque about the
middle atom to 10⁻⁹ kJ/mol. For a signed difference of two minimum-image
distances the CV itself has no periodic wrap.

- The OpenMM [compound bond](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomCompoundBondForce.html)
  evaluates `0.5*k*(distance(p1,p2)-distance(p2,p3)-s0)^2`
  with periodic distances enabled.
- Both PLUMED inputs use [COMBINE](https://www.plumed.org/doc-v2.10/user-doc/html/_c_o_m_b_i_n_e.html)
  with coefficients `1,-1`, `PERIODIC=NO` and a restraint at 0.5 Å.
  GROMACS again recorded zero `Potential`. The energy came from `b.bias`.
- [Colvars](https://colvars.github.io/gromacs-2026/colvars-refman-gromacs.html)
  uses `componentCoeff` values +1 and −1 in one variable, with the
  same width and force constant as the pair.
- [Native GROMACS](https://manual.gromacs.org/2026.4/reference-manual/special/pulling.html)
  sets both distance springs to zero. Only the third coordinate,
  the transformation `x1-x2`, carries a restraint.

The largest direct force error always occurred on atom 2. The following
zero-based frames in `configurations("difference")` locate the first
maximum errors in the [results table](../docs/content/benchlab/benchmarks/distance_difference.md).

| Implementation | Energy frame | Force frame and axis | Derivative frame and axis for 10⁻⁴, 10⁻⁵ and 10⁻⁶ nm |
| --- | ---: | --- | --- |
| OpenMM compound bond | All equal | 948 x | 7 x, 7 x, 24 y |
| OpenMM with PLUMED | 480 | 645 x | 7 x, 1 y, 4 x |
| GROMACS transformation | 804 | 260 x | 7 x, 12 z, 4 x |
| GROMACS with PLUMED | 480 | 645 x | 7 x, 1 y, 4 x |
| GROMACS with Colvars | 1756 | 444 z | 7 x, 6 x, 19 y |

Run the [study command](#running-the-static-force-study) with
`--case difference`. The script prints every discrepancy and exits
unsuccessfully if any selected route misses a numerical tolerance.
On this build the native GROMACS transformation missed the force
limit and the two finer finite-difference limits. The other four
routes passed independently.

### GROMACS transformation step

**Local report for the [GROMACS tracker](https://gitlab.com/gromacs/gromacs/-/issues).**
The requested `pull-coord3-dx` appeared in `mdout.mdp` but changing
it produced identical TPR files. This was observed on the patched
double-precision [MolI build](#running-the-static-force-study).
Verify on an unpatched build before attributing the result to a release.

The [documented step](https://manual.gromacs.org/2026.4/user-guide/mdp-options.html#mdp-pull-coord1-dx)
controls numerical differentiation of the transformation with respect
to its input coordinates. At revision `05a553da8`,
[readpull.cpp](https://gitlab.com/gromacs/gromacs/-/blob/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/gmxpreprocess/readpull.cpp#L485-489)
reads the value. The [TPR serializer](https://gitlab.com/gromacs/gromacs/-/blob/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/fileio/tpxio.cpp#L359-463)
stores the expression but omits `dx`. The [default](https://gitlab.com/gromacs/gromacs/-/blob/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/mdtypes/pull_params.h#L80-86)
is 10⁻⁹. The [force calculation](https://gitlab.com/gromacs/gromacs/-/blob/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/pulling/transformationcoordinate.cpp#L121-136)
uses a forward difference. A regression for the provider should round-trip
a nondefault value through a TPR and check the resulting force.

**One-frame reproducer.** The [diagnostic](../devtools/studies/check_gromacs_pull_dx.py)
uses equal perpendicular arms of 0.30 nm, with fixed `gen-seed` and
`ld-seed`. Only `pull-coord3-dx` varies. The energy should be 1.25
kJ/mol and the analytic force on atom 1 along x is +50 kJ/mol/nm.
The diagnostic checks the processed inputs, binary equality and force
accuracy at the two nondefault steps.

| Requested step (nm) | Predicted forward difference (kJ/mol/nm) | Observed force (kJ/mol/nm) |
| ---: | ---: | ---: |
| 10⁻⁹ | 50.000001361461 | 50.000001361461 |
| 10⁻⁴ | 49.999999999994 | 50.000001361461 |
| 0.125 | 50 | 50.000001361461 |

The prediction uses $50[(0.30+dx)-0.30]/dx$ with binary64 arithmetic.
Both arm lengths remain between 0.25 and 0.50 nm throughout the study,
where floating-point spacing is constant. Multiplying the analytic
forces by the predicted default-step slope of 1.0000000272292198
reproduces all measured GROMACS components within 1.28 × 10⁻¹²
kJ/mol/nm. The benchmark evaluates the original forces without rescaling.

Run the automated diagnostic with
`python -B devtools/studies/check_gromacs_pull_dx.py --gmx /path/to/gmx_d`.
For a standalone GROMACS reproduction, generate only the five text inputs
and run the following commands from the checkout.

```bash
gmx=/path/to/gmx_d
python -B devtools/studies/check_gromacs_pull_dx.py --inputs pull-dx
cd pull-dx || exit 1
for dx in 1e-9 0.0001 0.125
do
    mkdir "$dx" || exit 1
    (
        set -e
        cd "$dx"
        sed "s/^pull-coord3-dx = .*/pull-coord3-dx = $dx/" ../grompp.mdp > grompp.mdp
        "$gmx" grompp -p ../topol.top -c ../conf.gro -n ../index.ndx
        grep '^pull-coord3-dx' mdout.mdp
        "$gmx" mdrun -rerun ../all.gro -ntmpi 1 -ntomp 1 -pin off -nb cpu
        printf '0\n' | "$gmx" traj -f traj.trr -of forces.xvg -fp -xvg none
        awk '{print $2}' forces.xvg
    ) || exit 1
done
cmp 1e-9/topol.tpr 0.0001/topol.tpr
cmp 1e-9/topol.tpr 0.125/topol.tpr
```

### Periodic dihedral and molecular mapping

Run the [static force study](#running-the-static-force-study) with
`--case dihedral`. The [benchmark](../docs/content/benchlab/benchmarks/periodic_dihedral.md)
gives the geometry, error limits and measured maxima. All five routes
passed for a spring of 100 kJ mol⁻¹ rad⁻² centered at +179°.

- OpenMM's [custom torsion](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomTorsionForce.html)
  wraps the displacement with `atan2(sin(theta-theta0),cos(theta-theta0))`.
- The [GROMACS dihedral](https://manual.gromacs.org/2026.4/reference-manual/special/pulling.html)
  uses groups `1 2 2 3 3 4`, a center in degrees and stiffness per
  squared radian. It uses no transformation coordinate.
- Both [PLUMED torsions](https://www.plumed.org/doc-v2.10/user-doc/html/_t_o_r_s_i_o_n.html)
  take the same ordered quartet. The restraint center is in radians.
- With a width of 1° in [Colvars](https://colvars.github.io/gromacs-2026/colvars-refman-gromacs.html),
  PyUnitWizard converts the spring to $100(\pi/180)^2$ kJ mol⁻¹ deg⁻²
  before multiplication by the squared width.

The entries identify the first maximum in `configurations("dihedral")`.
Frame and atom indices start at zero. Each force entry gives the frame,
atom and axis. The derivative columns use displacements in nm.

| Implementation | Energy | Force | 10⁻⁴ | 10⁻⁵ | 10⁻⁶ |
| --- | ---: | --- | --- | --- | --- |
| OpenMM custom torsion | 405 | 307 1 x | 13 2 y | 13 2 y | 27 0 x |
| OpenMM with PLUMED | 713 | 1629 3 y | 13 2 y | 13 0 x | 13 0 x |
| GROMACS dihedral | 993 | 314 3 y | 13 2 y | 13 2 y | 4 0 z |
| GROMACS with PLUMED | 713 | 1629 3 y | 13 2 y | 13 0 x | 13 0 x |
| GROMACS with Colvars | 55 | 1000 1 z | 13 2 y | 13 2 y | 13 3 y |

The [alanine recipe](../docs/content/cookbook/alanine_torsion.ipynb)
shows how to obtain the ordered atoms from MolSysMT. In the
[molecular check](../devtools/studies/check_alanine_restraints.py),
OpenMM Reference generated 32 frames per seed. MDTraj 1.11.2 read
the saved coordinates. LandscapeMT, MolSysMT `0.25.0+71.g39b27d1fe`,
OpenMM and PLUMED evaluated φ and ψ on those 64 structures. The PLUMED
driver used one-based atom numbers and `NOPBC` for this vacuum system.

### How PLUMED processes a force request

In [PLUMED 2.10.3](https://github.com/plumed/plumed2/commit/a991703c2cd0b1273f21aa73a4ddf7a9e9fce4ba),
follow a torsion with a harmonic restraint from coordinates to forces.

1. [PlumedMain](https://github.com/plumed/plumed2/blob/v2.10.3/src/core/PlumedMain.cpp#L1156-L1193)
   selects the actions scheduled for the step and activates their dependencies.
2. [Torsion](https://github.com/plumed/plumed2/blob/v2.10.3/src/colvar/Torsion.cpp#L252-L289)
   handles periodic images and computes the value, atom derivatives and
   box derivatives. [Restraint](https://github.com/plumed/plumed2/blob/v2.10.3/src/bias/Restraint.cpp#L123-L135)
   uses the displacement from the center to compute energy and force
   along the collective variable.
3. [Bias](https://github.com/plumed/plumed2/blob/v2.10.3/src/bias/Bias.cpp#L58-L68)
   passes forces to its arguments during the
   [reverse traversal](https://github.com/plumed/plumed2/blob/v2.10.3/src/core/PlumedMain.cpp#L1373-L1403).
   Compare the resulting Cartesian forces with the gradient of the full
   restrained energy at fixed bias state.
4. [The calculation entry points](https://github.com/plumed/plumed2/blob/v2.10.3/src/core/PlumedMain.cpp#L1238-L1256)
   allow a caller to evaluate forces separately from advancing the bias.
   This distinction matters for repeated energy queries and for the
   [metadynamics correction](#well-tempered-metadynamics).

The [OpenMM plugin](https://github.com/openmm/openmm-plumed/blob/295e1880a9b24ba18a12a1841f4559b118b4a256/openmmapi/src/PlumedForceImpl.cpp#L122-L151)
calls `performCalcNoUpdate` and compares the current step with the last
updated step before calling `update`. The [GROMACS 2026.4 provider](https://gitlab.com/gromacs/gromacs/-/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/applied_forces/plumed/plumedforceprovider.cpp#L158-199)
passes the atom mapping when needed, supplies force and virial buffers
and calls `performCalc`. Check the number and timing of updates in each
engine. A difference in call sequence alone does not establish an error.

For [OPES_METAD](https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__m_e_t_a_d.html),
inspect [evaluation and update](https://github.com/plumed/plumed2/blob/v2.10.3/src/opes/OPESmetad.cpp#L1011-L1056)
and [restart state](https://github.com/plumed/plumed2/blob/v2.10.3/src/opes/OPESmetad.cpp#L75-L87)
together. Test the full saved state for continuation. Reloading kernels
alone can yield an approximate restart.

### Alternatives for well-tempered metadynamics

**OpenMM.** The inspected [Metadynamics implementation](https://github.com/openmm/openmm/blob/853da6c5d32ba67ce98cabb790d25a3e61f449a8/wrappers/python/openmm/app/metadynamics.py#L122-L173)
uses a tabulated [CustomCVForce](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomCVForce.html)
with one to three variables of the same periodicity type. Its `step`
method advances the simulation to each scheduled deposition, measures
the bias and adds a Gaussian. Calling the simulation's ordinary `step`
alone would bypass this schedule. Test how the reporter observations
line up with each table update.

**GROMACS.** In addition to its [PLUMED interface and restrictions](https://manual.gromacs.org/2026.4/reference-manual/special/plumed.html),
GROMACS has a [Colvars interface](https://manual.gromacs.org/2026.4/reference-manual/special/colvars.html)
with checkpoint support. The [Colvars manual, section 6.6](https://colvars.github.io/gromacs-2026/colvars-refman-gromacs.html)
describes both conventional and well-tempered metadynamics. In the 2026.4
source, the [dihedral](https://gitlab.com/gromacs/gromacs/-/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/external/colvars/colvarcomp_angles.cpp#L285-305)
is in degrees. With [hillWidth](https://gitlab.com/gromacs/gromacs/-/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/external/colvars/colvarbias_meta.cpp#L79-101)
the standard deviation is half the product of that parameter and the
variable width. Use explicit `gaussianSigmas` for the first comparison.
The [update sequence](https://gitlab.com/gromacs/gromacs/-/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/external/colvars/colvarbias_meta.cpp#L424-453)
checks for a new hill before computing energy and forces. Compare the
bias on both sides of [each deposition](https://gitlab.com/gromacs/gromacs/-/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/external/colvars/colvarbias_meta.cpp#L560-622).

**Local starting points.** MolSysMT supplies an [OpenMM H5MSM reporter](https://git.uibcdf.org/MolI/molsysmt/src/commit/560fdfd94ab4ef46edf6097b9054fc0ade60c028/molsysmt/third_party/openmm/reporters/h5msm.py)
and an experimental [run_steps](https://git.uibcdf.org/MolI/molsysmt/src/commit/560fdfd94ab4ef46edf6097b9054fc0ade60c028/molsysmt/molecular_dynamics/run_steps.py)
for prepared simulations. The [MolI H5MSM restart build](https://git.uibcdf.org/MolI/gromacs-integration/src/commit/e2d4c4cf6a11fff9cd293d398178d0335553827d/README.md#full-restart-build-on-ixtlilton)
uses a different GROMACS revision, `05a553da8` with local patches.
The [static study](#static-distance-control) exercised PLUMED and Colvars
on this build. The recorded restart checks cover trajectory output.
Verify bias state and matching structures in separate PLUMED and Colvars
restart runs.

## Weighted ensemble

The [archive check](../devtools/studies/check_westpa_archive.py) compares
the [public reader](https://westpa.readthedocs.io/en/latest/documentation/analysis/index.html)
with the [HDF5 fields](https://westpa.readthedocs.io/en/latest/documentation/hdf5.html)
of the versioned [WESTPA fixture](https://github.com/westpa/westpa/blob/ba24cf1095aaf52bd3264f9ef84cfe16eb267871/tests/refs/west_ref.h5).
The fixture uses file format 7. Its 51 iteration groups contain 50 completed
iterations, 9985 completed segments and 39 recycled endpoints. Each completed
iteration has total weight 1 within 10⁻¹².

Keep two distinct relationships for each segment.

- **Coordinate ancestry.** The path to segment 14 in iteration 4 is
  `(1, 3) → (2, 14) → (3, 17) → (4, 14)`. Join by run, iteration and
  segment ID. For 9980 parent links the maximum coordinate mismatch was
  0.00009632 in the stored progress coordinate. The [fixture configuration](https://github.com/westpa/westpa/blob/ba24cf1095aaf52bd3264f9ef84cfe16eb267871/tests/refs/west_ref.cfg)
  uses four decimal places of precision. Equality of floating-point
  coordinates would lose valid links.
- **Weight transfer.** Segment 14 receives a combined weight of 0.03733333
  from segments 0, 16, 17 and 19 in iteration 3. Only segment 17 continues
  the observed path. In total 1652 segments have multiple weight contributors.
  Keep the [weight transfer graph](https://github.com/westpa/westpa/blob/ba24cf1095aaf52bd3264f9ef84cfe16eb267871/src/westpa/core/data_manager.py)
  alongside the path. Contributor IDs alone need not specify how a parent
  weight was split.

A first saved-run adapter should expose completed segments, weights,
parents, contributors, endpoints, progress coordinates and available
structure references. Preserve initial-state references and recycling
boundaries. A progress coordinate alone cannot identify molecular atoms.
Raw counts from the Metabasis pilot would ignore resampling weights.

### Recycling and missing iterations

The [flux check](../devtools/studies/check_westpa_flux.py) matches all 39
recycled endpoint IDs and weights against the [saved w_succ output](https://github.com/westpa/westpa/blob/ba24cf1095aaf52bd3264f9ef84cfe16eb267871/tests/refs/w_succ_ref.txt).
The `bound` target at 1.2 is active in all 50 completed iterations.
The total arriving weight is 4.97842224824 × 10⁻¹⁵. Its mean per
completed iteration is 9.95684449649 × 10⁻¹⁷. The fixture alone does
not establish a stationary rate or a physical first-passage time.

In WESTPA 2022.16 the [flux extractor](https://github.com/westpa/westpa/blob/ba24cf1095aaf52bd3264f9ef84cfe16eb267871/src/westpa/cli/tools/w_fluxanl.py#L55-L128)
reads transfers from the following iteration. It returned only iterations
40–50 here. The mean over those rows is 4.52583840750 × 10⁻¹⁶, a factor
of 50/11 higher. In a second case the target remained active for eight
iterations with unit arrivals every second iteration. The extractor
returned only iteration 8, losing three of the four arrivals. This
reproduces [WESTPA #630](https://github.com/westpa/westpa/issues/630).

Require complete iteration IDs and target history. Reconcile events with
the original endpoints and transfers before averaging. Filling absent
rows blindly with zeros also loses mass. The script records the affected
version's exact behavior so a change prompts a fresh comparison.

### First passage with immediate recycling

The synthetic chain starts in A. At each 2 ps step A moves to I with
probability 1/4. I moves to A or to the sink with probability 1/4 each.
Remaining probability stays put. Every arrival returns immediately to A.
Solving the transient first-step equations gives mean first-passage
times of 24 ps from A and 16 ps from I.

Independently, forward propagation gives arrival probability
`(1 − 0.25^(i−1)) / 12` at step i. The study splits each nonzero
arrival into contributions of 1/4 and 3/4 and saves the transfers through
`WESTDataManager`. WESTPA reads the recorded flux back from HDF5. The
last ten steps of 40 give 1/24 ps⁻¹ and a reciprocal of **24 ps**.
The first three steps fail the stationary check. This is an exact
transfer-record test. It does not exercise stochastic walker propagation
or establish uncertainty for an experimental rate.

## Multistate inputs and target weights

The [multistate study](../devtools/studies/check_multistate_inputs.py)
tests whether observations retain their identity across file formats,
state sorting and reweighting. Four iterations of three replicas give
four samples from state 0 and eight from state 1. The exact odds of
`x=0` versus `x=1` are 3:1 and 1:3 in the two states. The unsampled
target has odds 2:1. The five observations at zero must each receive
weight 2/15 and the seven at one must each receive 1/21.

All three routes recovered a population of **2/3** at zero. After reversing
the sort, both basins retained the exact replica and iteration indices.
The first two routes use LandscapeMT's PyMBAR adapter. The third computes
its own weights and compares them with the adapter's result.

| Route | What the check establishes | Limit |
| --- | --- | --- |
| OpenMMTools `MultiStateReporter` | A NetCDF round trip preserves assignments, reduced potentials, the evaluation mask and the unsampled target. LandscapeMT rejects an unset required mask entry even if the stored energy is finite. | The reader covers ReplicaExchange 0.2 with explicit flags. The reporter API is experimental. |
| alchemlyb `extract_u_nk` | Two synthetic GROMACS XVG files in kJ/mol at 300 K give the expected reduced potentials. Reading windows in reverse order with overlapping time axes tests the file and row mapping. | These are well-formed, single-lambda files with filtering disabled. The target and original row IDs come from the reference case. |
| FastMBAR `log_prob_mix` | Normalizing `exp(-u_target - log_prob_mix)` with a stable softmax gives the same per-frame probabilities as PyMBAR. | The solver receives complete arrays. Overlap policy and correlated-sample uncertainty need separate checks. |

The [OpenMMTools alanine dipeptide archive](https://github.com/choderalab/openmmtools/blob/f6fe77ad09a1122ffe87e29e5b76a4c2761b5be2/openmmtools/data/reporter-examples/alanine_dipeptide_legacy.nc)
provides a separate reader check. It contains three iterations of one
replica. All 20 states have evaluated energies, yet every sample came from
state 0. Derive sample counts from the assignments and check completeness
from the evaluation mask. This archive alone cannot validate exchange
between sampled states.

### FastMBAR and PyMBAR on CPU

Each harmonic state contributes 512 independent normal samples of unit
variance. The centers span −2 to 2, with a target centered at 0.25 and
random seed 98. The table reports differences between solvers. The last two
columns give median process CPU time in milliseconds and the interquartile
range for fitting sampled states and obtaining pairwise free-energy
differences and standard errors.

| States | Samples | Target mean | Sum of absolute weight differences | Max Δf discrepancy | Max standard error discrepancy | PyMBAR (ms) | FastMBAR (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 3584 | 0.281098 | 8.97 × 10⁻⁹ | 9.30 × 10⁻⁸ | 3.70 × 10⁻⁹ | 44.23 (44.15–44.71) | 8.40 (8.16–8.48) |
| 21 | 10752 | 0.252223 | 1.15 × 10⁻¹⁰ | 1.46 × 10⁻⁹ | 3.39 × 10⁻¹¹ | 417.50 (416.36–421.83) | 55.03 (53.40–55.81) |

The [timing procedure](../devtools/studies/_timing.py) alternates the
two fits for 12 repetitions each after checking agreement. The run used
one core of the same Xeon, one numerical thread, PyMBAR without JAX and
FastMBAR's Newton solver with CPU PyTorch. Imports, data preparation
and target weight calculations are outside the timer. The solvers use
their own stopping criteria. GPU performance remains unmeasured.

### Molecular exchange and sparse checkpoints

The [exchange study](../devtools/studies/check_exchange_frames.py) runs
OpenMMTools' [replica exchange sampler](https://github.com/choderalab/openmmtools/blob/f6fe77ad09a1122ffe87e29e5b76a4c2761b5be2/openmmtools/multistate/replicaexchange.py)
on alanine dipeptide in vacuum. The two replicas sample 300 and 340 K.
The reporter evaluates 320 K without sampling it. With 26 iterations
of 25 Langevin steps and an initial record, the archive has 54 energy
rows. Saving structures every third iteration yields 18 structures at
iterations 0, 3, …, 24. Iterations 25 and 26 have energies only.

Re-evaluating the saved, single-precision coordinates on the OpenMM
Reference platform reproduced all three reduced potentials to within
0.001. Shifting the coordinates by one checkpoint broke agreement.
After excluding the two copies of the initial condition, the fit used
eight frames per state. The script checks wrapped φ angles from MolSysMT
against MDTraj to within 2 × 10⁻⁶ radians. Each basin retains the original
replica and iteration after regrouping for MBAR. NumPy seeds the neighbor
proposals. OpenMM chooses the Langevin seeds, so actual swap counts and
angles vary. This short run tests provenance only.

The [LandscapeMT reader and fit](../docs/content/benchlab/benchmarks/saved_multistate.md)
were checked against these reporter outputs and a second fit using
recomputed energies in replica-major order. The reader only needs
netCDF4. OpenMMTools and OpenMM are needed to generate the reference run.

### Molecular umbrella refits

The [molecular comparison](../devtools/studies/check_molecular_windows.py)
uses PyMBAR's [26-window valine torsion example](https://github.com/choderalab/pymbar/blob/cf12100f8fc42fcdcda4f00c3a5094d530de5f2f/examples/umbrella-sampling-fes/README.md)
at 300 K. Of 13026 recorded angles, 289 fall outside ±180°. Two
independent minimum-image calculations check the periodic restraint
energy with spring constants in kJ/mol/rad². Each window contributes
its first 500 of 501 frames, spaced by 0.2 ps. Each of five refits
omits one matched block of 100 frames from every window.

| Quantity | Result |
| --- | ---: |
| PyMBAR overlap, full fit | 0.00918303 |
| PyMBAR weight effective sample size, full fit | 2037.82 |
| PyMBAR fraction with absolute wrapped angle ≥120° | 0.86226869 |
| Largest population discrepancy across six fits | 1.113 × 10⁻⁶ |
| Jackknife standard error with PyMBAR | 0.05347600 |
| Jackknife standard error with FastMBAR | 0.05347616 |

**The weight comparison missed its target.** The sum of absolute
differences ranged from 1.12 × 10⁻⁶ to 2.23 × 10⁻⁶, exceeding the
harmonic test's 10⁻⁶ threshold in all six fits. One MBAR self-consistency
update changed the weights by at most 1.04 × 10⁻¹⁴ for PyMBAR and
2.95 × 10⁻⁸ for FastMBAR Newton. The script reports the failed weight
criterion separately from its checks on the observable and jackknife
error. Pass `--require-weight-agreement` to make a missed threshold a
nonzero exit. Keep PyMBAR as the reference. The overlap falls below the 0.01
threshold used in the synthetic stress test. This diagnostic run uses
the adapter's default connectivity check. The block comparison measures
sensitivity to omitted data and does not establish independent sampling.

### Periodic window selection

On 2026-12-28 the [public window definition](../docs/content/periodic_umbrellas.md)
reproduced the PyMBAR column above to the reported precision, including
the five-block standard error. The FastMBAR figures retain their earlier
comparison run. The [periodic study](../docs/content/benchlab/benchmarks/periodic_umbrellas.md)
gives the separate selection experiment, the two-angle reference and the
outcomes of all six selection rules. For the automatic choice, PyMBAR
selected initial offsets between 0 and 425 frames. Conditional on the
selected rows, the fit only checks thermodynamic connectivity.

The [fixed sampling design](../devtools/studies/check_periodic_windows.py)
uses independent draws on a torus. The [alanine tutorial](../docs/content/cookbook/periodic_umbrellas.ipynb)
uses correlated structures from the OpenMM Reference platform. Both
keep the generating state and source rows through the PyMBAR fit.
The new OpenMM force and GROMACS parameter block also reproduced the
direct errors in the [static torsion table](#periodic-dihedral-and-molecular-mapping).

These CPU checks used the [static study environment](#running-the-static-force-study)
with PyMBAR 4.2.0. Run the commands sequentially. The local checks used
one logical CPU, one thread per native library and a 65 s command limit.
The sensitivity route requires neither Torch nor FastMBAR.

```bash
python -B devtools/studies/check_periodic_windows.py
python -B devtools/studies/check_molecular_windows.py \
    "$HOME/repos@others/pymbar/examples/umbrella-sampling-fes/data" --sensitivity
python -B devtools/studies/check_bias_forces.py --case dihedral \
    --gmx /path/to/gmx_d --routes analytic openmm gromacs
```

## Reproducing the checks

### Umbrella sampling and weighted ensemble

Use a development installation of LandscapeMT with PyMBAR 4.2.0. The
comparison imports bussilab 0.0.52 and runs a supplied Grossfield 2.1.1
executable. The archive check uses WESTPA 2022.16 and h5py. Each study
runs independently. The following commands assume the reviewed checkouts
under `$HOME/repos@others` and a working directory at the LandscapeMT root.
With the remaining scientific dependencies present in the development
environment, these commands build a local 1D executable and install the
two additional wheels in a temporary directory. The checkouts stay
unchanged. Omit the wheel step if WESTPA is already installed.

```bash
refs="$HOME/repos@others"
work=$(mktemp -d)
src="$refs/wham"
cc -O2 -I"$src/wham" "$src"/wham/{wham,file_read,histogram,bootstrap}.c \
    "$src"/nr/{ran2,locate}.c -lm -o "$work/wham"
python -B -m pip install --only-binary=:all: --no-deps --target "$work/site" \
    westpa==2022.16 blessings==1.7
PYTHONPATH="$refs/py-bussilab${PYTHONPATH:+:$PYTHONPATH}" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -B devtools/studies/compare_umbrella_estimators.py --wham "$work/wham" --timings
PYTHONPATH="$work/site${PYTHONPATH:+:$PYTHONPATH}" \
    python -B devtools/studies/check_westpa_flux.py "$refs/westpa/tests/refs/west_ref.h5"
```

The negative overlap check deliberately emits `LMT-E030`. Timing is optional.
The recorded run used CPython 3.14.10, NumPy 2.5.5, SciPy 1.18.1 and h5py
3.16.0 on Linux x86-64. The four inspected PyMBAR modules matched the
installed files byte for byte. WESTPA and blessings 1.7 were loaded from
temporary wheel installations. The WHAM executable was built with `cc -O2`
using the source list in its build file. Compilation warned about a null
stream on the file-open failure path in [wham.c](https://github.com/agrossfield/wham/blob/b9a17f34396af72448119745adb3b0b639e8e255/wham/wham.c#L513-L529).
The successful runs used writable temporary output directories. These
checks cover development experiments only.

### GROMACS and PLUMED commands

Use the same Grossfield executable and bussilab checkout as above.
The runs used conda-forge Linux x86-64 builds of GROMACS 2026.3
(`nompi_h26635d9_100`, mixed precision, SSE2) and PLUMED 2.10.3
(`nompi_hc139f64_100`) with FFTW 3.3.11 and GSL 2.9. Supply the
executable paths available on the local system. Both studies create
temporary inputs and remove them on exit. The PLUMED study needs
`pesmd` and can run independently of the WHAM programs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$refs/py-bussilab${PYTHONPATH:+:$PYTHONPATH}" \
    python -B devtools/studies/compare_umbrella_estimators.py \
    --wham "$work/wham" --gmx "$(command -v gmx)"
python -B devtools/studies/check_plumed_metad.py --plumed "$(command -v plumed)"
python -B devtools/studies/check_plumed_metad.py --plumed "$(command -v plumed)" --steps 200000
```

The WESTPA flux study also executes the original archive checks. To
reproduce those alone, use `check_westpa_archive.py` with the same path.

### Running the static force study

Run the [analytic regression](../tests/test_bias_forces.py) from the
checkout with the standard test dependencies. The study command accepts
any subset of the listed routes and defaults to `analytic`. Each
requested route must succeed. Only GROMACS routes need `--gmx`.

```bash
python -B -m pytest --receptor=llm tests/test_bias_forces.py
python -B devtools/studies/check_bias_forces.py
```

The [five-route comparison](#static-distance-control) used Linux x86-64,
an Intel Xeon E5-2630 v4, CPython 3.14.10 in `MolI_dev@3.14`, NumPy
2.5.5 and PyUnitWizard `0.29.5+5.g4b68ca4`. The run used two logical
CPUs, a single rank and one thread per GROMACS process, with a 30 s
limit per command. All force calculations ran on the CPU.

- OpenMM `8.6.1 py314h9eae95d_1` reported `8.6.1.dev-b399af4`.
  The [openmm-plumed 2.1 source](https://github.com/openmm/openmm-plumed/tree/295e1880a9b24ba18a12a1841f4559b118b4a256)
  was built separately against this installation.
- GROMACS `2028.0-dev-20261201-05a553d-dirty-unknown` was the
  [MolI double-precision build](https://git.uibcdf.org/MolI/gromacs-integration/src/commit/e2d4c4cf6a11fff9cd293d398178d0335553827d/README.md#full-restart-build-on-ixtlilton)
  with local patches on `05a553da8ab70cec2657bb669adbc3927ba42d64`,
  thread-MPI and Colvars 2026-09-10.
- Both PLUMED startup logs identified the same `libplumedKernel.so`
  from conda-forge `plumed 2.10.3 nompi_hc139f64_100`. The separate
  prefix also contained `fftw 3.3.11 nompi_ha3e756b_102` and
  `gsl 2.9 h3cd6761_0`.

With a compatible `openmmplumed` already installed, go straight to the
run command. Otherwise, the following Linux build keeps the plugin
outside the active OpenMM environment. Set `src` to the source revision
above and `prefix` to the PLUMED installation. The local build used
CMake 4.5.2, GNU C++ 15.2.0 and SWIG 4.5.1.

```bash
src=/path/to/openmm-plumed
prefix=/path/to/plumed-prefix
work=$(mktemp -d)
cmake -S "$src" -B "$work/build" -DOPENMM_DIR="$CONDA_PREFIX" \
    -DPLUMED_LIBRARY_DIR="$prefix/lib" -DPLUMED_INCLUDE_DIR="$prefix/include/plumed" \
    -DCMAKE_INSTALL_PREFIX="$work/local" -DPLUMED_BUILD_PYTHON_WRAPPERS=ON
cmake --build "$work/build" --target OpenMMPlumed --parallel 1
(
    cd "$work/build/python" || exit 1
    swig -python -c++ -o PlumedPluginWrapper.cpp -I"$CONDA_PREFIX/include" "$src/python/plumedplugin.i"
    python -B setup.py build_ext --inplace
)
export PYTHONPATH="$work/build/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$work/build:$prefix/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Run from the repository root with `prefix` set to the PLUMED installation.
The study creates a separate temporary working directory for each
GROMACS route. Keep the console output for the loaded versions and
indices of the largest errors.

```bash
export PLUMED_KERNEL="$prefix/lib/libplumedKernel.so" PLUMED_ROOT="$prefix/lib/plumed"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1
python -B devtools/studies/check_bias_forces.py --gmx /path/to/gmx_d \
    --routes analytic openmm openmm-plumed gromacs gromacs-plumed gromacs-colvars
```

### Multistate data and solvers

The following commands assume the same development environment and the
OpenMMTools checkout linked above, including its example and checkpoint
files. The run used OpenMMTools 0.27.1+1.gf6fe77a, OpenMM 8.6.1, netCDF4
1.7.5 and pandas 3.1.1. It loaded [mpiplus v0.0.3](https://github.com/choderalab/mpiplus/tree/9f4823db4ded7f7debf2a6688b79d90fdda86286)
and the additional wheels from a temporary directory. The FastMBAR solver
and alchemlyb GROMACS parser in the wheels matched the linked sources byte
for byte. OpenMMTools emitted a Python 3.14 warning about a return inside
a `finally` block in `storage/iodrivers.py`.

```bash
refs="$HOME/repos@others"
work=$(mktemp -d)
git clone --depth 1 --single-branch --branch v0.0.3 \
    https://github.com/choderalab/mpiplus.git "$work/mpiplus"
python -B -m pip download --only-binary=:all: --no-deps -d "$work/wheels" \
    --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
python -B -m pip install --only-binary=:all: --no-deps --target "$work/site" \
    "$work"/wheels/torch-*.whl FastMBAR==1.4.6 alchemlyb==2.5.0 \
    sympy==1.14.0 mpmath==1.3.0 fsspec==2026.9.0 loguru==0.8.0 pyarrow==27.0.0
PYTHONPATH="$work/site:$work/mpiplus:$refs/openmmtools${PYTHONPATH:+:$PYTHONPATH}" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1 \
    python -B devtools/studies/check_multistate_inputs.py openmmtools alchemlyb fastmbar --timings
PYTHONPATH="$work/mpiplus:$refs/openmmtools${PYTHONPATH:+:$PYTHONPATH}" \
    OPENMM_CPU_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -B devtools/studies/check_exchange_frames.py
PYTHONPATH="$work/site${PYTHONPATH:+:$PYTHONPATH}" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -B devtools/studies/check_molecular_windows.py \
    "$refs/pymbar/examples/umbrella-sampling-fes/data"
```

For `check_multistate_inputs.py`, select any subset of the three provider
names. Only `fastmbar` uses `--timings`. The exchange study also uses
MolSysMT, PyUnitWizard and MDTraj 1.11.2. Remove the temporary installation
directories after inspecting the results.
