# Enhanced sampling and conformational exploration with OpenMM and GROMACS

**Research and development plan · 2026-12-28.** This plan connects
[reweighting saved simulations](SCIENTIFIC_PLAN.md#phase-3-reweighting-saved-simulations)
with [adaptive sampling](SCIENTIFIC_PLAN.md#adaptive-and-replica-exchange-execution).
It describes experiments and design choices. The [optional engine review](optional_engine_review.md)
lists what users can run through LandscapeMT today.

[Development sequence](#development-sequence) ·
[Protocol design](#what-a-protocol-must-describe) ·
[BenchLab experiments](#benchlab-experiments) ·
[Coordinate discovery](#coordinate-discovery) ·
[Adaptive exploration](#adaptive-exploration) ·
[Local implementations](#when-to-develop-a-local-implementation)

**How should LandscapeMT spend the next unit of simulation time?**
Given a scientific question, observations and a budget, decide whether
to extend a run, select another starting structure, change the bias or
stop. Measure what that decision adds to our knowledge of the landscape.
A better population estimate, discovery of a previously unseen basin
and evidence of a hidden slow process each call for a different test.

The first molecular objective is to bias the backbone angle φ of alanine
dipeptide and recover the **joint equilibrium distribution of φ and ψ**.
Trace each estimate to its structures, check the forces that produced
them and compare the population estimates and their uncertainties with
an independent reference.

**Next, replay an interrupted adaptive round.** The [funnel study](#first-comparison)
found gains in basin discovery for least counts and a directed FAST policy.
The [AdaptiveBandit study](ADAPTIVE_SAMPLING_PLAN.md#adaptivebandit-decisions-and-evidence)
shows that the model used to score actions can change the search outcome.
Test model estimates, retries and changing partitions. Keep the
[population accuracy question](#a-decision-at-the-end-of-a-round)
separate.

Five implementations passed the [static pair check](#one-harmonic-restraint)
and four passed the [shared-atom check](#a-difference-of-distances).
Five passed the [torsion check](../docs/content/benchlab/benchmarks/periodic_dihedral.md).
The native GROMACS transformation needs a separate
[derivative check](EXTERNAL_METHODS.md#gromacs-transformation-step) on
each candidate build. Reuse the [known joint distribution](#a-joint-distribution-with-known-probabilities)
before adding [a bias that changes with time](#depositions-and-restarts).
Use the [starting frame selector](../docs/content/starting_frames.md)
for the uniform baseline in the [adaptive sampling experiment](#adaptive-exploration).

## Decisions and open questions

- **OpenMM and GROMACS integrate the molecular dynamics.** A study selects
  its engine and bias implementation separately. Keep that choice in the
  result and report unsupported combinations before launching dynamics.
- **LandscapeMT owns the scientific protocol.** Specify what to sample,
  which quantity to estimate, how the bias evolves and when to collect
  evidence. Keep those definitions usable across implementations. A
  common definition can have different levels of support on each engine.
- **Use PLUMED as a reference and an optional implementation.**
  Compare it with existing engine features and Colvars before maintaining
  a new force calculation. Saved results should remain analyzable with
  just the readers and estimators they need. Use analytic controls to
  detect errors shared by two engines running the same bias library.
- **Expose the reusable calculation.** The [public bias API](../docs/content/bias.md)
  evaluates a static harmonic restraint on ordered atoms. The
  [Cookbook](../docs/content/cookbook/index.md) uses it on saved coordinates
  and connects the resulting energies to PyMBAR. BenchLab owns the test
  poses and engine comparisons. The [window definition](../docs/content/periodic_umbrellas.md)
  produces an OpenMM force, a GROMACS pull section and energies for saved
  observations. Simulation scheduling and time-dependent protocols remain
  separate work.

For each method and engine, decide separately whether we can generate
the bias, resume a run, reconstruct a profile along the biased coordinate
and reweight another observable without PLUMED. A final bias grid might
support the profile while the history needed for the other observable
is missing. Record each capability as demonstrated, failed or untested,
with the version, input and result that justify it.

## Development sequence

These ten stages describe work within this plan. The broader
[scientific phases](SCIENTIFIC_PLAN.md#development-priorities) retain their
own numbering. Dependencies apply to the capability under study. A
restraint can proceed on one engine while a second is being evaluated.
Optimization follows a measured need. Selecting new starting structures
can advance independently of new force methods.

| Stage | Builds on | Deliverable | Evidence for the decision |
| --- | --- | --- | --- |
| 0. Compare implementations | Existing studies | Capability table for OpenMM, GROMACS, PLUMED and Colvars | For each claimed operation, record the exact route and a runnable example. Keep source inspection distinct from execution. |
| 1. Define collective variables | 0 for the selected engine | Distance, dihedral and a composed variable with atom maps | Recover every atom identity. Compare values and Cartesian derivatives on the same frames, including the periodic seam. |
| 2. Represent biases and schedules | 1 | Harmonic restraint and a replayable sequence of observations and updates | Reproduce the [static distance results](#one-harmonic-restraint) and preserve every event under repeated force calls. |
| 3. Sample fixed windows | 2 | Periodic umbrella study with PyMBAR and an independent reference | Recover the known joint probabilities, identify the distorted sample and reject disconnected windows. |
| 4. Change a bias in time | 2 and a known equilibrium target | Moving restraint with a work record and a separate Gaussian deposition study | Recover the equilibrium profile from repeated pulls within the error budget. Verify the analytic two-hill ratio and every event on restart. |
| 5. Compare adaptive biases | 3 and the relevant update test from 4 | Well-tempered metadynamics comparison followed by individual OPES, ABF, eABF and AWH studies | Compare forces or method-specific updates, population error and cost at matched conditions. Identify which observables can be reconstructed. |
| 6. Coordinate replicas and walkers | 3 for fixed windows, 5 for evolving biases | Known exchange schedule and separate shared-bias replay | Recover every accepted and rejected swap, source structure and contribution to shared history across a restart. |
| 7. Optimize measured bottlenecks | A validated reference from 1–6 | Accuracy and cost curves for a candidate kernel or engine adapter | Preserve the reference error bounds and show an end-to-end benefit including data movement and setup. |
| 8. Discover coordinates | 1 and independent trajectories | A learned or optimized coordinate compared with a simple physical one | Evaluate on unseen trajectories. Pass derivative checks before using the coordinate to bias a run. |
| 9. Direct exploration | 1, a validated observable and segment execution | Reproducible choices of initial structures, protocols, budgets and stopping decisions | Replay each decision from the available history. Compare independent campaigns with fixed policies at equal cost. |

### Acceptance criteria

Before a comparison, record the observable, reference, precision, hardware,
independent sampling unit, resource limit and allowed error. Choose the
error from the scientific use of the result. Numerical checks use an
absolute tolerance near zero and a relative tolerance elsewhere. Record
the largest discrepancy and the input that produced it. Identity and
event counts must match exactly.

For population accuracy, choose bins or basins and a tolerance $\epsilon$
in probability units. Include uncertainty in the reference when estimating
the error across independent repetitions. For the first studies, use a
predeclared 95% interval. Accept equivalence when the upper bound on
absolute error is below $\epsilon$. An interval entirely above it indicates
failure. An interval touching or crossing it leaves the comparison
unresolved. Check interval coverage and premature stopping on synthetic
repeats. Retain runs that exhaust the budget without a decision.

### Choice of implementation

These are candidates for comparison. Each row needs its own evidence.
The [source review](EXTERNAL_METHODS.md#bias-implementations-in-molecular-engines)
explains the differences between the routes. The
[research priorities](EXTERNAL_METHODS.md#enhanced-sampling-research-priorities)
pair each additional method with a question and comparison.

| Scientific task | OpenMM | GROMACS | What LandscapeMT should test or develop |
| --- | --- | --- | --- |
| Select new starting structures between runs | Prepared simulations | Prepared runs | Select from measured coverage or uncertainty, preserve ancestry and compare with uniform selection. This needs no added force. |
| Static umbrella windows | Harmonic or custom forces | Pull code | Define window centers and stiffnesses, check forces against PLUMED restraints and fit the target with PyMBAR. |
| Moving restraint | Time-dependent parameters with a specified update schedule | Pull code with a moving center | Record work increments, the initial ensemble and the schedule. Validate nonequilibrium reconstruction separately. |
| Well-tempered metadynamics | OpenMM `Metadynamics` or `openmm-plumed` | Colvars or PLUMED | Compare event histories, saved weights and joint basin populations in (φ, ψ). |
| Conventional metadynamics | PLUMED first | Colvars or PLUMED | Verify constant hill heights and the corresponding estimator independently of the well-tempered case. |
| On-the-fly probability enhanced sampling (OPES) | PLUMED `OPES_METAD` | PLUMED `OPES_METAD` | Study probability estimation, kernel compression and restart state. Establish a reference before considering a local implementation. |

Treat [GROMACS AWH](https://manual.gromacs.org/2026.4/reference-manual/special/awh.html)
and [Colvars adaptive biasing force](https://colvars.github.io/gromacs-2026/colvars-refman-gromacs.html)
as distinct methods for future comparisons of sampling efficiency.
Replica exchange has its own [state and replica bookkeeping](SCIENTIFIC_PLAN.md#adaptive-and-replica-exchange-execution).

## What a protocol must describe

### Collective variables and forces

Use MolSysMT for the molecular system, selections, ordered atom groups,
periodic geometry and trajectory access. Resolve a selection once against
the prepared system. Keep the mapping from molecular atoms to engine
particles and to each output selection. Check the order explicitly when
an engine adds particles or an input language numbers atoms from one.

LandscapeMT selects the collective variables (CVs) for a scientific
question. Each definition includes its domain, unit, periodicity, sign,
atom order, mass weighting and treatment of the periodic cell. Begin with
a pair distance and an ordered dihedral. Distinguish three uses.

1. **Measure** a quantity on saved structures.
2. **Choose** the next starting structures using a measured quantity.
3. **Bias** the dynamics through a differentiable quantity.

A discrete basin label from a Metabasis analysis can guide the second
operation. To use a smooth approximation for the third, validate its
definition and gradient separately. For a bias energy $V$ on CVs $s_j$,
the additional force on particle $i$ is

$$
\mathbf{F}^{\mathrm{bias}}_i =
-\sum_j \frac{\partial V}{\partial s_j}
        \nabla_{\mathbf r_i}s_j .
$$

The engine or its coupled provider evaluates this force whenever the
integrator requests it. Verify the cell derivative and the engine's
virial convention before extending a fixed-box result to pressure coupling.
Keep the first molecular study at fixed volume.

#### From a molecular definition to an engine input

Write down the expression and its inputs before translating it. Work
through the following cases in order.

1. **Primitives.** For each distance, angle, torsion or contact record
   ordered atom identities, any reference structure and the imaging
   convention. Evaluate the saved frames with MolSysMT. Reorder the
   topology deliberately and verify that remapping restores the values.
2. **Composition.** Combine primitives with explicit mathematical
   operations and dimensional checks. Record shared inputs once. Start
   with the vector $(\cos\phi,\sin\phi)$ and the periodic energy
   $K[1-\cos(\phi-\phi_0)]$. Check continuity of both energy and force
   across the angular seam. This energy differs from a wrapped quadratic
   restraint away from its minimum.
3. **Vectors and models.** Track component order, shape, scaling and
   units. For a learned CV, include the feature calculation, model
   revision, weights, preprocessing, training domain and a held-out test.
   Test invariance to translations, rotations or atom permutations only
   where the definition requires it.
4. **Differentiation.** Propagate the derivatives of the scalar bias
   through all components back to atoms. Compare analytic derivatives,
   automatic differentiation and directional finite differences at
   regular points. Include shared atoms, a vanishing distance and a
   collinear quartet. Report singular or discontinuous configurations
   explicitly. Keep measurements with unavailable derivatives out of
   force calculations.
5. **Translation.** For each supported expression record the actual
   OpenMM force or table, GROMACS pull definition, Colvars configuration
   or PLUMED actions. Compare each translation with the same physical
   inputs. Reject unsupported operations, units and periodicity combinations
   before running. Preserve the resolved input for replay.

The [difference of distances](#a-difference-of-distances) illustrates
why a composed variable needs its own derivative check. A uniform
scaling error can preserve force balance and rotational symmetry.

### Bias models and updates

Describe a protocol in terms of the quantity evaluated, the information
that changes it and the estimator that can interpret the output. Combine
rows when needed. A learned coordinate can participate in either a fixed
umbrella or an evolving metadynamics bias.

| What changes | Examples | What to retain and test |
| --- | --- | --- |
| Nothing within a window | Harmonic umbrella | Center, stiffness, boundary convention and energy in every contributing window. Verify the force sign and reduced potentials. |
| A prescribed parameter | Moving restraint | Parameter path, update order and work increments. Reversing the path must reverse the protocol ordering. |
| The deposition history | Metadynamics | Centers, heights, widths, grid and history before and after each event. Compare with direct Gaussian sums. |
| An estimated distribution | OPES, adaptive biasing potentials | Density, normalization, compression settings, regularization and state for restart. Measure error in the low-density regions. |
| An estimated mean force | Adaptive biasing force (ABF), extended-system ABF (eABF) | Force samples and counts by bin, integration convention and any auxiliary variables. Check the physical marginal separately from the auxiliary distribution. |
| Other trajectories | Multiple walkers, bias exchange | Which walker wrote and received each contribution, communication times, exchange attempts and state assignments. |
| A trained representation | Learned CVs used for biasing | Freeze a model within each initial trial. Treat retraining as a new protocol segment and retain the former model. |

Keep evaluation at a specified state separate from updating that state.
An analysis should be able to replay the energy on a saved configuration
without adding a hill, collecting a force sample or changing a counter.

### Time and state

Specify the integration step, observation interval, force evaluation,
bias update, output and checkpoint schedules separately. A force request
can occur several times at the same step. For each scheduled update,
retain enough information to reproduce the following sequence.

1. Identify the coordinates and the bias state used for the evaluation.
2. Record the CVs, bias energy, forces in validation runs and any log
   weight with the state that produced it.
3. Identify the event that changes the bias and the first evaluation
   to which that change applies. Record the state needed to continue.

Compare the actual order for each implementation. A checkpoint ties the
engine state, bias history, update counter and output boundary to the same
step. Preserve walker identity and shared history if multiple walkers are
added later. A restart with lost bias history starts a new experiment.

### Saved observations

Associate each value with its run, segment, replica or walker, original
step, physical time and source record. Keep the generating state separate
from the replica. Link a structure only when the mapping is unambiguous.
For example, with CVs every 10 steps and coordinates every 50, use the
matched subset to estimate a property calculated from coordinates.
Compute normalized weights again on that subset and report exclusions.
Retain the denser series for analyses that need only the recorded CVs.

Keep the trajectory in a format supported by MolSysMT. Evaluate H5MSM
with separate protocol records first. Preserve the engine inputs, atom
mapping, version and build, precision, temperature, seeds, time origin,
output intervals and restart boundaries. File order alone cannot resolve
a repeated time after a restart. For PLUMED `COLVAR` or Colvars trajectory
files, read the declared fields and check the recorded step or time against
the run schedule. Reject ambiguous matches. Keep the source rows available
for inspection even when a weight cannot be assigned.

| Available evidence | Supported analysis |
| --- | --- |
| Fixed equilibrium windows, generating states and evaluated reduced potentials | Use [multistate weights](../docs/content/benchlab/benchmarks/saved_multistate.md) with PyMBAR. Recompute counts after selection, check overlap and refit when resampling blocks. |
| A time-dependent bias with validated per-frame log weights | Use the protocol's reweighting rule on matched observations. Store the log weights before normalization and identify all bias contributions. |
| A metadynamics deposition record such as `HILLS` | Examine the bias history and compare the appropriate reconstruction with [PLUMED sum_hills](https://www.plumed.org/doc-v2.10/user-doc/html/sum_hills.html). Recovering a weight for another observable needs additional information. |
| Structures with an unknown bias or ambiguous time mapping | Report observed conformations and the missing information. Withhold corrected populations for the affected observations. |

For the [single-bias PLUMED example](EXTERNAL_METHODS.md#well-tempered-metadynamics),
prefer the saved `REWEIGHT_METAD` log weight. With the corresponding
`rbias` in molar energy units, the log weight is $\ell_i=\mathrm{rbias}_i/(RT)$.
Normalize with $w_i=\exp(\ell_i-\max\ell)/\sum_j\exp(\ell_j-\max\ell)$.
Check the temperature and units. The reduced-unit example has $k_BT=1$.
Neither a raw bias column nor a final free-energy grid supplies this
history. Treat other protocols according to their own estimators.

These weights support equilibrium observables under the assumptions of
the estimator. They cannot undo changes to transition times caused by
the bias. Validate the dynamics and kinetic estimator separately.

## BenchLab experiments

Run the controls below in order within the relevant method. Saved-data
work can proceed independently of engine installation. Use the
[BenchLab execution tiers](BENCHLAB_PLAN.md#execution-tiers-packaging-and-evidence-policy)
to separate small deterministic checks from molecular simulations.

For molecular exploration, the [small molecular benchmarks](MOLECULAR_BENCHMARKS.md)
start with [alanine tetrapeptide](../docs/content/benchlab/molecular/alanine_tetrapeptide/index.md).
Use its eight reference regions to test how the choice of collective
variables affects discovery. Evaluate adaptive restarts and continuous
bias in separate experiments with the same definition of a sustained visit.

### One harmonic restraint

Place two particles at $(0,0,0)$ and $(r,0,0)$ nm with no other
interactions. Restrain their separation with $V=k(r-r_0)^2/2$,
$r_0=0.30$ nm and $k=1000$ kJ mol⁻¹ nm⁻². Evaluate the configurations
without integrating.

| Separation in nm | Bias in kJ/mol | Force on particle 1 along x in kJ/mol/nm | Force on particle 2 along x in kJ/mol/nm |
| ---: | ---: | ---: | ---: |
| 0.25 | 1.25 | −50 | +50 |
| 0.30 | 0 | 0 | 0 |
| 0.35 | 1.25 | +50 | −50 |

The [BenchLab study](../docs/content/benchlab/benchmarks/bias_forces.md)
reproduced these values with an OpenMM harmonic bond, two single-atom
[GROMACS pull groups](https://manual.gromacs.org/2026.4/user-guide/mdp-options.html#mdp-pull-coord1-type),
a [PLUMED restraint](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_s_t_r_a_i_n_t.html)
on both engines and Colvars on GROMACS. It also checks oblique pairs,
periodic images, zero net and transverse forces and central differences
along all six Cartesian components. The [regression](../tests/test_bias_forces.py)
rejects a wrong length unit, reversed forces and misaligned observations.

Keep the [precision limits and energy sources](EXTERNAL_METHODS.md#static-distance-control)
with the results. Set tolerances independently for other precisions.
Each subsequent bias needs the same comparison between the Cartesian
forces received by the engine and the derivative of the recorded energy.
A scalar pull force alone cannot establish that the atom mapping is correct.

### A difference of distances

The [three-particle study](../docs/content/benchlab/benchmarks/distance_difference.md)
biases $s=d_{12}-d_{23}$ around +0.05 nm. Atom 2 must receive
contributions from both arms. The nonzero center makes reversing the
sign observable. Change the bend, rotate the system and translate the
shared atom by box vectors. Check all nine force components against the
analytic result and the negative energy gradient.

OpenMM with a compound bond, both PLUMED couplings and GROMACS with
Colvars passed. The [native GROMACS transformation](EXTERNAL_METHODS.md#gromacs-transformation-step)
missed the force tolerance on the tested build. Keep its failing case
and retest after upgrades. A direct GROMACS dihedral uses a different
geometry and needs independent qualification.

### A periodic coordinate and fixed windows

1. The [alanine check](../devtools/studies/check_alanine_restraints.py)
   recovered both quartets with MolSysMT and checked signed angles against
   OpenMM and [PLUMED driver](https://www.plumed.org/doc-v2.10/user-doc/html/driver.html)
   on 64 matched structures from the [alanine protocol](../docs/content/benchlab/molecular/alanine_dipeptide/matched_reference.ipynb).
2. The [public restraint tests](../tests/test_harmonic_restraint.py)
   check the +2° displacement from +179° to −179°, atom remapping,
   wrong order, collinear triples and the ambiguous antipode. The
   [benchmark](../docs/content/benchlab/benchmarks/periodic_dihedral.md)
   compares the Cartesian derivatives with five implementations.
3. The [window tests](../tests/test_periodic_umbrellas.py) check unequal
   counts, order, gaps, disconnection and the unrestrained target. For a
   shared Hamiltonian and temperature each reduced bias is $V_k(s_i)/(RT)$.
   Otherwise supply the full reduced potentials. On a torus, [12 independent
   sets](../docs/content/benchlab/benchmarks/periodic_umbrellas.md)
   passed the joint-mass criterion and the shifted ψ control failed it.
4. The [OpenMM tutorial](../docs/content/cookbook/periodic_umbrellas.ipynb)
   matches applied and reconstructed energies. The
   [valine comparison](EXTERNAL_METHODS.md#periodic-window-selection)
   measures sensitivity to selection. Molecular equivalence across engines,
   equilibrium coverage and interval coverage under repeated sampling
   remain open.

Report angle, energy and force errors separately. Check equilibration
and correlation within each continuous segment. For the primary
[PyMBAR fit](https://pymbar.readthedocs.io/en/stable/mbar.html), select
effectively independent samples and record their original indices.
Compare estimates across independent window sets. As a sensitivity
check, vary the discarded transient and the length of blocks omitted
from the original series. Redo sample selection, window counts and the
fit for each omission. Inspect the overlap matrix to locate weak
connections and decide where to add windows or extend sampling.

### A joint distribution with known probabilities

Before interpreting the alanine result, run the
[exact four-cell example](EXTERNAL_METHODS.md#correct-marginals-and-incorrect-joint-probabilities).
Two windows bias $x$ while the target is uniform in $(x,y)$. In the
negative control all four cells are occupied, both marginals are correct
and the overlap and weight concentration match the positive control.
The error lies in the conditional distribution of $y$ at fixed $x$.

With the target given, compute total variation
$D_{\rm TV}=\tfrac12\sum_b|p_b-q_b|$ over **all** bins, including those
missing in one distribution. Require 0 and 0.40 in the two examples
within $10^{-12}$. Withhold the target and check that the analysis gives
neither an absolute error nor a verdict of equilibration. The example
uses constructed counts. It supplies no information about time correlation.

The [conditional population diagnostic](../docs/content/conditional_populations.md)
compares aligned basin assignments and preserves the contributing source
pairs. The [exact regression](../tests/test_conditional_populations.py)
gives a distance of 0.40 in each common region with no target supplied.
Regions without support in either group yield NaN.

The [rotated double well](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/conditional_windows.md)
uses five windows on the misleading projection. For the primary strip
the mean between-start distance was 0.4893 with a 95% interval of
0.2304–0.7482 across eight independent window sets. The interval for
the longer runs straddled the threshold of 0.20. Compare both signed
differences and distances because sampling noise alone can increase TV.

The [alanine lesson](../docs/content/cookbook/starting_conformations.ipynb)
varies the width of the common φ interval and the observation duration
for two initial ψ values at each center. It verifies the energy and
source mapping. More independent paths and a molecular reference are
needed to estimate absolute error.

### A moving restraint

The [physical work study](../docs/content/benchlab/benchmarks/bias_history.md)
implements the harmonic control and compares three pulling speeds. The
[public lesson](../docs/content/cookbook/bias_updates.ipynb) includes the
low effective count at the highest speed.

Use an initially equilibrated harmonic system and move the restraint
center on a known schedule. For a discrete parameter change at fixed
configuration $q_n$, record work done on the system as
$V(q_n,\lambda_{n+1})-V(q_n,\lambda_n)$. State whether the change
precedes or follows propagation. Verify the sum against direct energy
differences and require zero work for a stationary center. Change the
order deliberately in a trajectory with nonzero displacements.

Repeat independent pulls at several speeds from the appropriate initial
ensemble. Use [Hummer–Szabo reconstruction](https://doi.org/10.1073/pnas.071034098)
and compare the profile with the equilibrium reference. Track sensitivity
to rare low-work trajectories. Resample entire pulls when computing
uncertainties. A displaced work record or unknown initial ensemble makes
the reconstruction unsupported.

### Depositions and restarts

The [single-walker comparison](../devtools/studies/check_bias_history.py)
checks prescribed steps on OpenMM Reference and GROMACS with PLUMED 2.10.3.
The [tests](../tests/test_bias_history.py) resume event histories around
depositions. The same study now also checks GROMACS checkpoints at
steps 5, 6 and 7. Selecting the pre-deposition row at step 6 matters
even when the physical configuration is repeated. Grid-dependent
normalization remains open.

Start from the [asymmetric double well](../devtools/studies/check_plumed_metad.py).
The saved PLUMED weights reproduced the histogram to within 10⁻¹¹ in
bin probability. Two longer runs still missed the exact left population
by about 0.037. Preserve both comparisons when moving to physical units.

For a single walker, use a prescribed sequence of CV values to isolate
the [well-tempered rule](https://doi.org/10.1103/PhysRevLett.100.020603)
from stochastic dynamics. At an eligible deposition, the new height is
$h=h_0\exp[-V_{\rm before}(s)/(R\Delta T)]$ for molar energies, with
$\Delta T=(\gamma-1)T$. A first test at 300 K with $\gamma=6$ uses
1500 K for the Colvars `biasTemperature`. Match the physical Gaussian
width, grid endpoints, interpolation, boundary behavior, first deposition
and interval. Record differences that cannot be removed by unit conversion.

For an exact check, start from zero bias and deposit twice at the same
coordinate with $h_0=RT$. The second hill has $\exp(-1/5)$ times the
height of the first, approximately 0.818731. Test the applied heights
before any rescaling for output. Repeat off the grid nodes to quantify
interpolation error.

Compare the first hills, the energy and derivative at probe coordinates
on either side of each update and any time-dependent normalization.
Reconstruct the bias from the recorded events using the provider's hill
convention. Test the following failure modes.

- Ask for energy and forces twice at one step. Count the actual deposits.
- Save observations at an interval that does not divide the deposition
  interval. Detect missing weights and a one-record time shift.
- Stop before, at and after a deposition. Resume from each checkpoint
  and compare with uninterrupted replay. Require the same events, without
  omissions or duplicates. Reject an unrelated or incomplete bias state.

Then run the φ experiment. Inspect each route's support for the
[time-dependent correction](https://doi.org/10.1021/jp504920s).
If the required history is unavailable, report that limit and evaluate
the one-dimensional reconstruction separately. A bias held fixed during
a later equilibrium production run permits a different estimator. Label
that production segment and check equilibration after freezing the bias.

### Replica exchange and multiple walkers

Use two replicas and two states with known reduced potentials. Supply
fixed uniforms so the reference sequence includes accepted and rejected
attempts. For swapping states $i,j$ between configurations $a,b$, compare
each decision with $\min(1,\exp[-\Delta])$, where
$\Delta=u_i(b)+u_j(a)-u_i(a)-u_j(b)$. Record assignments before and after
each attempt and which assignment generated each observation. Repeat with
a checkpoint at an attempt and with a missing coordinate record. Verify
the [saved structure mapping](EXTERNAL_METHODS.md#molecular-exchange-and-sparse-checkpoints)
and recompute PyMBAR counts from retained samples. Following one state
across swaps can jump between replicas. Keep exchange events visible to
kinetic analyses.

Use a different control for walkers sharing a bias. Script two writers,
one delayed contribution and a retry after a checkpoint. Identify events
by run, walker and sequence number. Record the history each walker saw
before a deposition. Verify that each contribution is incorporated once
and that replay reproduces the bias at fixed probe points. Compare a
delayed run with its own event order. A different synchronization schedule
can change well-tempered hill heights. Estimate uncertainty across
independent groups of walkers sharing no history.

### Equilibrium and useful sampling

Match the Hamiltonian, solvent, temperature, constraints, integration
settings and output selection. Compare static energies and forces on
common frames first. Compare independent stochastic runs by distributions.
Use distinct seeds and starting basins, vary the discarded transient and
record the physical length of each run.

Use quadrature for the double well. For alanine dipeptide, compare joint
(φ, ψ) bin masses on a fixed periodic grid with independent, unbiased
runs after checking their coverage. Report total variation, basin
populations and relative free energies with uncertainty. Include regions
of missing support. Choose the tolerable error for the intended observable
before comparing routes.

Without a reliable target, report evidence of poor sampling, including
dependence on the start, missing transitions and sensitivity to block
length. Follow
[LandscapeMT #7](https://git.uibcdf.org/MolI/landscapemt/issues/7)
and the [hidden slow coordinate](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/misleading_projection.ipynb)
for cases where runs agree while missing a basin. Report weight
concentration separately from time correlation for each observable.

## Coordinate discovery

Ask whether a different coordinate improves a specified measurement or
sampling decision. Start with a dihedral or distance on a molecule and
a known slow direction on the rotated double well. Use the same input
features and comparable training budgets when the methods allow it.

| Candidate | Information used to propose a coordinate | Test on unseen data |
| --- | --- | --- |
| [SGOOP](https://doi.org/10.1073/pnas.1600917113) | Spectral separation for trial order parameters | Vary the discretization and check that the slow process survives projection. |
| [Deep-LDA](https://doi.org/10.1021/acs.jpclett.0c00535) | Labeled metastable states | Verify separation of the known states and inspect the path between them for poorly resolved intermediates. |
| [Deep-TICA](https://doi.org/10.1073/pnas.2113533118) | Time-lagged features with the appropriate time convention | Compare slow modes with linear TICA at several lags and check recovery on independent dynamics. |
| [RAVE](https://doi.org/10.1063/1.5025487) | Reweighted training observations and iterative representation learning | Repeat from different starting ensembles and compare the resulting populations after reweighting. |
| [State predictive information bottleneck](https://doi.org/10.1063/5.0038198) (SPIB) | Prediction of a future state from the present configuration | Vary the prediction lag and initial labels. Test future-state probabilities on independent segments. |

Split data by independent trajectories or campaigns **before** fitting
feature scaling, selecting variables, assigning learned labels or tuning
any model. Keep related walkers and descendants together. For time-lagged
methods, exclude pairs that cross a gap, restart discontinuity or exchange.
Specify how the training method handles biased observations and time.
If that interpretation is unavailable, reserve unbiased runs for the
time-dependent calculation.

First compare projected coverage, slow-mode recovery or predictive accuracy
on held-out data. Then compare the best candidate with the physical CV in
fresh, equal-budget simulations. Require stable derivatives on the tested
domain and assess error in a common observable outside the training
objective. Preserve failed candidates and the cost of training.

**Active learning pilot.** Rank eligible starting structures by disagreement
among independently fitted models. Compare with uniform choices and the
[coverage policy](#first-comparison). Check that disagreement predicts
actual error on reserved data before using it to allocate simulation time.
Archive the selected structures, retrain between rounds and evaluate the
final model once on untouched campaigns. Keep network and kinetic
estimators with [Metabasis](SCIENTIFIC_PLAN.md#metabasis-as-an-optional-provider).

## Adaptive exploration

LandscapeMT should decide where to spend a limited simulation budget,
then measure the value of that decision. Begin with a choice between
existing structures. Introduce changes to the CV, bias and duration one
at a time so their contributions can be measured.

### First comparison

The [BenchLab record](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_sampling.md)
contains the results and data for this design. The inverse-count policy
missed the required margin against continuation on 48 pilots. Two additional
rankings, least counts and a FAST variant, passed both comparisons on
96 fresh pilots. The [Cookbook example](../docs/content/cookbook/adaptive_sampling.ipynb)
follows the decisions of a single campaign. The [methods review](ADAPTIVE_SAMPLING_PLAN.md)
covers the subsequent tests and the HTMD protocols that motivate them.

Use the [hierarchical funnel](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/index.md)
with a fixed set of basin definitions. Reserve the reference populations
and fine basin labels for evaluation. Give each policy the same initial
observations, a coarse partition of the coordinates, a fixed number of
segments per round and the same total integration time. Run the following
policies from matched starting pools with independent dynamic seeds.

1. Continue the original trajectories without reselection.
2. Select uniformly among eligible saved structures and start new segments.
3. Prefer poorly visited regions. Choose a nonempty coarse cell $c$
   with probability proportional to $1/(1+n_c)$, where $n_c$ counts
   observations at a common stride. Choose a saved frame uniformly within
   that cell. Save both probabilities. A cell with no structure cannot
   provide a starting point.

Score the fraction of reference basins reached as a function of total
simulated time. Count a new visit only after a trajectory actually enters
the basin. Exclude copies of starting frames and define a minimum dwell
time in advance. Report discoveries, revisits, time to first discovery
and replicate variability. Discovery time here measures search cost.
Use the [selected-start analysis](SCIENTIFIC_PLAN.md#estimation-from-selected-starting-conformations)
for separate questions about equilibrium and kinetics.

Use independent campaigns as the sampling unit. Estimate paired gains in
coverage relative to each baseline within matched starting pools. Prefer
a new policy if both lower confidence bounds exceed the predeclared
useful gain at the fixed budget, accounting for the two comparisons.
Inspect a held-out coordinate for losses. Repeat on the hidden
slow coordinate with a deliberately poor partition. A policy can spread
samples across that partition and still miss the other basin.

### A decision at the end of a round

The [sampling budget study](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/sampling_budget.md)
used the rotated double well with 16 fresh pilots. At 450,000 steps
per strategy, mean absolute population errors were 0.0952 for extension,
0.0576 for restarts balanced by the slow coordinate and 0.0474 for a
second restraint. The last two met the individual 0.10 accuracy criterion.
None of the simultaneous lower bounds on paired gains exceeded 0.02.
The [Cookbook](../docs/content/cookbook/sampling_budget.ipynb) uses
the measured estimates and the [public comparison API](../docs/content/sampling_comparison.md).

The [reproduction script](../devtools/studies/check_sampling_budget.py)
saves pilot frames, candidate masks, parent choices, inclusion probabilities
and child segments. Replaying the same seeds reproduced every recorded
array.

The [restart study](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md)
compared extension, uniform restarts and balanced restarts on 48 new
pilots. The [script](../devtools/studies/check_start_selection.py)
shares velocities and noise across the two restart rules. Balancing
eliminated one-sided starts in 17 of 240 windows. It reduced mean
absolute error relative to uniform selection by 0.0074 with a simultaneous
95% interval from −0.0214 to 0.0362. The two-point improvement criterion
remains unresolved. The study also measures how often parents share
a trajectory and how their descendants differ after the common discard.

The [pentalanine lesson](../docs/content/cookbook/starting_frames.ipynb)
uses the same selector with MolSysMT and six OpenMM trajectories. Retain
the selected source IDs, selection seed, child IDs and separate seeds for
velocities and propagation on each retry. The six short segments check
this mapping. A molecular population test still needs a reference.

| Observed evidence | Candidate action | Check in the next round |
| --- | --- | --- |
| Poor overlap between fixed windows | Add an intermediate window or extend a poorly sampled window | Repeat the overlap calculation and estimate the uncertainty in the target population. |
| Good overlap and start-dependent conditional populations | Seed different conformers at the same CV value or propose a second coordinate | Compare the conditional distributions on fresh trajectories. |
| Missing transitions between populated regions | Launch independent segments near observed boundaries | Check new connections while preserving the segment boundaries. |
| Repeated visits with little improvement in precision | Allocate more time to the dominant source of uncertainty | Compare the reduction in uncertainty per unit cost with an equal allocation. |
| Evidence outside a learned model's training domain | Collect independent validation data and suspend use of the model for biasing | Test the revised model on new data and recheck the gradients. |

For every round, save the data available at decision time, candidate
structures and exclusions, scores, selection probabilities, random seeds,
chosen method, model version, parent frames and budget spent. Record
velocity initialization or continuation and any bias state carried over.
Use MolSysMT to recover the chosen structures. Use validated Metabasis
operations for graph-based proposals when available. Preserve each child
as a separate segment and keep retries linked to the original request.
Never count a selection as a physical transition.

Replay historical decisions before automating launches. Saved data can
verify the calculation of scores and selections. A prospective experiment
is needed to compare outcomes from choices that were never run.
See [adaptive sampling with Markov models](https://doi.org/10.1021/ct900620b)
and [effects of selection on inferred mechanisms](https://pmc.ncbi.nlm.nih.gov/articles/PMC6571142/).

### Budget and stopping

Declare the maximum cost, evaluation times, primary observable, required
precision or coverage and an independent confirmation budget before
starting. End a campaign when the target is confirmed, the budget runs
out or the available protocol fails a validity check. Report which
condition ended it. If progress stalls, compare a change of method with
continued sampling at equal remaining cost. Count tuning, model training
and failed launches in wall time.

Test the stopping rule on repeated campaigns with known truth, including
trapped starts and a missing basin. Measure how often it claims success
outside the tolerance. Repeated inspection can give optimistic intervals.
Use fresh confirmation runs reserved from policy selection, or calibrate
a sequential procedure before relying on intermediate intervals.

## When to develop a local implementation

First identify a missing scientific operation, an accuracy problem or
a measured cost that affects the intended study. Use the smallest change
that can resolve it.

1. **Analysis or decisions between runs.** Implement the estimator or
   scheduling policy in LandscapeMT using [existing providers](SCIENTIFIC_PLAN.md#integration-with-molsyssuite).
   Keep reusable molecular geometry in MolSysMT and network methods in
   Metabasis. Use PyMBAR for compatible multistate fits.
2. **A new bias with an existing force representation.** For example, a
   LandscapeMT prototype could update a bias table at deposition steps and
   let OpenMM differentiate the interpolated energy. Compare this split
   with OpenMM's own implementation. For a new operation needed on both
   engines, consider a shared [PLUMED extension](https://www.plumed.org/doc-v2.10/user-doc/html/_l_o_a_d.html)
   where dynamic loading is available.
   Measure the cost of refreshing parameters and moving data between host
   and device. Test that the selected representation preserves derivatives.
3. **A new numerical kernel.** Prototype the equations independently in
   BenchLab. Consider Rust when profiling identifies a substantial cost
   in LandscapeMT. Account for the work of connecting to each engine,
   parallel execution, device transfers, checkpoints and ongoing tests.
   Keep per-step force evaluation inside the engine or a coupled provider.

### Numerical work worth testing

Use [BenchLab potentials](../landscapemt/benchlab/potentials.py) as
starting points. `CustomPotential` evaluates expressions with reverse-mode
automatic differentiation in Rust. `Tabulated1D` and `Tabulated2D`
provide spline interpolation. Their gradients are with respect to input
coordinates. A molecular force also needs the derivatives of those
coordinates with respect to the particles.

| Candidate operation | Reference and stress case | Measure before choosing an implementation |
| --- | --- | --- |
| Gaussian sums and incremental updates | Sum every recorded hill directly. Compare full replay with single-event updates and batched evaluation. | Maximum bias and gradient errors as hill count and dimension grow, update time and memory. |
| Interpolation and sparse representations | Use analytic periodic surfaces, then a dense table on the same domain. Probe seams, edges and narrow basins. | Force error between nodes and memory at a fixed population accuracy. |
| Adaptive density estimation and kernel compression | Compare the uncompressed history with several bandwidth and merge settings. Include low-density regions. | Normalization error, rare-basin mass, lost peaks and restart cost. |
| Composed expressions and derivatives | Compare explicit gradients, Rust differentiation and finite differences. Include a shared input and a singular point. | Accuracy, setup time, throughput and explicit handling of invalid inputs. |
| Vectorized CPU and GPU evaluation | Evaluate identical inputs individually and in batches with the same precision. | Latency for a single force call, batch throughput, transfers, synchronization and peak memory. |

### Comparing implementations

After the accuracy checks, compare each route with the same engine
running without bias and with PLUMED on the same hardware. Record setup
time, steps per second, memory and wall time to reach a specified error
or coverage. Include runs that exhaust the budget. Report CPU and GPU
results separately, with matched precision and output schedules.

For each method, record the tested versions, inputs, support for saved
analysis and restart, failed controls, cost and decision. Keep an existing
implementation when it meets the scientific and computational goals.
Adopt a local one when it passes the controls and demonstrates a gain
worth maintaining. Leave unsupported combinations explicit. Revisit a
decision when a provider changes a relevant capability or a new observable
requires additional evidence.

Keep comparison results in the [external methods inventory](EXTERNAL_METHODS.md)
and follow the [reporting protocol](reporting_protocol.md) for individual
implementation tasks. Before exposing a route, review the
[support libraries](SCIENTIFIC_PLAN.md#support-libraries) and the
[optional engine contract](../MOLSYSSUITE_GUIDE.md#optional-engines-and-external-methods).
Verify saved-data use without the simulation stack, an absent requested
provider and a real provider failure separately. Record the tested
public operation in the [optional engine review](optional_engine_review.md).
