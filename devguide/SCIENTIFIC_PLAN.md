# LandscapeMT scientific plan

LandscapeMT will estimate conformational populations, relative free energies,
metastable states, and transition kinetics for molecular systems. The first
three phases use saved data to establish reference workflows for equilibrium
analysis, kinetics, and reweighting. Later phases cover rare events, sampling
orchestration, and generative ensembles. Experimental comparison and research
pilots have their own reference cases. The Python package foundation is tracked in
[LandscapeMT #2](https://git.uibcdf.org/MolI/landscapemt/issues/2).

## Inputs and results

The scientific claims depend on how the samples were obtained and which
distribution or dynamics the analysis targets.

| Input | What the workflow needs | Result supported by those data |
| --- | --- | --- |
| Unordered structures or independent samples | Structure identities and, for equilibrium estimates, a justified target ensemble and any required weights | Structural distributions and candidate conformations. Equilibrium populations and relative free energies when the sampling supports them. |
| Time-ordered trajectories | Physical times or a known sampling interval, continuous segments, and the dynamical conditions | Time correlations and transitions at a defined lag. Kinetic estimates after validation. |
| Biased or multiensemble simulations | The target state, sample-to-state or window mapping, and the bias or energy information required by the estimator | Reweighted equilibrium observables in the target ensemble. Kinetic estimates only with a method validated for those dynamics. |
| Weighted-ensemble simulations | Segment weights, lineage, physical time, and the source, target, and recycling rules | Weighted path statistics, target fluxes, and first-passage times under a validated protocol. |

Use the public MolSysMT API for molecular forms, atom selections, structure
indices, periodic geometry, alignments, and descriptors such as distances,
contacts, and dihedrals. Keep the correspondence between every feature row
or state assignment and its source molecular system, trajectory, and
structure index. Preserve trajectory and replica boundaries, including gaps
and restarts. When a form supports chunked reads, check that chunking preserves
sample order and the results of the same in-memory analysis.

Results carry the feature definitions, selection and index mappings, units,
target conditions, method and parameters, input references, and software
versions needed to interpret and reproduce them. Report uncertainty and flag
estimates with inadequate sampling separately from invalid inputs. Preserve
that distinction when exporting results or representative structures. Record
whether weights came from correcting a simulation bias, resampling trajectory
segments, correcting a generative proposal, or fitting experimental data.
Keep the weight convention and its association with samples or segments.

## Phase 1 Equilibrium distributions and free-energy profiles

Start with one or two physically interpretable variables, such as a distance
or a dihedral. Establish a histogram estimator for probability densities and
populations of explicitly defined basins. Accept per-sample weights when
provided by a documented method and verify their alignment with the samples.
Respect the period of angular coordinates. At the target temperature $T$,
estimate $\Delta F(\xi) = -k_B T \ln[p(\xi)/p(\xi_\mathrm{ref})]$ from
densities in the declared coordinates. Use $RT$ for molar energies. Record
the sampled reference, binning, and energy units. Report undersampled
regions as such and report barriers only as estimates along the stated
coordinates. Evaluate continuous density estimators against this baseline
when needed.
[Shirts and Ferguson on estimating free-energy surfaces](https://doi.org/10.1021/acs.jctc.0c00077)

**Acceptance for the first increment.** Recover the unequal populations and
relative free-energy profile of a synthetic asymmetric double well. Derive
reference bin masses independently from the known equilibrium density and
declare tolerances before testing. Check uncertainty across repeated samples
and use block or trajectory resampling for correlated inputs. On a saved
alanine dipeptide trajectory, use MolSysMT to obtain the periodic backbone
dihedrals $\phi$ and $\psi$. Compare the profile and basin populations with an
independent reference at the same force field, solvent conditions, and
temperature. Check angular wrapping, units, and source-structure mappings.
[Alanine dipeptide benchmark](https://doi.org/10.1038/s41524-023-01189-z)

### Data-driven basin discovery

Build on the explicit-basin workflow with a density-based method such as
density peak clustering. Propose basins and observed representative
structures in a declared feature space. Record the density estimate, feature
metric, and assignments. Check the stability of the assignments across
resamples and plausible feature choices. Use time-resolved evidence from
Phase 2 to assess metastability. [Density peak clustering](https://arxiv.org/abs/1802.10549)

**Acceptance.** Recover the supported basins of a distribution with unequal
populations and test a unimodal case to detect spurious splitting. Compare
assignments and basin populations across independent samples. Surface
unstable assignments and sparsely sampled basins in the result.

## Phase 2 Metastability and transition kinetics

Build a reference workflow for trajectories of one dynamical condition.
Compute features with MolSysMT and use time-lagged independent component
analysis (TICA) when slow-coordinate reduction is useful. Cluster the feature
space into microstates and estimate a Markov state model (MSM) at a declared
physical lag. Count lagged pairs within continuous trajectories and check
coverage and connectivity before estimating rates. Use reversible estimation
when detailed balance is justified. Keep the microstate-to-structure mapping
and use a method such as PCCA+ to derive metastable macrostates from a validated
model. Select representative observed structures using a declared criterion
and retain their source indices. [TICA](https://doi.org/10.1063/1.4811489) · [MSM construction and validation](https://doi.org/10.1063/1.3565032) · [PCCA+](https://doi.org/10.1016/j.laa.2004.10.026)

For specified source and target states, use transition path theory (TPT) to
estimate committors, reactive fluxes, and dominant paths. Report mean first
passage times with the starting distribution and time units. Compare apo and
bound conditions in a common state definition when the molecular mapping
supports it. Estimate each condition from its own trajectory data.
[Transition path theory](https://doi.org/10.1137/070699500)

### Estimation from selected starting conformations

An adaptive campaign can start many short trajectories from deliberately
selected structures while propagating them with the same unbiased dynamics.
Preserve the selection history and trajectory boundaries. Treat pooled frame
frequencies as observations of the collected samples. Evaluate a suitable MSM
estimator or Koopman reweighting for equilibrium populations and kinetics
under the shared dynamics. [Variational Koopman models](https://doi.org/10.1063/1.4979344)

If the Markov model fails validation after revisiting the features and lag,
evaluate a hidden Markov model when memory from the projection is a plausible
cause. Retain the reference MSM and compare predictions on held-out
trajectories. Report a kinetic estimate as unsupported when the data still
offer inadequate evidence. [Projected and hidden Markov models](https://doi.org/10.1063/1.4828816)

**Acceptance.** Recover stationary populations, relaxation times, and first
passage times on a synthetic Markov chain with known transition probabilities.
Test that gaps and trajectory boundaries never create spurious counts.
Test short runs initiated disproportionately in one basin against a reference
that represents the shared dynamics at equilibrium. Include a projection that
obscures a slow coordinate and check whether model validation detects the
loss. On a molecular reference dataset, assess sensitivity to the features
and lag and check implied timescales, Chapman–Kolmogorov predictions, and
uncertainty on data reserved from model selection. Qualify reactive fluxes
separately on a network with a known solution.

## Phase 3 Reweighting saved simulations

Start with umbrella sampling. Use multistate Bennett acceptance ratio (MBAR)
as the first reference estimator where the required reduced potentials are
available. Keep weighted histogram analysis (WHAM) as a candidate for
compatible window data. Check window overlap, sample coverage, and the effect
of temporal correlation on uncertainty. Reuse the equilibrium profile
estimator with weights for the declared target ensemble. Use a method specific
to the metadynamics protocol for time-dependent bias. Evaluate multiensemble
kinetic approaches such as TRAM once there are data that meet their
assumptions. [MBAR](https://doi.org/10.1063/1.2978177) · [Metadynamics reweighting](https://doi.org/10.1021/jp504920s) · [TRAM](https://doi.org/10.1073/pnas.1525092113)

**Acceptance.** Reconstruct a known unbiased distribution from overlapping
synthetic umbrella windows and compare a molecular example with an independent
implementation under matching assumptions. Exercise poorly connected windows,
missing bias information, and insufficient sample support. Qualify each added
protocol against its own reference case and required metadata.

When simulated or experimental pulling data are available, evaluate a
separate reconstruction from nonequilibrium work, such as Hummer–Szabo.
Record the driving protocol, work convention, initial ensemble, temperature,
and coordinate and time alignment. Compare with an equilibrium profile and
quantify sensitivity to the work distribution and sample count.
[Work-based free-energy reconstruction](https://pmc.ncbi.nlm.nih.gov/articles/PMC31107/)

## Phase 4 Rare events and sampling orchestration

### Analysis of saved rare-event simulations

Use weighted ensemble as the first rare-event integration. Start with a
versioned saved dataset from WESTPA. Preserve the segment-to-structure
mapping, physical durations, weights, and lineage, including resampling and
recycling information required by the chosen estimator. Estimate target flux
for declared source and target states. Convert steady-state flux to a mean
first-passage time only under a validated recycling protocol and starting
distribution. [WESTPA 2.0](https://doi.org/10.1021/acs.jctc.1c01154) · [WE steady-state flux](https://westpa.github.io/westpa/overview.html)

**Acceptance.** Check weight conservation across resampling and trace
reactive paths to source segments. Recover known flux and mean first-passage
time on a synthetic case. Compare a saved WESTPA dataset with an independent
analysis using the same source, target, and recycling rules. Use independent
runs to assess uncertainty and exercise a case that provides insufficient
evidence for a steady-state rate. Qualify live orchestration separately from
saved-result analysis.

### Adaptive and replica-exchange execution

Build adaptive sampling around the analysis results. Select starting
conformations using an explicit exploration criterion, delegate simulation to
a supported external engine, and feed the resulting trajectories back to
LandscapeMT for analysis. Candidate integrations include OpenMM for dynamics
and PLUMED for biasing. Record the starting structure and parent trajectory,
random seeds, engine, and settings. For temperature replica exchange (parallel
tempering or REMD), preserve the replica and thermodynamic-state assignments
and the exchange history. Apply equilibrium or kinetic estimators to these
outputs only where their sampling and continuity requirements are met.
[Replica-exchange molecular dynamics](https://doi.org/10.1016/S0009-2614(99)01123-9)

**Acceptance.** Run a small adaptive round through one selected engine and
trace the produced data to their seed structures and run settings. Verify
that retries preserve trajectory identity and that segments from separate runs
stay separate. Compare the adaptive selection criterion with a baseline at
equal total simulated time under the same dynamics. Use independent repeats
and a declared measure such as recovered basin coverage or uncertainty in a
target population. Validate replica exchange against a reference with known
exchange events and thermodynamic-state assignments before adding that route.

## Phase 5 Generative ensembles and exploratory projections

Receive samples from an optional generative provider such as BioEmu, retain
the model and input identity, and compare conformational coverage and selected
distributions with an independent reference. Use candidate structures as
starting points for physical sampling where appropriate. Validate any
equilibrium population claims for the chosen model and domain. Independent
generated structures provide a structural ensemble. A kinetic analysis
requires data with a validated interpretation in physical time.
[BioEmu equilibrium ensemble study](https://doi.org/10.1126/science.adv9817)

Use principal component analysis (PCA) as a baseline for describing
structural variation. Consider variational autoencoders for nonlinear
structural features and VAMPnets when the goal is to learn a kinetic
representation from trajectories. Compare kinetic predictions with the TICA
and MSM reference. Use UMAP and t-SNE for visual exploration, with quantitative
landscape estimates based on declared collective variables and validated
estimators. Standard UMAP and t-SNE can distort densities in their embeddings.
[VAMPnets](https://doi.org/10.1038/s41467-017-02388-1) ·
[Density preservation in low-dimensional embeddings](https://pmc.ncbi.nlm.nih.gov/articles/PMC8195812/)

**Acceptance.** Measure conformational coverage and the agreement of
predeclared observables against a reference. Keep projected rows linked to
their source structures and evaluate learned features on held-out data.

## Experimental comparison and ensemble refinement

Begin with a class of observables, such as NMR chemical shifts, and obtain
independent experimental data at matched conditions. Predict the observables
from the simulated ensemble with an explicit forward model. Carry the
measurement uncertainty and account for uncertainty in the forward model.
When the prior ensemble has adequate support for the measurements, test
Bayesian maximum-entropy reweighting and report the change in weights and
effective sample size. Keep both the prior and refined ensemble available
for comparison. [Bayesian maximum-entropy reweighting with NMR data](https://pmc.ncbi.nlm.nih.gov/articles/PMC7515419/)

**Acceptance.** Recover known observables in a synthetic case. On an
experimental dataset, compare the prior and refined predictions on
observables excluded from fitting. Check whether improved agreement is
sensitive to the forward model or depends on a small number of conformations.

## Research pilots

Evaluate each pilot against a reference for its intended result. Record the
conditions, datasets, metrics, and compute budget used in the comparison.

1. **Generative proposals for reactive paths.** Evaluate Gen-COMPAS first.
   Use diffusion-generated intermediates between known endpoints as proposals
   for short physical simulations. Check whether the resulting paths recover
   known routes. Calibrate the committor, the probability of reaching the
   target before returning to the source, using independent unbiased runs.
   Compare path coverage and computational cost with a physical sampling
   baseline. [Gen-COMPAS](https://doi.org/10.1038/s41586-026-11025-1)
2. **Generative sampling with statistical correction.** Evaluate sequential
   Boltzmann generators against a declared physical potential. For methods
   such as Enhanced Diffusion Sampling, record when the target is the base
   diffusion model's distribution. Measure weight concentration, effective
   sample size, and agreement of basin populations and free-energy differences
   with an independent reference for the stated target.
   [Sequential Boltzmann generators](https://proceedings.mlr.press/v267/tan25a.html) ·
   [Enhanced Diffusion Sampling preprint](https://arxiv.org/abs/2602.16634)
3. **Emulation of dynamics at a physical lag.** Evaluate a model such as TITO
   against independent trajectories from the declared dynamics. Assess both
   equilibrium populations and kinetic predictions, including transitions at
   the claimed lag, relaxation times, and first-passage times. Define the
   tested molecular systems and conditions before making transfer claims.
   [TITO](https://doi.org/10.1126/sciadv.aed2333)

## Integration with MolSysSuite

LandscapeMT owns conformational thermodynamics and kinetics. It can pass
representative structures, state assignments, populations, and uncertainty to
TopoMT for pocket analysis, AlloMT for allosteric interpretation, and
BindingMT for binding-specific studies. Elastic-network operations remain in
ElastNetMT. [Scientific coordination in LandscapeMT #1](https://git.uibcdf.org/MolI/landscapemt/issues/1)

- **PyUnitWizard** handles physical quantities, with explicit target units at
  numerical boundaries and preserved units in exported quantities. Validate
  conversions under a non-default application policy.
- **ArgDigest** validates and normalizes public arguments such as feature
  definitions, lag times, weights, and method parameters.
- **DepDigest** checks and loads optional backends when their route is
  selected. Saved-data analyses can run with the dependencies of their own
  route.
- **SMonitor** carries structured diagnostics for issues such as insufficient
  samples, invalid units, or an unavailable requested backend.
- **Ackredit** optionally records the methods, references, and software
  actually used in a calculation. Preserve completed scientific results when
  attribution is unavailable.

The first increment is complete when the Phase 1 explicit-basin reference
cases pass and the results are traceable to the selected source structures.
Qualify each subsequent method on the input profile it supports before
expanding that profile. [MolSysSuite integration rules](../MOLSYSSUITE_GUIDE.md#applicable-support-libraries-and-developer-tools)
