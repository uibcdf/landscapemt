# Adaptive sampling in LandscapeMT

**Literature and implementation review · 2026-12-28.** This is a focused
reading list for the [exploration programme](ENHANCED_SAMPLING_PLAN.md#adaptive-exploration).
It covers decisions about where to start new trajectories. Methods that
modify the potential during a trajectory have a separate
[validation plan](ENHANCED_SAMPLING_PLAN.md#development-sequence).

[Implemented policies](#first-implementations) ·
[De Fabritiis and Acellera](#gianni-de-fabritiis-htmd-and-playmolecule) ·
[Research queue](#papers-and-implementations-to-study) ·
[Small molecular benchmarks](#small-molecular-benchmarks) ·
[Duration calibration](#duration-calibration) ·
[Paired molecular comparison](#paired-molecular-comparison) ·
[Next experiments](#implementation-sequence)

## Decide what a good policy should achieve

One policy might quickly reach a specified conformation while another
visits more basins. Either can distort a population estimate when the
restart distribution differs from the stationary distribution. Evaluate
these questions separately. See [3. Kleiman, Nadeem and Shukla](https://doi.org/10.1021/acs.jpcb.3c04843)
for a review, [11. Hruška et al.](https://doi.org/10.1063/1.5053582)
for a comparison across objectives and [4. Zimmerman et al.](https://doi.org/10.1021/acs.jctc.8b00500)
for effects on discovery and apparent pathways. Numbers beside papers
identify results in the initial Consensus literature search. Each link
resolves to the publication.

| Question | Primary measure | Failure to look for |
| --- | --- | --- |
| Did we explore new regions? | Dwell-qualified reference basins reached by a fixed aggregate cost. | Recounting copied parents, boundary flicker or remote grid cells as discoveries. |
| Did we reach the requested state? | Probability of arrival by a fixed cost, retaining unsuccessful campaigns. | Choosing a goal that already encodes the solution or a short route through an implausible barrier. |
| Did inference improve? | Error in held-out populations, relaxation times or transition probabilities with independent repeats. | Pooling selected starts, crossing segment boundaries or using the selection model as its own reference. |
| Is a new choice worth its cost? | Paired gain against extension and uniform restarts, with analysis and training time reported separately. | Tuning and claiming success on the same pilots. |

## First implementations

The [public selectors](../docs/content/adaptive_sampling.md) take actual
source pairs. Each policy can operate on assigned groups without an MD
engine, a graph package or an external service. The application owns
dynamics. Preserve segment IDs, the eligible table in order, the feature
and partition definitions, policy inputs, probabilities and random seeds.
When a partition changes, relabel the complete eligible history at the
next decision and retain the previous version for replay.

| Policy | Evidence and scope |
| --- | --- |
| Continue and restart uniformly | Fixed reference policies in every discovery comparison. The [pentalanine example](../docs/content/cookbook/starting_frames.ipynb) also checks launch and retry from selected molecular frames. |
| Balanced restart | [Separate experiment](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md) using group quotas and marginal inclusion probabilities. |
| `inverse_count` | Local baseline from the [original design](ENHANCED_SAMPLING_PLAN.md#first-comparison). Weight occupied cells by $1/(1+n_c)$ and sample remaining frames uniformly inside the chosen cell. These are empirical observation counts. |
| `least_counts` | The count ranking from the [2018 comparison, Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC6571142/). Prefer the smallest observed counts. This implementation uses supplied cells, uniform tie breaks and distinct parents. |
| `adaptive_bandit` | The [stability reward and UCB1 ranking](https://arxiv.org/pdf/2002.12582) use the current state probabilities and the complete observed histories. The [Cookbook](../docs/content/cookbook/adaptive_bandit.ipynb) changes the probability model while holding the observations fixed. |
| `knn_as` | The public [frontier selector](../landscapemt/sampling/frontier.py) uses SciPy for nearest neighbors in a dimensionless embedding. Score the net displacement to the other neighbors. |
| `reap` | Use cluster centers and observed counts, then carry forward the bounded coordinate weights. The [round lesson](../docs/content/cookbook/adaptive_replay.ipynb) includes a constant feature. |
| `fast` | [17. Zimmerman and Bowman](https://doi.org/10.1021/acs.jctc.5b00737) introduce goal-directed exploration. We implemented the count-based variant of [equations 11 and 12](https://pmc.ncbi.nlm.nih.gov/articles/PMC6571142/) with unit coefficients. The user supplies scaled goal scores and a distance matrix in Gaussian widths. No MSM fitting or FAST-string path refinement is implied. |

[BenchLab](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_sampling.md)
keeps the initial 48 funnel campaigns, a 48-campaign hidden-coordinate
control and 96 fresh confirmation campaigns separate. In the confirmation
experiment both rank-based rules cleared the five-point coverage margin
against both baselines. This evidence applies to the declared six regions,
starting pool and budget. It leaves target-specific and kinetic performance
open.

## Gianni De Fabritiis, HTMD and PlayMolecule

**Priority reading for adaptive campaigns.** Start with the
statistical decision in each paper. Study how the tools expose that
decision, how they schedule new jobs and what is needed to replay it.
Keep OpenMM and GROMACS as the target engines for molecular applications.

| Work | Design question | Independent check in LandscapeMT |
| --- | --- | --- |
| [Doerr and De Fabritiis, 2014, on-the-fly learning in ligand binding](https://doi.org/10.1021/ct400919u) | How can an updated Markov model allocate trajectories as data arrive? | Compare raw observation counts with estimates of state population on a synthetic chain. Keep the state-to-frame map and identify unsupported states. |
| [Doerr, Harvey, Noé and De Fabritiis, 2016, HTMD](https://doi.org/10.1021/acs.jctc.6b00049) | How does HTMD organize simulation, analysis, model fitting and reseeding? | Replay a complete epoch with a missing segment and a retried job. Count each successful segment once. Recompute the selected parent IDs from the recorded observations. |
| [9. Pérez, Herrera-Nieto, Doerr and De Fabritiis, 2020, AdaptiveBandit](https://doi.org/10.1021/acs.jctc.0c00205) | How does AdaptiveBandit combine a learned reward with uncertainty in the choice of state? | Start with a fixed action set and a deterministic reward table. Verify first visits, return updates and exploration bonuses by hand. Test the model-derived reward separately. |
| [Herrera-Nieto, Pérez and De Fabritiis, 2023, learning during binding and folding](https://pmc.ncbi.nlm.nih.gov/articles/PMC10863933/) | How are bandit actions and rewards updated after rebuilding a molecular model? | Trace each action to its descendants and the model used to score them. Compare count sampling and the bandit under a common partition before permitting state splits and mergers. |
| [Martínez-Rosell, Giorgino and De Fabritiis, 2017, PlayMolecule ProteinPrepare](https://doi.org/10.1021/acs.jcim.7b00190) | What preparation provenance must survive into a campaign? | Retain the chosen molecular input, atom mapping, parameterization and protonation assumptions. Evaluate adaptive decisions separately from preparation. |

### AdaptiveBandit decisions and evidence

The [2023 methods section](https://pmc.ncbi.nlm.nih.gov/articles/PMC10863933/)
connects the [2020 algorithm](https://doi.org/10.1021/acs.jctc.0c00205) to
HTMD. It identifies a state in a Markov state model (MSM) as the action,
selects a random conformation from that state, and evaluates the resulting
trajectory with a stability reward derived from estimated equilibrium
probabilities. UCB1 combines an estimated return with a bonus based on
how often the action has been taken.

The [original description, pages 7–8](https://arxiv.org/pdf/2002.12582)
defines one action per trajectory frame. Every round reassigns the whole
history and recomputes the rewards with the latest model. Keep launch counts
for provenance. Use observation counts in the exploration bonus. A
launch-only policy would be a separate experiment. The LandscapeMT
implementation includes the action frame in its remaining path, consistent
with the tuple in equation 5. A terminal frame contributes its own log
probability. This convention, the fixed grid, the absence of a goal prior,
and the distinct-parent batch rule specify the variant tested here.

The [selector tests](../tests/test_adaptive_bandit.py) compare hand-derived
rewards on interleaved paths, a flat probability law, changed probabilities
and a merged partition. The [two-start benchmark](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_bandit.md)
uses the six-basin funnel of Prada-Gracia et al. with 48 fresh pilots
per start. Starting at a, the online policy missed the discovery margin.
From f it reached a in 19/48 campaigns compared with 45/48 using reference
cell masses. The online study symmetrizes counts on a separate Metabasis
graph. Its stationary distribution can retain strong initial-condition
bias. The result applies to this model and experiment. We made no
implementation comparison against HTMD.

**Next test.** Hold the pilots from f fixed and compare model probability
errors on exactly the same occupied cells before changing the exploration
coefficient. Test a Metabasis estimator for trajectories with selected
starts when available. Record the lag, supported components, handling of
unobserved transitions and probability uncertainty. Validate the chosen
estimator on new campaigns, including finer partitions and independent
initial conditions, before using it to infer molecular populations.

### Protocol and software inventory

The [HTMD overview](https://software.acellera.com/htmd/explanation/adaptive-sampling.html)
and [configuration guide](https://software.acellera.com/htmd/how-to/adaptive-configure.html)
describe analysis between epochs and the management of simulation inputs,
data and limits. The public repository snapshot inspected was
[Acellera/htmd at c5f7abf](https://github.com/Acellera/htmd/tree/c5f7abf7e1d5dc72724b41fe33bed7a644a52e83/htmd/adaptive).
This inventory records published interfaces and file availability. No
HTMD or PlayMolecule job was run.

| Resource | Operation to study | Evidence required before considering integration |
| --- | --- | --- |
| [AdaptiveMD](https://software.acellera.com/htmd/reference/htmd.adaptive.adaptiverun.html) and [tutorial](https://software.acellera.com/htmd/tutorials/adaptive-sampling.html) | Feature projection, discretization, model-based respawning, limits per epoch and dry runs. | An authorized example with exact state definitions, spawn distribution, original trajectory IDs and frame numbers. Keep empirical counts distinct from stationary probabilities. |
| [AdaptiveGoal](https://software.acellera.com/htmd/reference/htmd.adaptive.adaptivegoal.html) | Relate a molecular observable to the directed part of the ranking. | Check the score direction, scaling and treatment of a constant observable against an independently defined target. |
| [AdaptiveGoalEG](https://software.acellera.com/htmd/reference/htmd.adaptive.adaptivegoaleg.html) | Divide a finite batch between exploration and exploitation using epsilon as the exploration fraction. | Check the endpoints, allocation of fractional slots, stochastic replay and overlap between candidate lists. |
| [AdaptiveBandit](https://software.acellera.com/htmd/reference/htmd.adaptive.adaptivebandit.html) and [worked example](https://software.acellera.com/htmd/tutorials/adaptive-bandit.html) | Distinguish the state representation, reward, action history and exploration rule. | Compare model versions and selection histories. Check frame-based action counts, terminal rewards and handling of priors against the published definitions. |
| [PlayMolecule client](https://software.acellera.com/playmolecule/index.html), [tool catalogue](https://playmolecule.ai/tools/), [protocol catalogue](https://playmolecule.ai/skills/) and [ACEMD](https://playmolecule.ai/tools/acemd/) | Identify accessible engines, application inputs, output artifacts and provenance. | The catalogues reviewed establish MD capabilities. We could not verify a standalone public adaptive selector in PlayMolecule. Request an exact named workflow and its terms before an execution study. |

**Reuse boundary.** The [HTMD license at the inspected revision](https://github.com/Acellera/htmd/blob/c5f7abf7e1d5dc72724b41fe33bed7a644a52e83/LICENSE)
restricts use to specified non-profit research and limits redistribution,
replication and reverse engineering. Keep the papers as the basis for
independent algorithms. No HTMD code or data is bundled. The
[PlayMolecule installation guide](https://software.acellera.com/playmolecule/installation.html)
distinguishes client installation from access to licensed applications.
Check terms per artifact before any provider comparison. No account,
credential or external submission is needed by the current selectors.

## Papers and implementations to study

| Family and original work | What to build or evaluate | First falsification test |
| --- | --- | --- |
| [Singhal and Pande, 2005](https://doi.org/10.1063/1.2116947) and [Bowman et al., 2010](https://doi.org/10.1021/ct900620b) | Allocate trajectories by uncertainty in a specified kinetic observable. Metabasis owns the Markov estimator and its uncertainty. | On a known chain, compare the predicted uncertainty reduction with measured error across independent runs. |
| [41. Wan and Voelz, 2020](https://doi.org/10.1063/1.5142457) | Evaluate estimators on short trajectories from deliberately distorted initial populations. | Vary the lag, segment length and initial mixture independently. Preserve missing connections and never join across restarts. |
| [1. Shamsi, Cheng and Shukla, REAP](https://doi.org/10.1021/acs.jpcb.8b06521) and [implementation](https://github.com/ShuklaGroup/REAP-ReinforcementLearningBasedAdaptiveSampling) | Learn the relative contribution of candidate coordinates to exploration. | Add redundant and irrelevant features. Test sensitivity to units and periodic wrapping. Hold out the true slow direction from policy fitting. |
| [2. Kleiman and Shukla, MA-REAP](https://doi.org/10.1021/acs.jctc.2c00683) and [implementation](https://github.com/ShuklaGroup/MA_REAP) | Coordinate several initial ensembles while retaining their separate histories. | Compare duplicated agents and complementary starting regions at fixed total cost. |
| [6. Rovers et al., kNN-AS](https://doi.org/10.1021/acs.jctc.5c00462) | Use a neighborhood graph to find boundary states. Coordinate graph operations with Metabasis. | Test a curved manifold with an interior low-density region and isolated outliers. Measure genuine discoveries outside the training partition. |
| [13. Tian et al., LAST](https://doi.org/10.1021/acs.jcim.2c01213) and [5. Kleiman and Shukla, maximum entropy VAMPNets](https://doi.org/10.1021/acs.jctc.3c00040) | Compare latent-space proposals with acquisition based on uncertainty in state memberships. | Use held-out trajectories for model evaluation. Check that projection error or ambiguous assignments predict gains in the target observable. |
| [7. Nadeem and Shukla, EASE](https://doi.org/10.1021/acs.jctc.4c01488) and [policy ranking implementation](https://github.com/ShuklaGroup/EASE) | Choose between policies during a campaign. | Compare with every fixed component at the same budget and account for any extra simulations used for ranking. |
| [AdaptivePy, 2026](https://doi.org/10.1021/acs.jctc.6c01596) and [repository](https://github.com/ShuklaGroup/AdaptivePy) | Review common policy inputs, ensemble selection and the TS-DAR proposal. | First compare a fixed input table with known candidate IDs. Audit version, license, required dependencies and stochastic choices before any cross-package claim. |

## Small molecular benchmarks

The [molecular benchmark panel](MOLECULAR_BENCHMARKS.md) records the six
systems and the separate pentalanine restart control. This plan describes
how to compare policies on the first multi-basin case.

### First comparison with eight regions

Use the [42-atom tetrapeptide](../docs/content/benchlab/molecular/alanine_tetrapeptide/index.md)
in vacuum. Test whether the [sensitivity to coordinates](MOLECULAR_BENCHMARKS.md#discovery-on-a-small-landscape)
observed under bias also affects restart policies. The signs of the three
φ angles define eight evaluation labels. The [saved records](../docs/content/cookbook/tetrapeptide_coverage.ipynb)
inform the scoring checks.

The [restart pilot](../docs/content/benchlab/molecular/alanine_tetrapeptide/restarts.md)
used a new Amber ff14SB model at 400 K. MolSysMT and MDTraj agreed on all
six angles. Using φ or ψ on the [same grid](../docs/content/adaptive_sampling.md)
led to different parent choices. The [replay test](../tests/test_tetrapeptide_restarts.py)
reconstructs every choice from the archived observations and checks
the launch coordinates. Across both starts, no arm confirmed a second
region at 120 ps. This limits the conclusions to execution and scoring.

1. **Calibrate the budget.** The [continuous paths](#duration-calibration)
   support a first-discovery test at 250 ps per path from `---` and `-+-`.
   Calibrate a larger budget separately for all-eight discovery.
2. **Separate calibration and confirmation.** Choose the segment duration,
   number of rounds, budget and primary endpoint from these pilots.
   Record them before generating independent starting pools. Keep the
   initial regions separate and match each pool across strategies. Preserve
   launch coordinates, velocity treatment and random streams.
3. Compare extension and uniform restart with least counts and the
   stability-based bandit. Compare periodic features derived from $\phi$
   or $\psi$ at matched discretization complexity. Use the same evaluator
   in both cases. Include a goal-directed method only with a declared goal.
4. Measure all-eight success by a fixed cost, cumulative discovery and
   the time to sustained visits to rare regions. Count misses. Compare
   estimators of equilibrium populations separately against a matched
   reference. The [funnel results](#adaptivebandit-decisions-and-evidence)
   make sensitivity to the probability model a specific concern.
5. Reuse the evaluator for metadynamics and OPES. Record bias histories,
   reweighting support and actual computational overhead. A biased first
   arrival measures exploration cost and cannot establish an unbiased rate.

### Duration calibration

Use eight continuous OpenMM Reference paths per start, all with fresh
velocity and thermostat seeds, up to 2 ns per path. Keep the minimized
structures, force field, integrator, 400 K temperature and 1 ps stride
of the restart pilot. A success is the first confirmation of any region
other than the starting one. Require three successive observations in
that same region. Check ten separately. Retain misses in every denominator.

Screen 250, 500, 1,000 and 2,000 ps per path. For an informative pilot
look for at least two hits and two misses out of eight from each start.
Use the earliest shared duration in this range as a candidate. These
counts are a design heuristic for detecting both improvement and loss.
If there is no shared duration, extend sparse cases or plan separate
budgets by start. Inspect how much discovery occurs before any selection.
For a proposed two-path campaign charge the full two paths, including a
shared prefix of one fifth of the duration followed by four equal rounds.
Use independent campaigns for policy comparisons.

**Result and next protocol.** The
[BenchLab calibration](../docs/content/benchlab/molecular/alanine_tetrapeptide/duration.md)
and [worked analysis](../docs/content/cookbook/tetrapeptide_duration.ipynb)
use `landscapemt.diagnostics.discovery_probability`. The first duration,
250 ps, gave 2/8 successes per start, with the same counts for ten
observations and a separate 20° boundary check. The empirical success
probability reached one half at 521 ps from `---` and 959 ps from `-+-`.
By 2 ns the counts were 8/8 and 7/8. Only four regions were confirmed
across all paths.

- Use two independent paths per initial pool and per round. Charge a
  common 50 ps prefix per path and four 50 ps rounds to every arm.
  This is 500 ps per arm at 2 fs per step. Keep the 1 ps observation
  stride. None of the 16 paths confirmed a departure before selection.
- Keep the two starts separate. Within each new campaign match the
  initial pool across extension, uniform restart, least counts and
  AdaptiveBandit. Repeat the adaptive arms on the six-bin φ and ψ grids.
  Retain the probability model and its limitations from the restart pilot.
- The primary outcome is a campaign-level indicator of any confirmed
  visit to a second region at three frames by the budget. Include shared
  prefix hits in all arms. Never count copied starts as discoveries.
  Report the ten-frame result and number of regions as secondary checks.
  Preserve failures and pair by campaign, including descendants.
- Reserve new seeds for evaluation. Choose a replication count and a
  minimum meaningful paired effect before confirmation. The
  [generator](../devtools/studies/check_tetrapeptide_duration.py) and
  [regression tests](../tests/test_tetrapeptide_duration.py) keep the
  calibration data separate from that comparison.

### Paired molecular comparison

**Design fixed before generating the policy outcomes.** Use 12 campaigns
per start and six arms per campaign. The 24 campaigns need 60 ns of actual
integration after sharing each prefix. This is a small screen for large
effects. With 12 pairs one net success changes the observed difference
by 8.33 percentage points.

- Use campaign IDs 0–11 from `---` and 12–23 from `-+-`. For round
  `r` in 0–4 and campaign `i` use `100000 + 1000*i + 10*r` as the base.
  The two velocity and noise seed pairs are offsets (1, 2) and (3, 4).
  Round zero supplies uninterrupted 250 ps paths. The other rounds use
  the base as the draw seed and match velocity and noise seeds by slot
  across restart arms. Keep each arm's history separate after its prefix.
- Compare continuous extension, uniform restarts, least counts and
  AdaptiveBandit. Run each adaptive policy on φ and ψ separately. Use
  the [pilot model and partition](../docs/content/benchlab/molecular/alanine_tetrapeptide/restarts.md),
  the 50 ps segments and the first-discovery criterion above. No stopping
  after a hit. An incomplete campaign must be recovered with the same
  seeds or reported as incomplete before interpreting the panel.
- The primary contrasts compare each **φ** policy against extension and
  uniform restarts, separately for each start. Report paired wins, losses,
  ties and the difference in success fractions over all 12 campaigns.
  Require a gain of at least 10 percentage points (at least two net
  successes here) and a one-sided exact McNemar test against equality
  with Bonferroni adjustment over eight contrasts at family level 0.05.
  A policy must clear both controls at both starts for a general claim
  within this panel. The ten-point margin is a practical threshold for
  the observed difference. The test addresses equality.
- Treat the ψ arms, ten-frame dwell, number of regions and discovery
  curves as descriptive. Inspect pilot hits and outcomes that change
  when each path's uninterrupted residence in its launch basin is excluded.
  Do not count descendants as independent replicates or pool starts.

#### Outcomes and implications

The [complete record](../docs/content/benchlab/molecular/alanine_tetrapeptide/policies.md)
contains all 24 campaigns, the 960 parent records, launch coordinates
and measured angles. All arms paid 250,000 steps. The
[generator](../devtools/studies/check_tetrapeptide_policies.py)
integrated 60 ns after sharing prefixes. The
[analysis](../devtools/studies/summarize_tetrapeptide_policies.py)
verified each Cartesian copy. The [independent checks](../tests/test_tetrapeptide_policies.py)
reconstruct each decision and scan each segment for sustained entries.
Use the [Cookbook lesson](../docs/content/cookbook/tetrapeptide_policies.ipynb)
to reproduce the paired analysis without running dynamics.

| Three-frame successes out of 12 | `---` | `-+-` |
| --- | ---: | ---: |
| Extension | 3 | 0 |
| Uniform | 5 | 0 |
| Least counts φ | 5 | 1 |
| Least counts ψ | 3 | 1 |
| AdaptiveBandit φ | 6 | 1 |
| AdaptiveBandit ψ | 6 | 1 |

**Keep both controls.** No primary contrast met both criteria. The smallest
raw p-value was 0.2266. None of the prefixes earned credit. Allowing
continued residence after copying left the first confirmation columns
unchanged. The additional 20° boundary check preserved every success
indicator. At ten observations the counts from `---` in table order were
3, 2, 5, 1, 4 and 4. From `-+-` the only AdaptiveBandit φ hit ended with
seven frames in the new region at a segment boundary. Replaying that
child from its archived launch and two seeds reproduced all 51 frames
exactly on this build.

The short experiment has two limits. No strategy reached more than two
regions in any campaign and each φ comparison from `-+-` had only one
discordant pair. With this family of tests, even eight wins with zero
losses are just enough to clear the statistical threshold. This screen
cannot resolve modest improvements or support a policy ranking.

This motivated a calibration of **whole two-path campaigns** with
continuation and uniform restart. The all-eight target still needs
its own cost calibration.

### Longer two-path calibration

**Protocol fixed before simulation.** Use fresh campaign IDs 24–32 from
`---` and 33–41 from `-+-`. Keep the same seed formula, initial structures,
integrator, 1 ps stride and two paths per arm as in the paired comparison.
Generate extension and uniform restart only. Share the initial 50 ps per
path. Keep the restart interval fixed at 50 ps and continue for 19 rounds
after that prefix. Finish every campaign even after discovery. The
aggregate cost of 18 complete pairs is 70.2 ns after sharing the pilots.

1. Inspect prefixes at 250, 500, 750 and 1,000 ps per path. These nested
   budgets use the same campaigns. Count discovery of a second region at
   three consecutive observations as before. Report ten observations and
   visits to a third region separately. Count shared pilot successes.
2. A candidate duration needs at least two successes and two misses out
   of nine in **each** control, plus at least two discordant pairs. Prefer
   the first duration meeting these criteria at both starts. Otherwise
   report the first eligible duration at each start, or mark it unresolved.
   These thresholds screen for informative outcomes. They are design
   choices for calibration, independent of the final hypothesis tests.
3. At each internal boundary, count paths ending with an entry of one or
   two observations in a region still unconfirmed by the campaign. Require
   a label change in that segment. For continuation check how many of
   these visits actually complete their dwell across the boundary. A
   restart leaves that outcome unknown. Exclude the terminal horizon from
   the boundary count.
4. For planning retain the eight one-sided tests, family level 0.05 and
   observed gain threshold of 0.10. Compute exact power over the random
   number of discordant pairs. Explore discordance probabilities 0.20,
   0.40 and 0.60 with true gains 0.10, 0.15 and 0.20. Include the control
   discordance at candidate durations as a sensitivity check. Two
   controls cannot identify a future policy's discordance.
5. Inspect panels of 25 to 1,500 independent campaigns per start in
   increments of 25. Report the first tested size reaching 80% power for
   a single comparison and 95% for each of the four required comparisons
   of one candidate. The latter bounds the probability of any of those
   four failures by 20% under the assumed alternatives, even with related
   controls. Separate rejection of equality from the joint requirement
   on rejection and observed gain. Validate a chosen size directly since
   discrete power can decrease with increasing sample size. Reserve new
   random streams for confirmation.

#### Two-path results and replication

All 18 campaigns finished. The [BenchLab record](../docs/content/benchlab/molecular/alanine_tetrapeptide/controls.md)
provides the angles, Cartesian launches, 684 parent draws, seeds, costs
and outcomes. The [Cookbook](../docs/content/cookbook/tetrapeptide_controls.ipynb)
recomputes the screen and power curves using the public diagnostics.
The [campaign checks](../tests/test_tetrapeptide_policies.py) replay
draws, independently scan every segment at every budget and verify the
old comparison is unchanged. The [power tests](../tests/test_discovery_power.py)
enumerate the trinomial distribution for small samples.

| Start | Selected ps per path | Total ps per arm | Extension successes | Uniform successes | Discordant pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `---` | 250 | 500 | 3/9 | 6/9 | 5/9 |
| `-+-` | 750 | 1,500 | 5/9 | 3/9 | 4/9 |

No candidate duration worked for both starts. No prefix qualified
before the first decision. At 1 ns both starts had only one discordant
pair. Preserve start-specific costs for first-discovery comparisons.
Neither the durations nor the observed control disagreement rates have
independent confirmation.

Under 40% candidate–control discordance and a true gain of 15 points,
the first grid sizes with 80% and 95% decision power for one contrast
were 225 and 400 pairs per start. With the two durations, the 400-pair
scenario would require 4.4 µs for six arms after sharing prefixes.
At a true gain equal to the ten-point decision threshold none of the
tested sizes reached 80% decision power. A candidate-specific pilot
must check feasible win and loss probabilities before interpreting
any of these costs. Keep pilot and evaluation seeds disjoint.

#### Follow-up on restart frequency

At 1 ns per path from `-+-`, four of nine continuous campaigns and zero
uniform campaigns confirmed three regions. The difference remained at
ten frames. Inspection after the comparison showed `-+-`, `---` and
`+--` in that order on one path in each of the four continuous campaigns.
The time between the last two first confirmations ranged from 57 to
616 ps. No restarted path from `-+-` had a pending three-frame entry
at an internal boundary. Excluding incomplete visits alone cannot
explain these counts. The experiment did not vary restart frequency.

Test this observation separately before scaling up a six-arm experiment.
Use fresh paired campaigns from `-+-` with a common 50 ps prefix and
1 ns per path. Compare extension and uniform restarts every 50 ps with
longer intervals. Keep the first selection, pool access, velocity
protocol, observation stride and total cost matched. Specify how to
handle the last partial interval before generation. Track third-region
discovery, recovery of the same order on a continuous segment and the
ancestry of restarted paths separately. Preserve misses and report
whether any apparent gain survives the ten-frame check.

#### Interval experiment

**Design fixed before simulation.** Use nine independent campaigns
(IDs 42–50) from the minimized `-+-` conformation. Keep the dynamics,
observation stride, two slots and 50 ps pilot of the longer controls.
Give every arm two paths of 1,000 ps, including the shared pilot.

- Compare uninterrupted extension with uniform selection at intervals
  of 50, 190, 475 and 950 ps after the pilot. These divide the remaining
  950 ps exactly into 19, 5, 2 and 1 rounds. The last schedule isolates
  the first restart. All arms pay for 1,000,000 steps. No early stopping.
- Match the first selected parents, velocities and noise across restart
  arms. Simulate that first pair for 950 ps once. Expose only the first
  interval to each schedule before its next decision. Reuse no other
  schedule's subsequent frames. Draw from all observed frames in that
  arm, excluding every launch, without replacement within the batch.
  Use the previous seed formula with the zero-based index of each launch
  time in the sorted union of launch times including zero. This requires
  73.53 ns of integration after prefix sharing.
- Primary endpoint is confirmation of a **third distinct region** by
  budget, including the starting region, at three saved observations
  per visit. Recheck ten. Match each alternative against the 50 ps arm
  by campaign. Report wins, losses, ties and one-sided exact McNemar
  p-values adjusted for four contrasts. With nine pairs this is a
  screen for large effects. Treat differences as exploratory.
- Report second-region discovery and the order of confirmations
  separately. Within one uninterrupted segment starting in `-+-`,
  ask whether the first confirmed entry into `---` precedes the first
  confirmed entry into `+--`. Also check the same order along a chain
  with the two confirmations in different segments. Follow the actual
  parent frame back to the root, truncating every ancestor there. A
  visit must complete before or at the copied frame to count. Never
  combine dwell across a copy, use another slot's unrelated visits or
  give credit for uninterrupted residence in a launch region. Allow
  intervening visits. This order alone cannot establish a mechanism.

#### Interval outcomes and decision

All nine campaigns finished. The [BenchLab record](../docs/content/benchlab/molecular/alanine_tetrapeptide/intervals.md)
includes the physical layout, launch coordinates, angular records,
486 parent choices and all 45 outcomes. Reusing common prefixes reduced
integration from 90 to 73.53 ns. A separate 0.10 ns retry reproduced
both 50 ps prefixes of the first restarted pair in campaign 42 exactly.

| Schedule | Second region | Third region | Third region at ten observations |
| --- | ---: | ---: | ---: |
| Continuous | 3/9 | 2/9 | 2/9 |
| Uniform 50 ps | 6/9 | 1/9 | 1/9 |
| Uniform 190 ps | 5/9 | 2/9 | 2/9 |
| Uniform 475 ps | 3/9 | 0/9 | 0/9 |
| Uniform 950 ps | 5/9 | 3/9 | 3/9 |

The single restart had two wins, zero losses and seven ties against
50 ps. Its one-sided p-value of 0.25 was the smallest before adjustment.
All four adjusted values were 1. The counts varied nonmonotonically.
No interval warrants adoption as a general optimum. Keep the continuous
control and a single restart to separate the first draw from repeated
selection. Match the schedule when testing which policy to use.

The [Cookbook](../docs/content/cookbook/tetrapeptide_intervals.ipynb)
uses `campaign_discovery` with unequal round lengths and a parent map.
In campaign 50, `trace_campaign_lineage` retains an entry confirmed at
local frame 19 of segment 3 and drops a later confirmation at 26 when
truncating at frame 24. The third-region count was unchanged when
requiring ten observations. The ordered history across copies was lost.
Keep the campaign, continuous segment and lineage outcomes separate.

The [generator](../devtools/studies/check_tetrapeptide_intervals.py)
and [exporter](../devtools/studies/summarize_tetrapeptide_intervals.py)
use the same physical layout. The [independent checks](../tests/test_tetrapeptide_intervals.py)
reconstruct draws and truncate each ancestor before scanning its visits.
The [API tests](../tests/test_campaign_lineage.py) cover skipped rounds,
unequal widths, sibling visits, pending confirmation and invalid sources.

### Aib₉ route resolution

The [first Aib₉ experiment](MOLECULAR_BENCHMARKS.md#first-aib₉-experiment)
uses the same run at 10 ps and 0.2 ps intervals. The
[passage reader](../docs/content/adaptive_sampling.md#recover-the-route-between-sustained-visits)
works on independent `StateTrajectory` segments, preserves the original
structure IDs and returns both directions. An [independent scan](../tests/test_passages.py)
covers all six-frame sequences of two endpoints, one intermediate and a
gap for three dwell thresholds.

Three R → L and two L → R passages survived 0, 20 and 90 ps endpoint
spans on both grids. Five of six apparent two-residue changes on the
coarse grid split into single changes on the fine grid. The sixth
involved a crossing of the periodic cut. The [Cookbook lesson](../docs/content/cookbook/aib9_passages.ipynb)
shows both effects. Keep the sign labels for comparison with the source
literature. Record the circular angles for mechanism analysis. A route
with more labels at a different observation interval cannot establish
an improvement in exploration.

**Choice of starts.** After inspecting the sign changes, we tightened
the definition of a candidate start. The first two full boxes passing
the [φ and ψ check](../docs/content/benchlab/molecular/aib9/index.md#which-structures-could-seed-future-runs)
are DCD frames 717 and 3092. These are observations from one trajectory.
We selected these geometries for a new protocol with independent draws.
Neither frame includes source velocities.

#### Solvated OpenMM pilot

**Protocol fixed before the four pilot paths, 2026-12-29.** Use 500 K
and 1 bar from the GROMACS test input. The measured OpenMM temperature
motivates this high-temperature control. Its thermostat setting remains
unknown. Keep the two selected geometries and their own solvent boxes.
Apply constraints without minimization. Generate two independent velocity
and noise draws per box. These are conditional replicates from one
geometry per direction.

- Import the common GROMACS topology. Use PME at 1.2 nm with tolerance
  0.0001, constraints on hydrogen bonds, rigid waters, no dispersion
  correction and the GROMACS force switch from 1.0 to 1.2 nm. Keep the
  1–4 terms and nine backbone corrections. The fixed-frame comparison
  uses a common finer mesh to isolate the switch and CMAP contributions.
- Propagate at 2 fs with OpenMM CPU, Langevin middle, friction 1/ps.
  After 2 ps at fixed volume transfer positions, velocities and box
  unchanged into 8 ps with isotropic Monte Carlo volume proposals every
  25 steps. Start independent stochastic streams at the boundary. Record
  angles, energy and box every 0.2 ps and retain both stage endpoints.
  No restarts or adaptive decisions in this pilot.
- Screen the two consecutive 4 ps pressure-coupled blocks separately
  on each path. Exclude the initial sample of each block. Require finite
  observations, positive volumes, a visible volume change in each
  block and each mean kinetic temperature within 15 K of target.
  Require a change in mean volume below 5% of the first block mean
  and a change in mean potential energy below 0.25 kJ/mol per atom.
  These are pilot tolerances for gross drift. Retain failures.
  Longer controls must establish block stability and starting-state
  sensitivity before ranking restart policies or interpreting populations.

**Outcome, 2026-12-29.** The [fixed-frame check and four runs](../docs/content/benchlab/molecular/aib9/relaxation.md)
are reproducible from the two saved inputs. The engines agree on the
energy change due to the switch to within 0.002 kJ/mol on these boxes.
The absolute potential differences of 1.09 and 1.19 kJ/mol fall below
0.006 kJ/mol with all charges removed. Avoid pooling energies from the
two engines. Use OpenMM consistently in the next controls.

All four paths met the stated tolerances. Mean volume increased by
0.24–3.33% across blocks. In the [lesson](../docs/content/cookbook/aib9_relaxation.ipynb),
2 ps blocks show a late rebound in L2 and sustained increases in R2
and L1. No central φ sign changed. All 13 recorded departures from
the stricter core were isolated. The [offline checks](../tests/test_aib9_protocol.py)
recompute the checkpoint angles, water geometry and block statistics.
All four 10 ps states also passed a live reload and one finite step
in fresh OpenMM CPU contexts. The check uses separate seeds and
contributes no observations to the pilot.

#### Extended pressure controls

**Design fixed before propagation on 2026-12-29.** Extend pressure
control from each full 10 ps state with separately recorded new
stochastic streams. Retain all four
paths and record each launch boundary. Compare successive 10 ps blocks
and repeat with 5 ps blocks. Inspect volume, energy, kinetic temperature
and core occupancy by start. Check more than one starting geometry per
handedness before estimating a direction effect. Do not select the
quietest replica as the sole starting structure.

- Run 200 ps per path with the pilot Hamiltonian, integration step,
  thermostat, barostat, PME settings, initial box for the PME mesh and
  0.2 ps recording interval. Use one new OpenMM OpenCL mixed-precision
  context per path, in sequence. Preserve positions, box and velocities.
  Use seeds `950001 + 10*i` and `950002 + 10*i` for noise and pressure.
  Set local time zero at each relaunch. Retain the full states at 0,
  100 and 200 ps. No decisions or resets occur at 100 ps.
- First check each launch against OpenMM CPU. Require the same PME mesh
  and splitting parameter, positions within 0.000002 nm, velocities
  within 0.000001 nm/ps, the same box, potential energy within 0.1 kJ/mol,
  kinetic energy within 0.01 kJ/mol and relative force RMS difference
  below 0.00003. These are transfer tolerances for this model. A separate
  short device probe used the first box and independent trial seeds.
- Use only 0–100 ps for choosing a candidate. Apply the pilot temperature,
  visible volume change and adjacent mean drift limits to 10 and 5 ps
  blocks. At each resolution the first mean excludes time zero. Every
  block includes the step from its left boundary for counting volume
  changes. On the 10 ps grid find the earliest common boundary from
  0 through 50 ps after which every remaining block and internal pair
  pass on all paths at both resolutions. Require at least 50 ps.
- Keep this boundary fixed and check through 200 ps, including the
  pair across the split. Also require the first and last 20 ps means
  of the retained segment on each path to meet the same volume and
  energy change limits, both at selection and at confirmation. A failure
  vetoes the candidate without moving it. If no candidate exists,
  describe both halves separately and retain all failures. The second
  half is a temporal check on the same paths.
- Report the fraction of observations in the starting core and the
  central φ signs separately from the thermodynamic decision. Treat
  any surviving boundary as a candidate for these boxes only. The
  screen cannot prove equilibrium or erase conformational memory.

**First decision.** No common boundary qualified. On the 5 ps grid
R1 exceeded the energy limit at 20 ps and R2 exceeded the volume limit
at 95 ps. Only 5 ps remained for R2 in the selection half. The final
100 ps separately passed both resolutions and the endpoint test.
This is an exploratory observation. It cannot confirm an earlier cut.

**Prospective replication fixed before the second set, 2026-12-29.**
Test exactly 100 ps of additional pressure control followed by 100 ps
of observations. Return to the same four 10 ps CPU states, preserving
velocities. Use fresh seeds `960001 + 10*i` and `960002 + 10*i`.
Run the same four OpenCL integrations for 200 ps each. For each path,
use 100 ps as the initial boundary and check (100, 200] ps. Every
5 and 10 ps block and internal pair must meet the same limits. Compare
the first and last 20 ps of that fixed interval using the two original
drift thresholds. Require all four paths to pass without changing the
cut or dropping a path. Retain any failures. These draws test sensitivity
to the stochastic streams conditional on the same initial states.

**Replication outcome.** All four paths passed. Use the additional
100 ps for these starts, giving 110 ps from each original velocity
draw. The [BenchLab study](../docs/content/benchlab/molecular/aib9/stability.md)
reports the two decisions separately. The [lesson](../docs/content/cookbook/aib9_stability.ipynb)
uses `landscapemt.diagnostics.npt_stability_window` to retain all
paths. Its [regression checks](../tests/test_aib9_extension.py)
cover a failed pair across the split and a gradual drift large enough
to invalidate an otherwise qualifying interval.

The core occupancies in the replication over (100, 200] ps were
95.8%, 64.4%, 90.2% and 96.8%. R2 entered label 16 at 172.2 ps and
confirmed it at 192.2 ps. The visit continued at 200 ps. This was
the only new central sign label sustained for 20 ps in this interval.
Its endpoint is available as a full state. Do not use the outcome
of this search to choose the starts for an unbiased comparison.

#### Conventional reference before adaptive restarts

**Design fixed before production, 2026-12-29.** First measure how
much a continuous path explores at a longer budget. Use the four
100 ps replication states in R1, R2, L1, L2 order. This selects a
common time independent of future visits. Preserve the positions,
velocities and boxes. Give path `i` thermostat seed `990001 + 10*i`
and barostat seed `990002 + 10*i`. Keep the checked OpenMM OpenCL
model, PME setup, mixed precision, 2 fs step, 500 K and 1 bar.

- Run 5,000,000 steps per path (10 ns), without bias, adaptive
  selection or velocity resets. Use time zero at the new launch.
  Stop at the fixed budget even if a passage occurs early. Any future
  extension to 50 ns is a separate decision.
- Record all 18 backbone torsions, box, kinetic and potential energy
  every 0.2 ps. Store full positions and velocities every 10 ps.
  Record complete 100 ps chunks with engine checkpoints. Verify the
  step and state before resuming an interrupted path. Keep gaps and
  new stochastic launches separate from continuous observations.
- At 1, 2, 5 and 10 ns, score discoveries with the two original
  handedness labels already known. Require 101 consecutive observations
  in a new central φ sign label (20 ps between first and last).
  Report single-observation sensitivity and the stricter φ and ψ core
  occupancies. Count confirmed core-to-core passages separately
  within each path. Do not infer a rate from pooled time.
- Audit within-path thermal behavior. Report wall time for integration
  and sampling, effective throughput including output, platform and
  device. Distinguish elapsed time with concurrent hardware from the
  sum of the path timings. Retain the full launch states locally and
  publish compact measurements for offline analysis.

**Outcome, 2026-12-29.** The [four conventional paths](../docs/content/benchlab/molecular/aib9/reference.md)
completed 40 ns of integration in 3489.7 s on two GPUs. Their worker
durations summed to 6853.3 s. The [offline lesson](../docs/content/cookbook/aib9_reference.ipynb)
reproduces discovery, passage, thermal and throughput measurements.

| ns per path | Total ns | New signs seen once or more | New signs confirmed over 20 ps |
| ---: | ---: | ---: | ---: |
| 1 | 4 | 7 | 2 |
| 2 | 8 | 9 | 4 |
| 5 | 20 | 15 | 9 |
| 10 | 40 | 25 | 14 |

No path entered the opposite core or even the opposite five-sign
endpoint. A sign label can support a discovery experiment here.
Helix inversion remains a separate, rarer outcome with an unknown
probability at this budget. Avoid a policy ranking or rate inference
from these four paths.

**Consequence for restart selection.** Inspect the 0.2 ps observations
when scoring dwell. At 6550, 6560 and 6570 ps on R1, three saved
states suggested a sustained visit to label 12. Fourteen intervening
observations had label 8. No qualifying visit to 12 occurred on the
fine grid. Conversely, only 8 of the 14 first discoveries still had
their label continuously through the first full state at or after
confirmation. Including returns gave 57 such visits out of 74 and 13
distinct labels. State explicitly whether a selector may use earlier
frames, waits for the next saved state, or saves the current state at
confirmation. Apply the same eligibility rule to all policies.

The [driver](../devtools/studies/run_aib9_reference.py) keeps complete
states and engine checkpoints under the local run directory. The
[offline audit](../devtools/studies/summarize_aib9_reference.py)
and [regressions](../tests/test_aib9_reference.py) separate file
boundaries from stochastic launches. Any extension to 50 ns per path
would add 160 ns. At the observed 990.3 ns/day across both GPUs,
that is about 3.9 hours under similar conditions. Preserve the
original 10 ns evidence and verify the checkpoint boundary before
continuing. A fresh stochastic launch requires its own segment.

**Subsequent restart experiment.** Use the four 100 ps replication states as a
matched starting panel. All four are in their original strict cores
at that boundary. Freeze the pilot budget, launch schedule, velocity
handling and eligible frame grid before fresh propagation. Compare
uninterrupted paths with a single uniform restart in each direction
at equal integrated time. Monitor central torsions at 0.2 ps or faster
and retain coordinates at every eligible launch. Keep the one-time
relaxation cost separate from the cost of each arm. Score continuous
passages separately from discoveries along copied lineages. A saved
angle without its coordinates cannot start another path. Use more
source geometries before comparing directions or generalizing the
thermal criterion. Keep the eight pressure controls and four conventional
paths out of any new paired comparison.

### Molecular policy transfer screen

Design recorded before fresh propagation on 31 December. Use 24 independent
velocity and thermostat draws on the same alanine dipeptide starting
structure (last frame of archived panel path 1, zero-based). Give each
draw 20 ps of relaxation and a fresh 20 ps pilot. Each arm then has
four 20 ps rounds with one trajectory. Include the pilot in every arm's
100 ps budget. Continue the original context or restart from a post-launch
frame chosen by uniform sampling, least counts, FAST, AdaptiveBandit,
kNN-AS or REAP. Preserve positions and velocities and pair the thermostat
seeds across the six restart arms. Save every 0.2 ps. Use the same
vacuum ff14SB, 300 K, 2 fs Langevin middle integrator as the panels.

Use 45° cells in both backbone angles and sine/cosine features for
continuous distances. Direct FAST toward ψ = −45°. Supply AdaptiveBandit
with the symmetrized transition model of that arm only. Use four neighbors
for kNN-AS and up to eight candidate cells with a 0.1 weight change for
REAP. Preserve each selection, including any one-cell fallback.
The primary event is a new entry into negative ψ confirmed by three
consecutive observations, with copied launches excluded. Report ties,
discordant pairs and the ten one-sided tests against the controls at
family level 0.05. Check five observations and an independent 30° grid
as sensitivity analyses. These runs test decision and scoring transfer.
They cannot determine the best policy for helix inversion.

Separately replay the same selectors on eligible Aib₉ full states only,
using five central φ angles, the opposite helix as FAST's goal, and a
10 ps stride. Analyze parent identities and support. A selected state
without observed offspring provides no estimate of a policy's yield.

The [published screen](../docs/content/benchlab/molecular/alanine_dipeptide/screen.md)
replayed every selection. Only a uniform restart supplied a further
three-frame confirmation beyond the common pilot. The five-frame test
gave no successes. Use these counts to assess feasibility before
committing to more campaigns.

### Frozen Aib₉ protocols

Design recorded before fresh propagation on 31 December 2026. The
[continuation driver](../devtools/studies/run_aib9_reference.py) reads
the four original 10 ns paths without writing to them. The original
manifest digest and all 400 block hashes were verified. An offline
[audit](../devtools/studies/summarize_aib9_reference.py) recovered
50,001 observations per path up to step 5,000,000, matching signs, cores,
temperatures, volumes and terminal positions, velocities and boxes.
The largest angular discrepancy at a saved state was below 4.3 × 10⁻¹³ rad.

**Conventional reference.** Resume on the same OpenMM build and OpenCL
hardware. Pin all four paths to the same previously validated 500 K,
1 bar, 2 fs setup. Restore the state, verify positions, velocities, box
and step and compare the overlapping records before counting any new
observation. Add exactly 400 blocks of 100 ps per path, ending at 25
million steps. Report discoveries at 1, 2, 5, 10, 20, 30, 40 and 50 ns,
both passage directions, temperature and volume stability, and elapsed
cost including paths with zero passages. Keep original and new timing
records separate. A new stochastic launch breaks this protocol.

**Outcome on 31 December 2026.** The [four 50 ns paths](../docs/content/benchlab/molecular/aib9/continuation.md)
passed the offline checks for 2,000 blocks, including the 400 original
blocks. All four paths resumed at 10, 20, 30, 35 and 40 ns. L1 also
resumed at 14.9, 15 and 39 ns. The 160 ns continuation spanned
25,636.8 s. Only one GPU made progress on this extension. The
[shared turn](https://git.uibcdf.org/MolI/MolI-Infraestructura/issues/1)
closed at 22:37 CDMX.

The new sustained sign counts at the eight fixed horizons were 2, 4,
9, 14, 21, 23, 24 and 27. Both definitions found one confirmed R → L
crossing and zero in reverse. The [lesson](../docs/content/cookbook/aib9_continuation.ipynb)
shows how the fine-grid R2 core confirmation at 29.8116 ns was followed
by an exit at 29.8132 ns, before the next full state at 29.82 ns. Of the
27 intermediate patterns, 19 supplied a full state on their first
sustained visit at or after confirmation. All 27 did so with returns.
For the next comparison, record the state at confirmation or require
continuous membership until the next saved state. Freeze that choice
before selection and score it on every arm. Keep inversion separate
from intermediate discovery.

**Paired pilot.** The [driver](../devtools/studies/run_aib9_pairs.py)
starts four fresh paths from the matched 100 ps replication states.
Preserve full positions, velocities and box. Integrate 1 ns of shared
prefix and 1 ns of uninterrupted continuation for each path. Launch
one additional 1 ns child from a uniform choice among its own 100
post-launch prefix states at 10 ps spacing, keeping positions, velocities
and box with new integrator and barostat streams. The same cost of
2 ns per path is charged to both arms. Counting the common prefix once
requires 12 ns of new propagation overall. Keep the original relaxation
cost separate.

| Replica | Selection seed | Parent time in fresh prefix | New integrator seed |
| --- | ---: | ---: | ---: |
| R1 | 1021001 | 480 ps | 1120923427 |
| R2 | 1021002 | 670 ps | 72102679 |
| L1 | 1021003 | 590 ps | 1232391456 |
| L2 | 1021004 | 180 ps | 38570899 |

The original integrator seeds are `1020001 + 10*i` in table order
starting at zero. Pressure seeds are integrator seeds plus one. Retain
the 0.2 ps observations. Score 101 successive observations, or 20 ps
between first and last, for the 32 sign labels and the strict cores.
Keep 0 and 31 known for discovery. Count crossings on continuous segments
only. Truncate the copied ancestry at the actual parent. Report each
pair and both directions. Four paired starts do not support a ranking.

The [matched outcomes](../docs/content/benchlab/molecular/aib9/pairs.md)
recover all four planned parents from their fresh runs. The public
[lesson](../docs/content/cookbook/aib9_matched.ipynb) separates campaign
coverage from inherited visits and physical crossings.

After local resource admission, run one assigned path at a time per
device. Set `i` and `device` for that worker. The analysis commands
require all four complete paths. Keep all raw files outside the docs.

```bash
python -m devtools.studies.run_aib9_reference --path "$i" --device "$device" --prefix benchlab_runs/aib9_10ns --resume --stop-after 500 --output benchlab_runs/aib9_50ns
python -m devtools.studies.summarize_aib9_reference --prefix benchlab_runs/aib9_10ns --runs benchlab_runs/aib9_50ns --blocks 500 --output benchlab_runs/aib9_50ns/compact
python -m devtools.studies.run_aib9_pairs --path "$i" --device "$device" --output benchlab_runs/aib9_pairs
python -m devtools.studies.run_aib9_pairs --output benchlab_runs/aib9_pairs
```

The [design checks](../tests/test_aib9_pairs.py) cover eligibility,
the equal budgets and a crossing that disappears at a restart.
The [saved data checks](../tests/test_aib9_saved_controls.py) recover
the chosen parents and the discovery and passage results without an
engine. The [compact export](../devtools/studies/pack_aib9_controls.py)
keeps launchable torsions, the full label series and separate worker
and sampling clocks. Supply a new archive path and `--runs` to regenerate.
For a conventional extension also supply `--prefix` and `--blocks` as
above. An optional `workers.jsonl` records each attempt in exit order,
with `path`, `device_index`, `target` (total blocks), `exit` (process
status), `start_epoch`, `elapsed` and `unit` (`s`). Use the same clock
for all workers. Retain failures and interrupted attempts.

### Aib₉ branching pilot

Design fixed on 1 January 2027 before propagation. Start fresh from
the four 100 ps replication states, in R1, R2, L1, L2 order. Keep
the 500 K, 1 bar, 2 fs model and the 0.2 ps angle clock. Run 500 ps
of shared pilot, then 500 ps of continuous extension and three
separate 500 ps children. Charge 1 ns to each arm. The four matched
sets cost 8 ns of unique integration. Retain unsuccessful outcomes.

Use all 50 post-launch full states at 10 ps spacing in each pilot.
Draw one parent per arm. Uniform draws a frame. Least counts chooses
a least frequent observed sign pattern and draws a frame within it.
FAST adds the fraction of signs matching the opposite helix to the
normalized low-count preference. Use Hamming distances in units of
one bit. The single draw has no previous choice for diversity.
Use the same cell definition across both adaptive arms. Keep
availability after confirmation as a separate diagnostic.

Use thermostat seed `1160001 + 10*i` for pilot i, with pressure seed
one greater. For uniform, least counts and FAST in order, use selection
seed `1170001 + 10*i + j` and round seed `1180001 + 10*i + j` with
zero-based j. Derive child seeds with `plan_adaptive_round` at round 1.
Copy positions, velocities and box, then use fresh streams. Bind the
five pilot blocks and all choices before extending or branching.

For each arm count new intermediate sign patterns sustained over 20 ps
after the pilot. A visit can span the boundary only for continuation.
Success requires at least one additional pattern. Also report the
distinct intermediates on the inherited branch and physical passages
in both directions by signs and strict cores. Keep the four matched
sets descriptive. For a future test consider four directed contrasts
of the two adaptive policies against the two controls. Plan for a
0.15 gain, minimum observed gain 0.10 and family level 0.05. Vary
discordance across 0.20, 0.30 and 0.50.

#### CPU rehearsal

On 1 January the host reported an NVML driver and library mismatch.
Use a separate CPU rehearsal when device monitoring is unavailable.
Keep the four starting states, model and four arms. Use 10 ps of pilot
and 10 ps more per arm, with ten post-launch states every 1 ps. Keep
the fine spacing of 0.2 ps. Require 11 points spanning 2 ps for this
short test. Add 100000 to each seed base. Verify all state transfers
and replay all decisions. The 160 ps of new propagation exercises the
workflow. The 8 ns experiment retains its original criteria.

### Complementary systems

Follow [Aib₉](MOLECULAR_BENCHMARKS.md#helix-inversion) with
[CLN025](MOLECULAR_BENCHMARKS.md#folding-with-chignolin)
for folding. Use [Met-enkephalin and Trp-cage](MOLECULAR_BENCHMARKS.md#additional-controls)
for questions about hidden coordinates and tertiary contacts.

Villin HP35 [2F4K](https://arxiv.org/pdf/2002.12582) remains a later
comparison with the original AdaptiveBandit folding application. Do not
infer a policy ranking across systems from a single successful trajectory.

## Implementation sequence

The [round API](../docs/content/cookbook/adaptive_replay.ipynb) now
records and replays initial, adaptive and frontier selections. The
[first screen](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/frontier.md)
includes two fixed-budget funnel panels and a hidden-coordinate control.
Keep independent goal allocation, estimator validation and transfer to
the molecular benchmarks open.

1. **Prepare a replayable round.** Separate a policy's eligible observations,
   ranked actions, selected frames and child outcomes. Preserve the ordered
   inputs, definitions, numerical scores, conditional probabilities and
   RNG provenance even after updating the model. Check retries, missing
   outputs and interrupted campaigns. The current synthetic archives are
   an executable first case.
2. **Validate the probability model and compare goal allocation.** Follow
   the [AdaptiveBandit tests](#adaptivebandit-decisions-and-evidence)
   with an independent estimator comparison. Evaluate cold starts and
   changing partitions. Compare a declared exploration fraction against
   the fixed FAST ranking as a separate policy.
3. **Compare frontier and coordinate methods.** Prioritize kNN-AS and REAP
   against least counts, FAST, uniform restart and extension. Require
   independent confirmation of gains on a second grid and a second starting
   basin. Include the misleading projection and an irrelevant feature.
4. **Move the best supported policies into [small molecular campaigns](#small-molecular-benchmarks).** Use
   MolSysMT for features and structure recovery, and OpenMM or GROMACS for
   propagation. Test missing windows and multiple replicas. Record force
   field, ensemble, parent and child IDs, velocities, cost, and all choices
   made before each launch. Use the [optional provider review](optional_engine_review.md)
   for actual execution boundaries.
5. **Evaluate policy ranking after the component tests.** Freeze costs,
   objective and stopping criteria before the comparison. Track failed
   launches and unfinished campaigns and reserve fresh confirmation data.
   Publish a runnable [Cookbook lesson](../docs/content/cookbook/index.md)
   and a BenchLab record with inputs and limitations for each completed study.
