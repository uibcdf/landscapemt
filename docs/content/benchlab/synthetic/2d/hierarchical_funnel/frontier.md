# Do boundary and coordinate rewards transfer?

**No strategy showed a consistent advantage over both controls.**
Explore all {download}`432 outcomes <frontier.csv>` and run the
[restart lesson](../../../../cookbook/adaptive_replay.ipynb).

## Paired comparison

We ran 16 independent pilots in each of three panels. Each pilot
launched nine arms. A pilot and eight subsequent rounds each cost
four paths × 500 steps. All arms were charged the same 18,000 steps.
They shared the pilot and random streams for subsequent propagation.
Restarts drew fresh velocities and extensions retained them. We scored
three successive observations in a reference basin, saving every ten
steps and excluding copied residence. The reference regions were held
out of all choices. The table gives mean final fraction of reference
basins visited, including the original basin.

| Rule | Funnel a, width 0.4 | Funnel f, width 0.3 | Hidden axis, width 0.4 |
| --- | ---: | ---: | ---: |
| Extend | 0.677 | 0.948 | 0.563 |
| Uniform | 0.604 | 0.740 | 0.563 |
| Least counts | 0.833 | 0.958 | 0.594 |
| FAST | 0.896 | 0.969 | 0.531 |
| AdaptiveBandit | 0.688 | 0.813 | 0.563 |
| kNN-AS | 0.729 | 0.990 | 0.625 |
| REAP | 0.813 | 0.927 | 0.594 |
| kNN-AS with noise | 0.708 | 0.948 | 0.563 |
| REAP with noise | 0.750 | 0.854 | 0.531 |

The second panel changes the start and grid together. It tests transfer
without isolating their individual effects. The hidden-axis control
exposes only x to the policies. For the noise controls we append an
independent normal variable of standard deviation 0.4. AdaptiveBandit
uses the [symmetric count estimate](adaptive_bandit.md) and exploration
coefficient 1. FAST rewards decreasing x except from f, where the
predefined direction is reversed.

The exploratory paired t intervals below use Bonferroni correction for
24 comparisons across FAST, AdaptiveBandit, kNN-AS and REAP against the
two controls in three panels. The unit is a campaign. FAST from a gained
0.219 over extension (0.034 to 0.404). From f, kNN-AS gained 0.250 over
uniform (0.152 to 0.348) and 0.042 over extension (−0.091 to 0.174).
The hidden-axis intervals all included zero. These intervals are
descriptive, especially near ceiling or with few distinct outcomes.

For a future binary molecular endpoint, `diagnostics.discovery_power`
gives a different design calculation. Assume 30% discordant pairs, a
10 percentage point true gain, ten one-sided comparisons and family
error 0.05. Exact McNemar power per comparison is 0.0025 for 16 pairs,
0.164 for 96 and 0.832 for 384. Those values are conditional on assumed
effects. Use pilot data to plan a new study.

## How frames were selected

- [kNN-AS](https://doi.org/10.1021/acs.jctc.5c00462) scores the length
  of the sum of displacements to four other frames. This corresponds to
  five neighbors including self in the [authors' implementation](https://github.com/ERovers/kNN-AS/blob/23a228ab8b32cdf5ea10830cb473619a0c778fc4/algorithms/kNN.py).
  We use SciPy's tree lookup on all eligible points, exclude self and
  break distance ties by original row. Scale features deliberately and
  represent periodic coordinates continuously.
- [REAP](https://doi.org/10.1021/acs.jpcb.8b06521) uses absolute
  standardized center deviations. This implementation uses observed
  grid cells, the eight least frequent cells or all if fewer, including
  cutoff ties, equal initial feature weights and SLSQP with a 0.1 bound
  per update. Constant features give zero reward. Draw one uniform frame
  in each winning cell. When fewer than four cells were populated we used
  uniform draws, recorded as five fallback rounds in the hidden panel.
  Preserve the weight vector across rounds.
- Both selectors return scores, eligibility and probabilities conditional
  on preceding draws. These probabilities describe the proposal.
  Equilibrium estimation needs its own model and validation.

## What does the provider recover?

On 16 additional pilots per start, empirical counts and symmetrized counts
had mean TV errors 0.1441 and 0.1447 from a, 0.5715 and 0.5722 from f.
The reference integrates the Boltzmann law over just the observed cells.
On a controlled two-state chain with transition probabilities 0.1 and
0.3, changing the ratio of launches from 1:1 to 9:1 and 1:9 gave
pooled masses 0.45, 0.13 and 0.77. Propagation of the directed model
returned 0.25 in every case. This exact chain does not validate equilibrium
inference from selected molecular starts.

Metabasis SSD recovered the minima at −1 and +1 of the discretized
double well and the single harmonic minimum at zero. A directed cycle
remained unresolved. A separate funnel run fit counts to six training
paths and evaluated six independently generated paths (10,000 steps
each, seeds 820001 and 820002). We used the six landmarks only to
score the partition. Purity sums the most frequent reference label in
each predicted basin and divides by the number of assigned frames.

| Width | Lag in saved frames | Seed | Minima | Unresolved nodes | Test coverage | Six-label purity | Family purity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 1 | 1, 7 | 5 | 0 | 0.980 | 0.675 | 0.975 |
| 0.2 | 5 | 1 | 2 | 29 | 0.638 | 0.698 | 0.990 |
| 0.2 | 5 | 7 | 2 | 0 | 0.970 | 0.460 | 0.976 |
| 0.4 | 1 | 1, 7 | 2 | 0 | 0.996 | 0.449 | 0.930 |
| 0.4 | 5 | 1, 7 | 2 | 0 | 0.994 | 0.450 | 0.930 |

Coverage includes the effect of unseen cells. Purity excludes them.
The apparent improvement in purity at low coverage illustrates why the
two measures belong together. These are basin proposals.

## Does memory decay before a first exit?

We launched 16 new paths from each of the six landmarks, seed 820003.
Use the fitted lag-one partitions with tie seed 1. At each horizon,
follow a path only until the first observed exit or an unresolved
assignment. Count subsequent returns separately. Among paths still
inside the original minimum, compare the current distributions of
reference labels for pairs of starting landmarks in that minimum.
Require at least four surviving paths per starting landmark. The
final column is the mean TV over the eligible pairs.

| Width | Saved intervals | Stayed inside | Exited | Unresolved first | Back at horizon after exit | Pairs | Mean TV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 10 | 83 | 12 | 1 | 2 | 4 | 0.871 |
| 0.2 | 50 | 67 | 23 | 6 | 4 | 4 | 0.434 |
| 0.2 | 100 | 55 | 31 | 10 | 9 | 4 | 0.204 |
| 0.4 | 10 | 88 | 8 | 0 | 2 | 7 | 0.915 |
| 0.4 | 50 | 74 | 19 | 3 | 9 | 4 | 0.651 |
| 0.4 | 100 | 62 | 28 | 6 | 9 | 4 | 0.552 |

Survival conditions the comparison. The eligible preparations can
change with time. Substantial differences remain on the coarser grid
even after many exits. We withhold a kinetic interpretation.

```bash
python -m devtools.studies.compare_frontiers fresh.csv
python -m devtools.studies.compare_frontiers --report docs/content/benchlab/synthetic/2d/hierarchical_funnel/frontier.csv
python -m devtools.studies.check_ssd_holdout
```
