# Does adaptive sampling discover more basins?

**At 18,000 integration steps, least counts and a directed FAST policy
each found more of the six reference basins than either continuing the
original paths or restarting uniformly.** This result comes from 96 fresh
pilots in the [hierarchical funnel](landscape_and_sampling.ipynb).
A simpler inverse-count rule fell short of the chosen margin in the
initial study. In a separate double well, most campaigns missed the
other basin regardless of policy.

Try the [Cookbook lesson](../../../../cookbook/adaptive_sampling.ipynb)
for a single campaign. The [public API](../../../../adaptive_sampling.md)
specifies the selection probabilities and the entry criterion.
The [AdaptiveBandit comparison](adaptive_bandit.md) tests a model-based
policy on new campaigns starting from two different minima.

## What constitutes a discovery?

All four paths start at minimum a, a known basin. For evaluation only,
assign each saved observation to the nearest of the six fixed minima
a through f. Credit an entry when the path changes label and remains in
the new basin for three consecutive saved frames, including the entry.
The third observation sets the confirmation cost. A path that starts in
a copied structure and stays there earns no credit. If two paths enter
the same new basin at once, one counts as a discovery and the other as
a revisit.

The score is the fraction of the six basins confirmed by the final
budget, including a. All campaigns contribute, including those with no
post-pilot discovery. These regions are geometric. Reaching one does
not establish its equilibrium probability or a kinetic pathway.

## Matched budgets

Each campaign has one shared pilot and eight further rounds per policy.
Each round and the pilot run four paths for 500 steps each. We charge
each policy for the pilot, giving $4 \times 500 \times 9 = 18{,}000$
steps, or 54 aggregate reduced time units. This budget measures simulated
time. It excludes analysis, launch overhead and elapsed computer time.

We use unit mass, Langevin BAOAB, $k_B T=0.9$, damping 10, step 0.003
and one observation every ten steps. Pilots start at rest. Each policy
has its own history and independent propagation seeds after the pilot.
Each saved column advances aggregate cost by 40 steps. Each round
advances it by 2,000.

| Policy | What happens at a round boundary |
| --- | --- |
| Extend | Continue all four positions and velocities. Keep a pending dwell across the boundary. |
| Uniform | Draw four distinct frames uniformly from all eligible observations. |
| Inverse count | Choose among occupied cells with weights $1/(1+n_c)$, then pick a remaining frame uniformly within the chosen cell. |
| Least counts | Rank cells by increasing observation count. Break ties uniformly. |
| FAST | Combine a preference for smaller $x$ with normalized low counts and separation from cells already chosen in the batch. |

All restarts draw fresh independent velocities with variance $k_B T$
per component. Restarted paths are scored separately. Exclude the
launch column from the pool. A chosen parent remains eligible in later
rounds. Use cells of width 0.4 with integer indices
$(\lfloor x/0.4\rfloor,\lfloor y/0.4\rfloor)$. Relabel all observations
after each round. For FAST, scale decreasing $x$ bin index linearly to
$[0,1]$ over the occupied cells, using zero for a constant index.
Measure Euclidean distances in cell widths. The rankings never receive
the reference labels. The choice of direction still conveys information
about the geometry of this particular funnel.

## Initial study and hidden-coordinate control

Download the {download}`48 funnel campaigns <funnel.csv>` and the
{download}`48 double-well campaigns <hidden.csv>`. The initial question
was whether inverse counts would improve mean coverage by more than
**five percentage points** relative to each baseline. The other two
adaptive rankings were exploratory.

| Policy | Mean final coverage ± SD | All six found | Mean revisits | Both wells found in control |
| --- | ---: | ---: | ---: | ---: |
| Extend | 76.74% ± 18.43 | 12/48 | 35.04 | 6/48 |
| Uniform | 63.54% ± 17.07 | 3/48 | 34.60 | 3/48 |
| Inverse count | 80.21% ± 19.34 | 18/48 | 34.17 | 9/48 |
| Least counts | 89.58% ± 14.02 | 28/48 | 31.10 | 8/48 |
| FAST | 88.19% ± 16.47 | 27/48 | 32.19 | 11/48 |

The funnel pilots already covered 38.54% on average. Inverse counts gained
16.67 points over uniform restart, with a simultaneous interval of
[9.68, 23.66]. The gain over extension was 3.47 points [−6.07, 13.01].
Only the first comparison cleared the margin.

In the [rotated double well](../hidden_slow_coordinate/index.md), policies
see only bins of $x$. The evaluator uses the sign of the slow coordinate
$u=x\cos(65^\circ)+y\sin(65^\circ)$. Paths start at $u=1$ on the slow
axis with $k_B T=1$. The pilot reached both sides in one of 48 campaigns.
Even the highest observed completion count was 11 of 48. A well-spread
projection alone would be weak evidence for discovery.

## Independent confirmation

Use the {download}`96 confirmation campaigns <confirmation.csv>`
to evaluate the two exploratory candidates on new pilots with the
same funnel, partitions, settings and five-point margin. The starting
coverage was 37.67% on average.

| Policy | Mean final coverage ± SD | All six found | New basin after pilot | Median steps to first new basin among successes | Mean revisits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extend | 71.88% ± 19.39 | 21/96 | 89/96 | 4,720 | 35.32 |
| Uniform | 64.24% ± 14.90 | 4/96 | 86/96 | 5,380 | 36.22 |
| Least counts | 86.63% ± 16.51 | 50/96 | 94/96 | 4,720 | 33.10 |
| FAST | 89.76% ± 14.58 | 56/96 | 96/96 | 4,400 | 31.86 |

The median includes the cost of the pilot and excludes unsuccessful
searches. Read it alongside the success count. SD denotes the sample
standard deviation across campaigns, in percentage points.

| Candidate | Gain over extension, points | Gain over uniform restart, points |
| --- | ---: | ---: |
| Least counts | 14.76 [8.05, 21.46] | 22.40 [16.41, 28.38] |
| FAST | 17.88 [11.72, 24.05] | 25.52 [20.70, 30.35] |

For each contrast, subtract the baseline coverage from the candidate
coverage within the same pilot. Use the sample standard deviation of
these differences divided by the square root of the campaign count.
Form two-sided Student intervals with a Bonferroni adjustment for a
family confidence level of at least 95% under the paired model. The
initial decision used two contrasts and the confirmation used four.
Require both lower bounds for a candidate to exceed five points. Both
candidates passed. These contrasts do not test FAST against least counts.

Different policies can miss different basins. FAST found basin f in
70 of the 96 campaigns compared with 57 for least counts, but reached c
in 85 compared with 94. With the dwell changed to one or five observations,
mean coverage was 90.80% or 88.72% for FAST and 87.15% or 85.59% for
least counts. These are descriptive checks. Generalization to another
starting basin, grid or molecular system still needs testing.

## Reproduce the comparison

From the development checkout, choose new output directories. The recorded
runs used Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1 and one Intel Xeon
E5-2630 v4 CPU thread.

```bash
python -B devtools/studies/check_adaptive_sampling.py --output initial-run
python -B devtools/studies/check_adaptive_sampling.py --confirmation --output confirm-run
python -B -m pytest --receptor=llm tests/test_adaptive_sampling.py tests/test_basin_discovery.py tests/test_adaptive_study.py
```

The CSVs contain one row per pilot and policy. `coverage_0` is the
pilot score and `coverage_1` through `coverage_8` are the scores at
round ends. `first_0` through `first_5` give aggregate confirmation
steps for a through f. The double well uses only the first two labels.
Zero marks a known initial basin and −1 marks a missing confirmation.
`first_new` gives the first confirmation of a previously unseen basin
after the pilot or −1 if none occurs. `revisits` includes pilot visits
after first discovery. `dwell_1` and `dwell_5` rescore the same paths.

The script also generates one compressed NumPy archive per pilot.
Campaign IDs run from 2000 to 2047 for the initial funnel, 3000 to 3047
for the control and 4000 to 4095 for confirmation. The pilot seed is
1,000 times the ID. For policy number $k$ in the listed order starting at
one and round $r$ from 1 to 8, add $100k+10r$ to the pilot seed for the
selection seed. Add one more for velocities and two for propagation.
Extension uses only the propagation seed. Policy numbers stay fixed in
the confirmation run.

For each policy the archive includes positions, velocities, parent
pairs, seeds and decisions. A parent pair gives the segment ID
$4\,\mathrm{block}+\mathrm{path}$ starting at zero and the local step
from 10 to 500. Each decision records the selected score, the conditional
cell probability and the probability within that cell. For uniform
selection the score is the remaining cell size. For extension the three
entries are ones. The grids and scores can be rebuilt from earlier
observations. A second execution reproduced the three CSVs and all
192 archives byte for byte in the recorded environment.
