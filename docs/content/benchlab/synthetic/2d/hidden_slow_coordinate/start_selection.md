# Does knowing the slow coordinate help when restarting?

In the [previous comparison](sampling_budget.md), the restart rule used
the known slow coordinate $u$ to supply three parents from each side
of a barrier whenever possible. What does this knowledge add over a
uniform draw from exactly the same eligible frames?

**Balancing covered both sides in all 240 windows. Its advantage in
population accuracy remains unresolved.** Balanced starts gave a smaller
absolute error in 24 of 48 independent campaigns. The mean reduction was
0.74 percentage points with a simultaneous 95% interval from −2.14 to
3.62 points.

{download}`Download the 144 campaign estimates and parent summaries <start_selection.csv>`
or use the [starting frame selector](../../../../starting_frames.md) on a
[pentalanine trajectory](../../../../cookbook/starting_frames.ipynb).

## Controlled comparison

Use the same five windows, reduced units, BAOAB dynamics and
[quadrature target](conditional_windows.md) as before. Estimate the
unrestrained probability $P(u\ge0\mid -0.5\le x<0.5)=0.34004575$.
Set the replication count, evaluation time and thresholds before sampling.
Keep the previous 16 pilots out of this comparison.

1. Generate 48 new independent pilots. For each window, start three paths
   at each of $u=-1$ and $u=+1$ at the window center. Run 5,000 steps per
   path. Eligible parents are saved every 100 steps from 2,100 through
   4,900 and satisfy $|x-c|<0.5$ at center $c$.
2. **Extend** all 30 paths using their final positions and velocities.
   For the two restart strategies draw six distinct parents per window.
   **Uniform** sees only the eligible source IDs. **Balanced** receives
   the same IDs and the sign of $u$ as a group label. Both sample without
   replacement. The reference probability enters only during evaluation.
3. Match any parent selected by both restart rules to the same child
   slot. Fill vacant slots in balanced draw order. Use the same fresh
   velocity vectors and Langevin noise per slot across both restarts.
   The two draws have different selection seeds. This pairs the dynamics
   and varies only the choice of initial structures between restart rules.
4. Propagate every child for 10,000 steps under the original $x$ umbrella.
   Charge 150,000 pilot steps plus 300,000 additional steps to each
   strategy. Sharing each pilot once required 50.4 million integration
   steps in total. Stop once at this budget.
5. Discard the pilot and the first 2,000 steps of each child from the
   estimate. Fit PyMBAR to 2,400 saved observations per strategy and
   campaign. Reconstruct the conditional fraction with the pooled weights.
   Require an overlap gap above 0.05 and at least 20 effective observations
   by weight in the strip. Check the direct weighted ratio to $10^{-12}$
   and the contributing source IDs exactly.

The primary contrast is the reduction in absolute error from uniform to
balanced restarts. Treat the complete campaign as the independent unit.
Use the [paired comparison](../../../../sampling_comparison.md) with
Student intervals, 47 degrees of freedom and Bonferroni correction for
all three pairs. Require the lower bound to exceed two percentage points
for a useful gain. Separately ask whether the individual 95% interval
for mean absolute error lies below ten points.

## Population error at equal integration cost

All 144 estimates passed the support checks. Overlap gaps ranged from
0.2623 to 0.2842. The minimum weight-based effective count was 530.9.
Errors and intervals are in percentage points.

| Strategy | Mean estimate | Mean absolute error (95% interval) | Worst error (campaign) | Accuracy |
| --- | ---: | ---: | ---: | --- |
| Extend | 0.3905 | 6.82 (5.23 to 8.40) | 21.96 (1146) | Within |
| Uniform | 0.3923 | 9.13 (7.05 to 11.22) | 34.01 (1122) | Unresolved |
| Balanced | 0.4101 | 8.39 (7.04 to 9.74) | 22.10 (1127) | Within |

| Change | Mean reduction | Simultaneous 95% interval |
| --- | ---: | ---: |
| Uniform to balanced | 0.74 | −2.14 to 3.62 |
| Uniform to extension | 2.32 | −0.75 to 5.38 |
| Extension to balanced | −1.58 | −4.15 to 1.00 |

All three intervals include zero. Extension has the smallest point
estimate here. Its ranking differed in the [earlier study](sampling_budget.md).
The pilots differ between studies, so only compare paired errors **within**
an experiment. The present data allow both a useful benefit and some harm
from balancing relative to uniform selection.

## What changed at the start?

The 240 candidate pools contained 19,762 frames in total, with 56 to 110
per window. The table counts windows by the number of positive parents
among the six selected frames.

| Draw | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 13 | 36 | 70 | 50 | 40 | 27 | 4 |
| Balanced | 0 | 1 | 0 | 239 | 0 | 0 | 0 |

Uniform selection produced 17 one-sided starts. In the central window
of campaign 1140 only one of 78 eligible frames had positive $u$.
Balancing chose that frame once and five of the other 77. Across both
rules, 110 of 1,440 slots had the same parent and produced identical
child coordinates.

In the central window the candidates lie inside the measurement strip.
An even draw there starts 50% of paths on the positive side, compared
with an unrestrained target of about 34% in that strip. Discarding a
fixed transient may leave some of this initial imbalance. The measured
errors include any such effect.

## Do children from the same pilot path behave alike?

Distinct frames can come from one pilot path. Among 3,600 unordered
within-window pairs of children per strategy, 595 uniform pairs and 546
balanced pairs shared a pilot path. Every extension used a different
parent path within its window.

For a descriptive check, let $q_i$ be the fraction of the 80 retained
observations of child $i$ with $u\ge0$ under its generating umbrella.
Group children by campaign, window and **starting sign**. Within groups
containing both pair types, average $|q_i-q_j|$ separately by parent
relationship. Give each eligible group equal weight.

| Draw | Comparable groups | Same pilot path | Different pilot paths |
| --- | ---: | ---: | ---: |
| Uniform | 244 | 0.3594 | 0.3221 |
| Balanced | 311 | 0.3463 | 0.3410 |

Shared ancestry did not yield smaller average differences here. This
check uses correlated pairs and unweighted fractions across the whole
window. It cannot establish independence or identify a causal effect of
ancestry. The population comparison above uses only 48 independent units.

## Reproduce and inspect the choices

Run from the development checkout with a new output directory. The
recorded run used Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1 and PyMBAR
4.2.0, double precision and one Intel Xeon E5-2630 v4 CPU thread.

```bash
python -B devtools/studies/check_start_selection.py --output parent-run
python -B -m pytest --receptor=llm tests/test_starting_frames.py tests/test_start_selection_study.py
```

For campaign $s=1100,\ldots,1147$ and zero-based window index $j$,
the pilot seed is $100s+j$. Offsets 10, 20, 30, 40 and 50 give the
extension, uniform draw, balanced draw, fresh velocities and common
restart dynamics seeds. Each campaign archive records the pilot,
candidate mask, inclusion probabilities, parent pairs, velocity data,
seeds, child positions and step costs. Parent pairs contain the path
index within the window and the original pilot step. Replaying the
same seeds reproduced all 672 stored arrays and the CSV exactly in the
recorded environment.

Each CSV row contains one campaign and strategy. `even_windows` counts
three-per-side starts. `one_sided_windows` counts starts from a single
side. `shared_pairs` counts same-path pairs. Sum `same_gap_sum` and
`different_gap_sum` separately over campaigns, then divide each by the
total `matched_groups` for that strategy to reproduce the last table.
Extension has no qualifying pairs for this check.
