# AdaptiveBandit in a six-basin funnel

**The probability estimate changed the outcome of the search.** Starting
from f, the online model reached the deepest minimum's region a in 19 of
48 campaigns. Substituting reference probabilities for the same decision
rule yielded 45 successes. Continuing the initial paths reached a in 43.
Starting in a, the online policy did not clear the required margin for
discovering more basins.

[Inspect the first decision](../../../../cookbook/adaptive_bandit.ipynb)
or see the [public policy](../../../../adaptive_sampling.md). Download
the {download}`coverage runs from a <bandit_a.csv>` and
{download}`target searches from f <bandit_f.csv>`.

## Two questions on one potential

The [hierarchical funnel](landscape_and_sampling.ipynb) of
[Prada-Gracia et al.](https://doi.org/10.1371/journal.pcbi.1000415)
has six reference minima. Its deepest minimum is a. The energy at f is
higher by about 2.80 reduced units. We chose this landscape to reuse the
[existing discovery benchmark](adaptive_sampling.md) and evaluate a
known Boltzmann distribution on the same coordinates. The original
[AdaptiveBandit study](https://doi.org/10.1021/acs.jctc.0c00205) used
different potentials and objectives.

1. **Discovery from a.** Can AdaptiveBandit increase mean coverage by more
   than five percentage points relative to both extension and uniform
   restart at 18,000 aggregate steps?
2. **Search from f.** How often does a campaign enter a and stay there
   for at least three saved observations? This second comparison is
   descriptive. Neither bandit receives a target or a reference basin label.

Each question has 48 independent pilots. Within a pilot the methods share
the first four trajectories. Each policy then runs eight rounds of four
paths of 500 steps. The [baseline protocol](adaptive_sampling.md) specifies
the BAOAB settings, stride, grid, fresh velocities, copied launches and
dwell rule. Only the starting basin earns automatic credit. A restart
must enter another region and satisfy the dwell criterion to claim a
discovery. The analysis counts aggregate integration steps, excluding
model fitting and numerical integration of the reference distribution.

## One policy with two probability sources

At each decision, label all post-launch observations by occupied squares
of width 0.4. Use the stability reward and exploration bonus in
[Pérez et al., equations 5 and 6](https://arxiv.org/pdf/2002.12582).
Each recorded observation is an action. Compute the mean log probability
from that observation through the end of its segment, then average these
rewards by starting cell. At every round, rescore all past actions under
the current probability model.

Use reduced units, an exploration coefficient of one and no goal prior.
Select four parents with the [ranked selection rule](../../../../adaptive_sampling.md).
In particular, the selected cells are distinct when four or more are
available. The two variants use the same selection, velocity and dynamics
seeds. Their observed histories can diverge after the first decision.

**Online model.** Build a Metabasis transition network from each separate
path, using successive observations at lag 0.03. On a copy only, add
the reversed versions of the paths. If $C$ contains the original counts,
the model has symmetric weights $W=C+C^{\mathsf{T}}$. Normalizing its row
sums gives a stationary distribution for its row-normalized transition
matrix. At every round we check that a Metabasis propagation step
preserves the distribution to relative tolerance $10^{-12}$. Only the
original observations enter the policy and the discovery scores.

This is a simple model for testing sensitivity. Interior observations
contribute twice to the row sums and endpoints once. Consequently this
estimate closely follows the observed frequencies, which can reflect
deliberate starts and repeated selection. If the graph has disconnected
components, row sums also impose a particular mixture across them.
Stationarity under this constructed model does not establish physical
equilibrium.

**Reference control.** Integrate $\exp(-V/0.9)$ over each occupied
square by tensor-product Gauss–Legendre quadrature. Normalize over the
occupied squares only. We checked the normalized masses at orders 16 and
32 per axis with relative tolerance $10^{-8}$ and absolute tolerance
$10^{-14}$. This control uses knowledge of the potential unavailable to
the online policy. Its purpose is to isolate sensitivity to the probability
estimate.

## Discovery from a

The pilots already covered 37.5% of the six basins on average.

| Policy | Mean final coverage | All six found |
| --- | ---: | ---: |
| Extend | 76.39% | 9/48 |
| Uniform restart | 66.67% | 3/48 |
| Least counts | 85.07% | 24/48 |
| FAST, decreasing x | 88.89% | 27/48 |
| AdaptiveBandit, online | 74.31% | 4/48 |
| AdaptiveBandit, reference | 77.08% | 10/48 |

Using the same two paired Student intervals and Bonferroni correction as
the [initial study](adaptive_sampling.md), the differences for the online
policy were −2.08 percentage points against extension [−9.76, 5.59] and 7.64 against
uniform restart [−0.07, 15.34]. Neither lower bound exceeded five points.
These comparisons leave the direct differences with FAST, least counts
and the reference control untested.

## Search from f

One pilot already reached a. It counts as a success for every method.
We omitted the previous FAST goal because decreasing x directs the search
away from a when starting in f. Changing the goal would introduce target
information into just one policy.

| Policy | Reached a | Missed a | Mean final coverage |
| --- | ---: | ---: | ---: |
| Extend | 43/48 | 5 | 94.79% |
| Uniform restart | 28/48 | 20 | 81.60% |
| Least counts | 43/48 | 5 | 93.75% |
| AdaptiveBandit, online | 19/48 | 29 | 76.39% |
| AdaptiveBandit, reference | 45/48 | 3 | 94.10% |

Among matched pilots, 27 reached a only with the reference probabilities
and one only with the online model. Both succeeded in 18 and both failed
in two. This contrast includes the downstream effect of different choices
in earlier rounds.

We also checked **the first decision** on identical data. The mean total
variation distance between online and reference cell probabilities was
0.149 starting from a and 0.558 starting from f. The variants selected
an average of 2.50 and 0.98 identical parent frames respectively out of
four. These checks suggest testing the probability estimator and initial
conditions before tuning the exploration coefficient. No comparison
here establishes a molecular performance gain or a physical transition
rate.

## Reproduce and audit

The selector needs NumPy and the standard LandscapeMT dependencies.
The online experiment additionally needs a Metabasis build exposing
`TransitionNetwork.to_stochastic_network`, `get_origin_probabilities`
and `propagate`. We used a local development build reporting
`0.1.0.dev0`, Python 3.14.10 and one CPU thread. Choose new output
directories in a development checkout.

```bash
python -B devtools/studies/check_adaptive_bandit.py --start a --output from-a
python -B devtools/studies/check_adaptive_bandit.py --start f --output from-f
python -B -m pytest --receptor=llm tests/test_adaptive_bandit.py
```

Campaign IDs are 5000–5047 for a and 5100–5147 for f. The seed scheme
and [CSV fields](adaptive_sampling.md) follow the previous study.
Both bandits use policy number 6. For pilot ID $s$ and round $r$, the
selection seed is $1000s+600+10r$ and the next two integers seed the
velocities and propagation. The additional columns `pilot_model_tv`
and `pilot_shared_parents` describe the common first decision and repeat
for every strategy of that pilot. Count each pilot once.

The script saves a NumPy archive for every pilot. It includes the
probabilities in sorted cell order for all eight decisions of each
bandit, in addition to the positions, velocities, parents, scores,
conditional draw probabilities and seeds. Rebuild the cell order from
the occupied squares of all earlier blocks in lexicographic order.
The reference control uses the squares observed in its own history.
