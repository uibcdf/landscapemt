# Compare conditional basin populations

Two trajectories can have the same histogram of φ and the same histogram
of ψ while visiting different **pairs** of angles. Use
`landscapemt.diagnostics.conditional_populations` to ask whether the
distribution of ψ agrees within each common region of φ.

## An example with identical marginal distributions

The first run visits four combinations equally. In the second run,
90% of observations have $x=y$. In both runs, half of the observations
have $x=1$ and half have $y=1$. These are constructed counts
with no time evolution.

```python
import numpy as np
import landscapemt as lmt

cells = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
counts = [5, 5, 5, 5, 9, 1, 1, 9]
x, y = np.repeat(np.tile(cells, (2, 1)), counts, axis=0).T
source = np.column_stack((np.repeat([3, 91], 20), np.tile(np.arange(20), 2)))
regions = {"low": (-0.5, 0.5), "high": (0.5, 1.5)}
options = dict(kT=1, source_indices=source, uncertainty=None)

given = lmt.equilibrium.basin_populations(x, regions, **options)
outcomes = lmt.equilibrium.basin_populations(y, regions, **options)
report = lmt.diagnostics.conditional_populations(outcomes, given=given, min_count=5)

print(report.group_ids)            # [ 3 91]
print(report.condition_names)      # ('low', 'high')
print(report.populations["high"])  # [[0.5, 0.5], [0.1, 0.9]]
np.testing.assert_allclose(report.total_variation(3, 91), [0.4, 0.4])
print(report.sources(91, "low")[:2])  # [[91, 0], [91, 1]]
```

A comparison between two observations of a system needs no known
equilibrium target. It measures disagreement. A shared error in both
runs can remain invisible.

## Inputs and matching

Pass two results from `lmt.equilibrium.basin_populations`. Either can
describe one or two coordinates. Define basins, units, periodicity and
boundaries at that step. The outcome and conditioning coordinates can
have different units.

| Argument | Meaning |
| --- | --- |
| `result` | Outcome assignments and optional observation weights. |
| `given` | Conditioning assignments in the same order. Supply no weights or exactly the same weights as in `result`. |
| `groups` | Optional vector of nonnegative integer IDs in observation order. Defaults to the trajectory ID from each source pair. Use distinct IDs for different starts in one window. |
| `min_count` | Minimum number of rows per cell, including zero-weight observations. Default 1. |
| `min_effective_count` | Minimum effective sample size from the weights in that cell. Default 1. Both thresholds are positive integers. |

Use unique (trajectory, frame) pairs on both axes. The rows must match
exactly. Duplicates, mismatched order, conflicting weights and invalid
groups raise `ArgumentError`. If you independently filter or shuffle
coordinates, pass the original IDs. Automatically numbered rows cannot
reveal a permutation of the coordinate values.

## `ConditionalPopulations`

Rows follow sorted `group_ids`. Columns follow `condition_names` in
the order used to define the conditioning regions.

| Field or method | Interpretation |
| --- | --- |
| `populations[name]` | Weighted fraction in one outcome basin within each group and region. |
| `unassigned_fraction` | Fraction outside all outcome basins. It contributes to every distance. |
| `counts`, `outside_counts` | Row counts per cell and number of rows per group outside all conditioning regions. |
| `effective_sample_size` | $(\sum_i w_i)^2/\sum_i w_i^2$ within each cell, or zero for no positive weight. This measures weight concentration only. |
| `supported` | True when both thresholds are met and the cell has positive weight. Unsupported fractions are NaN. |
| `total_variation(first, second)` | One distance per region. Pass group IDs, even when their values differ from row numbers. A missing comparison returns NaN for that region. |
| `sources(group, condition)` | Source pairs in input order for every row counted in that cell, even if its fractions are withheld. |
| `metadata` | Source pairs, group and condition assignments, thresholds, weight provenance and attribution. |

For two groups $a,b$ within region $c$, the distance is
$\tfrac12\sum_j |p_a(j\mid c)-p_b(j\mid c)|$. It ranges from zero for
agreement to one for disjoint outcome distributions. The sum includes
the unassigned category. Rows outside all conditioning regions have no
conditioning cell and appear only in the outside count.

## Which weights answer the question?

- To compare two starts under the **same window potential**, use raw
  observations for a descriptive comparison. Vary the bin width. A wide
  region can mix different parts of the restrained coordinate.
- To compare different windows at a common target, account for the
  generating bias within each finite region. The
  [rotated double well](benchlab/synthetic/2d/hidden_slow_coordinate/conditional_windows.md)
  uses a separate inverse bias factor per window. Splitting the weights
  of a pooled MBAR fit by generating state generally changes the target.
- Check independent repetitions and trajectory length. A large effective
  sample size can still arise from many correlated frames.

The [alanine lesson](cookbook/starting_conformations.ipynb) shows how to
locate the contributing structures and repeat the comparison at several
angular resolutions.

With a reliable reference, [compare the population errors](sampling_comparison.md)
after trying different responses to starting-state dependence.
