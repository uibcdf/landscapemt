# Select starting frames from saved trajectories

Use `landscapemt.sampling.select_starting_frames` to choose parents for
new trajectory segments. Draw uniformly over eligible frames or allocate
the starts as evenly as possible across observed groups. Examples of
groups include basins, starting trajectories and regions of a periodic
coordinate.

The [pentalanine lesson](cookbook/starting_frames.ipynb) recovers the
chosen frames with MolSysMT and launches one OpenMM trajectory per frame.
The [double-well study](benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md)
compares both selection rules against a known equilibrium probability.

## Example

Seven structures are available from two trajectories. Only one belongs
to group 8. Request four starts.

```python
import numpy as np
import landscapemt as lmt

sources = np.array([[0, 20], [0, 40], [0, 60], [0, 80],
                    [1, 20], [1, 40], [1, 60]])
groups = np.array([2, 2, 2, 8, 2, 2, 2])
select = lmt.sampling.select_starting_frames

uniform = select(sources, n_starts=4, seed=42)
balanced = select(sources, n_starts=4, strata=groups, seed=43)

print(balanced.source_indices)  # original (trajectory, frame) pairs
print(balanced.indices)         # row numbers in sources
np.testing.assert_array_equal(sources[balanced.indices], balanced.source_indices)
np.testing.assert_allclose(uniform.inclusion_probabilities, 4 / 7)
np.testing.assert_allclose(
    balanced.inclusion_probabilities, [0.5, 0.5, 0.5, 1, 0.5, 0.5, 0.5]
)
```

The single frame in group 8 is always chosen. Three of the six remaining
frames fill the other slots. No frame can appear twice in one draw.

## Define the candidate pool

- `source_indices` is an $N\times2$ array of unique nonnegative integer
  pairs. The first column identifies the source trajectory or segment.
  The second identifies the original frame within it. Keep a mapping to
  the file and, if needed, from simulation step to saved structure row.
- `n_starts` is an integer from 1 to $N$. Pass one pool per window if
  each window has its own quota.
- `strata` defaults to `None`. To balance across groups, supply one
  nonnegative integer label per eligible row. Labels may be nonconsecutive.
- `seed` is a nonnegative integer, default 0. Use separate seeds for
  independent draws and record velocity and propagation seeds separately.

Filter the source table and the labels with the same mask. For example,
given a `basin_populations` result with preserved source IDs, use

```python
keep = result.assignments >= 0
selection = lmt.sampling.select_starting_frames(
    result.metadata["source_indices"][keep],
    n_starts=6,
    strata=result.assignments[keep],
    seed=714,
)
```

This excludes unassigned observations. Retain the exclusion mask with
the study. The selector cannot discover a basin absent from its inputs.
Duplicate IDs, missing labels, invalid indices and requests larger than
the pool raise `landscapemt.ArgumentError`.

## How inclusion probabilities work

Uniform draws select $n$ distinct frames from $N$ with inclusion
probability $n/N$. Longer trajectories can supply more candidates.

Balanced draws fill groups equally until a group runs out of frames.
Redistribute any shortage among the other groups. If $r$ slots remain
for $m$ groups with unused capacity and $r<m$, choose $r$ of those
groups uniformly without replacement. Then sample uniformly within
each group. For a group of size $N_g$ with $q_g$ guaranteed slots,
each candidate has probability $(q_g+r/m)/N_g$ when eligible for that
last draw and $q_g/N_g$ otherwise. For example, when selecting two
starts from three groups, each group has a two-thirds chance of
providing one start.

## Keep a record of the decision

`StartingFrameSelection` retains the ordered `candidate_sources`,
`strata`, `seed` and the chosen row numbers in `indices`. Use
`source_indices` to recover the selected structures in child order.
For a balanced draw, rows are grouped by ascending stratum ID.
`inclusion_probabilities` aligns with the full eligible pool and sums
to `n_starts`. Index it with `indices` for the selected rows. The
metadata includes the strategy, NumPy version, generator and attribution.

Inclusion probabilities describe the selection procedure. Estimating an
equilibrium population from subsequent trajectories requires a separate
analysis. In particular, balancing two groups can impose a 50/50 mixture
even when the equilibrium probabilities differ. Related frames can also
produce correlated observations. Preserve segment boundaries, parent
IDs and retries. Never count the selection itself as a physical transition.

To update a choice from the accumulated observations over several
rounds, see [adaptive sampling](adaptive_sampling.md). Those selectors
report the probability of each draw given all earlier choices in the batch.
