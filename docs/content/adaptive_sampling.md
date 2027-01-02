# Adaptive sampling

Use `landscapemt.sampling.select_adaptive_frames` between rounds of
simulation to choose new starting structures. Use
`landscapemt.diagnostics.basin_discovery` to check which basins the
trajectories actually reach. You control the dynamics, the coordinates
used for selection and the basin definitions used for evaluation.

The [Cookbook lesson](cookbook/adaptive_sampling.ipynb) runs eight
rounds on a two-dimensional funnel. The [BenchLab comparison](benchlab/synthetic/2d/hierarchical_funnel/adaptive_sampling.md)
includes two reference strategies and a case where the observed
coordinate misses a slow process.

## Assign molecular angles to cells

Use `landscapemt.sampling.assign_angular_cells` to keep the same cell
IDs as new frames arrive. Supply a quantity in degrees or radians with
one row per eligible observation. A vector represents one angle. A matrix
has one column per angle. Use the same columns in the same order and the
same `n_bins` across rounds.

```python
import numpy as np
import pyunitwizard as puw
import landscapemt as lmt

angles = puw.quantity([[179, 0], [-179, 360], [30, -60]], "degree")
grid = lmt.sampling.assign_angular_cells(angles, n_bins=6)
np.testing.assert_array_equal(grid.bin_indices, [[3, 0], [3, 0], [1, 5]])
np.testing.assert_array_equal(grid.cells, [18, 18, 11])
```

Each axis has `n_bins` equal bins centered at multiples of one turn
divided by `n_bins`. With six bins, bin zero spans [−30°, 30°) and
bin three spans [150°, 210°) modulo 360°. At an edge the increasing-angle
bin wins. In turns, the tolerance for an exact edge is eight times
float64 machine epsilon. Inputs must be finite and nonempty.
Use an integer `n_bins` from 2 to 2⁴⁸ − 1 with at most 2⁶³ possible cells.

`AngularCells.cells` encodes each row of `bin_indices` in base `n_bins`,
with the last angle varying fastest. These read-only labels can be sparse.
Pass `cells=grid.cells` and the same row order to the selector below.
The [tetrapeptide lesson](cookbook/tetrapeptide_restarts.ipynb) uses
three φ or three ψ angles to choose parents and evaluates both choices
against the same eight regions.

## Select the next starting frames

```python
import numpy as np
import landscapemt as lmt

sources = np.array([[0, 10], [0, 20], [1, 10], [1, 20], [2, 10], [2, 20]])
cells = np.array([3, 3, 3, 8, 8, 11])

draw = lmt.sampling.select_adaptive_frames(
    sources, cells=cells, n_starts=2, policy="least_counts", seed=7
)
np.testing.assert_array_equal(draw.cell_ids, [3, 8, 11])
np.testing.assert_array_equal(draw.counts, [3, 2, 1])
np.testing.assert_array_equal(cells[draw.indices], [11, 8])
np.testing.assert_allclose(draw.draw_probabilities, [1, 0.5])
print(draw.source_indices)
```

Each row of `source_indices` identifies one eligible observation by a
unique pair of nonnegative integers, the trajectory ID and the frame ID.
Assign a new trajectory ID whenever local frame numbering restarts. Supply
one nonnegative integer cell label per row. Use observations at a common
stride. Include the full eligible history of this campaign and exclude
copied launch frames. When the partition changes, relabel all observations
together. Retain the previous labels for replay.

Choose `n_starts` between one and the pool size. Counts are fixed at
the beginning of a call. Each draw uses a remaining frame chosen uniformly
within the selected cell. A row can appear only once in a batch. Several
frames can come from the same trajectory.

| Policy | Selection rule |
| --- | --- |
| `inverse_count` (default) | Give cell $c$ weight $1/(1+n_c)$ for $n_c$ observations. Renormalize over cells that still have frames. A cell can be chosen again immediately. |
| `least_counts` | Prefer the smallest observed count. The recorded score is $-n_c$. |
| `fast` | Rank by a directed goal, low counts and separation from cells already selected in this batch. |
| `adaptive_bandit` | Rank by the mean stability reward of paths from a cell plus a bonus for limited sampling. |

The three ranking policies choose uniformly between tied leaders and use
each available cell once before starting a new pass. Use
[uniform or balanced selection](starting_frames.md) to draw from the
pool without ranking by past counts.

## Direct the search with a goal

For `fast`, supply two additional dimensionless arrays, both in the
order of `np.unique(cells)`. Give each occupied cell a score in $[0,1]$
with higher scores preferred. Divide distances by a positive Gaussian
width in the same units. For a periodic coordinate, wrap the differences
before taking distances. The matrix must be symmetric and nonnegative
with zeros on the diagonal.

```python
# Three cells with equal counts. The first two are close together.
centers = np.array([0.0, 0.1, 3.0])
directed = lmt.sampling.select_adaptive_frames(
    sources, cells=[3, 3, 8, 8, 11, 11], n_starts=2, policy="fast",
    goal_scores=[1.0, 0.8, 0.7],
    scaled_distances=np.abs(centers[:, None] - centers[None, :]),
    seed=7,
)
np.testing.assert_array_equal(directed.cells[directed.indices], [3, 11])
```

Cell 3 has the highest goal score. Cell 11 wins the second slot because
of its separation from 3. This variant of [FAST](https://doi.org/10.1021/acs.jctc.5b00737)
uses the count ranking and Gaussian term of
[Zimmerman et al., equations 11 and 12](https://pmc.ncbi.nlm.nih.gov/articles/PMC6571142/)
with both coefficients set to one. With goal $g_c$, counts $n_c$ and
scaled distances $D$, the score after $m$ draws from cells $c_j$ is

$$
g_c + \frac{n_{\max}-n_c}{n_{\max}-n_{\min}}
+ \frac{1}{m}\sum_{j=1}^{m}\left(1-\exp(-D_{c,c_j}^2/2)\right).
$$

The count term is zero for equal counts. The final term is zero on the
first draw. This implementation uses the supplied partition directly.
The dense matrix requires storage quadratic in the number of occupied cells.

## Select parents with AdaptiveBandit

Supply the current `state_probabilities` in ascending cell ID order.
The values must be finite, strictly positive and sum to one. If the
model includes other states, condition its distribution on the occupied
cells. Investigate unsupported states before assigning them a probability.
The selector accepts the probabilities independently of the fitting software.

```python
history = [[7, 10], [7, 20], [7, 30], [8, 10], [8, 20]]
draw = lmt.sampling.select_adaptive_frames(
    history, cells=[9, 9, 2, 2, 2], n_starts=2, policy="adaptive_bandit",
    state_probabilities=[0.8, 0.2], exploration=0.75, seed=41,
)
np.testing.assert_array_equal(draw.cell_ids, [2, 9])
np.testing.assert_array_equal(draw.counts, [3, 2])
np.testing.assert_allclose(draw.bandit.rewards[0], np.log([0.2, 0.2, 0.8]).mean())
np.testing.assert_array_equal(draw.cells[draw.indices], [2, 9])
```

This implementation uses the stability reward and upper confidence bound
in [Pérez et al., equations 5 and 6](https://arxiv.org/pdf/2002.12582).
Each observed frame is an action. The reward of frame $i$ in a segment
ending at $L$ is the mean of $\log p$ from $i$ through $L$, inclusive.
A terminal frame contributes its own log probability. Use a separate
ID at every gap or restart. Within an ID the frame numbers must increase
at the common stride. Rows from different trajectories may interleave.

For each cell $c$, average the rewards of the $n_c$ actions starting in
that cell to obtain $Q_c$. With $N$ observations in the full pool and
the supplied dimensionless exploration coefficient $\lambda$, rank by

$$
Q_c + \lambda\sqrt{\frac{\log N}{n_c}}.
$$

Use `exploration=0` to rank solely by estimated stability. Positive values
favor less sampled cells. Scores are in units of $k_B T$ and remain fixed
within a batch. No goal prior or pseudocount is added. Recompute the
probabilities and resupply the full history on the next call. If the
partition changed, reassign every frame before computing the scores.

`draw.bandit` is a `BanditScores` snapshot. Inspect `rewards` in candidate
row order and `values`, `bonuses` and `state_probabilities` in `cell_ids`
order. Save the model version and the definition of its states separately.
Other policies return `None` for `draw.bandit`.

Try the [Metabasis lesson](cookbook/adaptive_bandit.ipynb) and the
[two starting basins](benchlab/synthetic/2d/hierarchical_funnel/adaptive_bandit.md).
An inaccurate probability model can favor a region simply because many
short paths started there.

## Replay a selection

`AdaptiveFrameSelection` preserves the ordered `candidate_sources`,
`cells`, ascending `cell_ids`, `counts`, policy, seed, goal scores and
distances. Use `indices` to recover rows and `source_indices` to launch
the children in draw order. The metadata includes NumPy version, random
generator and method attribution. Retain the mapping to the original
trajectory files and record the velocity and dynamics seeds separately.

For each slot, `scores` records the chosen cell's weight or ranking
score. The product of `cell_probabilities` and
`within_cell_probabilities` gives `draw_probabilities`, conditional
on the preceding choices. These values differ from the chance of being
included anywhere in a batch. They do not give equilibrium weights.

## Save a round before propagation

Use [the round lesson](cookbook/adaptive_replay.ipynb) to rehearse an
interruption. `sampling.plan_adaptive_round` accepts a starting-frame
selection, an adaptive draw or a `select_frontier_frames` result. Use
an independent root seed per campaign. The round number separates its
child streams. Record the source archive identity, the feature mapping,
velocity handling and dynamics in `protocol`.

Save the plan with `save` before submitting children. A coordinator calls
`with_attempt` to obtain a new snapshot after each outcome. Supply the
integrated steps even on failure. Successful attempts need a complete
file. Use a new filename for every snapshot. Keep local files in place
and load trusted records with `sampling.load_adaptive_round`. This
recomputes the decision and verifies each output checksum. Review
in-flight work separately, then retry only the `pending` child indices.
The engine handles any internal restart. A retry in this accounting
model repeats the whole child from its parent.

If a trusted output directory has moved behind a symbolic link at its
original path, pass `resolve_links=True` to `load_adaptive_round`.
The reader verifies the original snapshot and child checksums and
returns the current physical paths. The default requires the original
resolved paths.

The [frontier comparison](benchlab/synthetic/2d/hierarchical_funnel/frontier.md)
describes the kNN-AS and REAP feature, tie and probability conventions.

## Measure basin discovery

```python
visits = lmt.diagnostics.basin_discovery(
    [[0, 1, 1, 1, 0], [2, 2, 2, 2, 2]],
    n_basins=3, initially_visited=[0], min_dwell=3,
)
np.testing.assert_array_equal(visits.first_confirmation, [0, 3, -1])
np.testing.assert_array_equal(visits.visits, [[0, 1, 1, 3]])
np.testing.assert_allclose(visits.coverage, [1/3, 1/3, 1/3, 2/3, 2/3])
```

Each row of `assignments` is a continuous segment at a common saved
stride. The first column holds the starting frame. Supply at least one
more column. Labels run from zero to `n_basins - 1`. Use `-1` for an
observed point outside every basin. Split at gaps and restarts. For a
true extension, retain the preceding observations so that an unfinished
dwell can continue.

A visit begins when the label changes to a basin and earns credit after
`min_dwell` consecutive observations there, counting the entry frame.
The default is three. A copied starting structure earns no credit for
staying in place. In the example, basin 2 remains unconfirmed. Pass
previously confirmed IDs in `initially_visited` or use `None` to start
with none.

`BasinDiscovery.first_confirmation` gives the first confirmation column
for each basin, zero for already known basins and −1 for missing ones.
`coverage` gives their cumulative fraction. Each row of `visits` lists
the segment, basin, entry column and confirmation column in chronological
order. Simultaneous first hits in one basin count as one discovery and
the remaining hits as revisits. `n_discoveries` and `n_revisits` count
these events across all rows. Use synchronized segments for each call
and carry forward the confirmed IDs between rounds.

## Find a restart state after confirmation

Use `diagnostics.restart_candidates` to match a fine observation clock
to a sparse inventory of complete states. Here the first visit to 1
ends before frame 4. The second visit qualifies exactly at frame 6.

```python
from landscapemt.diagnostics import restart_candidates

pool = restart_candidates(
    [[0, 1, 1, 0, 1, 1, 1]], source_indices=[[0, 4], [0, 6]],
    n_basins=2, min_dwell=2, initially_visited=[0],
)
assert pool.source_indices.tolist() == [[0, 6]]
```

Read `pool.discovery.visits` alongside `pool.next_frames` and
`pool.eligible`. A value of −1 means no later state was available.
The [storage study](benchlab/molecular/aib9/restart_states.md)
compares different save intervals and offsets.

## Estimate the chance of discovering a new basin

Use `landscapemt.diagnostics.discovery_probability` to choose a simulation
duration from independent continuous paths. Give it one row per trial,
with the same starting protocol, stride, number of observations and set of
known basins. Include all assigned starting labels in `initially_visited`.
An observation outside every region has label −1. A missing observation
breaks continuity and cannot be replaced by −1 or padded to the horizon.

```python
import numpy as np
import landscapemt as lmt

trials = lmt.diagnostics.discovery_probability(
    [[0, 1, 1, 1, 0], [0, 0, 1, 1, 1], [0, 1, 0, 0, 1]],
    n_basins=2, initially_visited=[0], min_dwell=3,
)
np.testing.assert_array_equal(trials.first_confirmation, [3, 4, -1])
np.testing.assert_array_equal(trials.first_basin, [1, 1, -1])
np.testing.assert_array_equal(trials.n_confirmed, [0, 0, 0, 1, 2])
np.testing.assert_allclose(trials.probability, [0, 0, 0, 1 / 3, 2 / 3])
assert trials.median_confirmation == 4
```

Here the first two trials each discover the same basin. Both count toward
the probability. The last trial ends before it confirms a new visit and
stays in the denominator. A value of −1 in either first-event field means
no success by the final column. `median_confirmation` is the earliest
column where at least half the paths have succeeded, or `None` if the
sample never reaches half. Convert columns to elapsed times using the
saved stride. For parallel paths count all integration steps in the cost.

`DiscoveryProbability.intervals` contains a lower and upper 95% exact
binomial confidence limit at each column. These pointwise limits assume
independent trials with the same success probability at a fixed budget.
Do not treat overlapping prefixes, related children or multiple visits as
independent observations. Evaluate a selected budget on new campaigns.

The [duration lesson](cookbook/tetrapeptide_duration.ipynb) compares two
starting regions and checks the result with a separate count on the
[saved φ angles](benchlab/molecular/alanine_tetrapeptide/duration.md).

## Compare discovery across matched campaigns

Use `campaign_discovery` to score one strategy in a campaign. Supply
labels with axes (round, path, column). For unequal durations, pass a list
of matrices, one per round, with the same number of paths. Use a common
observation stride. Include the pilot as the first round and the launch
in column zero of every round. Leave each matrix at its observed length.
Each row in the next round starts a new segment unless
`continuous=True`. Use that flag only if the same paths continue with
their dynamics intact and their final labels repeated at the boundary.

```python
rounds = [[[0, 0, 1, 1]], [[1, 1, 1, 1]]]
options = dict(n_basins=2, initially_visited=[0], min_dwell=3)
extend = lmt.diagnostics.campaign_discovery(rounds, continuous=True, **options)
restart = lmt.diagnostics.campaign_discovery(rounds, continuous=False, **options)
np.testing.assert_array_equal(extend.first_confirmation, [0, 4])
np.testing.assert_array_equal(restart.first_confirmation, [0, -1])
np.testing.assert_array_equal(extend.pending_visits, [[0, 1, 2, 3, 4]])
np.testing.assert_array_equal(restart.pending_visits, [[0, 1, 2, 3, -1]])
```

The repeated boundary costs zero steps. The third observation in region 1
arrives at elapsed column 4 for the continuous path. The restart stays in
its copied region and never enters it again. For parallel paths, multiply
the confirmation column by the number of paths and the integration steps
per observation for aggregate cost. Segment IDs in `visits` are path IDs
for extension and `round * n_paths + slot` for restarts, from zero.

Read `pending_visits` to find entries still awaiting confirmation at
an internal boundary. Its columns are segment ID, basin, entry column,
first boundary reached and outcome. A positive outcome gives the eventual
confirmation on that path. Zero means the path left too soon. A value
of −1 means follow-up ended while the path was still in the region.
In this example the entry at 2 is pending at 3. Its outcome is 4 for
extension and unknown for restart. Each entry appears once, even if the
dwell spans several boundaries. The ledger excludes basins that any
path had already confirmed by that boundary. For a shorter budget, pass
only the rounds observed by that time.

For a fixed discovery target, give `compare_discovery_strategies` one
success indicator per strategy per independent campaign. Run every
strategy to the same budget. Match the initial pool within each campaign.
Count a discovery in the shared pilot in every arm and include campaigns
in which all strategies missed. The following example uses four campaigns.

```python
paired = lmt.diagnostics.compare_discovery_strategies(
    [True, False, True, True, False, False, True, False],
    strategies=["extend", "uniform"] * 4,
    campaign_ids=np.repeat([5, 6, 7, 8], 2),
    integration_steps=[250_000] * 8,
)
assert paired.strategy_names == ("extend", "uniform")
assert paired.wins[0, 1] == 2 and paired.wins[1, 0] == 0
assert paired.ties[0, 1] == 2
assert paired.gains[0, 1] == 0.5 and paired.p_values[0, 1] == 0.25
```

Read row `i` against column `j` in sorted strategy order. Gains equal
the difference of the two success fractions, including ties in both
denominators. The one-sided exact McNemar test uses only the campaigns
where one of the pair succeeded. It returns 1 for a pair with no such
campaigns. The p-values are unadjusted. Choose the comparisons and the
minimum useful gain in advance and account for multiple tests.

The [paired tetrapeptide lesson](cookbook/tetrapeptide_policies.ipynb)
applies this procedure to six strategies in two starting regions with
[144 saved outcomes](benchlab/molecular/alanine_tetrapeptide/policies.md).

## Trace a restart to the copied frame

An observation may belong to the campaign without belonging to the
history of a particular child. Supply `parent_frames` to record which
part of a parent's history the child inherits. Use one matrix per
restart round, excluding the pilot. Each row gives the parent segment
ID and the frame local to that segment, in child launch order.

```python
import numpy as np
import landscapemt as lmt

blocks = [
    [[2, 0, 0, 0, 1, 1, 1]],  # the pilot confirms both 0 and 1
    [[0, 4, 4, 4]],           # the child starts at pilot frame 3
]
history = lmt.diagnostics.campaign_discovery(
    blocks, n_basins=5, initially_visited=[2], continuous=False,
    parent_frames=[[[0, 3]]], min_dwell=3,
)
branch = lmt.diagnostics.trace_campaign_lineage(history, segment_id=1)
np.testing.assert_array_equal(branch.segment_ids, [0, 1])
np.testing.assert_array_equal(branch.last_frames, [3, 3])
np.testing.assert_array_equal(branch.visits, [[0, 0, 1, 3], [1, 4, 7, 9]])
assert history.first_confirmation[1] == 6
```

The pilot confirms region 1 at column 6, after the copied frame.
The branch omits that visit. The child's entry into region 4 still
has campaign column 7. These columns measure simulation budget. A gap
between a copied frame and its child's launch has no dynamical meaning.

`CampaignLineage.segment_ids` lists the ancestors and the requested
segment in order. `last_frames` gives the last local frame retained in
each. The four columns of `visits` have the same meaning as in
`BasinDiscovery`. A confirmation exactly at the copied frame survives.
An unfinished dwell cannot continue across a restart.

Parent IDs can reach back to any completed earlier round. Use frames
from 1 through that round's width. The diagnostic checks label
agreement at the launch. Check that the coordinates themselves
match when generating the trajectories. `metadata["round_widths"]`
contains the number of new observations per path in each round.
`metadata["round_width"]` is `None` for unequal rounds.

The [restart interval lesson](cookbook/tetrapeptide_intervals.ipynb)
uses a real parent map to distinguish an uninterrupted trajectory from
a discovery assembled across related segments.

## Recover the route between sustained visits

When the question concerns a transition, inspect each continuous
segment separately. A parent and a child can jointly discover both
endpoints without either path recording a passage between them.
Use `landscapemt.kinetics.extract_passages` with the same
`StateTrajectory` inputs used for transition counts.

```python
from landscapemt.kinetics import StateTrajectory, extract_passages

run = StateTrajectory("trial", [0, 0, 3, 7, 3, 7, 7], [10, 15, 20, 25, 30, 35, 40])
result = extract_passages([run], endpoints=(0, 7), dt="5 ps", min_dwell=2)
event, = result.passages
assert event.route == (0, 3, 7, 3, 7)
assert (event.departure, event.arrival, event.confirmation) == (1, 5, 6)
source = result.trajectories[event.trajectory_index]
frames = source.structure_indices[event.departure:event.arrival + 1]
assert list(frames) == [15, 20, 25, 30, 35]
elapsed = (event.arrival - event.departure) * result.dt
```

The first contact with 7 lasts just one observation. The qualifying
visit starts at column 5. The interval from the last sustained 0 to
the first frame of that visit is 20 ps. Confirmation takes another
5 ps. Keep the short contact in the route. A second sustained visit
to 0 would move the departure forward. Both directions are counted.
With the default `min_dwell=1` every contact qualifies.

Supply two different nonnegative endpoint IDs. Use one common positive
`dt`, in physical or reduced units, or provide regular `times` on all
segments. The tuple `result.passages` can be empty. Events follow
input order and use local zero-based columns. The original state
and structure IDs remain in `result.trajectories`. The arrays in
`result.state_ids` contain the labels actually scanned.

Mark missing frames with `gap_mask`. For an observed but unassigned
label of −1, choose `unassigned="gap"` to break continuity or supply a
new integer to retain it as a state. Gaps and changes of segment end
the current search. Split trajectories at each restart. The
[Aib₉ lesson](cookbook/aib9_passages.ipynb) checks what an apparently
simultaneous change can conceal between two coordinate frames.

## Check pressure-coupled paths before choosing starts

Use `landscapemt.diagnostics.npt_block_drift` to compare consecutive
blocks within each run. Supply one vector per observable or matrices
with one row per path and a common atom count. Begin each row with
the observation at the start of pressure control. Use a regular stride
and split at missing intervals, protocol changes and restarts.

```python
import numpy as np
import pyunitwizard as puw
from landscapemt.diagnostics import npt_block_drift

report = npt_block_drift(
    puw.quantity([303, 299, 301, 302, 300], "K"),
    puw.quantity([10, 10, 10, 11, 11], "nm**3"),
    puw.quantity([-502, -504, -506, -500, -502], "kJ/mol"),
    block_size=2,
    n_atoms=100,
)
np.testing.assert_array_equal(report.block_ends, [2, 4])
np.testing.assert_array_equal(report.volume_changes, [[0, 1]])
np.testing.assert_allclose(report.relative_volume_change, [[0.1]])
np.testing.assert_allclose(
    puw.get_value(report.energy_change_per_atom, to_unit="kJ/mol"), [[0.04]]
)
```

Column zero supplies the initial volume. Each subsequent observation
enters one block mean. Here the first block has mean temperature 300 K,
the second 301 K. The visible volume change into the second block counts
once. Several proposals can occur between observations, so these counts
cannot give an acceptance rate. Changes use the later mean minus the
earlier mean, divided by the earlier mean for volume or the total number
of atoms for potential energy. Provide at least two complete blocks.

The [solvated Aib₉ lesson](cookbook/aib9_relaxation.ipynb) uses
four paths to show why stable thermodynamic observables alone cannot
establish equilibration of the peptide.

### Find a common interval at the end of the runs

`npt_stability_window` takes the output of `npt_block_drift`. Specify
the temperature target and tolerance, the maximum relative volume
change as a fraction and the energy change limit per atom. Each
retained block needs at least one visible volume change. Temperatures
at the tolerance pass. Absolute volume and energy changes must stay
strictly below their limits.

```python
import numpy as np
import pyunitwizard as puw
from landscapemt.diagnostics import npt_block_drift, npt_stability_window

drift = npt_block_drift(
    puw.quantity(np.full((2, 7), 300), "K"),
    puw.quantity([[9, 9, 11, 11, 13, 11, 13], [9, 9, 11, 9, 11, 9, 11]], "nm**3"),
    puw.quantity(np.zeros((2, 7)), "kJ/mol"),
    block_size=2,
    n_atoms=100,
)
window = npt_stability_window(
    drift,
    target_temperature="300 K",
    temperature_tolerance="5 K",
    max_relative_volume_change=0.05,
    max_energy_change_per_atom="0.25 kJ/mol",
    min_blocks=2,
)
np.testing.assert_array_equal(window.start_indices, [2, 0])
assert window.common_start == 2
assert not window.volume_change_ok[0, 0]
```

The first path has mean volumes of 10, 12 and 12 nm³. The first
change exceeds 5%, so its final two blocks qualify. The second path
qualifies from the beginning. The longest common interval starts at
column 2. Keep that observation as the boundary when slicing all three
series with `series[:, window.common_start:]`. Means begin at column 3.

Each row of `temperature_ok` and `volume_changed` refers to individual
blocks. Column `j` of `volume_change_ok` or `energy_change_ok` compares
blocks `j` and `j + 1`. If a path lacks enough final blocks, its
`start_indices` entry is −1 and `common_start` is `None`. Check for
that outcome before slicing. A boundary of zero is valid.

The [extended Aib₉ controls](cookbook/aib9_stability.ipynb) repeat
the calculation at two block sizes and check for slower drift. They
then test a fixed boundary using new random seeds. Thermal stability
and a sustained visit to a conformation answer different questions.

## Measure simulation throughput

Record newly integrated time and elapsed wall time per run. Give all
workers the same timing boundaries. For instance, include setup,
reporting and final writes in every measurement. Leave any inherited
parent trajectory out of the integrated time.

```python
import numpy as np
import pyunitwizard as puw
from landscapemt.diagnostics import simulation_throughput

rates = simulation_throughput(
    puw.quantity([1, 1, 1], "ns"),
    puw.quantity([100, 200, 100], "s"),
    start_offsets=puw.quantity([0, 0, 200], "s"),
)
np.testing.assert_allclose(puw.get_value(rates.pooled_rate, to_unit="ns/day"), 648)
np.testing.assert_allclose(puw.get_value(rates.campaign_rate, to_unit="ns/day"), 864)
```

The three runs produce 3 ns in 400 worker seconds. Two start together
and the last finishes at 300 s. The pooled rate uses 400 s. The campaign
rate uses 300 s and includes any idle time between runs. Read
`run_rates` for individual speeds. If the schedule is unknown, omit
`start_offsets`. For multiple runs this leaves `campaign_duration`
and `campaign_rate` unset.

The [10 ns Aib₉ lesson](cookbook/aib9_reference.ipynb) measures both
rates and compares discovery at equal integrated time. A high throughput
can accompany many returns to the same conformation.

## Plan the number of paired campaigns

Use `landscapemt.diagnostics.discovery_power` before running new campaigns.
Choose the fixed budget, discovery criterion and family of comparisons.
Supply probabilities on a scale from 0 to 1.

- `discordance` is the probability that exactly one strategy succeeds.
- `true_gain` is the assumed difference in success probabilities in
  favor of the candidate. It cannot exceed `discordance`.
- `min_gain` is the minimum observed gain required for a positive
  decision. This is a separate criterion from the test against equality.
- `family_size` counts the planned one-sided comparisons. The individual
  test uses `alpha / family_size`. Defaults are one test and `alpha=0.05`.

```python
import numpy as np
import landscapemt as lmt

sizes = np.arange(25, 1501, 25)
plan = lmt.diagnostics.discovery_power(
    sizes, discordance=0.40, true_gain=0.15, min_gain=0.10, family_size=8,
)
eligible = plan.campaign_counts[plan.decision_power >= 0.80]
assert eligible.min() == 225
np.testing.assert_allclose(plan.decision_power[sizes == 225], [0.8466], atol=0.0001)
```

Here 27.5% of pairs are assumed wins, 12.5% losses and 60% ties.
For discordance `q` and true gain `g` these probabilities are
`(q + g) / 2`, `(q - g) / 2` and `1 - q`. If a baseline success rate is
known, check that assumed losses fit within baseline successes and wins
within baseline misses.

`test_power` gives the probability of rejecting equality. `decision_power`
gives the probability of both rejecting equality and reaching `min_gain`.
Both describe one contrast. The calculation sums over the possible
numbers of discordant pairs in independent, identically distributed
campaigns. Each conditional test uses the exact binomial upper tail.
Neither result accounts for estimating the inputs from a small pilot.
Check a range of plausible scenarios. Discrete thresholds can cause a
small drop in power even when the campaign count increases.

The [planning lesson](cookbook/tetrapeptide_controls.ipynb) uses four
budgets from [18 paired control campaigns](benchlab/molecular/alanine_tetrapeptide/controls.md)
and estimates the replication needed for a future comparison.
