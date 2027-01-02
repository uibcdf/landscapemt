# A merge has one coordinate parent

Run the [saved weights notebook](../../cookbook/saved_weights.ipynb)
for the exact first-passage calculation. Reading a WESTPA archive
requires the optional h5py dependency.

## Check a saved archive

`rare_events.read_westpa` reads a trusted local WESTPA version 7 archive
with one fixed target, one progress coordinate and a final pending
iteration. Supply the original coordinate unit. The reader checks the
unit total weight of each completed iteration, the balance of every
connected group of splits and merges, coordinate continuity and the
matching next-iteration recycling records. It requires explicit preceding
weight contributors after initialization. It rejects gaps and ambiguous
target histories.

On [WESTPA v2022.16](https://github.com/westpa/westpa/tree/v2022.16/tests/refs)
`west_ref.h5`, 50 completed iterations contain 9,985 segments. Iteration
51 is pending. Of the completed segments, 1,652 receive weight from
multiple contributors. Segment 14 in iteration 4 receives weight from
segments 0, 16, 19 and 17. Its coordinate trace is (1,3), (2,14),
(3,17), (4,14). Iteration numbers are one-based and segment IDs are
zero-based. A negative coordinate parent marks a fresh start.

All 39 recycled events match the independent `w_succ_ref.txt` table
by iteration, segment and weight. They sum to 4.97842225 × 10⁻¹⁵.
There are 39 zero-hit iterations before the first event. Counting
all completed iterations gives 9.95684450 × 10⁻¹⁷ per iteration.
A physical rate or mean first-passage time needs additional evidence
about the duration and the recycling process.

```bash
python -m devtools.studies.audit_recycling /path/to/westpa/tests/refs/west_ref.h5
```

## Exact check

Start in A. Each 2 ps step sends one quarter of A to I. One quarter of I
returns to A and another quarter enters the sink, with immediate
reinjection into A. The remaining mass stays in its original state.
The probability arriving at step $i$ is $(1-0.25^{i-1})/12$.
The final ten steps of 40 give a rate of 1/24 ps⁻¹ and a mean
first-passage time of 24 ps, matching the first-step equations.

`rare_events.recycling_flux` uses every retained interval, including
zeros. Use `stationary_recycling=True` only with evidence for the
stationary regime and the intended reinjection distribution. Zero
observed flux gives no finite estimate. Choose blocks long enough
that their means can reasonably be treated as independent. The
deterministic example tests the mean only.

## Independent stochastic runs

Repeat the two-state process with 16 walkers, 256 iterations and 64
independent seeds. If both states are occupied, restore eight walkers
per state. Split the heaviest in the smaller group. In the larger group,
merge the two lightest and choose the surviving parent in proportion
to its mass. Repeat until balanced. Verify conservation within each
state before proceeding. Across the full panel there were 37,095
binary splits and as many merges.

Discard 32 iterations per run. Bootstrap the remaining complete
histories 10,000 times with seed 451. The rate is 0.041623 ps⁻¹.
Inverting the pooled rate gives 24.025 ps and a 95% percentile
interval of 23.673–24.376 ps. The reciprocal requires a stationary
recycling law. An interval that reaches zero flux supplies no finite
upper endpoint for the passage time. Preserve the zero-hit runs.

Use the {download}`recycling_runs.npz` with the
[replicate lesson](../../cookbook/recycling_uncertainty.ipynb).
Regenerate it with `python -m devtools.studies.check_recycling_runs fresh.npz`.
The public `rare_events.recycling_ensemble` also accepts equally long
independent WESTPA archives for one fixed target. The single archive
above supplies no independent replicates.
