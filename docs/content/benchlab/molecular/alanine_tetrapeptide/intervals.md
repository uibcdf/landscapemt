# How often should a peptide simulation restart?

**No interval showed a reliable advantage over 50 ps.** One restart
after the pilot yielded the largest observed number of campaigns
reaching a third region, 3 of 9. Continuous dynamics reached three
regions in 2 of 9 and the shortest interval in 1 of 9. The results
also show why a visit made by a parent can be missing from the history
of its child.

The [Cookbook lesson](../../../cookbook/tetrapeptide_intervals.ipynb)
reads the {download}`45 outcomes <intervals.csv>` and
{download}`angles, launch coordinates and parent map <intervals.npz>`.
The {download}`restart ledger <interval_parents.csv>` records all 486
launches across the schedules, including the shared first launches.

## Why vary the interval?

In the [longer control runs](controls.md), four of nine uninterrupted
campaigns from `-+-` reached a third region by 1 ns per path. None of
the nine campaigns with 50 ps restarts did. In those four cases one
path confirmed `---` and then `+--`. The times between first
confirmations ranged from 57 to 616 ps. We designed a new experiment
to see how the frequency of uniform restarts affects discovery.

## Keep cost and initial selection matched

Start nine new campaigns from the same minimized `-+-` structure of
ACE–Ala₃–NME. Two continuous 1 ns paths provide the control and the
initial pool. Expose only the first 50 ps of each to the restart
strategies. Each frame after launch represents 1 ps. Every strategy
pays for both paths, including that initial pool, for 2 ns per campaign.

| Schedule | Restart rounds | Selection times in ps per path |
| --- | ---: | --- |
| Continuous | 0 | Keep each initial trajectory intact |
| 50 ps | 19 | 50, 100, …, 950 |
| 190 ps | 5 | 50, 240, 430, 620, 810 |
| 475 ps | 2 | 50, 525 |
| 950 ps | 1 | 50 |

These intervals divide the remaining 950 ps exactly. Each selection
draws two distinct frames uniformly from the arm's complete eligible
history, omitting all launch frames. A parent can come from either slot
and any completed round. Assign fresh velocities at every restart. Match
the first parents, velocities and noise across restart schedules.

Run the first two children for 950 ps once. At a decision after 50 ps of
child dynamics, expose just those 50 ps per child. Each arm then follows
its own selections. A separate 50 ps retry of **both** first children of
campaign 42 reproduced every coordinate and all six dihedrals of the
corresponding prefixes exactly on this build. Their parents were segment
1 at frame 14 and segment 0 at frame 34.

The 45 arms cost 90 ns before sharing. Reusing the common pilots saved
3.6 ns. Reusing the first child prefixes saved another 12.87 ns.
Integration took **73.53 ns**, plus 0.10 ns for the separate retry.
The nine campaigns are the independent replicates.

## Who reached a third region?

Count the starting region as known. Credit an entry after three successive
observations in the same new region, including the entry. A copied launch
and continued residence there earn no credit. Visits to two additional
regions on different paths can jointly qualify a campaign. The ten-frame
column repeats the third-region check with the longer dwell.

| Schedule | Rounds after pilot | Second region | Third region | Third at ten | Same segment | Across copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous | 0 | 3 | 2 | 2 | 2 | 0 |
| 50 ps | 19 | 6 | 1 | 1 | 0 | 1 |
| 190 ps | 5 | 5 | 2 | 2 | 1 | 0 |
| 475 ps | 2 | 3 | 0 | 0 | 0 | 0 |
| 950 ps | 1 | 5 | 3 | 3 | 3 | 0 |

Each entry after the round count is a count out of nine. The last two
columns use the three-frame rule and describe the following two ways
to observe the order `-+-`, `---`, `+--`.

- **Same segment** requires a segment launched in `-+-` and the first
  confirmed entry into `---` before the first confirmed entry into `+--`.
- **Across copies** requires the two confirmations in different segments
  of one family. Trace each selected frame back to the pilot and discard
  every later event of each ancestor. Never extend a dwell across a copy.
  Confirmations in unrelated branches cannot establish this order.

Both indicators can be true in one campaign. A first-confirmation order
allows intervening visits. It does not establish a direct transition,
an obligatory intermediate or a kinetic rate.

**The endpoint changes what looks promising.** The 50 ps schedule
reached a second region in six campaigns, the most of any arm. Only
one reached a third region. With a single restart five reached a
second region and three reached a third. In campaign 42, the 190 ps
schedule reached `++-` and then `+--` on segment 11. That counts as
three regions including the start, without the specified visit to `---`.

### When the parent keeps a visit that its child loses

The only third-region success at 50 ps occurred in campaign 50.
Segment 13 descended from segments 0, 3, 5 and 10. Segment 3 entered
`---` at its local frame 17. Its child launched from frame 24. The
three-frame rule confirmed the entry at 19, before the copy. The
ten-frame rule confirmed it at 26, after the copy. Segment 13 later
entered `+--`. The copied residence in `---` never earned a new entry.

The campaign still confirmed all three regions at both thresholds.
Only the shorter rule retained the ordered pair of confirmations on
this branch. The [lesson](../../../cookbook/tetrapeptide_intervals.ipynb)
reconstructs the copied frames with `trace_campaign_lineage` and
illustrates the discarded part of the parent's path.

## Matched contrasts

The reference is uniform restart every 50 ps. A win means only the
alternative confirmed a third region. Include both kinds of ties in
the denominator of nine. Gain is the change in success fraction in
percentage points. Each one-sided exact McNemar test conditions on
the discordant campaigns. The adjusted p-value is four times the raw
p-value, capped at one.

| Alternative | Wins | Losses | Ties | Gain (points) | Raw p | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous | 2 | 1 | 6 | +11.1 | 0.5000 | 1.0000 |
| 190 ps | 2 | 1 | 6 | +11.1 | 0.5000 | 1.0000 |
| 475 ps | 0 | 1 | 8 | -11.1 | 1.0000 | 1.0000 |
| 950 ps | 2 | 0 | 7 | +22.2 | 0.2500 | 1.0000 |

The single-restart schedule gained two successes and lost none,
with seven tied pairs. Its exact p-value before adjustment is 0.25.
None of the alternatives showed a statistically supported improvement.
The response varied with the interval and the number of discordant
pairs was small. Keep continuous dynamics and single restart as
controls when testing adaptive selection. This experiment tests
uniform selection and cannot rank adaptive methods.

## Read the archive

- In `intervals.csv`, `second_*` and `third_*` are elapsed confirmation
  columns per path. A miss is −1. `regions_*` includes the initial region.
  `same_segment_*` identifies a qualifying continuous segment.
  `ancestor_*` and `child_*` identify the two segments witnessing an
  inherited order, possibly with other ancestors between them. A value
  of −1 means no such witness. Suffixes 3 and 10 give the required dwell.
- In `interval_parents.csv`, segments are local to a campaign and arm.
  Segments 0 and 1 form the pilot. Segment `2*r + slot` belongs to restart
  round `r` from 1, with slots 0 and 1. `parent_frame` is local to its
  source segment. `start_column` and `intervals` count elapsed and newly
  simulated intervals per path, respectively. `draw_probability` is
  conditional on any earlier draw in that round.
- In `intervals.npz`, `campaign_ids` runs from 42 to 50. Each `layout`
  row gives a physical pair's launch column and number of new observations.
  Row zero contains the continuous control. Row one contains the full first
  restart. Later rows belong to a single schedule. The parent CSV's
  `pair_index` refers to this table. `parents` has shape (9, 24, 2, 2)
  with campaign, physical pair excluding the control, slot and
  (parent segment, local frame).
- `angles` has shape (9, 2, 4110, 3, 2) for campaign, slot, stored frame,
  alanine and (φ, ψ). Split the stored-frame axis into 25 blocks using
  `layout`. Include frame zero once per block. `launch_positions` has
  shape (9, 25, 2, 42, 3) for campaign, physical pair, slot, atom and
  Cartesian component in [pilot order](restarts.md). Read angles and
  `max_error` in degrees and positions in nm using their PyUnitWizard
  QuantityRecord metadata.

## Reproduce the experiment

Run these commands from the checkout in Bash. Give each command a new
directory. The first runs the dynamics. For disjoint sets of campaigns
pass the directories together after `--inputs`. Assembly checks every
source, copied coordinate and launch angle and requires all nine IDs.

```bash
python -m devtools.studies.check_tetrapeptide_intervals --campaigns {42..50} --output runs
python -m devtools.studies.summarize_tetrapeptide_intervals --inputs runs --output results
```

Use `100000 + 1000*i + 10*k` as the base seed for campaign `i` and
`layout` index `k`. The restart selection seed is the base. Velocity
and noise seeds use offsets (1, 2) and (3, 4) in slot order. This
experiment uses the [paired study's model](policies.md), initial frame
of pilot run 22, Amber ff14SB in vacuum at 400 K and OpenMM 8.6.1
Reference with a 2 fs step. MolSysMT checked all three stereocenters
and the dihedral quartets. The largest wrapped angle difference from
MDTraj was below 0.000068°. Exact stochastic replay can depend on the build.
