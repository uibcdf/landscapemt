# How long and how many campaigns?

**Use 250 ps per path from `---` and 750 ps per path from `-+-` as
candidates for first discovery.** No common duration passed the pilot
rule. At 1 ns per path the controls differed in only one of nine pairs
from each start. A larger budget can leave less room to distinguish
strategies on this endpoint.

The [Cookbook lesson](../../../cookbook/tetrapeptide_controls.ipynb)
uses {download}`the outcomes at four budgets <controls.csv>`. For a
closer look at the trajectories, download {download}`the parent frames
and seeds <control_parents.csv>` and {download}`the angles and launch
coordinates <controls.npz>`.

## Isolate the effect of duration

The [first comparison](policies.md) had at most one success in 12
campaigns per strategy from `-+-`. We kept the same two starting
conformations and simulated **nine fresh pairs per start**. Each pair
shares its first two 50 ps trajectories. Extension continues the same
two paths. Uniform restart draws two distinct frames every 50 ps from
the eligible history of that arm and assigns fresh velocities.

We kept the restart interval fixed and varied the number of rounds.
Each of the 18 pairs supplies four nested budgets. Counting each prefix
as independent would quadruple the apparent sample size. The 36
uninterrupted 1 ns trajectories and 684 restarted 50 ps children cost
**70.2 ns** in total. Sharing the pilot saved 1.8 ns.

A success requires entry into a second region and three successive
observations in that region. We keep misses in the denominator. At each
budget the two controls should each have at least two successes and two
misses. At least two pairs should have different outcomes. Choose the
earliest qualifying duration common to both starts. If none qualifies,
report the first eligible duration for each start or leave it unresolved.
This screening rule seeks variation for a future comparison. It does
not test which control is better.

## Which durations distinguish the controls?

Every count is out of nine paired campaigns. The two middle columns
with “only” count the discordant pairs in each direction. The aggregate
cost of a single arm is twice the time shown per path.

| Start | ps/path | Extension hits | Uniform hits | Extension only | Uniform only | Discordant | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `---` | 250 | 3 | 6 | 1 | 4 | 5 | Yes |
| `---` | 500 | 6 | 8 | 1 | 3 | 4 | No |
| `---` | 750 | 8 | 8 | 1 | 1 | 2 | No |
| `---` | 1,000 | 8 | 9 | 0 | 1 | 1 | No |
| `-+-` | 250 | 3 | 1 | 2 | 0 | 2 | No |
| `-+-` | 500 | 5 | 1 | 4 | 0 | 4 | No |
| `-+-` | 750 | 5 | 3 | 3 | 1 | 4 | Yes |
| `-+-` | 1,000 | 6 | 5 | 1 | 0 | 1 | No |

At 250 ps per path from `---`, the controls disagreed in 5/9 pairs.
At 750 ps from `-+-` they disagreed in 4/9. Pointwise 95% exact binomial
intervals are 21.2–86.3% and 13.7–78.8%, respectively. They ignore the
choice of duration on the same data. No shared pilot had a confirmed
discovery. We would keep the two starts separate and compare strategies
at the same total cost **within** each start.

## What happens at a restart boundary?

Count entries into a region still unconfirmed by the campaign at the
first internal boundary after entry, including entry on that boundary.
Exclude the final observation of the campaign as a boundary. A visit
with fewer observations than required can finish on a continuous path.
If the path ends in the region before the required dwell, follow-up is
incomplete. We cannot infer how many such visits would have qualified.

The table uses the 1 ns endpoint per path. “Hits” and “Three regions”
count campaigns out of nine. “Three regions” means at least three,
including the starting region. The remaining columns count individual
pending entries and their outcomes, so more than one can come from
the same campaign.

| Start | Arm | Dwell | Hits | Three regions | Pending | Completed | Exited | Unknown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `---` | Extension | 3 | 8 | 0 | 0 | 0 | 0 | 0 |
| `---` | Extension | 10 | 8 | 0 | 0 | 0 | 0 | 0 |
| `---` | Uniform | 3 | 9 | 0 | 1 | 0 | 0 | 1 |
| `---` | Uniform | 10 | 9 | 0 | 3 | 0 | 0 | 3 |
| `-+-` | Extension | 3 | 6 | 4 | 1 | 1 | 0 | 0 |
| `-+-` | Extension | 10 | 6 | 4 | 3 | 3 | 0 | 0 |
| `-+-` | Uniform | 3 | 5 | 0 | 0 | 0 | 0 | 0 |
| `-+-` | Uniform | 10 | 4 | 0 | 1 | 0 | 0 | 1 |

At three observations, campaign 33 entered `---` at column 200
and qualified at 202 on its second continuous path. In campaign 26
a restarted path entered `-+-` at 549 and ended there at 550. Its
third observation is unavailable. Neither case can tell us what an
alternative choice of parent would have produced.

**A third region suggests a separate experiment.** Four continuous
campaigns from `-+-` reached three regions at both dwell thresholds.
No uniform campaign did. Inspecting the three-frame records after
the screen revealed the same order of first confirmations on one
continuous path in each campaign.

| Campaign | Path (from zero) | First `---` (ps) | First `+--` (ps) | Difference (ps) |
| ---: | ---: | ---: | ---: | ---: |
| 34 | 1 | 448 | 609 | 161 |
| 38 | 0 | 82 | 139 | 57 |
| 39 | 0 | 806 | 945 | 139 |
| 41 | 1 | 60 | 676 | 616 |

All four differences exceed one 50 ps round. These are elapsed times
between first confirmations. They may include exits and returns.
They do not establish a required transition duration or an obligatory
intermediate. The [restart interval experiment](intervals.md) keeps
the integration budget and initial pool matched across schedules and
uses fresh campaigns to test this observation.

## How many pairs would a policy comparison need?

A pair is informative for the exact McNemar test when one arm succeeds
and the other misses. Let $q$ be that probability and $g$ the candidate's
true gain in success probability. The probabilities of a win, a loss and
a tie are $(q+g)/2$, $(q-g)/2$ and $1-q$. With $n$ independent pairs the
number $D$ of discordant outcomes has distribution
$\mathrm{Binomial}(n,q)$. Given $D=d$ with $q>0$, wins have distribution
$\mathrm{Binomial}(d,(1+g/q)/2)$. Under equality the latter probability
is one half. With zero discordance the test cannot reject.

The [power calculation](../../../adaptive_sampling.md)
averages the exact one-sided test over every possible $D$. We retained
a family level of 0.05 for eight planned tests, giving each a cutoff of
0.00625. The decision also requires an observed gain of at least 0.10,
or $(2W-D)/n \ge 0.10$ for $W$ wins. A true gain of 0.10 puts the
expected effect right at the practical cutoff. More campaigns make
rejection of equality easier while leaving roughly half of large
samples below that cutoff.

The entries below are **campaigns per start**. We checked multiples
of 25 through 1,500. Each column shows the first size on that grid to
reach the target. A dash means no tested size reached it. Individual
sizes can have lower power than smaller ones because counts are discrete.

| Discordance | True gain | Test 80% | Both criteria 80% | Test 95% | Both criteria 95% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 10 points | 250 | — | 350 | — |
| 20% | 15 points | 100 | 100 | 150 | 200 |
| 20% | 20 points | 50 | 50 | 75 | 75 |
| 40% | 10 points | 475 | — | 700 | — |
| 40% | 15 points | 225 | 225 | 325 | 400 |
| 40% | 20 points | 125 | 125 | 175 | 175 |
| 60% | 10 points | 700 | — | 1,050 | — |
| 60% | 15 points | 325 | 325 | 475 | 650 |
| 60% | 20 points | 175 | 175 | 275 | 275 |

Each probability concerns one contrast. A policy must pass four contrasts
to support a gain against both controls at both starts. If **each** has
at least 95% probability of meeting both criteria at the actual chosen
size, the union bound gives at least 80% for passing all four under
those assumptions. No independence among the four tests is required.

For a concrete scenario assume both controls succeed with probability
0.50, a candidate with 0.65 and candidate–control disagreement is 0.40.
A single comparison reaches 80% decision power at 225 pairs on this
grid. At 400 pairs it reaches 95.2%. With 400 campaigns per start and
the two candidate durations, repeating all six arms would integrate
**4.4 µs** after sharing the initial 100 ps five times per campaign.
This is an illustration of cost. Only the 70.2 ns calibration ran here.

The lesson also substitutes the observed control disagreement rates
into the power calculation to show sensitivity. A future policy can have
a different disagreement rate. If a control succeeds with probability
$p$, a feasible scenario requires losses at most $p$ and wins at most
$1-p$. For example, combining $q=5/9$ and $g=0.15$ would require a win
probability of about 35.3%. This exceeds the observed miss fraction of
3/9 for the stronger control from `---` if treated as exact. Use
independent pilot data for the actual candidate before committing to a
replication count.

## Reproduce the experiment

Run these commands from the checkout in Bash. The first runs OpenMM.
The second checks the complete set of campaign IDs and verifies every
launch against its source. It writes the three downloadable files.
Use new directories and pass all input directories together if running
disjoint sets of campaign IDs.

```bash
python -m devtools.studies.check_tetrapeptide_policies --controls --campaigns {24..41} --output runs
python -m devtools.studies.summarize_tetrapeptide_policies --controls --inputs runs --output results
```

- Campaigns 24–32 start from `---` and 33–41 from `-+-`. The seed base
  is `100000 + 1000*i + 10*r` for campaign `i` and round `r`. Round zero
  supplies the continuous trajectories. Rounds 1–19 use the base for
  selection. Slot 0 uses offsets 1 and 2 for velocity and noise, slot 1
  uses 3 and 4. The [earlier archive](policies.md) defines
  the segment numbering and the order of the two parent draws.
- In `controls.csv`, `path_intervals` counts 1 ps intervals per path.
  `integration_steps` includes both paths and the pilot. `first_3` and
  `first_10` give the first confirmation columns, or −1 for a miss.
  `regions_*` includes the start. `pending_*` is the sum of `completed_*`,
  `exited_*` and `censored_*` at the indicated dwell.
- In `controls.npz`, `control_angles` has shape (18, 2, 1001, 3, 2)
  for campaign, path, frame, alanine and (φ, ψ). `restart_angles` has
  shape (18, 1, 19, 2, 51, 3, 2) for campaign, restart arm, round, slot,
  frame, alanine and (φ, ψ). `launch_positions` uses the first four of
  those axes followed by atom and Cartesian component. Read the angular
  fields in degrees and positions in nm using the matching PyUnitWizard
  QuantityRecord metadata. Frame zero is the launch. The two starting
  structures come from the [pilot archive](restarts.md).

We used the [same 42-atom model](policies.md) in
vacuum at 400 K with Amber ff14SB, OpenMM 8.6.1 Reference and a 2 fs
step. The generator checked all three stereocenters and compared MolSysMT
and MDTraj torsions. The largest absolute wrapped difference was below
0.000071°. A different build can produce different stochastic paths.
The saved observations allow independent checking without a dynamics
engine.
