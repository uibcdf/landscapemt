# Transfer five restart policies to a molecule

Download the {download}`screen.npz` and run the
[matched campaign lesson](../../../cookbook/molecular_screen.ipynb).
The question is whether an adaptive start helps confirm a new visit
to negative ψ. We fixed the endpoint and comparisons before propagation.
This is a feasibility check on an inexpensive vacuum system.

## Propagation

Start 24 independent campaigns from the last frame of the second
[alanine panel path](panels.md), using different velocities and
thermostat seeds. Use ff14SB in vacuum with constrained hydrogen bonds,
300 K, a Langevin middle integrator with friction 1 ps⁻¹ and 2 fs steps
on OpenMM 8.6.1 Reference. After 20 ps relaxation, share a 20 ps pilot
within each campaign. Append four 20 ps rounds per arm. Continue in
the original context for the extension. For each restart copy both
positions and velocities, check their identity at launch and use fresh
thermostat noise matched by campaign and round across restart policies.
Save angles every 100 integration steps. Each policy costs 50,000
steps per campaign, including the pilot. Actual propagation across
all 24 campaigns was 13.92 ns plus 0.48 ns of initial relaxation.

The seed base is `410000 + 100*i` for campaign i, starting at zero.
Use the base for the pilot integrator and add 1 for velocities. For
rounds r from 1 to 4, add `10+r` for selection and `20+r` for dynamics.
All post-launch frames from completed rounds of the arm are eligible.
Use the public selectors with these inputs.

- Uniform sampling draws one eligible observation.
- Least counts and FAST use joint 45° cells. Direct FAST toward
  ψ = −45° with the cosine similarity scaled to [0,1].
- AdaptiveBandit uses the same cells and unit exploration coefficient.
  Build a copy of the arm's Metabasis graph and add reversed segments
  to model proposal probabilities. Keep the observed paths separate.
- Use sine and cosine features of both angles for kNN-AS (four neighbors)
  and REAP (up to eight cell candidates plus ties, equal starting
  weights and 0.1 maximum change per feature).

## Results

The primary criterion requires three consecutive observations inside
negative ψ after entry. Exclude a copied parent's ongoing visit.
A three-frame visit spans 0.4 ps. The independent 30° grid gives
a second, descriptive measure of coverage.

| Strategy | Successful campaigns out of 24 | Mean confirmed grid cells |
| --- | ---: | ---: |
| Extension | 1 | 5.375 |
| Uniform | 2 | 5.417 |
| Least counts | 1 | 4.917 |
| FAST | 1 | 4.708 |
| AdaptiveBandit | 1 | 5.167 |
| kNN-AS | 1 | 5.417 |
| REAP | 1 | 5.250 |

Campaign 13 succeeded at observation 22 in the common pilot. Only
campaign 6 produced a discordant result at observation 138 under
uniform selection. Each adaptive policy ties extension 24 times.
Against uniform it has 23 ties and one loss. Every planned one-sided
McNemar p-value equals 1. Requiring five observations removes every
success. There is no basis to rank the policies. Even assuming 30%
discordance and a 15 percentage point gain, exact power at family
level 0.05 for ten contrasts is only 0.036 at 24 paired campaigns.
It would be 0.890 at 192 pairs under those same assumptions.

## Can we choose a valid Aib₉ parent?

The separate [10 ns reference](../aib9/reference.md) provides 1,000
eligible full states per path. Replaying decisions with the five central
φ angles and the opposite helix as the FAST goal gave these parent times.
The times below are measured in ns from the start of each saved path.

| Path | Uniform | Least counts | FAST | AdaptiveBandit | kNN-AS | REAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 4.80 | 7.75 | 6.55 | 0.84 | 6.77 | 9.05 |
| R2 | 6.68 | 4.63 | 7.84 | 9.57 | 7.84 | 1.23 |
| L1 | 5.90 | 8.79 | 3.35 | 8.79 | 4.90 | 4.90 |
| L2 | 1.76 | 5.01 | 5.31 | 8.32 | 7.03 | 5.36 |

These are feasible proposals on a different time grid. Inferring
performance would require propagating each arm independently.

## Reproduce

The archive has axes for campaign, strategy, round, frame and angle.
Round 0 is the common pilot. Each subsequent segment has the parent's
segment and local frame under `parents`. Use the stored angle units.
The script repeats all 576 restart decisions and 96 continuation
boundaries before scoring. Run it from the repository root.

```bash
python -m devtools.studies.check_molecular_policies docs/content/benchlab/molecular/alanine_dipeptide/screen.npz
```

For fresh simulations supply a new archive path and
`--generate /path/to/new/scratch`. This additionally needs MolSysMT,
OpenMM, MDTraj and Metabasis.
