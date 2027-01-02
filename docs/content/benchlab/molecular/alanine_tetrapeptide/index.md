# Alanine tetrapeptide in vacuum

**A 42-atom system can expose false discoveries.** Each of the three
one-microsecond records below touches all eight backbone regions. Only
one visits all eight for three consecutive observations per region.
The [worked example](../../../cookbook/tetrapeptide_coverage.ipynb)
checks every visit with LandscapeMT and independently measures the
longest run of each label. A separate [OpenMM pilot](restarts.md)
generates new paths with restartable Cartesian coordinates. The
[duration study](duration.md) estimates how long a path needs to visit
a second region. The [paired experiment](policies.md) compares six
ways to spend a fixed budget from each starting structure.
The [longer control runs](controls.md) test four durations per path
and show how to plan the number of independent campaigns.
The [restart interval experiment](intervals.md) follows discovery of a
third region and traces the history of individual trajectories.

```{toctree}
:hidden:

restarts
duration
policies
controls
intervals
```

## Why this peptide?

Use ACE–Ala–Ala–Ala–NME, with three alanine residues between the caps.
[Invernizzi and Parrinello](https://doi.org/10.1021/acs.jctc.2c00152)
compare the discovery of eight metastable basins identified by the signs
of the three backbone $\phi$ angles. Their [Figures 5 and 6](https://arxiv.org/pdf/2201.09950)
show why the same molecule is useful for testing both the method and the
coordinates. Biasing the three $\psi$ angles instead of the three $\phi$
angles took roughly two orders of magnitude longer to explore the basins
in their comparison. This is a result for their bias protocols. Its size
for adaptive restarts remains an open question.

The [PLUMED inputs](https://www.plumed-nest.org/eggs/22/003/) call this
system `ala4`. The [Tiwary Lab benchmark](https://github.com/tiwarylab/biobench-jarvis)
calls it `ala3`. Check residue identities, terminal groups and atom order.
An uncapped trialanine has different backbone torsions.

## Independent check of saved observations

We analyzed `ala3/test/COLVAR0` through `COLVAR2` in
[Eric Beyerle's 2023 dataset for NIST JARVIS](https://doi.org/10.5281/zenodo.8015187)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The deposit describes unbiased GROMACS runs in vacuum at 400 K.
Each record contains 1,000,001 observations at 1 ps spacing, including
time zero. The initial six angles agree across the three records.
We analyze each series separately and count the initial region as known.

| Record | Any hit | 3 consecutive | 10 consecutive | 50 consecutive | Longest run in `-++` | Longest run in `+++` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `COLVAR0` | 8 | 6 | 6 | 6 | 1 | 1 |
| `COLVAR1` | 8 | 8 | 8 | 8 | 1,717 | 199 |
| `COLVAR2` | 8 | 6 | 6 | 6 | 1 | 1 |

The middle columns count distinct confirmed regions. The last two count
saved frames in the longest uninterrupted stay. For example, `-++` means
$\phi_1<0$, $\phi_2>0$ and $\phi_3>0$. Requiring three consecutive
observations and excluding frames within 20° of 0 or ±180° in any
$\phi$ gave the same totals of 6, 8 and 6. These are sensitivity checks
on saved angles. Three records from the same starting angles cannot
establish converged equilibrium probabilities or rank adaptive policies.

### Limits of the archive

- The bundled PDB has 42 atoms. MolSysMT identified all three backbone
  pairs and the same atom quartets as the [PLUMED declarations](https://github.com/invemichele/OPES-explore/blob/main/ala4/explore/plumed.dat).
  Its angles differ from the first recorded angles by up to 139.7°
  after periodic wrapping. There are no per-frame Cartesian coordinates
  in the ZIP for launching children.
- The description names Amber99SB-ILDN while the supplied topology
  includes `amber99sb.ff/forcefield.itp`. The name difference alone
  does not establish different forces for this sequence. Verify the
  actual parameters before treating these runs as a matched reference.
- The additional reference trajectory described on Zenodo is not included.
  The published curves and the three test records serve different purposes.

## From saved angles to restarts

The [restart lesson](../../../cookbook/tetrapeptide_restarts.ipynb)
uses a new ff14SB model, two initial regions and fixed labels for
evaluation. Its short trajectories check parent selection and replay.
The [duration lesson](../../../cookbook/tetrapeptide_duration.ipynb)
tests longer budgets on independent trajectories. Use the
[policy lesson](../../../cookbook/tetrapeptide_policies.ipynb) to check
the effect of restarting on the first sustained discovery.

Measure the fraction of campaigns reaching all eight regions by the budget,
time to the first sustained hit in the two difficult regions and coverage
over time. Include unsuccessful runs. Compare continuation, uniform restart,
least counts and AdaptiveBandit. Record geometric exploration separately
from errors against a matched equilibrium reference. A later bias study
can reuse the same evaluation labels for metadynamics and OPES.
