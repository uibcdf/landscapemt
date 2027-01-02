# Molecular systems

The pentalanine study starts with the trajectory bundled with MolSysMT.
It traces assignments back to structures and tests an optional Metabasis
network. The alanine dipeptide study saves two short OpenMM simulations and
compares the analysis with direct MDTraj and NumPy calculations. The
[alanine tetrapeptide study](alanine_tetrapeptide/index.md) checks whether
brief excursions change the number of regions discovered. Its
[OpenMM pilot](alanine_tetrapeptide/restarts.md) traces 40 restarts
to their parent frames and compares two choices of coordinates. The
[duration study](alanine_tetrapeptide/duration.md) tracks first discoveries
in 16 independent paths. The [policy comparison](alanine_tetrapeptide/policies.md)
uses 24 new campaigns with six strategies each. The
[replication study](alanine_tetrapeptide/controls.md) follows 18 fresh
pairs over longer budgets. The
[restart interval study](alanine_tetrapeptide/intervals.md) compares
four schedules and traces the history of each child.
The [Aib₉ study](aib9/index.md) checks whether coordinate snapshots
resolve the intermediate states seen in the saved torsion angles.
The [solvated Aib₉ pilot](aib9/relaxation.md) compares OpenMM and
GROMACS forces, then follows four independent velocity draws under
temperature and pressure control.
The [extended controls](aib9/stability.md) test a 100 ps relaxation
period on four new draws and identify a sustained torsional change.
The [10 ns controls](aib9/reference.md) follow four uninterrupted
paths and compare discoveries, sustained visits and wall time.
The [50 ns continuation](aib9/continuation.md) traces a helix inversion
and tests which confirmed visits provide usable restart states.
The [restart study](aib9/restart_states.md) varies the storage interval
and offset and compares parent selections at eight horizons.
The [matched controls](aib9/pairs.md) compare continuation to one
uniform restart on each of four fresh pilots.
The pocket example uses synthetic observations
with a known sampling history.

```{toctree}
:maxdepth: 2

pentalanine/index
alanine_dipeptide/index
alanine_tetrapeptide/index
aib9/index
cln025
pocket_observations
```
