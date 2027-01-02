# Pentalanine

Use the central alanine of ACE–ALA₅–NME to check the consistency of backbone
angles, basin assignments, trajectory windows and original frame identities.

To retrieve the structures in a region of the map, follow the
[Cookbook example](../../../cookbook/basin_structures.ipynb).
The [transition lesson](../../../cookbook/basin_trajectories.ipynb)
checks a three-run example with repeated frame numbers, an unassigned
observation and a saved Metabasis archive.

The [starting frame lesson](../../../cookbook/starting_frames.ipynb)
selects six of the same 200 frames and propagates each for 100 fs with
OpenMM. The two regions contained 69 and 131 frames. Uniform sampling
chose two and four, while balancing chose three from each. MolSysMT
recovered the selected backbone angles within $10^{-6}$ radians.
Replaying the first segment from frame 535 reproduced all ten saved
coordinate frames exactly on the Reference platform. These short
segments check identities and restart handling.

```{toctree}
:maxdepth: 1

dihedrals_and_transitions
```
