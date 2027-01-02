# Cookbook

These notebooks use the public Python API. Read the worked results here
or download a notebook and run the cells in order with a kernel that has
LandscapeMT installed. Save the linked datasets beside the corresponding
notebook. The other examples include their inputs.
Each ends with a check you can repeat after replacing them with your data.

| Task | What you will learn | Additional package | Notebook |
| --- | --- | --- | --- |
| [When can we restart a confirmed visit?](restart_states.ipynb) | Compare save intervals, shift the clock and size a paired experiment. | Matplotlib and {download}`continuation.npz <../benchlab/molecular/aib9/continuation.npz>` | {download}`Download <restart_states.ipynb>` |
| [How much does extra time reveal in Aib₉?](aib9_continuation.ipynb) | Follow four paths to 50 ns and check whether a helix inversion supplies a usable restart state. | Matplotlib and {download}`continuation.npz <../benchlab/molecular/aib9/continuation.npz>` | {download}`Download <aib9_continuation.ipynb>` |
| [How much did one Aib₉ restart change?](aib9_matched.ipynb) | Separate the pilot, the inherited visits and the completed crossings at equal cost. | Matplotlib and {download}`pairs.npz <../benchlab/molecular/aib9/pairs.npz>` | {download}`Download <aib9_matched.ipynb>` |
| [Predict transitions on new data](kinetic_predictions.ipynb) | Trace SSD exits and compare two propagated steps to independent observations. | Metabasis with basin characterization and propagation, Matplotlib and {download}`panels.npz <../benchlab/molecular/alanine_dipeptide/panels.npz>` | {download}`Download <kinetic_predictions.ipynb>` |
| [Which hairpin register fits?](folding_reference.ipynb) | Check CLN025 across solution and crystal structures and preserve ambiguous assignments. | MolSysMT, Matplotlib, {download}`cln025.npz <../benchlab/molecular/cln025.npz>` and {download}`5awl.npz <../benchlab/molecular/5awl.npz>` | {download}`Download <folding_reference.ipynb>` |
| [What did a restart add?](molecular_screen.ipynb) | Separate shared pilot hits from discoveries in seven matched arms. | Matplotlib and {download}`screen.npz <../benchlab/molecular/alanine_dipeptide/screen.npz>` | {download}`Download <molecular_screen.ipynb>` |
| [Estimate uncertainty across exchanges](exchange_intervals.ipynb) | Refit PyMBAR after removing whole intervals of exchange. | PyMBAR, Matplotlib and {download}`exchange_blocks.csv <../benchlab/benchmarks/exchange_blocks.csv>` | {download}`Download <exchange_intervals.ipynb>` |
| [Align torsion weights](torsion_replay.ipynb) | Restart a sparse periodic bias at a hill update. | Matplotlib and {download}`panels.npz <../benchlab/molecular/alanine_dipeptide/panels.npz>` | {download}`Download <torsion_replay.ipynb>` |
| [Keep recycling runs together](recycling_uncertainty.ipynb) | Resample complete histories and retain zero-hit runs. | Matplotlib and {download}`recycling_runs.npz <../benchlab/benchmarks/recycling_runs.npz>` | {download}`Download <recycling_uncertainty.ipynb>` |
| [Can independent runs miss the same basins?](sampling_support.ipynb) | Compare two independent alanine panels at two resolutions. | Matplotlib and {download}`panels.npz <../benchlab/molecular/alanine_dipeptide/panels.npz>` | {download}`Download <sampling_support.ipynb>` |
| [Resume an adaptive round](adaptive_replay.ipynb) | Select frames with kNN-AS and REAP, retry a child and map SSD basins. | Metabasis with SSD for the last cell | {download}`Download <adaptive_replay.ipynb>` |
| [Check bias updates](bias_updates.ipynb) | Replay depositions and reconstruct a harmonic profile at three pulling speeds. | None | {download}`Download <bias_updates.ipynb>` |
| [Check saved weights](saved_weights.ipynb) | Join overlapping files, refit MBAR and check first-passage times. | PyMBAR and optional h5py for WESTPA | {download}`Download <saved_weights.ipynb>` |
| [Which frames produced a transition?](basin_trajectories.ipynb) | Translate basin names to stable IDs, keep unassigned frames and verify a saved trajectory archive. | Metabasis for counting and replay | {download}`Download <basin_trajectories.ipynb>` |
| [Recover structures from a basin](basin_structures.ipynb) | Map a region of a Ramachandran plot back to frames in a pentalanine trajectory. | MolSysMT | {download}`Download <basin_structures.ipynb>` |
| [Trace a force back to its atoms](restraint_forces.ipynb) | Interpret the force sign, combine distances and check periodic images. | None | {download}`Download <restraint_forces.ipynb>` |
| [Restrain an alanine torsion](alanine_torsion.ipynb) | Resolve the φ and ψ atoms, change φ and follow a force across ±180°. | MolSysMT | {download}`Download <alanine_torsion.ipynb>` |
| [Reweight two umbrella windows](umbrella_reweighting.ipynb) | Evaluate every observation in each window and detect a biased joint distribution. | PyMBAR | {download}`Download <umbrella_reweighting.ipynb>` |
| [Run periodic umbrellas on alanine](periodic_umbrellas.ipynb) | Bias φ, verify the recorded energies and inspect joint φ, ψ coverage. | MolSysMT, OpenMM, PyMBAR, Matplotlib | {download}`Download <periodic_umbrellas.ipynb>` |
| [Compare starting conformations](starting_conformations.ipynb) | Compare ψ within common φ regions, check sensitivity to sampling time and recover the contributing structures. | MolSysMT, OpenMM, PyMBAR, Matplotlib | {download}`Download <starting_conformations.ipynb>` |
| [Spend a fixed sampling budget](sampling_budget.ipynb) | Use 16 matched campaigns to compare extending paths, restarting and adding a second restraint. | Matplotlib | {download}`Download <sampling_budget.ipynb>` |
| [Select frames and launch trajectories](starting_frames.ipynb) | Draw pentalanine structures, launch six separate segments and replay one child from its parent. | MolSysMT, OpenMM, Matplotlib | {download}`Download <starting_frames.ipynb>` |
| [Discover basins with adaptive sampling](adaptive_sampling.ipynb) | Choose four starting frames per round, replay a decision and compare two policies at the same cost. | Matplotlib | {download}`Download <adaptive_sampling.ipynb>` |
| [Inspect an AdaptiveBandit decision](adaptive_bandit.ipynb) | Compare a transition model with a known probability distribution and trace the selected parents. | Metabasis with stochastic networks, Matplotlib | {download}`Download <adaptive_bandit.ipynb>` |
| [Did all eight basins get sampled?](tetrapeptide_coverage.ipynb) | Check residence and boundary sensitivity in three saved alanine tetrapeptide runs. | MolSysMT, Matplotlib, [ala3.zip](https://zenodo.org/records/8015187) | {download}`Download <tetrapeptide_coverage.ipynb>` |
| [Restart a peptide from selected conformations](tetrapeptide_restarts.ipynb) | Choose structures from φ or ψ, propagate two rounds and retry a child from its parent. | MolSysMT, OpenMM, MDTraj, Metabasis with stochastic networks, Matplotlib | {download}`Download <tetrapeptide_restarts.ipynb>` |
| [Choose a simulation duration](tetrapeptide_duration.ipynb) | Estimate the chance of a sustained discovery by a fixed budget and retain trials that miss. | Matplotlib, {download}`duration.npz <../benchlab/molecular/alanine_tetrapeptide/duration.npz>` | {download}`Download <tetrapeptide_duration.ipynb>` |
| [Compare six strategies at equal cost](tetrapeptide_policies.ipynb) | Pair campaigns by their common pilot, count wins and losses and check how dwell affects discovery. | Matplotlib, {download}`policies.csv <../benchlab/molecular/alanine_tetrapeptide/policies.csv>` | {download}`Download <tetrapeptide_policies.ipynb>` |
| [Plan a paired discovery experiment](tetrapeptide_controls.ipynb) | Choose a duration using two controls and calculate the power of a future comparison. | Matplotlib, {download}`controls.csv <../benchlab/molecular/alanine_tetrapeptide/controls.csv>` | {download}`Download <tetrapeptide_controls.ipynb>` |
| [How often should we restart?](tetrapeptide_intervals.ipynb) | Compare four restart intervals and trace a discovery back to the frames used to launch each child. | Matplotlib, {download}`intervals.csv <../benchlab/molecular/alanine_tetrapeptide/intervals.csv>` and {download}`intervals.npz <../benchlab/molecular/alanine_tetrapeptide/intervals.npz>` | {download}`Download <tetrapeptide_intervals.ipynb>` |
| [Resolve a helix inversion in Aib₉](aib9_passages.ipynb) | Match sustained visits to coordinate frames and test which intermediates survive a coarser observation interval. | Matplotlib, {download}`aib9.npz <../benchlab/molecular/aib9/aib9.npz>` | {download}`Download <aib9_passages.ipynb>` |
| [Check a solvated Aib₉ simulation before restarting](aib9_relaxation.ipynb) | Compare fixed-frame forces and follow four paths from fixed volume to pressure control. | Matplotlib, {download}`forces.npz <../benchlab/molecular/aib9/forces.npz>` and {download}`relaxation.npz <../benchlab/molecular/aib9/relaxation.npz>` | {download}`Download <aib9_relaxation.ipynb>` |
| [How long should Aib₉ relax?](aib9_stability.ipynb) | Compare block sizes, test a fixed time on new paths and measure a sustained change in φ. | Matplotlib, {download}`extension.npz <../benchlab/molecular/aib9/extension.npz>` and {download}`replication.npz <../benchlab/molecular/aib9/replication.npz>` | {download}`Download <aib9_stability.ipynb>` |
| [What do four 10 ns Aib₉ paths explore?](aib9_reference.ipynb) | Compare fleeting and sustained visits, count helix inversions and measure the cost of concurrent runs. | Matplotlib, {download}`reference.npz <../benchlab/molecular/aib9/reference.npz>` and {download}`reference_angles.npz <../benchlab/molecular/aib9/reference_angles.npz>` | {download}`Download <aib9_reference.ipynb>` |

These notebooks ran with the development build of LandscapeMT on Python
3.14.10. The molecular examples used MolSysMT `0.25.0+71.g39b27d1fe`
and the umbrella examples used PyMBAR 4.2.0. The periodic windows and
both peptide restart examples ran on OpenMM 8.6.1 Reference.

The [bias API](../bias.md) describes the units and array shapes for the
restraints. BenchLab documents the [molecular studies](../benchlab/molecular/index.md)
and [independent comparisons](../benchlab/benchmarks/index.md) behind these lessons.

```{toctree}
:hidden:

kinetic_predictions
folding_reference
molecular_screen
exchange_intervals
torsion_replay
recycling_uncertainty
sampling_support
adaptive_replay
bias_updates
saved_weights
basin_structures
basin_trajectories
restraint_forces
alanine_torsion
umbrella_reweighting
periodic_umbrellas
starting_conformations
sampling_budget
starting_frames
adaptive_sampling
adaptive_bandit
tetrapeptide_coverage
tetrapeptide_restarts
tetrapeptide_duration
tetrapeptide_policies
tetrapeptide_controls
tetrapeptide_intervals
aib9_passages
aib9_relaxation
aib9_stability
aib9_reference
aib9_continuation
restart_states
aib9_matched
```
