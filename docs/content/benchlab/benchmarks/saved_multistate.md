# Reweighting saved multistate simulations with PyMBAR

An exchange simulation records **which state generated each sample** and
**which energies were evaluated there**. A replica can visit several
thermodynamic states. A state can also have an evaluated energy at every
frame without ever generating a sample.

LandscapeMT fits the sampled states with [PyMBAR](https://pymbar.readthedocs.io/en/stable/mbar.html)
and returns weights in the same order as the observations. The optional
`pymbar` package is needed for the fit. Reading a saved OpenMMTools run
requires only `netCDF4` in addition to LandscapeMT. Both packages are
available from conda-forge.

## An exactly solvable example

In this example each observation has a coordinate of zero or one. State
0 gives odds of 3 to 1 in favor of zero. State 1 reverses the odds. The
target favors zero by 2 to 1. Its population at zero should be 2/3.

```python
import numpy as np
import landscapemt as lmt

rw = lmt.reweighting
x = np.array([0, 1, 0, 1, 0, 0, 1, 1])
samples = rw.MultistateSamples(
    reduced_potentials=np.log(3.0) * np.array([x, 1 - x]),
    state_indices=[0, 1, 1, 0, 0, 0, 1, 1],
    source_indices=[(replica, step) for step in range(4) for replica in range(2)],
)
fit = rw.multistate_weights(samples, target_reduced_potential=np.log(2.0) * x)
np.testing.assert_array_equal(fit.sample_counts, [4, 4])
np.testing.assert_allclose(fit.weights[x == 0].sum(), 2 / 3)
```

Each column of the reduced potential matrix corresponds to one observation.
Each row represents a thermodynamic state. Use dimensionless energies and
provide an `evaluation_mask` of the same shape if some entries were never
computed. A finite placeholder with a false mask is still missing. A dense
fit needs every sampled-state energy and the target energy for each retained
observation. The input arrays are copied and stored read-only.

Use the original frame references with equilibrium observables.

```python
result = lmt.equilibrium.basin_populations(
    x,
    {"left": (-0.5, 0.5), "right": (0.5, 1.5)},
    weights=fit.weights,
    weight_source=fit.metadata["weight_source"],
    source_indices=fit.samples.source_indices,
    uncertainty=None,
)
np.testing.assert_array_equal(result.source_indices["left"], samples.source_indices[x == 0])
np.testing.assert_allclose(result.populations["left"], 2 / 3)
```

## Read an exchange run

For a local [OpenMMTools reporter](https://openmmtools.readthedocs.io/en/stable/api/generated/openmmtools.multistate.MultiStateReporter.html)
archive, pass the analysis file alone to inspect all committed energies.
Supplying the full checkpoint file selects only iterations with matching
structures. This example assumes an additional target stored in the
first row of `unsampled_energies` and a duplicated initial configuration.

```python
run = rw.read_openmmtools("exchange.nc", checkpoint_file="exchange_checkpoint.nc")
frames = run.select(run.source_indices[:, 1] > 0)
fit = rw.multistate_weights(frames, unsampled_state=0)
print(fit.metadata["sampled_states"], fit.sample_counts, fit.overlap)
print(fit.effective_sample_size)
```

The reader accepts one ReplicaExchange 0.2 run with explicit neighborhood
flags and reduced energies marked `kT`. It checks the run UUID, checkpoint
interval and position records in nm. It reads one checkpoint at a time
and keeps references to the structures. It does not concatenate restarts
or interpret subsets of analysis atoms as full structures.

For each weight `fit.weights[i]`, `frames.source_indices[i]` gives
`(replica, iteration)`. In the checkpoint file, use
`positions[frames.structure_indices[i], replica]` to retrieve the matching
structure. Store the run identity alongside the pairs if combining results
from separate runs. Equilibrium weights alone do not establish kinetic
continuity between frames.

Choose exactly one target for each fit.

| Argument | Target |
| --- | --- |
| `target_state=k` | Row k of the main potential matrix, including a sampled state |
| `unsampled_state=j` | Row j of the separate unsampled potential matrix |
| `target_reduced_potential=u` | A vector of reduced energies in the selected observation order |

The overlap matrix and counts follow `fit.metadata["sampled_states"]`.
The solver needs at least two sampled states. Disconnected states and
overlap at or below `min_overlap` raise `InsufficientOverlapError`.
Screen equilibration and time correlations separately. The weight
effective sample size measures weight concentration. For uncertainty
from correlated samples, omit blocks of original observations and refit
PyMBAR after each selection as in the [umbrella benchmark](umbrella_mbar.ipynb).

This workflow assumes equilibrium samples and fixed state potentials.
For a changing metadynamics bias, retain the protocol-specific log weights
and their frame identities. Applying MBAR directly to successive bias
values would treat the changing bias as a fixed ensemble.
