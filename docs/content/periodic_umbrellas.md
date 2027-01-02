# Periodic umbrella windows

Use one definition for each set of fixed harmonic windows on a dihedral.
With saved observations, you need only the angles, the window parameters,
the temperature and the source mapping. Simulating the windows is optional.
The [alanine tutorial](cookbook/periodic_umbrellas.ipynb) goes from an
OpenMM simulation to a joint φ, ψ profile.

## Reweight saved angles

Two centers at +165° and −165° are 30° apart. For this small exact
example a configuration in the opposite window costs $RT\ln 3$, so
each window favors its own state by 3 to 1. The first window supplies
twice as many observations. The target assigns equal mass to both states.

```python
import numpy as np
import pyunitwizard as puw
from scipy.constants import R

import landscapemt as lmt

temperature = puw.quantity(300, "K")
rt = R * 300 / 1000  # kJ/mol
spring = 2 * rt * np.log(3) / np.deg2rad(30)**2
windows = lmt.bias.PeriodicUmbrellas(
    centers=puw.quantity([165, -165], "degree"),
    stiffness=puw.quantity(spring, "kJ/mol/radian**2"),
)
phi = puw.quantity([165]*6 + [-165]*2 + [165] + [-165]*3, "degree")
origin = np.repeat([0, 1], [8, 4])
frames = np.concatenate([np.arange(8), np.arange(4)])
samples = lmt.reweighting.periodic_umbrella_samples(
    phi, umbrellas=windows, temperature=temperature,
    state_indices=origin, source_indices=np.column_stack((origin, frames)),
)

# Only this step requires PyMBAR.
fit = lmt.reweighting.multistate_weights(samples, unsampled_state=0)
positive = puw.get_value(phi, to_unit="degree") > 0
np.testing.assert_allclose(fit.weights[positive].sum(), 0.5, atol=1e-12, rtol=0)
```

## `landscapemt.bias.PeriodicUmbrellas`

Supply a nonempty vector of `centers` and a positive scalar `stiffness`
or one spring per center. Use quantities with explicit units. Angles use
degrees or radians. Springs use J/mol, kJ/mol or kcal/mol per squared
degree or radian. Unit-bearing strings are accepted for scalar springs.
The constructor copies the parameters. Window IDs start at zero and
follow the supplied order. There is no sorting or merging.

| Operation | Result |
| --- | --- |
| `len(windows)` | Number of windows. |
| `windows.centers`, `windows.stiffness` | Detached vectors in radians and kJ/mol/radian². |
| `windows.energies(angles)` | Bias energy in kJ/mol for each window and observation. Rows follow window order, columns follow the input angles. |
| `windows.openmm_force(window, quartet=..., periodic_box=False)` | A new OpenMM `CustomTorsionForce` for four ordered, distinct, zero-based particle IDs. Add it to the prepared system before creating a context. |
| `windows.gromacs_pull(window, group_names=...)` | A standalone `.mdp` pull section for four ordered single-atom index groups. |

For one angle $s_i$ per observation, the energy in window $k$ is

$$
d_{ki}=\operatorname{atan2}(\sin(s_i-c_k),\cos(s_i-c_k)),
\qquad V_{ki}=\tfrac12 k_k d_{ki}^{2}.
$$

A full turn leaves the energy unchanged. Opposite a center the two shortest
arcs give the same energy, so the entry remains valid in the energy matrix.
There is no unique force at that point. Avoid placing starting structures
at the antipode of their generating window. The
[Cartesian evaluator](bias.md) rejects that derivative.

### Prepare the engines

```python
# Zero-based particle IDs after preparing the OpenMM system.
force = windows.openmm_force(0, quartet=[4, 6, 8, 14])
# Alternatively, use single-atom groups defined in the GROMACS index.
pull = windows.gromacs_pull(0, group_names=("C_prev", "N", "CA", "C"))
```

Only the first call requires OpenMM. The [custom torsion](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomTorsionForce.html)
keeps its two parameters local to the force. Use `periodic_box=True` to
image bonds in a periodic simulation box. Angular wrapping always applies.

The [GROMACS pull section](https://manual.gromacs.org/2026.4/user-guide/mdp-options.html#mdp-pull-coord1-geometry)
uses groups `1 2 2 3 3 4`, a center in degrees, zero rate and a spring
in kJ/mol/radian². Supply four distinct names using ASCII letters, digits,
underscores, dots or hyphens. Check their one-based atom numbers against the
prepared topology. Replace the pull section for each window. This writes
no files and runs no commands. Record the final inputs and engine build.

## `landscapemt.reweighting.periodic_umbrella_samples`

Pass a nonempty, finite vector of angles and the following keyword arguments.

| Argument | Meaning |
| --- | --- |
| `umbrellas` | The same `PeriodicUmbrellas` definition used to generate the samples. |
| `temperature` | A single positive, unit-bearing absolute temperature shared by every window and the target. |
| `state_indices` | Generating window for each observation. A frame can be closer to a different center. |
| `source_indices` | Unique integer pairs of trajectory ID and original step or frame, shape `(N, 2)`. Use distinct trajectory IDs for restarts with repeated steps. |
| `structure_indices` | Optional structure row for each observation, unique within its trajectory. |

The returned `MultistateSamples` retains the observation order, including
gaps and interleaved windows. All indices are nonnegative integers.
The metadata holds the centers, springs, temperature and attribution.
The `(K, N)` matrix holds $V_{ki}/(RT)$. The common physical potential
cancels in every ratio, leaving a single zero row in the separate
unsampled matrix. **Unsampled row 0** means the unrestrained target.
`target_state=0` would instead select the first restrained state.

This cancellation requires the same temperature, underlying Hamiltonian
and ensemble. For other cases, supply [complete reduced potentials](benchlab/benchmarks/saved_multistate.md).
The function cannot verify those assumptions from angles alone.

### Selection and interpretation

Apply `samples.select(keep)` with a Boolean mask before fitting. Check
equilibration and correlations separately in continuous segments. Repeat
selection and fitting after each block omission. The fit requires at least
two retained states. Counts and overlap rows follow
`fit.metadata["sampled_states"]`. The weights follow `fit.samples.source_indices`.
Use those same rows for other observables.

Missing or incompatible units raise `UnitContractError`. Invalid shapes,
indices and parameters raise `ArgumentError`. Disconnected windows or an
overlap at or below the chosen `min_overlap` raise `InsufficientOverlapError`.
A missing requested engine raises `LibraryNotFoundError`. See the
[benchmark](benchlab/benchmarks/periodic_umbrellas.md) for a case where
overlap remains good while a joint population is badly biased.
