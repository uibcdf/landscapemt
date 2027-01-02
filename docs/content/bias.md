# Bias energies and Cartesian forces

For periodic metadynamics, see [replaying a torsion](cookbook/torsion_replay.ipynb)
and the [time alignment check](benchlab/benchmarks/bias_history.md).

## `landscapemt.bias.harmonic_restraint`

For a set of fixed torsional restraints, see
[periodic umbrella windows](periodic_umbrellas.md).

Evaluate a static harmonic restraint on one structure or a batch of saved
frames. The calculation returns the bias contribution only. It leaves the
coordinates untouched and runs without an MD engine.

```python
import landscapemt as lmt
import pyunitwizard as puw

xyz = puw.quantity([[0, 0, 0], [0.35, 0, 0]], "nm")
result = lmt.bias.harmonic_restraint(
    xyz,
    coordinate="distance",
    atom_indices=[0, 1],
    center="0.30 nm",
    stiffness="1000 kJ/mol/nm**2",
)
print(result.energy)  # 1.25 kJ/mol
print(result.forces)  # +50 and -50 kJ/mol/nm along x
```

### Inputs

Supply `coordinates` as a length quantity with shape `(atoms, 3)` or
`(frames, atoms, 3)`. All other inputs are keyword arguments. The
distinct, zero-based `atom_indices` refer to the supplied atom axis.
If you have already selected or reordered atoms, remap the indices.

| `coordinate` | `atom_indices` | Variable $s$ | `center` | `stiffness` |
| --- | --- | --- | --- | --- |
| `"distance"` | `[i, j]` | Nearest distance $d_{ij}$ | Nonnegative length | Molar energy per squared length |
| `"distance_difference"` | `[i, j, k]` | $d_{ij}-d_{jk}$ | Signed length | Molar energy per squared length |
| `"dihedral"` | `[i, j, k, l]` | Signed angle around $j\to k$ | Degrees or radians | J/mol, kJ/mol or kcal/mol per squared degree or radian |

Use scalar quantities for the center and positive stiffness. Unit-bearing
strings are accepted. A torsional spring requires an explicit angular
denominator, for example `"100 kJ/mol/radian**2"`. The calculation
converts both parameters independently using PyUnitWizard.

The optional `box_lengths` argument applies the minimum-image convention
to each consecutive bond. Supply a cubic side length, three orthorhombic
side lengths, or an array of lengths with shape `(frames, 3)`. Omit it
for direct Cartesian displacements. Triclinic boxes are outside this
interface. The angular displacement always follows the shortest arc,
including when no spatial box is given.

### `landscapemt.bias.BiasEvaluation`

For $V=k\,\Delta s^2/2$, the returned forces are $-\nabla V$. The
displacement is $s-s_0$ for lengths and its wrapped equivalent for angles.

| Field | Meaning |
| --- | --- |
| `values`, `displacement` | Variable and signed displacement in nm or radians. |
| `energy` | Bias energy in kJ/mol. |
| `forces` | Cartesian bias forces in kJ/mol/nm with the original coordinate shape. Unselected atoms have zero force. |
| `coordinate`, `atom_indices` | Variable name and ordered atom mapping. |
| `center`, `stiffness` | Parameters converted to nm or radians and the corresponding molar spring units. |
| `metadata` | Periodic box use and attribution. |

The first three quantities are scalars for `(atoms, 3)` and vectors of
length `frames` for a batch, even for a one-frame batch. Results preserve
frame order. Retain your own source identifiers when combining trajectories.

### Invalid inputs

`UnitContractError` identifies missing or incompatible units.
`ArgumentError` identifies invalid arrays, indices or parameters. A zero
bond, a tied nearest image, or a collinear triple makes a derivative
undefined. The same applies at the antipode of a dihedral center.
Such a frame stops the evaluation and its zero-based position is reported.

See the [Cookbook](cookbook/index.md) for examples and
[BenchLab](benchlab/benchmarks/index.md) for independent numerical checks.
