# Does a torsional force wrap correctly?

The [alanine recipe](../../cookbook/alanine_torsion.ipynb) biases a
backbone angle around +179°. In this benchmark we isolate the same
restraint on four atoms, then compare the signed φ and ψ angles of
64 molecular structures. Both studies use the
[public bias evaluator](../../bias.md).

## Two special angles

For $s_0=179°$ and $k=100$ kJ mol⁻¹ rad⁻², calculate the shortest
signed displacement in radians before evaluating the energy.

$$
\Delta s=\operatorname{atan2}(\sin(s-s_0),\cos(s-s_0)),
\qquad V=\tfrac{1}{2}k(\Delta s)^2.
$$

| Angle | Shortest displacement | Energy (kJ/mol) |
| ---: | ---: | ---: |
| +179° | 0° | 0 |
| ±180° | +1° | 0.015231 |
| −179° | +2° | 0.060923 |

At ±180° the reported signed angle changes branch. The force remains
continuous. At −1° the two shortest paths to the center are equally
long. The derivative is ambiguous and LandscapeMT rejects the frame.
It also rejects a collinear triple in the quartet.

## Cartesian forces

Place the middle bond along x in a 2 nm cubic cell. In nm the four
positions are $(0.07,0.30,0)$, $(0,0,0)$, $(0.35,0,0)$ and
$(0.24,0.27\cos s,0.27\sin s)$. The offsets along x make the forces
on the two inner atoms sensitive to tilting the central bond.

Use angles of +179°, −179°, 180°, +178°, −178°, +140° and −125°.
Rotate the poses and repeat with atom 2 translated by box vectors.
For all 28 poses, perturb each of the 12 Cartesian components by
three positive and three negative displacements. Check the 2,044
configurations per route, including net force, torque and the effect
of rotating and translating the atoms.

The first two columns give maximum absolute errors relative to
LandscapeMT in kJ/mol and kJ/mol/nm. The last three compare each
engine's forces with central differences of its own bias energy in
kJ/mol/nm. The step $h$ is a Cartesian displacement in nm.

| Implementation | Energy | Force | $h=10^{-4}$ | $h=10^{-5}$ | $h=10^{-6}$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenMM custom torsion | 9.95e−14 | 3.98e−13 | 2.72e−5 | 2.74e−7 | 6.85e−8 |
| OpenMM with PLUMED | 1.31e−11 | 4.78e−11 | 2.72e−5 | 7.04e−7 | 3.56e−6 |
| GROMACS dihedral | 6.04e−13 | 1.31e−12 | 2.72e−5 | 2.87e−7 | 4.80e−7 |
| GROMACS with PLUMED | 1.31e−11 | 4.81e−11 | 2.72e−5 | 7.04e−7 | 3.56e−6 |
| GROMACS with Colvars | 4.63e−11 | 3.12e−10 | 2.72e−5 | 2.87e−7 | 4.35e−7 |

All five passed. The absolute energy and force limits were 10⁻⁹ and
10⁻⁷, with respective derivative limits of 5 × 10⁻⁴, 6 × 10⁻⁶ and
5 × 10⁻⁶ for the three steps. The relative term was 10⁻¹⁰ in each
case. GROMACS used its direct dihedral geometry. The
[difference of distances](distance_difference.md) required a separate
transformation that failed the force check on this build.

## Molecular angles

Repeat the [alanine protocol](../molecular/alanine_dipeptide/matched_reference.ipynb)
for seeds 31 and 73, keeping the first 32 saved frames per seed.
MolSysMT identifies the ordered quartets (4, 6, 8, 14) for φ and
(6, 8, 14, 16) for ψ, using zero-based indices. Evaluate the same DCD
coordinates with each tool and compare angular differences modulo a full
turn. The maximum absolute differences from LandscapeMT were below the
10⁻⁵ rad tolerance for both angles.

| Reference | φ (rad) | ψ (rad) |
| --- | ---: | ---: |
| MolSysMT | 0 | 1.78e−15 |
| OpenMM Reference | 0 | 8.88e−16 |
| PLUMED driver | 4.44e−14 | 4.35e−14 |

These frames test geometry and atom mapping. Estimating a joint
population requires adequate sampling of both coordinates.
The [periodic umbrella study](periodic_umbrellas.md) tests this
requirement against a known joint distribution.

## Reproduce the checks

Use the [pair benchmark environment](bias_forces.md). The molecular
check additionally uses MolSysMT, MDTraj and the PLUMED executable.
Both commands run from the source checkout.

```bash
python -B devtools/studies/check_bias_forces.py --case dihedral --gmx /path/to/gmx_d \
    --routes analytic openmm openmm-plumed gromacs gromacs-plumed gromacs-colvars
python -B devtools/studies/check_alanine_restraints.py --plumed /path/to/plumed
```
