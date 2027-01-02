# Does a shared atom receive both forces?

The [pair restraint](bias_forces.md) tests the direction and size of a
single interaction. Now bias the signed difference $s=d_{12}-d_{23}$.
Moving atom 2 changes both distances. For a right angle with equal arms
of 0.30 nm, the expected force on atom 2 is $(-50,50,0)$ kJ/mol/nm.
Omitting one derivative eliminates a whole component.

## Analytic reference

Use the same three-dimensional periodic box of side 2 nm and three
12 Da particles. The only interaction is
$V=k(s-s_0)^2/2$ with $k=1000$ kJ mol⁻¹ nm⁻² and $s_0=0.05$ nm.
The nonzero center makes the order of the two distances observable
in the energy. Exchanging the endpoints changes $s$ to $-s$.

Let $\mathbf a$ and $\mathbf b$ point from atom 2 toward atoms 1 and 3,
respectively. Use unit vectors in the nearest periodic image.
Writing $g=k(s-s_0)$ gives

$$
\mathbf F_1=-g\mathbf a,\qquad
\mathbf F_2=g(\mathbf a-\mathbf b),\qquad
\mathbf F_3=g\mathbf b.
$$

| $d_{12}$ (nm) | $d_{23}$ (nm) | $s$ (nm) | $V$ (kJ/mol) | Force on atom 2 for arms along +x and +y (kJ/mol/nm) |
| ---: | ---: | ---: | ---: | --- |
| 0.30 | 0.35 | −0.05 | 5.00 | (−100, 100, 0) |
| 0.30 | 0.30 | 0 | 1.25 | (−50, 50, 0) |
| 0.35 | 0.30 | +0.05 | 0 | (0, 0, 0) |
| 0.40 | 0.30 | +0.10 | 1.25 | (50, −50, 0) |

Repeat with $\mathbf b=(-0.6,0.8,0)$. In the first row the force on
atom 2 becomes $(-160,80,0)$ while the energy remains 5 kJ/mol.
Rotate both sets of poses into three dimensions, then repeat all 16
poses with atom 2 translated by $(2,-2,2)$ nm. The benchmark checks
how the forces rotate, invariance under this translation, zero net
force and zero torque about atom 2 using the nearest images.

For each of the 32 poses, displace every Cartesian component of every
particle by $\pm h$ at three step sizes. This yields
$32(1+9\times2\times3)=1760$ configurations per route. The reference
rejects coincident endpoints of an arm and ties between periodic images.

## What passed?

The first two columns of errors compare against the analytic reference
on all configurations. The maximum component error occurred on atom 2
for every implementation. The last three columns compare forces on the
32 original poses with central differences of each route's recorded
energies. All entries are maximum absolute errors in kJ/mol for energy
and kJ/mol/nm for force.

| Implementation | Energy | Force | $h=10^{-4}$ nm | $h=10^{-5}$ nm | $h=10^{-6}$ nm |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenMM compound bond | 0 | 5.68e−14 | 1.81e−5 | 1.81e−7 | 1.75e−8 |
| OpenMM with PLUMED | 2.04e−12 | 4.04e−11 | 1.81e−5 | 2.22e−7 | 4.02e−7 |
| GROMACS transformation | 5.49e−13 | **4.36e−6** | 2.03e−5 | **4.27e−6** | **4.36e−6** |
| GROMACS with PLUMED | 2.04e−12 | 4.04e−11 | 1.81e−5 | 2.22e−7 | 4.02e−7 |
| GROMACS with Colvars | 5.31e−13 | 1.05e−12 | 1.81e−5 | 2.00e−7 | 5.00e−7 |

**Four routes passed.** Bold values exceed the original tolerances.
The absolute limits are 10⁻⁹ for energy, 10⁻⁷ for force, and
5 × 10⁻⁵, 2 × 10⁻⁶ and 3 × 10⁻⁶ for the three derivative checks.
Each comparison also allows a relative term of 10⁻¹⁰.

GROMACS pull passed the [single-distance study](bias_forces.md). Its
`transformation` coordinate adds a numerical derivative with respect
to the two underlying distances. On this double-precision build,
three choices of `pull-coord3-dx` produced identical binary run inputs.
For the equal-arm pose the observed $F_{1x}$ was 50.000001361461
kJ/mol/nm, consistent with rounding at the default step of 10⁻⁹ nm.
This small scaling error preserves force balance and zero torque.
Independent analytic forces exposed it.

## Reproduce the comparison

Use the [same engine installations](bias_forces.md)
as for the pair. These commands run the reference, the four passing
routes and the native GROMACS diagnostic separately.

```bash
python -B devtools/studies/check_bias_forces.py --case difference
python -B devtools/studies/check_bias_forces.py --case difference --gmx /path/to/gmx_d \
    --routes openmm openmm-plumed gromacs-plumed gromacs-colvars
python -B devtools/studies/check_bias_forces.py --case difference --gmx /path/to/gmx_d --routes gromacs
python -B devtools/studies/check_gromacs_pull_dx.py --gmx /path/to/gmx_d
```

The last two commands exit with a failure on the tested build. The
developer guide records the exact revision and the one-frame reproducer
in `devguide/EXTERNAL_METHODS.md`. This result concerns a linear
combination of two distances at fixed coordinates. The
[periodic torsion study](periodic_dihedral.md) tests an angular difference
across the coordinate seam.
