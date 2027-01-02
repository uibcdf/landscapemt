# Does the engine apply the intended bias force?

Two particles at 0.25 and 0.35 nm separation have the same energy under
a harmonic restraint centered at 0.30 nm. The forces point in opposite
directions. Checking only the energies would miss a reversed force.

This BenchLab study compares five implementations on fixed coordinates.
The only interaction between the two 12 Da particles is the restraint.
No integration, thermostat or sampling error enters the comparison.

## Analytic reference

Let $\mathbf{d}$ be the minimum-image vector from particle 1 to particle 2
in a cubic box of side 2 nm, and $r=\|\mathbf{d}\|$. With $r_0=0.30$ nm
and $k=1000$ kJ mol⁻¹ nm⁻², the expected bias and forces are

$$
V=\tfrac12 k(r-r_0)^2,\qquad
\mathbf F_1=k(r-r_0)\frac{\mathbf d}{r},\qquad
\mathbf F_2=-\mathbf F_1.
$$

| Separation (nm) | Energy (kJ/mol) | Force on particle 1 along x for an axial pair (kJ/mol/nm) | Force on particle 1 for an oblique pair (kJ/mol/nm) |
| ---: | ---: | ---: | --- |
| 0.25 | 1.25 | −50 | (−24, 32, −30) |
| 0.30 | 0 | 0 | (0, 0, 0) |
| 0.35 | 1.25 | +50 | (24, −32, 30) |

Start particle 1 at the origin. Place particle 2 along x or along
$(0.48,-0.64,0.60)$. Repeat after translating particle 2 by $(2,0,0)$ nm
for the axial pairs and $(0,-2,2)$ nm for the oblique pairs.

For each of the 12 poses, displace each of the six Cartesian components
independently by $+h$ and $-h$ at three step sizes. This gives
$12(1+6\times 2\times 3)=444$ configurations per implementation.
Check every energy and Cartesian force against the formulas above.
Also check zero net force, zero transverse force and invariance under
translation by box vectors.

## Comparing forces with energy differences

For each original pose, compare the engine force along component $q$
with $[V(q-h)-V(q+h)]/(2h)$ using that implementation's own energies.
The last three columns show this discrepancy. The first two compare
with the analytic reference over all 444 configurations. Each entry is
a maximum absolute error. Energy is in kJ/mol and forces are in kJ/mol/nm.

| Implementation | Energy | Force | $h=10^{-4}$ nm | $h=10^{-5}$ nm | $h=10^{-6}$ nm |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenMM harmonic bond | 0 | 1.42e−14 | 9.22e−6 | 9.22e−8 | 7.10e−9 |
| OpenMM with PLUMED | 4.49e−13 | 1.42e−11 | 9.22e−6 | 8.27e−8 | 1.26e−7 |
| GROMACS pull | 4.76e−13 | 4.44e−13 | 9.22e−6 | 1.00e−7 | 8.55e−11 |
| GROMACS with PLUMED | 4.49e−13 | 1.42e−11 | 9.22e−6 | 8.27e−8 | 1.26e−7 |
| GROMACS with Colvars | 4.76e−13 | 4.44e−13 | 9.22e−6 | 1.00e−7 | 8.56e−11 |

All five passed. A zero means the values matched at the precision used.
Reducing $h$ from $10^{-4}$ to $10^{-5}$ nm reduced the largest
derivative error by about two orders of magnitude. At $10^{-6}$ nm,
subtracting close energies amplified roundoff in the PLUMED results.
Both engines used the same PLUMED library.

**Which energy should enter the derivative?** In the tested GROMACS
build with PLUMED, `Potential` was zero for every frame. The force
written to the trajectory agreed with the derivative of `b.bias` in
PLUMED's `COLVAR` file. The study uses that field for this route,
`Potential` for GROMACS pull and Colvars, and the context potential
energy for both OpenMM routes. In a system with other interactions,
isolate the contribution of the bias before making this comparison.

## Reproduce the check

The [restraint cookbook](../../cookbook/restraint_forces.ipynb) uses the
same public evaluator. From the source checkout, run its analytic control
alone or include the implementations available on your system.

```bash
python -B devtools/studies/check_bias_forces.py
python -B devtools/studies/check_bias_forces.py --routes openmm
python -B devtools/studies/check_bias_forces.py --gmx /path/to/gmx_d \
    --routes openmm openmm-plumed gromacs gromacs-plumed gromacs-colvars
```

The comparison used OpenMM 8.6.1 Reference, a double-precision GROMACS
development build at `05a553da8` with local patches, PLUMED 2.10.3
and Colvars 2026-09-10. The last command requires both PLUMED couplings
and a thread-MPI build with Colvars. The developer guide records the
build and tolerances in `devguide/EXTERNAL_METHODS.md`.

This checks one static bias in a cubic box. The
[difference of distances](distance_difference.md) introduces a shared
atom. A torsion introduces angular wrapping and an evolving bias
introduces history. Each needs its own test.
