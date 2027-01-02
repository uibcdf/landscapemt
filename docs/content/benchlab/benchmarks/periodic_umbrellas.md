# Can periodic umbrellas recover a joint distribution?

We bias one angle and use the fitted weights for two. The
[window API](../../periodic_umbrellas.md) constructs one column per
observation. The [alanine tutorial](../../cookbook/periodic_umbrellas.ipynb)
shows how to recover the corresponding molecular structures.

## A known answer on a torus

Both angles have period $2\pi$. The target density in radians is

$$
p(\phi,\psi)=\frac{(1+0.6\cos 2\phi)(1+0.8\cos(\psi-\phi))}{4\pi^2}.
$$

The φ marginal has two maxima. The ψ marginal is uniform, while the
conditional density of ψ depends on φ. Integrate this expression over
each cell of a 6 × 6 grid on $[-\pi,\pi)^2$. Gauss–Legendre quadrature
with 12 and 24 points per axis agrees to within $10^{-14}$ per cell.

For each of 12 independent sets, use eight umbrellas centered every 45°
from −157.5° through +157.5°, at 300 K with a spring of 14 kJ mol⁻¹ rad⁻².
Window $j$ supplies $1000+100j$ independent observations, starting at $j=0$.
Generate them separately from the energy calculation under test.

1. Draw a Gaussian displacement with variance $RT/k$, rejecting values
   outside $[-\pi,\pi]$. Add the center and accept the resulting φ with
   probability $(1+0.6\cos 2\phi)/1.6$.
2. Draw $\psi-\phi$ uniformly on a full turn and accept it with probability
   $(1+0.8\cos(\psi-\phi))/1.8$.
3. Shuffle the 10,800 rows together with their generating windows and
   original frame numbers. Recompute all biases with LandscapeMT, fit
   the unrestrained target using PyMBAR and bin both angles in source order.
4. Shift every ψ by 180° and repeat the binning with the same weights.
   This swaps the conditional maxima and minima. The underlying marginal
   distributions and the observed window overlap remain unchanged.

The error is total variation $D=\frac12\sum_b |p_b-\hat p_b|$ over all 36
cells. A bound of 0.05 corresponds to five percentage points for any
union of these cells. The fixed decision rule tests the **mean** error
across complete sets. Use a two-sided 95% Student interval with 11 degrees
of freedom. Accept below 0.05, reject above it and leave a crossing interval
unresolved. All 12 repeats contribute, with no early stopping.

| Input | Mean error | 95% interval | Largest error | Decision |
| --- | ---: | ---: | ---: | --- |
| Correct conditional | 0.02547 | 0.02282–0.02812 | 0.03140, seed 317 | Accept |
| Shifted ψ | 0.48627 | 0.48375–0.48879 | 0.49057, seed 314 | Reject |

The overlap spectral gap ranged from 0.1330 to 0.1345. The matrix entry
from window 7 to window 0 across the seam ranged from 0.1764 to 0.1824.
The weakest forward neighbor entry was 0.1666 from 5 to 6, seed 318.
These intervals describe this sampling design and bin size. They give
no guarantee about a molecular trajectory.

The [rotated double well](../synthetic/2d/hidden_slow_coordinate/conditional_windows.md)
tests the effect of different starts under actual Langevin dynamics.

An exact four-cell control uses centers at ±165° with 80 and 40
observations. The two inputs have identical marginals. The joint errors
are 0 and 0.40 to $10^{-12}$. Separately, two isolated windows at 0°
and 180° with 10,000 kJ mol⁻¹ rad⁻² springs raise
`InsufficientOverlapError`. An antipodal **energy** still belongs in
the matrix, even though its force is ambiguous.

## Valine and the choice of retained frames

Read all 13,026 observations from the
[26-window PyMBAR example](https://github.com/choderalab/pymbar/tree/cf12100f8fc42fcdcda4f00c3a5094d530de5f2f/examples/umbrella-sampling-fes).
Of these, 289 angles are outside ±180°. Compare every reduced bias against
a separate modulo calculation in degrees. The maximum absolute error
was $9.10\times10^{-13}$ or less, at row 12 and column 11697, both
zero-based. The limit was $2\times10^{-12}$.

Use the first 500 frames per window, separated by 0.2 ps. The observable
is the fraction with $|\chi|\ge120°$ after wrapping. Estimate the statistical
inefficiency of sine, cosine, the generating bias and the trans indicator
where each varies. Within each continuous segment, take the largest value
and use [PyMBAR's conservative subsampling](https://pymbar.readthedocs.io/en/stable/timeseries.html).
Refit after each selection. For the automatic start, take the latest
detected equilibration index across the varying series, testing every 25th
candidate in each window. Fixed exclusions use half-open frame ranges.

| Initial discard | Additional omission | Kept | Counts per window | Overlap gap | Weight ESS | Trans fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Automatic | None | 4615 | 25–250 | 0.00498 | 821.0 | 0.87216 |
| 0 | None | 5246 | 42–250 | 0.00557 | 936.9 | 0.88878 |
| 50 | None | 4749 | 33–225 | 0.00536 | 877.1 | 0.86465 |
| 100 | None | 4190 | 29–200 | 0.00575 | 723.8 | 0.90460 |
| 50 | [200, 250) | 4440 | 57–213 | 0.00668 | 717.4 | 0.91052 |
| 50 | [200, 300) | 4059 | 72–200 | 0.00770 | 612.0 | 0.92660 |

The variation exceeds six percentage points. These are sensitivity
checks on one data set. The weight effective sample size (ESS) describes
weight concentration only. Slow processes can remain unresolved in short
segments. Preserve all original source pairs and reselect after omissions
because both correlations and window counts can change.

## What the molecular run establishes

The [three-window OpenMM lesson](../../cookbook/periodic_umbrellas.ipynb)
uses the φ quartet (4, 6, 8, 14) in alanine dipeptide. The maximum
discrepancy between the applied and recomputed restraint energies was
$1.68\times10^{-12}$ kJ/mol over 180 structures, at step 2250 in
window 0, structure row 24. With 75 retained observations, only 6 of 144
joint cells were occupied. The largest weight was 0.119 at step 2500 in
window 2, structure row 149. A global molecular population estimate still needs
broader coverage, independent starts and an unbiased reference.

The [torsion check](periodic_dihedral.md) also ran the OpenMM force
and the GROMACS pull block produced by the public window definition
on 2,044 fixed configurations each. The short molecular trajectories
here used OpenMM Reference.

## Reproduction

These checks used Python 3.14.10, NumPy 2.5.5 and PyMBAR 4.2.0 on CPU.
Run from a development checkout. The last command needs the data directory
at the linked PyMBAR revision. It reads the files in place.

```bash
python -B -m pytest --receptor=llm tests/test_periodic_umbrellas.py
python -B devtools/studies/check_periodic_windows.py
python -B devtools/studies/check_molecular_windows.py /path/to/pymbar/examples/umbrella-sampling-fes/data --sensitivity
```
