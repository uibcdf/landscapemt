# Do overlapping windows hide a slow coordinate?

In the [rotated double well](misleading_projection.ipynb), a single
value of $x$ is compatible with either well. Place five harmonic umbrellas
on $x$. Start trajectories on both sides of the hidden barrier at **the
same initial $x$**. Compare the fraction in the positive well within a
fixed strip of $x$ using the
[conditional population diagnostic](../../../../conditional_populations.md).

## Independent reference

Use reduced units with $k_BT=1$, unit mass and $\theta=65°$. Define

$$
u=x\cos\theta+y\sin\theta,\quad
v=-x\sin\theta+y\cos\theta,\quad
U=5(u^2-1)^2+0.35u+\tfrac12(0.35)v^2.
$$

The slow coordinate is $u$. The two outcomes are $u<0$ and $u\ge0$.
At equilibrium without a restraint, $v$ is an independent Gaussian with
variance $1/0.35$. Given $u$, the mean of $x$ is $u\cos\theta$ and its
standard deviation is $\sigma=\sin\theta/\sqrt{0.35}$. For the strip
$[a,b)$ define

$$
q(u)=e^{-5(u^2-1)^2-0.35u}
\left[\Phi\left(\frac{b-u\cos\theta}{\sigma}\right)-
      \Phi\left(\frac{a-u\cos\theta}{\sigma}\right)\right].
$$

Here $\Phi$ is the standard normal cumulative distribution. Numerically
integrate $q$ over each half-line and divide the positive mass by the
sum. For $[-0.5,0.5)$ the target is **0.340046**. Each quadrature error
estimate was below $10^{-10}$.

## Sampling and decision rule

- Run eight independent sets of windows with seed labels 810 through
  817. At each center $c=-2,-1,0,1,2$, add $V_c=1.5(x-c)^2/2$. Use
  three trajectories at each of $u=-1$ and $u=+1$, all with $x=c$
  and zero initial velocity. Window $j$ uses seed $10s+j$ for set $s$.
- Integrate with BAOAB, damping 2, step 0.01, for 20,000 steps. Save
  every 20 steps. Drop the first 2,000 steps. Compare time intervals
  $(20,50]$ and $(20,200]$ on the same paths.
- For each duration use the pooled PyMBAR overlap matrix as a diagnostic.
  In each window and starting group weight observations by $\exp(V_c)$
  to remove that window's bias within the strip. This factor varies
  across a finite strip. Compute each ratio separately so its normalization
  cancels. Use pooled MBAR weights only for the pooled column.
- Require at least 20 effective observations by weight per cell. The
  unit of replication is a complete set of windows. Use the eight
  values to form approximate two-sided 95% Student intervals, with seven
  degrees of freedom. Frames along one trajectory are correlated.

The primary comparison uses the central window $c=0$, unit strip width
and the short duration. We specified a pooled overlap spectral gap above
0.05 in every fit and a lower interval bound above 0.20 for the mean
between-start distance. These thresholds define this stress test.

## Results

For two complementary outcomes the total variation (TV) distance is
the absolute difference in the positive fractions. Compute TV **before**
averaging across sets. The cross-window column compares centers −1
and +1 at each fixed start sign, averaged over 16 supported comparisons.

| End time | Width | Reference | Start − | Start + | Pooled | TV between starts (95% interval) | Cross-window TV |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 50 | 0.5 | 0.3401 | 0.2300 | 0.7184 | 0.4623 | 0.5142 (0.2574–0.7709) | 0.2076 |
| 50 | 1.0 | 0.3400 | 0.2402 | 0.7162 | 0.4685 | 0.4893 (0.2304–0.7482) | 0.1897 |
| 50 | 2.0 | 0.3400 | 0.2334 | 0.7072 | 0.4698 | 0.4738 (0.2114–0.7362) | 0.1809 |
| 200 | 0.5 | 0.3401 | 0.2790 | 0.5385 | 0.4046 | 0.3008 (0.1055–0.4961) | 0.2474 |
| 200 | 1.0 | 0.3400 | 0.2833 | 0.5285 | 0.4075 | 0.2848 (0.0917–0.4779) | 0.2525 |
| 200 | 2.0 | 0.3400 | 0.2923 | 0.5250 | 0.4065 | 0.2882 (0.0983–0.4781) | 0.2555 |

The overlap gap ranged from 0.2626 to 0.2863 for the short runs and
from 0.2659 to 0.2795 for the longer ones. Both primary criteria passed.
The largest absolute population error in the primary comparison was
0.659954 for set 810 started at $u=+1$.

TV can be positive from sampling noise alone. The **signed** difference
(positive start minus negative start) for the primary case was 0.4760
with interval 0.1980–0.7540. The starting side still affects the
observed population. For the longer runs the TV interval straddles
0.20. The smaller point estimate leaves the question of adequate mixing
open. Test independent starting structures at the same $x$ or include
a second coordinate before adding more windows along $x$.

The [follow-up experiment](sampling_budget.md) compares these strategies
with extension using 16 fresh pilots and the same reference probability.

## A molecular comparison

The [alanine lesson](../../../../cookbook/starting_conformations.ipynb)
compares two initial ψ values within each φ window. It measures observed
fractions under the same restraint within a pair. The maximum difference
between applied and reconstructed energies was $7.11\times10^{-15}$
kJ/mol over 720 frames, at run 5, step 3550. For the common φ interval
$[-85°,-65°)$, the three between-start distances at 14 ps were 0.057,
0.064 and 0.087. There is one path per start and window. Without an
independent molecular target these differences cannot establish the
absolute population error or equilibration.

## Reproduce the benchmark

Run from the development checkout with NumPy, SciPy and PyMBAR. The
recorded run used Python 3.14.10, NumPy 2.5.5 and PyMBAR 4.2.0 on CPU.
The script checks every central-window fraction and frame list against
a separate direct selection. Additional tests cover disjoint support,
unassigned outcomes, periodic regions and source order.

```bash
python -B devtools/studies/check_hidden_coordinate.py
python -B -m pytest --receptor=llm tests/test_conditional_populations.py
```
