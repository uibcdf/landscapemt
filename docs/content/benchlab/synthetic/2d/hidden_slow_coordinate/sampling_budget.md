# Extend, restart or add a second restraint?

The [first umbrella experiment](conditional_windows.md) found that
trajectories started on different sides of a barrier can disagree within
well-connected windows. Given 300,000 more integration steps, which
response improves a population estimate?

In 16 fresh campaigns, **restarting from selected structures and adding
a second restraint both met the mean error requirement**. The difference
between them remains uncertain. The extra restraint approximately doubled
the CPU cost of integrating the additional steps in this implementation.

Try the [worked comparison](../../../../cookbook/sampling_budget.ipynb)
or {download}`download all 48 estimates <sampling_budget.csv>` with their
overlap gaps and effective counts.

## What counts as an improvement?

Use the same rotated double well and the
[quadrature reference](conditional_windows.md).
The target is the unrestrained probability
$P(u\ge0\mid -0.5\le x<0.5)=0.3400457529449252$. The quadrature
uncertainty is negligible at the chosen error thresholds. The primary
error is the absolute difference from this reference **per campaign**.

We fixed the following criteria before generating the campaigns.

- Require an individual 95% upper interval endpoint below 0.10 for mean
  absolute error. This screening tolerance allows ten percentage points.
- Require a mean error reduction of more than 0.02 against **both**
  alternatives, using the lower bounds of simultaneous 95% paired
  intervals. Use the [comparison API](../../../../sampling_comparison.md)
  with a Bonferroni correction for all three pairs.
- Evaluate once at the fixed budget. Retain every campaign. Use Student
  intervals across 16 independent pilots with 15 degrees of freedom.

## Matched pilot and branches

For each campaign run the same five $x$ umbrellas as in the first study.
Use six trajectories per center, initially three at $u=-1$ and three at
$u=+1$, each at $x=c$ with zero velocity. Use BAOAB in reduced units,
unit mass, $k_BT=1$, damping 2 and time step 0.01. Save every 100 steps.
The pilot costs $5\times6\times5{,}000=150{,}000$ steps.

Fork each pilot into three sets of 30 trajectories of 10,000 steps each.
Use fresh stochastic streams for all branches. Each strategy costs
**450,000 steps** including the same pilot. Running the pilot once per
campaign required 16.8 million actual steps for the complete experiment.

| Strategy | Initial positions and velocities | Bias energy during the new segment |
| --- | --- | --- |
| Extend | Continue each pilot endpoint with its velocity. | $V_c=1.5(x-c)^2/2$ |
| Restart | Choose six distinct earlier frames within the window. Draw independent unit Gaussian velocity components. | $V_c$ |
| Second bias | Use the same pilot endpoints and velocities as extension. | $V_c+4u^2$ |

Restart candidates must satisfy $|x-c|<0.5$ and come from saved pilot
steps 2,100 through 4,900. Draw three uniformly without replacement
from each sign of $u$. If one sign has too few frames, fill the remaining
slots from the other. Stop with an error if there are fewer than six
eligible frames. All 80 windows had enough candidates of each sign.
For a stratum of size $N$ with $r$ selected frames, each frame's inclusion
probability is $r/N$. The 480 selected frames can share ancestry.
Treat each child as a separate path. Selection creates no physical jump.

Both interventions use prior knowledge of $u$. The balanced restart
intentionally changes the initial mixture. The second bias favors the
barrier region. Neither strategy uses the reference probability to choose
a starting point.

## Recover the common target

Exclude the pilot and the first 2,000 steps of **every** child. Fit
PyMBAR separately to the remaining 2,400 observations per strategy and
campaign. Subtract the physical potential from all rows and the target.
The five sampled rows contain their respective bias energies and the
unrestrained target is zero. Keep $4u^2$ in all five rows of the second
bias fit. It is absent from the target and affects the final weights.

Use the [conditional population diagnostic](../../../../conditional_populations.md)
with the pooled weights. Check the contributing trajectory IDs and steps
and compare with the direct weighted ratio in the strip. Require an
overlap gap above 0.05 and at least 20 effective observations by weight
in the strip. A fixed discard may leave residual start dependence. This
experiment measures the error of the resulting finite-time procedure.

## Observed accuracy

All 48 fits passed the support checks. Error and interval columns are in
**percentage points**. The effective count is the median within the strip.
It measures weight concentration and ignores serial dependence.

| Strategy | Mean estimate | Mean absolute error (95% interval) | Worst error (campaign) | Effective count | Accuracy |
| --- | ---: | ---: | ---: | ---: | --- |
| Extend | 0.3984 | 9.52 (5.33 to 13.70) | 30.60 (913) | 601 | Unresolved |
| Restart | 0.3924 | 5.76 (2.41 to 9.11) | 20.02 (903) | 616 | Within |
| Second bias | 0.3503 | 4.74 (2.66 to 6.82) | 15.97 (905) | 115 | Within |

The second bias concentrated the weights on fewer observations. Its
smallest effective count was 47.6. The pooled gaps spanned 0.2642 to
0.2853 across the three strategies.

| Change | Reduction in mean absolute error | Simultaneous 95% interval |
| --- | ---: | ---: |
| Extend to restart | 3.76 | −3.51 to 11.04 |
| Extend to second bias | 4.78 | −0.79 to 10.34 |
| Restart to second bias | 1.01 | −3.30 to 5.33 |

No lower bound cleared two points. The smallest observed error alone
does not resolve the choice. Sixteen campaigns give limited information
about the tails of the error distribution. Test any proposed decision
on independent campaigns before transferring it to a molecular system.
The [follow-up study](start_selection.md) holds the restart velocities
and dynamics fixed while varying the choice of parents in 48 new campaigns.

## Cost and numerical checks

On one Intel Xeon E5-2630 v4 CPU thread, median process times for the
integration calls in a campaign were 21.7 ms for the pilot, 41.6 ms for
extension, 41.5 ms for restart and 84.7 ms for the second restraint.
These exclude selection, setup of the potential, file writing and MBAR.
The second restraint uses BenchLab's expression evaluator. A study
limited by elapsed time would have to budget that cost explicitly.

The largest discrepancies between the additional potential and its
analytic energy and gradient were $2.67\times10^{-15}$ and
$1.78\times10^{-15}$ respectively, below the $10^{-12}$ tolerance.
Example maxima occurred in window index 4 of campaigns 914 (path 3,
step 9,100) and 915 (path 0, step 5,200). A separate discrete control
checks that removing the extra bias changes the positive-to-negative
odds by the expected factor $\exp(3)$.

## Reproduce or replay

Run from the development checkout. The recorded CPU run used Python
3.14.10, NumPy 2.5.5, SciPy 1.18.1, PyMBAR 4.2.0 and double precision.
Choose a new output directory. Omit `--output` to print the summary only.

```bash
python -B devtools/studies/check_sampling_budget.py --output sampling-run
python -B -m pytest --receptor=llm tests/test_sampling_comparison.py tests/test_sampling_budget.py
```

`estimates.csv` contains the table used for the analysis. Each campaign
archive contains the pilot positions and velocities, candidate mask,
chosen parents, restart inclusion probabilities and velocities, child
positions, step counts and seeds. The first array index on trajectories
is the window and the next is the path. Parent entries are zero-based
path indices and integration steps within that window's pilot.

For campaign $s=900,\ldots,915$ and window index $j=0,\ldots,4$, the
pilot seed is $100s+j$. Add 10, 20 and 30 for extension, restart and
the second bias. Add 40 for selection and 50 for velocities. A replay
with the same seeds reproduced all stored arrays and the CSV exactly
in the recorded environment. The replay contributes no additional
independent campaigns.
