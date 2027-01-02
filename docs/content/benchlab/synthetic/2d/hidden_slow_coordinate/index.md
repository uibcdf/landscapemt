# 2D hidden slow coordinate

Rotated `DoubleWell2D` with a soft transverse valley, demonstrating how both a
naive 1D coordinate projection and standard PCA (maximum variance) completely
hide a $5\,k_B T$ barrier—whereas time-lagged autocorrelation (the physical
principle of TICA) cleanly isolates the slow transition coordinate.

The [umbrella study](conditional_windows.md) biases the projected
coordinate and compares conditional populations from opposite starts.
The [fixed-budget experiment](sampling_budget.md) asks which response
reduces the error in the population estimate.
The [restart comparison](start_selection.md) isolates the contribution
of balancing starts across the two wells.
In the [adaptive sampling control](../hierarchical_funnel/adaptive_sampling.md),
policies choose frames using only the misleading projection. We check
how often a campaign actually reaches both wells.

```{toctree}
:maxdepth: 1

misleading_projection
conditional_windows
sampling_budget
start_selection
```
