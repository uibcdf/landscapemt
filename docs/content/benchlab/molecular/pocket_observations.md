# When is an open fraction a population?

Consider one tracked site at a fixed probe radius of 0.14 nm. A provider
has resolved site identity and reported a volume in nm³ for each eligible
structure. A confirmed closure has volume zero here. Store one observation
per site and frame even when a pocket has several mouths. Keep ambiguous
matches, missing geometry and provider failures as separate exclusions.

| Source | Replica | Segment | Frame | Observation | Volume (nm³) | Target weight |
| --- | --- | --- | ---: | --- | ---: | ---: |
| A | 0 | 0 | 100 | Confirmed closed | 0 | 3 |
| A | 0 | 0 | 101 | Open | 0.4 | 1 |
| B | 0 | 0 | 100 | Ambiguous match | — | 2 |

For selected relaxation endpoints or structures generated along an elastic
network branch, report one open hit among two eligible structures and one
exclusion. Ordering siblings differently leaves the summary unchanged.
Branch counts and generation numbers provide neither equilibrium weights
nor an elapsed time.

## A separate equilibrium example

Suppose the same three observations represent independent draws with known
importance weights for a 300 K target. The weights are part of this synthetic
example. The following calculation is conditional on interpretable observations.

```python
import numpy as np
import pyunitwizard as puw
from landscapemt.equilibrium import basin_populations, free_energy_profile

source = np.array([[0, 100], [0, 101], [1, 100]])
volume = np.array([0., 0.4, np.nan])
weight = np.array([3., 1., 2.])
valid = np.isfinite(volume)
excluded_mass = weight[~valid].sum() / weight.sum()
samples = puw.quantity(volume[valid], "nm**3")
options = dict(
    temperature=puw.quantity(300., "K"), weights=weight[valid],
    weight_source="synthetic equilibrium target", source_indices=source[valid],
    uncertainty=None,
)
regions = {
    "closed": puw.quantity([0., 0.1], "nm**3"),
    "open": puw.quantity([0.1, 0.5], "nm**3"),
}
pop = basin_populations(samples, regions, **options)
profile = free_energy_profile(
    samples, bins=puw.quantity([0., 0.1, 0.5], "nm**3"), **options
)
assert pop.populations["open"] == 0.25
assert np.isclose(excluded_mass, 1/3)
np.testing.assert_array_equal(pop.source_indices["open"], [[0, 101]])
```

The conditional open probability is 1/4 and the open-minus-closed molar
free energy is $RT\ln 3$. Use basin masses for this difference. The
histogram densities also depend on the unequal bin widths.

The unresolved third of the weight could be closed or open. The full
open probability is bounded by 1/6 and 3/6. Two eligible observations
illustrate the arithmetic only. For a longer correlated series, split at
each missing interval, keep independent runs separate and compare block
sizes with `landscapemt.diagnostics.basin_convergence`.
