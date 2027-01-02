# Compare sampling strategies at a fixed budget

If a [conditional population](conditional_populations.md) depends on
the starting structure, how should you spend the next simulation budget?
Use `landscapemt.diagnostics.compare_sampling_strategies` when you can
measure the error in a population against a **known reference**. The
[Cookbook lesson](cookbook/sampling_budget.ipynb) uses 16 independent
campaigns and three strategies.
The [restart experiment](benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md)
uses the same analysis on 48 new pilots to compare two ways of
[selecting starting frames](starting_frames.md).

## A small example

Suppose quadrature gives a basin probability of 0.40. For each of four
independent pilots, try two ways to spend the remaining steps. These
illustrative estimates are deliberately out of order.

```python
import landscapemt as lmt

comparison = lmt.diagnostics.compare_sampling_strategies(
    estimates=[0.59, 0.42, 0.41, 0.55, 0.57, 0.43, 0.45, 0.54],
    strategies=["extend", "restart", "restart", "extend",
                "extend", "restart", "restart", "extend"],
    campaign_ids=[2, 1, 3, 1, 3, 2, 4, 4],
    integration_steps=[450_000] * 8,
    reference_probability=0.40,
    tolerance=0.08,
    min_gain=0.02,
)

print(comparison.strategy_names)   # ('extend', 'restart')
print(comparison.accuracy)         # ('outside', 'within')
print(comparison.leading_strategy) # restart
print(comparison.gain_intervals[1, 0])  # improvement from restarting
```

## Inputs

Supply one row per campaign and strategy. A campaign includes every
window and path required for one estimate. Match the starting pool within
each campaign and generate new pools independently across campaigns.
All four vectors must have the same length.

| Argument | Meaning |
| --- | --- |
| `estimates` | Finite probabilities in [0, 1] for the same observable, region and target ensemble. |
| `strategies` | Nonempty, case-sensitive strategy names. Surrounding whitespace is removed. |
| `campaign_ids` | Nonnegative integer identifiers shared by the alternatives in a campaign. |
| `integration_steps` | Positive integer step totals. Include the full shared pilot, transients and every path for each strategy. Each row must have the same budget. |
| `reference_probability` | One probability in [0, 1] treated as fixed. Account for appreciable reference uncertainty separately. |
| `tolerance` | Maximum acceptable mean absolute error in probability units, e.g. 0.10 for ten percentage points. |
| `min_gain` | Required reduction in mean absolute error, in the same units. Defaults to zero. |

Use at least two campaigns and two strategies. Duplicate or missing
combinations, unequal budgets, masked observations and invalid values
raise `landscapemt.ArgumentError`. Keep failures in the experiment log.
Check the full roster against that log, since an entirely absent campaign
cannot be inferred from the table. The caller must verify the system,
integration time step, independence and cost accounting. Equal step
counts can entail different wall times.

## Read a `SamplingComparison`

`campaign_ids` and `strategy_names` are sorted. Each row of `estimates`
and `absolute_errors` is one complete campaign. `integration_steps` is
the common row budget. The report retains the reference, thresholds
and interval methods.

For strategy $i$ in campaign $c$, define $e_{ci}=|\hat p_{ci}-p_*|$.
`mean_errors[i]` averages these errors over campaigns. The two entries
in `error_intervals[i]` give the individual two-sided 95% Student interval
for that mean. `accuracy[i]` is `within` if the upper endpoint is below
`tolerance`, `outside` if the lower endpoint is above it and `unresolved`
otherwise. This criterion concerns average performance. Individual
campaigns can still have large errors.

`mean_gains[i, j]` averages $e_{cj}-e_{ci}$ across the **matched**
campaigns. A positive value favors $i$. For $k$ strategies and $n$
campaigns, `gain_intervals[i, j]` uses the standard error of these
paired differences and the Student quantile at $1-0.025/m$ with $n-1$
degrees of freedom, where $m=k(k-1)/2$. This Bonferroni correction
covers the family of pairwise contrasts. The individual error intervals
are unadjusted. All intervals are reported without clipping.

`leading_strategy` is a name only when every lower gain bound against
the other strategies clears `min_gain`. Otherwise it is `None`. Check
`accuracy` independently. A relative improvement can leave every strategy
outside the required tolerance.

The intervals are approximate with few or skewed observations. A constant
observed difference yields zero estimated variance. Choose the evaluation
time in advance and confirm decisions on fresh campaigns before adopting
a sampling protocol. These results cannot establish equilibrium or justify
repeated early stopping.
