# Predict transitions on independent paths

Use the [prediction lesson](../../cookbook/kinetic_predictions.ipynb)
with Metabasis. On the original graph, `kinetics.basin_traffic` attaches
the provider's characterization to individual exits, including moves
into unresolved nodes. `iter_exits()` gives the input trajectory,
its two original structure indices and the departure and arrival basin
IDs. An unresolved destination has ID −1. Unassigned observations
treated as gaps break continuity.

## Test a lag before interpreting a basin

Fit the training data with `kinetics.build_transition_network`. Supply
independent `StateTrajectory` objects to `kinetics.check_propagation`.
Use distinct run IDs and a common time grid, state definition and gap
policy. The method splits each path at gaps and subsamples at `lag`
saved intervals. It pools all offsets by default. Use `sliding=False`
for the first offset in each stretch. A prediction spans `multiple`
such steps. Metabasis propagates each origin on the training counts.
The comparison uses the empirical endpoint distribution of all complete
test windows from that origin.

Check `origins` and `destinations` before indexing. Residuals are
observations minus predictions. An unseen destination contributes to
the total variation. If the training paths cannot support propagation
for an origin, its predictions are undefined. Report `coverage` alongside
the mean error on supported origins, weighted by their observed counts.
Overlapping windows are correlated. Keep independent trajectories for
uncertainty analysis. Use small partitions for these dense arrays.

## A slow process hidden by an accurate predictor

Each step independently flips a fast bit with probability 0.25 and a
slow bit with probability 0.01. Fit exact one-step frequencies and test
4,096 fresh paths from 00. Populate `within` with states 0 and 1 to
measure survival with the slow bit unchanged at every step. At step 32,
the predicted survival is 0.99³² = 0.7250. Empirical survival is 0.7205.
The probability of ending on the original side, including returns, is
(1 + 0.98³²)/2 = 0.7619.

Discard the slow bit. The fast bit is still Markovian, and its mean
endpoint error at step 32 is 0.0020 versus 0.0026 for the joint model.
Accurate prediction on a projection cannot establish that it resolves
the physical event. With longer lag times, `within` only tests the
lag boundaries. Short departures between them are invisible.

## Four training and four held-out alanine paths

Use the [eight panel paths](../molecular/alanine_dipeptide/panels.md).
Train on paths 0–3 and test paths 4–7. Compare two propagated steps
to direct observations. The joint grid uses 30° bins starting at −180°.
One joint-grid window at each horizon lacks a supported origin.

| Horizon (ps) | Windows | Sign of ψ TV | Joint TV | Joint coverage |
| ---: | ---: | ---: | ---: | ---: |
| 0.4 | 1,992 | 0.0031 | 0.2378 | 99.950% |
| 2 | 1,960 | 0.0021 | 0.1651 | 99.949% |
| 10 | 1,800 | 0.0005 | 0.1888 | 99.944% |
| 20 | 1,600 | 0.0034 | 0.2085 | 99.938% |

Run `python -m devtools.studies.check_propagation` to repeat both tests.
Neither representation has seen positive φ in these panels.
