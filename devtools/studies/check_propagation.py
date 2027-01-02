"""Endpoint and first-exit tests with a hidden slow mode and two alanine panels."""

from pathlib import Path

import numpy as np

from landscapemt import kinetics as k

from ._quantities import read_values


def runs(rows, panel):
    return [
        k.StateTrajectory(f"{panel}-{i}", row, np.arange(len(row)))
        for i, row in enumerate(rows)
    ]


def four_state():
    """Cross a fast binary variable with an independent slow binary variable.

    Use exact transition multiplicities in the fit. The holdout starts in
    state 0. A 25% fast flip and a 1% slow flip yield four outgoing counts
    per row of 297, 99, 3 and 1. Marginalizing over the slow bit gives
    perfect Markov predictions of the fast bit at every lag.
    """
    data = []
    for i in range(4):
        for mask, count in enumerate((297, 99, 3, 1)):
            data.extend([[i, i ^ mask]] * count)
    train = np.array(data)
    random = np.random.default_rng(12097)
    flips = (random.random((4096, 32)) < 0.25).astype(int)
    flips += 2 * (random.random(flips.shape) < 0.01)
    test = np.column_stack(
        (np.zeros(len(flips), int), np.bitwise_xor.accumulate(flips, axis=1))
    )
    for projection, mod, region in (("joint", 4, [0, 1]), ("fast", 2, [0])):
        model = k.build_transition_network(runs(train % mod, "train"), dt=1)
        for n in (2, 8, 32):
            r = k.check_propagation(
                model,
                runs(test[:, : n + 1] % mod, "new"),
                multiple=n,
                sliding=False,
                within=region,
            )
            p = (1 + 0.5**n) / 2
            slow = (1 + 0.98**n) / 2
            exact = np.array([p, 1 - p])
            if mod == 4:
                exact = np.r_[exact * slow, exact * (1 - slow)]
            np.testing.assert_allclose(r.predicted[0], exact)
            np.testing.assert_allclose(
                r.predicted_survival[0], (0.99 if mod == 4 else 0.75) ** n
            )
            yield projection, n, r


def molecular(path):
    """Coarse psi signs and twelve bins per dihedral, trained on runs 0–3."""
    with np.load(path, allow_pickle=False) as data:
        angles = read_values(data, "angles", "rad")
        np.testing.assert_array_equal(data["steps"], np.arange(10100, 60001, 100))
        np.testing.assert_allclose(read_values(data, "dt", "fs"), 2)
    fine = np.floor((angles + np.pi) * 6 / np.pi).astype(int) % 12
    for label, states in (
        ("psi", (angles[:, :, 1] >= 0).astype(int)),
        ("joint", fine[:, :, 0] * 12 + fine[:, :, 1]),
    ):
        model = k.build_transition_network(runs(states[:4], "train"), dt="200 fs")
        for lag in (1, 5, 25, 50):
            yield (
                label,
                lag,
                k.check_propagation(model, runs(states[4:], "test"), lag=lag),
            )


def summary(check):
    mask = np.isfinite(check.total_variation)
    weights = check.counts.sum(axis=1)
    if not mask.any():
        return weights.sum(), 0.0, None
    return (
        weights.sum(),
        check.coverage,
        np.average(check.total_variation[mask], weights=weights[mask]),
    )


if __name__ == "__main__":
    for label, n, r in four_state():
        print(label, n, summary(r), r.predicted_survival, r.observed_survival)
    path = Path("docs/content/benchlab/molecular/alanine_dipeptide/panels.npz")
    for label, lag, r in molecular(path):
        print(label, lag, r.elapsed, summary(r))
