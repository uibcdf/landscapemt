"""Test SSD basins on reversible chains and independent funnel paths."""

import numpy as np

import landscapemt as lmt

from .check_adaptive_sampling import MINIMA, labels


def wells(model, expected):
    # A symmetric edge count of one between neighbors, with self transitions
    # proportional to the discrete Boltzmann law after subtracting edge visits.
    points = np.arange(-1.5, 1.6, 0.5)
    mass = np.exp(-model.energy(points[:, None]))
    counts = 2 + np.rint(200 * mass / mass.max()).astype(int)
    runs = []
    for i, n in enumerate(counts):
        for j in [i - 1, i + 1]:
            if 0 <= j < len(points):
                runs.append([i, j])
                n -= 1
        if n:
            runs.append([i] * (n + 1))
    graph = network(runs, 1)
    for seed in (1, 7):
        result = lmt.kinetics.ssd_basins(graph, dimension=1, seed=seed).result
        np.testing.assert_equal(sorted(result.minima), expected)
        assert not result.unresolved
    print(type(model).__name__, "minima", points[expected])


def network(rows, lag):
    return lmt.kinetics.build_transition_network(
        [
            lmt.kinetics.StateTrajectory(i, row, 10 * lag * np.arange(len(row)))
            for i, row in enumerate(rows)
        ],
        dt=0.03 * lag,
    )


def paths(seed, replicas=1, steps=10000):
    starts = np.repeat(MINIMA, replicas, axis=0)
    return lmt.benchlab.integrate_langevin(
        lmt.benchlab.HierarchicalFunnel2D(),
        starts,
        initial_velocities=np.zeros_like(starts),
        n_steps=steps,
        dt=0.003,
        kT=0.9,
        damping=10.0,
        integrator="baoab",
        save_every=10,
        include_initial=True,
        seed=seed,
        n_threads=1,
    ).positions


def retention(partition, reference, horizon):
    """Separate a first exit, a censored path, a return and uninterrupted survival."""
    rows = partition[:, : horizon + 1]
    valid = rows >= 0
    left = rows != rows[:, :1]
    first = np.argmax(left | ~valid, axis=1)
    survived = (~left & valid).all(axis=1)
    resolved = valid[np.arange(len(first)), first]
    exited = ~survived & resolved
    returned = exited & (rows[:, -1] == rows[:, 0]) & valid.all(axis=1)
    # Compare original preparations only within the same inferred minimum.
    distances = []
    for group in np.unique(rows[survived, 0]):
        members = survived & (rows[:, 0] == group)
        distributions = []
        for start in np.unique(reference[members, 0]):
            keep = members & (reference[:, 0] == start)
            if keep.sum() >= 4:
                counts = np.bincount(reference[keep, horizon], minlength=6)
                distributions.append(counts / counts.sum())
        for i, p in enumerate(distributions):
            distances.extend(0.5 * np.abs(p - q).sum() for q in distributions[i + 1 :])
    return (
        int(survived.sum()),
        int(exited.sum()),
        int((~resolved).sum()),
        int(returned.sum()),
        len(distances),
        round(float(np.mean(distances)), 4) if distances else None,
    )


def funnel():
    train, test = paths(820001), paths(820002)
    extra = paths(820003, replicas=16, steps=1000)
    origins = labels("funnel", extra)
    reference = labels("funnel", test)
    # Fit a discrete partition on the training data only. Unobserved cells keep -1.
    for width in (0.2, 0.4):
        centers, codes = np.unique(
            np.floor(train.reshape(-1, 2) / width).astype(int),
            axis=0,
            return_inverse=True,
        )
        index = {tuple(c): i for i, c in enumerate(centers)}
        seen = np.array(
            [
                index.get(tuple(c), -1)
                for c in np.floor(test.reshape(-1, 2) / width).astype(int)
            ]
        ).reshape(test.shape[:2])
        holdout = np.array(
            [
                index.get(tuple(c), -1)
                for c in np.floor(extra.reshape(-1, 2) / width).astype(int)
            ]
        ).reshape(extra.shape[:2])
        for lag in (1, 5):
            graph = network(codes.reshape(train.shape[:2])[:, ::lag], lag)
            for seed in (1, 7):
                result = lmt.kinetics.ssd_basins(graph, dimension=2, seed=seed).result
                lookup = np.full(len(centers) + 1, -1)
                lookup[result.node_ids] = result.basin_ids
                pred = lookup[seen]
                valid = pred >= 0

                # Purity uses reference labels only after the held-out assignment.
                def purity(ref):
                    return (
                        sum(
                            np.bincount(ref[pred == i]).max()
                            for i in np.unique(pred[valid])
                        )
                        / valid.sum()
                    )

                exits = []
                for row in pred:
                    if row[0] < 0:
                        continue
                    end = np.flatnonzero(row != row[0])
                    if end.size and row[end[0]] >= 0:
                        exits.append(int(end[0]))
                print(
                    width,
                    lag,
                    seed,
                    result.n_basins,
                    len(result.unresolved),
                    np.round(
                        [valid.mean(), purity(reference), purity(reference // 3)], 4
                    ),
                    exits,
                )
                if seed == 1 and lag == 1:
                    for horizon in (10, 50, 100):
                        print(
                            "Retention",
                            width,
                            horizon,
                            retention(lookup[holdout], origins, horizon),
                        )


if __name__ == "__main__":
    wells(lmt.benchlab.Harmonic(0.0, 2.0), [3])
    wells(lmt.benchlab.DoubleWell1D(barrier=1.5), [1, 5])
    funnel()
