"""Weighted two-state passages with explicit stochastic resampling and reinjection."""

import argparse
from pathlib import Path

import numpy as np

from landscapemt import rare_events

from ._quantities import put


def resample(states, weights, rng):
    """Restore half the walkers in each occupied bin when both are occupied."""
    n = len(states)
    sources = []
    result = []
    for label in (0, 1):
        pool = [(weights[i], i, [i]) for i in np.flatnonzero(states == label)]
        if not pool:
            continue
        total = sum(w for w, _, _ in pool)
        target = n if len(pool) == n else n // 2
        while len(pool) > target:
            pool.sort(key=lambda x: x[0], reverse=True)
            w, a, p = pool.pop()
            v, b, q = pool.pop()
            who = a if rng.random() < w / (w + v) else b
            pool.append((w + v, who, p + q))
        while len(pool) < target:
            pool.sort(key=lambda x: x[0])
            w, a, p = pool.pop()
            pool.extend([(w / 2, a, p)] * 2)
        assert abs(sum(w for w, _, _ in pool) - total) < 1e-12
        result.extend(pool)
        sources.extend([label] * len(pool))
    w, selected, contributors = zip(*result, strict=True)
    np.testing.assert_array_equal(states[list(selected)], sources)
    return np.array(sources), np.array(w), np.array(selected), contributors


def run(seed, steps=256, walkers=16):
    if walkers < 2 or walkers % 2:
        raise ValueError("Use a positive even population")
    rng = np.random.default_rng(seed)
    states = np.zeros(walkers, int)
    weights = np.full(walkers, 1 / walkers)
    masses = []
    splits = merges = 0
    for _ in range(steps):
        r = rng.random(walkers)
        hits = (states == 1) & (r >= 0.75)
        masses.append(weights[hits].sum())
        # I goes to A with probability 1/4. Reinjection also goes to A.
        next_states = np.where(states == 0, r < 0.25, (r >= 0.25) & (r < 0.75)).astype(
            int
        )
        states, weights, _, parts = resample(next_states, weights, rng)
        sizes = np.bincount(np.concatenate(parts), minlength=walkers)
        assert np.all(sizes > 0) and abs(weights.sum() - 1) < 1e-12
        splits += int((sizes - 1).sum())
        merges += sum(len(c) - 1 for c in parts)
    assert splits == merges
    return masses, splits


def analyze(rows):
    return rare_events.recycling_ensemble(
        rows,
        iteration_time="2 ps",
        discard=32,
        independent_runs=True,
        stationary_recycling=True,
        n_bootstrap=10000,
        seed=451,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seeds = np.arange(86200, 86264)
    rows, events = zip(*(run(s) for s in seeds), strict=True)
    data = dict(seeds=seeds, arrivals=np.array(rows), splits=events, walkers=16)
    put(data, "iteration_time", np.array(2.0), "ps")
    with args.output.open("xb") as f:
        np.savez_compressed(f, **data)
    r = analyze(rows)
    print(sum(events), r.mean_rate, r.rate_interval, r.mfpt, r.mfpt_interval)
