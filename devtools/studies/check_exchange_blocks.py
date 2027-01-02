"""Replica-exchange coverage test with exactly stationary harmonic marginals."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t

from landscapemt import reweighting as rw


def simulate(seed, rho, n=256):
    """Stationary Gaussian updates followed by Metropolis exchanges."""
    rng = np.random.default_rng(seed)
    centers = np.array([-0.75, 0.75])
    states = np.arange(2)
    x = rng.normal(size=2) + centers
    observations = []
    assignments = []
    for _ in range(n):
        mean = centers[states]
        x = mean + rho * (x - mean) + np.sqrt(1 - rho**2) * rng.normal(size=2)
        change = 0.5 * np.sum((x - mean[::-1]) ** 2 - (x - mean) ** 2)
        if rng.exponential() > change:
            states = states[::-1]
        observations.append(x)
        assignments.append(states)
    x = np.ravel(observations)
    source = np.column_stack(
        (np.tile([17, 33], n), np.repeat(3 * np.arange(1, n + 1), 2))
    )
    panel = rw.MultistateSamples(
        0.5 * (x - centers[:, None]) ** 2,
        np.ravel(assignments),
        source,
        unsampled_reduced_potentials=0.5 * x[None, :] ** 2,
    )
    return panel, x


def estimate(panel, x, blocks):
    return rw.exchange_jackknife(
        panel,
        observable=x,
        unsampled_state=0,
        n_blocks=blocks,
        stride=3,
        min_overlap=1e-6,
    )


def main(output):
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["seed", "rho", "blocks", "swaps", "mean", "se", "overlap", "covered"]
        )
        for idx, rho in enumerate((0.0, 0.95)):
            trials = [
                (seed, *simulate(seed, rho))
                for seed in range(32100 + idx * 100, 32132 + idx * 100)
            ]
            for b in (4, 16):
                se = []
                good = 0
                for seed, panel, x in trials:
                    r = estimate(panel, x, b)
                    swaps = np.count_nonzero(np.diff(panel.state_indices[::2]))
                    covered = int(abs(r.mean) <= t.ppf(0.975, b - 1) * r.standard_error)
                    writer.writerow(
                        [
                            seed,
                            rho,
                            b,
                            swaps,
                            r.mean,
                            r.standard_error,
                            r.overlaps.min(),
                            covered,
                        ]
                    )
                    se.append(r.standard_error)
                    good += covered
                print(rho, b, good, len(trials), np.mean(se), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
