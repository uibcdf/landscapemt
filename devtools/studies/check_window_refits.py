"""Cross-check periodic weights and delete-block refits on two restart files."""

import numpy as np
import pyunitwizard as puw
from bussilab.wham import wham

from landscapemt import bias
from landscapemt import reweighting as rw

from . import check_periodic_windows as p


def main():
    rng = np.random.default_rng(67309)
    windows = bias.PeriodicUmbrellas(
        puw.quantity(p.CENTERS, "degree"), puw.quantity(p.K, "kJ/mol/radian**2")
    )
    counts = p.COUNTS
    states = np.repeat(np.arange(len(windows)), counts)
    frames = np.concatenate([np.arange(n) for n in counts])
    points = np.concatenate(
        [
            p.window(rng, c, n)
            for c, n in zip(np.deg2rad(p.CENTERS), counts, strict=True)
        ]
    )
    full = rw.periodic_umbrella_samples(
        puw.quantity(points[:, 0], "rad"),
        umbrellas=windows,
        temperature="300 K",
        state_indices=states,
        source_indices=np.column_stack((states, frames)),
    )
    # Simulate restarted files with one overlapping frame per window.
    half = counts[states] // 2
    first, second = full.select(frames <= half), full.select(frames >= half)
    samples = rw.join_multistate_segments(
        [first, second],
        stride=1,
        protocol="fixed phi windows at 300 K in ascending order",
    )
    ix = np.lexsort(samples.source_indices.T[::-1])
    np.testing.assert_array_equal(samples.source_indices[ix], full.source_indices)
    other = wham(
        full.reduced_potentials.T, traj_weight=counts, T=1.0, method="substitute"
    )
    fit = rw.multistate_weights(samples, unsampled_state=0)
    np.testing.assert_allclose(fit.weights[ix], np.exp(other.logW), rtol=1e-7, atol=0)
    print(
        "Max difference",
        abs(fit.weights[ix] - np.exp(other.logW)).max(),
        "overlap",
        fit.overlap,
    )
    y = (np.cos(points[:, 1] - points[:, 0]) > 0).astype(float)
    goal = 0.5 + 0.8 / np.pi
    for blocks in (5, 10, 20):
        r = rw.mbar_jackknife(
            samples,
            observable=y[np.argsort(ix)],
            unsampled_state=0,
            n_blocks=blocks,
            min_overlap=0.01,
        )
        np.testing.assert_allclose(r.mean, fit.weights[ix] @ y)
        print(
            "Blocks",
            blocks,
            "estimate",
            r.mean,
            "truth",
            goal,
            "SE",
            r.standard_error,
            "minimum overlap",
            r.overlaps.min(),
        )


if __name__ == "__main__":
    main()
