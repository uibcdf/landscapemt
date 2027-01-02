"""Reweight independent samples on a torus against integrated joint masses.

Fixed design: 12 complete sets, seeds 310..321, eight unequal windows,
6 x 6 cells, no interim stops. Accept mean total variation below 0.05
only when its two-sided 95% t interval lies below that bound. The same
criterion must reject the conditional distribution shifted by half a turn.
"""

import numpy as np
import pyunitwizard as puw
from scipy.constants import R
from scipy.stats import t

import landscapemt as lmt

CENTERS = np.arange(-157.5, 180, 45)
COUNTS = 1000 + 100 * np.arange(8)
K = 14.0  # kJ/mol/rad²
TEMPERATURE = 300.0  # K
BINS = 6
LIMIT = 0.05
SEEDS = range(310, 322)


def reference(order):
    """Integrate the normalized unbiased density directly over each cell."""
    x, weights = np.polynomial.legendre.leggauss(order)
    q = (2 * np.arange(BINS)[:, None] + 1 + x) * np.pi / BINS - np.pi
    phi, psi = q[:, None, :, None], q[None, :, None, :]
    density = (1 + 0.6 * np.cos(2 * phi)) * (1 + 0.8 * np.cos(psi - phi))
    return np.einsum("ijkl,k,l->ij", density, weights, weights) / (2 * BINS) ** 2


def window(rng, center, count):
    """Draw exact independent pairs by rejection, without LandscapeMT energies."""
    # The generating proposal includes the spring exactly within ±π.
    sigma = np.sqrt(R * TEMPERATURE / 1000 / K)
    accepted = []
    while len(accepted) < count:
        d = rng.normal(0, sigma, size=2 * count)
        values = center + d
        keep = (abs(d) <= np.pi) & (
            rng.uniform(0, 1.6, len(d)) < 1 + 0.6 * np.cos(2 * values)
        )
        accepted.extend(values[keep])
    phi = np.asarray(accepted[:count])
    offsets = []
    while len(offsets) < count:
        d = rng.uniform(-np.pi, np.pi, size=2 * count)
        offsets.extend(d[rng.uniform(0, 1.8, len(d)) < 1 + 0.8 * np.cos(d)])
    return np.column_stack((phi, phi + offsets[:count]))


def population(points, fit):
    period = puw.quantity([-np.pi, np.pi], "radians")
    result = lmt.equilibrium.free_energy_profile(
        puw.quantity(points, "radians"),
        bins=BINS,
        period=(period, period),
        temperature=puw.quantity(TEMPERATURE, "K"),
        weights=fit.weights,
        weight_source=fit.metadata["weight_source"],
        source_indices=fit.samples.source_indices,
        uncertainty=None,
    )
    np.testing.assert_array_equal(
        result.metadata["source_indices"], fit.samples.source_indices
    )
    mass = result.weight_sum
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-12, rtol=0)
    return mass


def run(seed, target):
    rng = np.random.default_rng(seed)
    xy = np.concatenate(
        [window(rng, c, n) for c, n in zip(np.deg2rad(CENTERS), COUNTS, strict=True)]
    )
    windows = lmt.bias.PeriodicUmbrellas(
        puw.quantity(CENTERS, "degree"), puw.quantity(K, "kJ/mol/radian**2")
    )
    states = np.repeat(np.arange(len(windows)), COUNTS)
    frames = np.concatenate([np.arange(n) for n in COUNTS])
    order = rng.permutation(len(states))
    xy = xy[order]
    sources = np.column_stack((states, frames))[order]
    samples = lmt.reweighting.periodic_umbrella_samples(
        puw.quantity(xy[:, 0], "radian"),
        umbrellas=windows,
        temperature=puw.quantity(TEMPERATURE, "K"),
        state_indices=states[order],
        source_indices=sources,
    )
    fit = lmt.reweighting.multistate_weights(samples, unsampled_state=0)
    np.testing.assert_array_equal(fit.sample_counts, COUNTS)
    np.testing.assert_array_equal(fit.samples.source_indices, sources)
    np.testing.assert_allclose(fit.overlap_matrix.sum(axis=1), 1, atol=1e-10, rtol=0)
    # Change only psi. The generating windows and all weights are unchanged.
    mass = population(xy, fit)
    shifted = population(xy + [0, np.pi], fit)
    np.testing.assert_allclose(
        shifted, np.roll(mass, BINS // 2, axis=1), atol=1e-12, rtol=0
    )
    tv = [0.5 * abs(m - target).sum() for m in (mass, shifted)]
    ring = np.arange(len(windows))
    neighbors = fit.overlap_matrix[ring, np.roll(ring, -1)]
    print(
        f"{seed}: TV {tv[0]:.6f} shifted {tv[1]:.6f} gap {fit.overlap:.6f} "
        f"seam {neighbors[-1]:.6f} min adjacent {neighbors.min():.6f} at {neighbors.argmin()}"
    )
    return tv


def main():
    target = reference(24)
    np.testing.assert_allclose(target, reference(12), rtol=0, atol=1e-14)
    np.testing.assert_allclose(target.sum(axis=0), 1 / BINS, atol=1e-14, rtol=0)
    errors = np.array([run(seed, target) for seed in SEEDS])
    mean = errors.mean(axis=0)
    half = (
        t.ppf(0.975, len(SEEDS) - 1) * errors.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
    )
    print("Mean TV", mean, "95% bounds", mean - half, mean + half)
    for i, label in enumerate(("original", "shifted")):
        lo, hi = mean[i] - half[i], mean[i] + half[i]
        if lo <= LIMIT <= hi:
            raise AssertionError(f"{label} unresolved at TV {LIMIT}")
        if (hi < LIMIT) != (i == 0):
            raise AssertionError(f"{label} missed expected outcome at TV {LIMIT}")


if __name__ == "__main__":
    main()
