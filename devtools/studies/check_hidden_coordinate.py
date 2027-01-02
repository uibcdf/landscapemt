"""Compare opposite starts in overlapping umbrellas on the rotated double well.

Primary design: eight independent window sets, central window, -0.5 <= x < 0.5,
times (20, 50]. Require a spectral gap above 0.05 in every pooled MBAR fit
and a lower 95% bound above 0.20 for mean between-start total variation.
Repeat with two more widths and longer trajectories as sensitivity checks.
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import t

import landscapemt as lmt

THETA = np.deg2rad(65)
AXIS = np.array([np.cos(THETA), np.sin(THETA)])
CENTERS = np.arange(-2, 3)
SPRING = 1.5
STARTS = np.repeat([-1, 1], 3)
WIDTHS = (0.5, 1.0, 2.0)
ENDS = (5000, 20000)
SEEDS = range(810, 818)


def reference(width):
    """P(u >= 0 | -width/2 <= x < width/2), integrating out the Gaussian axis."""
    sd = AXIS[1] / np.sqrt(0.35)

    def density(u):
        low, high = (np.array([-0.5, 0.5]) * width - AXIS[0] * u) / sd
        return np.exp(-5 * (u**2 - 1) ** 2 - 0.35 * u) * (ndtr(high) - ndtr(low))

    masses = []
    for sign in (-1, 1):
        mass, error = quad(
            lambda u: density(sign * u), 0, np.inf, epsabs=1e-12, epsrel=1e-12
        )
        assert error < 1e-10
        masses.append(mass)
    return masses[1] / sum(masses)


def rotated_well():
    """Return the common physical potential before adding any bias."""
    return lmt.benchlab.DoubleWell2D(
        barrier_x=5, x0=1, asymmetry_x=0.35, k_y=0.35, rotation=THETA
    )


def window(center):
    """Return the restrained potential and six matched starting points."""
    well = rotated_well()
    bias = lmt.benchlab.Harmonic([center, 0], [SPRING, 0])
    y = (STARTS - AXIS[0] * center) / AXIS[1]
    initial = np.column_stack((np.full_like(y, center), y))
    np.testing.assert_allclose(initial @ AXIS, STARTS, atol=1e-14)
    return well + bias, initial


def simulate(seed):
    """At the same x, start three paths at each sign of the hidden axis u."""
    runs = []
    for j, center in enumerate(CENTERS):
        potential, initial = window(center)
        run = lmt.benchlab.integrate_langevin(
            potential,
            initial,
            initial_velocities=np.zeros_like(initial),
            n_steps=ENDS[-1],
            dt=0.01,
            kT=1,
            damping=2,
            integrator="baoab",
            save_every=20,
            include_initial=False,
            seed=10 * seed + j,
            n_threads=1,
        )
        np.testing.assert_allclose(run.times, np.arange(20, ENDS[-1] + 1, 20) * 0.01)
        runs.append(run.positions)
    return np.stack(runs)


def analyze(runs, end):
    steps = np.arange(20, end + 1, 20)
    keep = steps > 2000
    positions = runs[:, :, : len(steps)][:, :, keep].reshape(-1, 2)
    x, slow = positions[:, 0], positions @ AXIS
    windows, paths, frames = np.indices(
        (len(CENTERS), len(STARTS), keep.sum())
    ).reshape(3, -1)
    sources = np.column_stack((windows * len(STARTS) + paths, steps[keep][frames]))
    origin = (STARTS[paths] > 0).astype(int)
    reduced = 0.5 * SPRING * (x - CENTERS[:, None]) ** 2
    fit = lmt.reweighting.mbar_weights(reduced, np.bincount(windows), np.zeros_like(x))

    # Within each generating window, remove its own bias before comparing
    # finite x intervals. Global mixture weights above apply to the pooled fit.
    unbias = np.exp(reduced[windows, np.arange(len(x))])
    options = dict(kT=1.0, source_indices=sources, uncertainty=None)
    outcomes = lmt.equilibrium.basin_populations(
        slow,
        {"negative": lambda u: u < 0, "positive": lambda u: u >= 0},
        weights=unbias,
        weight_source="inverse generating umbrella factor within window",
        **options,
    )
    results = []
    for width in WIDTHS:
        inside = (x >= -width / 2) & (x < width / 2)
        region = lmt.equilibrium.basin_populations(
            x, {"central": (-width / 2, width / 2)}, **options
        )
        report = lmt.diagnostics.conditional_populations(
            outcomes, given=region, groups=2 * windows + origin, min_effective_count=20
        )
        # IDs 4 and 5 are the two start signs in the window centered at 0.
        pair = report.populations["positive"][4:6, 0]
        for side in (0, 1):
            chosen = inside & (windows == 2) & (origin == side)
            np.testing.assert_array_equal(
                report.sources(4 + side, "central"), sources[chosen]
            )
            expected = np.average(slow[chosen] >= 0, weights=unbias[chosen])
            np.testing.assert_allclose(pair[side], expected, atol=1e-12, rtol=0)
        across = [report.total_variation(2 + i, 6 + i)[0] for i in (0, 1)]
        pooled = np.average(slow[inside] >= 0, weights=fit.weights[inside])
        results.append([*pair, report.total_variation(4, 5)[0], pooled, *across])
    return fit.overlap, results


def interval(values):
    """Approximate a mean interval across complete independent sets."""
    half = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return values.mean() - half, values.mean() + half


def main():
    targets = np.array([reference(w) for w in WIDTHS])
    gaps = []
    measurements = []
    for seed in SEEDS:
        runs = simulate(seed)
        fits = [analyze(runs, end) for end in ENDS]
        gaps.append([fit[0] for fit in fits])
        measurements.append([fit[1] for fit in fits])
    values = np.array(measurements)
    for j, end in enumerate(ENDS):
        print(f"End {end}, gap range", np.min(gaps, axis=0)[j], np.max(gaps, axis=0)[j])
        for k, width in enumerate(WIDTHS):
            sample = values[:, j, k]
            assert np.isfinite(sample[:, :4]).all()
            mean = sample[:, :4].mean(axis=0)
            low, high = interval(sample[:, 2])
            signed_low, signed_high = interval(sample[:, 1] - sample[:, 0])
            across = sample[:, 4:]
            valid = across[np.isfinite(across)]
            print(
                f"width {width}: reference {targets[k]:.6f}, means (-,+,TV,pooled) {mean}, "
                f"TV 95% [{low:.5f}, {high:.5f}], "
                f"signed 95% [{signed_low:.5f}, {signed_high:.5f}], "
                f"cross-window TV {valid.mean() if len(valid) else np.nan:.5f} ({len(valid)}/{across.size})"
            )
            if end == 5000 and width == 1:
                errors = abs(sample[:, :2] - targets[k])
                row, sign = np.unravel_index(errors.argmax(), errors.shape)
                print(
                    f"Maximum absolute population error {errors[row, sign]:.6f}, seed {SEEDS[row]}, start {2 * sign - 1:+d}"
                )
    assert np.min(gaps) > 0.05
    primary = values[:, ENDS.index(5000), WIDTHS.index(1.0), 2]
    assert interval(primary)[0] > 0.20


if __name__ == "__main__":
    main()
