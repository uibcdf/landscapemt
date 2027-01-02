"""Compare molecular umbrella refits on PyMBAR's 26-window torsion example."""

import argparse
from pathlib import Path

import numpy as np
import pyunitwizard as puw
from scipy.constants import R
from scipy.special import logsumexp, softmax

import landscapemt as lmt


def residual(weights, energy, counts):
    """L1 change in target weights after one MBAR self-consistency step."""
    log_z = logsumexp(np.log(weights) - energy, axis=1)
    log_mix = logsumexp((np.log(counts) - log_z)[:, None] - energy, axis=0)
    return np.abs(weights - softmax(-log_mix)).sum()


def load_windows(data):
    centers, springs = np.loadtxt(data / "centers.dat").T
    assert centers.shape == springs.shape == (26,)
    series = np.stack(
        [
            np.loadtxt(data / f"prod{k}_dihed.xvg", comments=("#", "@"))
            for k in range(len(centers))
        ]
    )
    assert series.shape == (26, 501, 2)
    times, degrees = series.transpose(2, 0, 1)
    np.testing.assert_allclose(
        times, np.broadcast_to(0.2 * np.arange(501), times.shape), atol=2e-5, rtol=0
    )
    # Some reported angles lie outside [-180, 180). The restraints have
    # kJ/mol/rad^2 spring constants at a common 300 K.
    chi = (degrees + 180) % 360 - 180
    windows = lmt.bias.PeriodicUmbrellas(
        puw.quantity(centers, "degrees"), puw.quantity(springs, "kJ/mol/radian**2")
    )
    state, frame = np.indices(chi.shape).reshape(2, -1)
    samples = lmt.reweighting.periodic_umbrella_samples(
        puw.quantity(degrees.ravel(), "degrees"),
        umbrellas=windows,
        temperature="300 K",
        state_indices=state,
        source_indices=np.column_stack((state, frame)),
    )
    # Check against minimum-image distances in degrees before any fitting.
    delta = (degrees.ravel() - centers[:, None] + 180) % 360 - 180
    expected = 0.5 * springs[:, None] * np.deg2rad(delta) ** 2 / (300 * R / 1000)
    errors = abs(samples.reduced_potentials - expected)
    index = np.unravel_index(errors.argmax(), errors.shape)
    print(f"Max reduced bias error {errors[index]:.6g} at {tuple(map(int, index))}")
    np.testing.assert_allclose(samples.reduced_potentials, expected, atol=2e-12, rtol=0)
    assert np.any(np.abs(degrees) > 180)
    print(
        f"{degrees.size} rows, {np.sum(np.abs(degrees) > 180)} outside the principal interval"
    )

    return chi, samples


def sensitivity(data):
    """Compare retained source frames under several within-window selections."""
    from pymbar import timeseries

    chi, samples = load_windows(data)
    # sin and cos remain continuous at ±180°. Include the observable and
    # the generating bias when they vary. Never correlate across a gap.
    observables = np.stack(
        [
            np.sin(np.deg2rad(chi)),
            np.cos(np.deg2rad(chi)),
            (abs(chi) >= 120).astype(float),
            samples.reduced_potentials[
                samples.state_indices, np.arange(chi.size)
            ].reshape(chi.shape),
        ],
        axis=1,
    )
    starts = [
        max(timeseries.detect_equilibration(x, nskip=25)[0] for x in row if np.ptp(x))
        for row in observables[:, :, :500]
    ]
    print("Latest detected start per window", list(map(int, starts)))
    for discard, omit in [(0, 0), (50, 0), (100, 0), (50, 50), (50, 100), (None, 0)]:
        keep = np.zeros_like(chi, dtype=bool)
        for w, row in enumerate(observables):
            start = starts[w] if discard is None else discard
            ranges = [(start, 200), (200 + omit, 500)] if omit else [(start, 500)]
            for lo, hi in ranges:
                block = row[:, lo:hi]
                g = max(
                    timeseries.statistical_inefficiency(x) for x in block if np.ptp(x)
                )
                ids = timeseries.subsample_correlated_data(
                    block[0], g=g, conservative=True
                )
                keep[w, lo + np.asarray(ids)] = True
        subset = samples.select(keep.ravel())
        fit = lmt.reweighting.multistate_weights(subset, unsampled_state=0)
        np.testing.assert_array_equal(fit.sample_counts, keep.sum(axis=1))
        np.testing.assert_array_equal(subset.source_indices, np.argwhere(keep))
        trans = abs(chi[keep]) >= 120
        print(
            f"discard {discard}, omit {omit}: N={keep.sum()}, "
            f"counts {fit.sample_counts.min()}–{fit.sample_counts.max()}, "
            f"overlap {fit.overlap:.7f}, weight ESS {fit.effective_sample_size:.1f}, "
            f"trans {fit.weights[trans].sum():.6f}"
        )


def compare(data):
    from FastMBAR import FastMBAR

    chi, samples = load_windows(data)
    estimates, differences = [], []
    # Equal blocks of 100 frames. Reserve the last observation in each
    # window so the full fit and all deletions use the same design.
    indices = np.arange(500)
    for omit in [[], *np.split(indices, 5)]:
        keep = np.setdiff1d(indices, omit)
        x = chi[:, keep].ravel()
        subset = samples.select(np.isin(samples.source_indices[:, 1], keep))
        pymbar = lmt.reweighting.multistate_weights(subset, unsampled_state=0)
        u, counts = subset.reduced_potentials, pymbar.sample_counts
        # FastMBAR wraps NumPy arrays as writable Torch tensors.
        fast = FastMBAR(u.copy(), counts, cuda=False, method="Newton")
        weights = softmax(-fast.log_prob_mix)
        discrepancy = np.abs(weights - pymbar.weights).sum()
        differences.append(discrepancy)
        ref_residual = residual(pymbar.weights, u, counts)
        fast_residual = residual(weights, u, counts)
        assert ref_residual < 1e-10
        assert fast_residual < 1e-7
        # Use an observable that spans the periodic boundary.
        trans = np.abs(x) >= 120
        estimates.append([pymbar.weights[trans].sum(), weights[trans].sum()])
        print(
            f"N={len(x)}, overlap={pymbar.overlap:.6g}, weight ESS={pymbar.effective_sample_size:.2f}, "
            f"L1={discrepancy:.3g}, residuals={ref_residual:.3g}/{fast_residual:.3g}, trans={estimates[-1][0]:.8f}"
        )
    # Keep the harmonic test's limit visible even when solver agreement
    # falls short. Still compare the effect on the reported observable.
    failed = np.count_nonzero(np.asarray(differences) >= 1e-6)
    print(
        f"Fits outside the harmonic L1 tolerance of 1e-6: {failed}/{len(differences)}"
    )
    pop_difference = np.max(np.abs(np.diff(estimates, axis=1)))
    print(f"Maximum trans population discrepancy {pop_difference:.4g}")
    assert pop_difference < 1e-5
    deleted = np.asarray(estimates[1:])
    error = np.sqrt(4 / 5 * ((deleted - deleted.mean(axis=0)) ** 2).sum(axis=0))
    np.testing.assert_allclose(error[0], error[1], rtol=0, atol=1e-6)
    print("Five-block jackknife standard errors", error)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="PyMBAR examples/umbrella-sampling-fes/data"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--require-weight-agreement",
        action="store_true",
        help="Also require all six fits to pass the harmonic L1 threshold",
    )
    mode.add_argument(
        "--sensitivity",
        action="store_true",
        help="Check frame selection with PyMBAR alone",
    )
    args = parser.parse_args()
    if args.sensitivity:
        sensitivity(args.data)
        raise SystemExit(0)
    failed = compare(args.data)
    if args.require_weight_agreement and failed:
        raise SystemExit(f"{failed} fits missed the 1e-6 weight agreement threshold")
