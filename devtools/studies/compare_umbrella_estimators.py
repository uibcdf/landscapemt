"""Compare three external estimators on the same BenchLab observations."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import bussilab
import numpy as np
import pymbar
from bussilab.wham import wham

import landscapemt as lmt

if __package__:
    from ._gromacs_wham import run_gromacs
    from ._timing import time_pair
else:
    from _gromacs_wham import run_gromacs
    from _timing import time_pair

GRIDS = (18, 36, 72, 144, 288)


def run_grossfield(executable, windows, centers, stiffness):
    """Read the probability column of the 1D WHAM program in reduced units."""
    with TemporaryDirectory() as tmp:
        metadata = []
        for i, (row, center) in enumerate(zip(windows, centers, strict=True)):
            filename = f"window{i}.dat"
            np.savetxt(Path(tmp, filename), np.column_stack((np.arange(len(row)), row)))
            metadata.append(f"{filename} {center:.17g} {stiffness}")
        Path(tmp, "metadata").write_text("\n".join(metadata) + "\n")
        for n_bins in GRIDS:
            output = f"profile-{n_bins}.dat"
            subprocess.run(
                [
                    executable,
                    "units",
                    "lj",
                    "-2",
                    "2",
                    str(n_bins),
                    "1e-10",
                    "1",
                    "0",
                    "metadata",
                    output,
                ],
                cwd=tmp,
                check=True,
                timeout=30,
                stdout=subprocess.DEVNULL,
            )
            x, mass = np.loadtxt(Path(tmp, output), usecols=(0, 3), unpack=True)
            assert len(x) == n_bins and np.all(mass >= 0)
            # The CLI writes masses to six decimal places.
            np.testing.assert_allclose(mass.sum(), 1, atol=0.5e-6 * n_bins, rtol=0)
            np.testing.assert_allclose(
                x, (np.arange(n_bins) + 0.5) * 4 / n_bins - 2, atol=1e-6, rtol=0
            )
            yield n_bins, mass / mass.sum()


def time_mbar(bias, counts, target):
    """Compare full calls and weight-only calls in separate pairs."""

    def fit_pymbar():
        return pymbar.MBAR(np.vstack((bias, target)), np.append(counts, 0))

    def direct():
        fit = fit_pymbar()
        matrix = fit.compute_overlap()["matrix"][:-1, :-1].copy()
        weights = fit.weights()[:, -1].copy()
        return weights, matrix, 1.0 / np.dot(weights, weights)

    def adapted():
        fit = lmt.reweighting.mbar_weights(bias, counts, target, min_overlap=0.01)
        return fit.weights, fit.overlap_matrix, fit.effective_sample_size

    def pymbar_weights_only():
        return fit_pymbar().weights()[:, -1].copy()

    def bussi_weights_only():
        fit = wham((bias - target).T, traj_weight=counts, T=1.0, method="substitute")
        assert fit.eps < 1e-20
        return np.exp(fit.logW)

    for a, b in zip(direct(), adapted(), strict=True):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(
        pymbar_weights_only(), bussi_weights_only(), rtol=1e-7, atol=0
    )
    time_pair(direct, adapted)
    time_pair(pymbar_weights_only, bussi_weights_only)


def sample_windows(well, centers, stiffness):
    windows = []
    for i, center in enumerate(centers):
        simulation = lmt.benchlab.integrate_langevin(
            well + lmt.benchlab.Harmonic(center, stiffness),
            [center],
            integrator="baoab",
            dt=0.025,
            kT=1.0,
            mass=1.0,
            damping=2.0,
            n_steps=60_000,
            save_every=25,
            seed=110 + i,
            n_threads=1,
        )
        windows.append(simulation.positions[0, 201:, 0])
    return windows


def check_overlap(well, centers):
    """Repeat with tighter restraints, preserving the sampling protocol."""
    for stiffness in (48.0, 108.0):
        rows = sample_windows(well, centers, stiffness)
        x = np.concatenate(rows)
        counts = np.array(list(map(len, rows)))
        bias = 0.5 * stiffness * (x - centers[:, None]) ** 2
        fit = lmt.reweighting.mbar_weights(bias, counts, np.zeros_like(x))
        other = wham(bias.T, traj_weight=counts, T=1.0, method="substitute")
        print(
            f"k={stiffness:g}  overlap={fit.overlap:.6f}  MBAR left={fit.weights[x < 0].sum():.8f}"
            f"  binless nit={other.nit}  eps={other.eps:.3g}"
        )
        if stiffness == 48.0:
            assert fit.overlap > 0.01 and other.eps < 1e-20
            np.testing.assert_allclose(
                np.exp(other.logW), fit.weights, rtol=1e-7, atol=0
            )
        else:
            assert fit.overlap < 0.01 and other.eps >= 1e-20
            # A return value by itself doesn't establish sufficient support.
            with np.testing.assert_raises(lmt.InsufficientOverlapError):
                lmt.reweighting.mbar_weights(
                    bias, counts, np.zeros_like(x), min_overlap=0.01
                )


def compare(executable, timings=False, gmx=None):
    print(
        f"PyMBAR {pymbar.__version__}, bussilab {bussilab.__version__}, WHAM {executable}"
    )
    well = lmt.benchlab.DoubleWell1D(barrier=3.0, asymmetry=0.6)
    centers = np.linspace(-1.2, 1.2, 7)
    stiffness = 12.0
    regions = {"left": (-np.inf, 0), "right": (0, np.inf)}
    reference = well.reference_basin_populations(regions, kT=1.0)["left"]
    windows = sample_windows(well, centers, stiffness)

    # Test equal counts, then unequal counts where implicit equal window
    # contributions would solve a different problem.
    for rows in (windows, [w[: 1000 + 200 * i] for i, w in enumerate(windows)]):
        x = np.concatenate(rows)
        assert np.all(np.abs(x) < 2.0)
        counts = np.array(list(map(len, rows)))
        bias = 0.5 * stiffness * (x - centers[:, None]) ** 2
        fit = lmt.reweighting.mbar_weights(
            bias, counts, np.zeros_like(x), min_overlap=0.01
        )
        left = fit.weights[x < 0].sum()
        print(
            f"N={len(x)}  quadrature={reference:.8f}  raw={np.mean(x < 0):.8f}  MBAR={left:.8f}"
            f"  overlap={fit.overlap:.6f}"
        )
        assert abs(left - reference) < 0.05
        # The target potential has been subtracted from each window, kT = 1.
        other = wham(bias.T, traj_weight=counts, T=1.0, method="substitute")
        assert other.eps < 1e-20
        weights = np.exp(other.logW)
        np.testing.assert_allclose(weights, fit.weights, rtol=1e-7, atol=0)
        print(
            f"binless={weights[x < 0].sum():.8f}  max |dw|={np.max(np.abs(weights - fit.weights)):.3g}"
            f"  nit={other.nit}  eps={other.eps:.3g}"
        )
        if np.ptp(counts) > 0:
            # Negative control for our equal-weight, unequal-length windows.
            wrong = wham(bias.T, T=1.0, method="substitute")
            assert wrong.eps < 1e-20
            wrong_left = np.exp(wrong.logW[x < 0]).sum()
            # Check that the discrepancy follows from assigning equal counts,
            # independently of the optimizer or implementation.
            equal = np.full_like(counts, len(x) // len(counts))
            wrong_mbar = lmt.reweighting.mbar_weights(bias, equal, np.zeros_like(x))
            np.testing.assert_allclose(
                np.exp(wrong.logW), wrong_mbar.weights, rtol=1e-7, atol=0
            )
            print(f"binless without window counts={wrong_left:.8f}")
            assert abs(wrong_left - left) > 0.05
        elif timings:
            time_mbar(bias, counts, np.zeros_like(x))
        gromacs = dict(run_gromacs(gmx, rows, centers, stiffness, GRIDS)) if gmx else {}
        for bins, mass in run_grossfield(executable, rows, centers, stiffness):
            estimate = mass[: bins // 2].sum()
            if gmx:
                other_mass = gromacs[bins]
                gmx_left = other_mass[: bins // 2].sum()
                diff = np.abs(mass - other_mass).sum()
                print(
                    f"GROMACS bins={bins:3d} left={gmx_left:.8f} L1 vs Grossfield={diff:.3g}"
                )
                assert abs(gmx_left - estimate) < 1e-5
                assert diff < 2e-4
            print(
                f"WHAM bins={bins:3d}  left={estimate:.8f}  |difference vs MBAR|={abs(estimate - left):.6f}"
            )
            if bins >= 144:
                assert abs(estimate - left) < 0.005
    check_overlap(well, centers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wham", type=Path, required=True, help="Grossfield 1D executable"
    )
    parser.add_argument("--gmx", type=Path, help="Also run GROMACS grompp and wham")
    parser.add_argument(
        "--timings", action="store_true", help="Measure single-process CPU time"
    )
    args = parser.parse_args()
    compare(
        args.wham.resolve(strict=True),
        args.timings,
        args.gmx.resolve(strict=True) if args.gmx else None,
    )
