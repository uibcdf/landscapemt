"""Reconstruct PLUMED's weighted histogram for a short well-tempered run."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

import landscapemt as lmt

ACTIONS = """UNITS NATURAL
d: POSITION ATOM=2 NOPBC
energy: CUSTOM ARG=d.x FUNC=3*(x*x-1)^2+0.6*x PERIODIC=NO
physical: BIASVALUE ARG=energy
m: METAD ARG=d.x SIGMA=0.15 TEMP=1 HEIGHT=0.25 PACE=100 BIASFACTOR=6 GRID_MIN=-2.5 GRID_MAX=2.5 GRID_BIN=250 CALC_RCT RCT_USTRIDE=1 FILE=HILLS
lw: REWEIGHT_METAD ARG=m.rbias TEMP=1
h: HISTOGRAM ARG=d.x GRID_MIN=-2.375 GRID_MAX=2.375 GRID_BIN=19 KERNEL=DISCRETE LOGWEIGHTS=lw
DUMPGRID GRID=h STRIDE={steps} FILE=hist FMT=%24.16e
PRINT ARG=d.x,energy,m.bias,m.rct,m.rbias,lw STRIDE=1 FILE=monitor FMT=%24.16e
"""
DYNAMICS = """periodic true
min -3
max 3
temperature 1
tstep 0.005
friction 2
dimension 1
nstep {steps}
ipos -1
idum {seed}
"""


def check(executable, well, seed, steps):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "plumed.dat").write_text(ACTIONS.format(steps=steps))
        proc = subprocess.run(
            [executable, "pesmd"],
            cwd=root,
            input=DYNAMICS.format(steps=steps, seed=seed),
            text=True,
            capture_output=True,
            timeout=60,
        )
        if proc.returncode:
            raise RuntimeError(
                f"PLUMED pesmd failed\n{proc.stdout[-1200:]}\n{proc.stderr[-1200:]}"
            )
        time, x, e, bias, offset, rbias, logw = np.loadtxt(root / "monitor").T
        centers, mass, _ = np.loadtxt(root / "hist").T
        hills = np.loadtxt(root / "HILLS")[:, 0]
    np.testing.assert_allclose(time, np.arange(steps + 1) * 0.005, rtol=0, atol=1e-7)
    np.testing.assert_allclose(hills, time[100::100])
    assert np.max(abs(x)) < 2.5  # Inside the grid, away from the periodic box at ±3.
    np.testing.assert_allclose(well.energy(x[:, None]), e, atol=1e-12, rtol=0)
    np.testing.assert_allclose(rbias, logw, rtol=0, atol=1e-12)  # kT = 1
    # The engine accumulates steps 1..N. The bias used on step i precedes
    # the deposition, but the printed offset includes that deposition.
    np.testing.assert_allclose(bias[1:] - offset[:-1], rbias[1:], atol=1e-12, rtol=0)
    different = np.flatnonzero(np.abs(bias - offset - rbias) > 1e-10)
    np.testing.assert_allclose(time[different], hills)

    edges = np.linspace(-2.5, 2.5, 21)
    np.testing.assert_allclose(centers, (edges[1:] + edges[:-1]) / 2)
    weights = softmax(rbias[1:])
    profile = lmt.equilibrium.free_energy_profile(
        x[1:],
        bins=edges,
        kT=1.0,
        weights=weights,
        weight_source="PLUMED METAD.rbias",
        source_indices=np.arange(1, steps + 1),
        uncertainty=None,
    )
    mass = mass / mass.sum()
    predicted = profile.density * np.diff(edges)
    np.testing.assert_allclose(predicted, mass, atol=1e-11, rtol=0)
    for name, incorrect in (("no offset", bias), ("same row", bias - offset)):
        other = np.histogram(x[1:], bins=edges, weights=softmax(incorrect[1:]))[0]
        error = np.max(abs(other - mass))
        assert error > 1e-8
        print(f"{name} max bin error {error:.3g}")
    print(
        f"seed={seed} depositions={len(hills)}, left={mass[centers < 0].sum():.8f}, "
        f"raw={np.mean(x[1:] < 0):.8f}, max bin error={np.max(abs(predicted - mass)):.3g}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plumed", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(20000, 200000), default=20000)
    args = parser.parse_args()
    executable = args.plumed.resolve(strict=True)
    well = lmt.benchlab.DoubleWell1D(barrier=3.0, asymmetry=0.6)
    print(
        "Left population by quadrature",
        well.reference_basin_populations(
            {"left": (-np.inf, 0), "right": (0, np.inf)}, kT=1.0
        )["left"],
    )
    for seed in (42, 43, 44):
        check(executable, well, seed, args.steps)
