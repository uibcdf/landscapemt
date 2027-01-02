"""Check physical bias updates against OpenMM and GROMACS with PLUMED."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyunitwizard as puw
from scipy.constants import R
from scipy.special import ndtr

from landscapemt import bias

from .check_bias_forces import DT_PS, invoke, read_rows, write_gromacs_inputs

PROTOCOL = dict(
    pace=3,
    sigma="0.05 nm",
    height="0.4 kJ/mol",
    temperature="300 K",
    bias_factor=6,
    kernel="plumed_stretched",
)
SCRIPT = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
d: DISTANCE ATOMS=1,2 NOPBC
m: METAD ARG=d SIGMA=0.05 TEMP=300 HEIGHT=0.4 PACE=3 BIASFACTOR=6 FILE=HILLS FMT=%24.16e
PRINT ARG=d,m.bias STRIDE=1 FILE=COLVAR FMT=%24.16e
"""


def compare(actual, expected, tol, field):
    error = np.max(np.abs(actual - expected))
    print(field, "max error", error)
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)


def gromacs(executable, root, xyz, history):
    args = write_gromacs_inputs(root, xyz, "gromacs-plumed", "distance")
    (root / "plumed.dat").write_text(SCRIPT)
    invoke(executable, root, "grompp", "-n", "index.ndx")
    invoke(
        executable,
        root,
        "mdrun",
        "-rerun",
        "all.gro",
        "-ntmpi",
        "1",
        "-ntomp",
        "1",
        "-pin",
        "off",
        "-nb",
        "cpu",
        *args,
    )
    invoke(
        executable,
        root,
        "traj",
        "-f",
        "traj.trr",
        "-of",
        "f.xvg",
        "-fp",
        "-xvg",
        "none",
        stdin="0\n",
    )
    measured = read_rows(root / "f.xvg", len(xyz), 6)
    q, values = read_rows(root / "COLVAR", len(xyz), 2).T
    time, centers, sigma, scaled, factor = np.loadtxt(root / "HILLS").T
    compare(q, xyz[:, 1, 0], 1e-12, "distance nm")
    compare(time, history.deposit_steps * DT_PS, 1e-12, "steps ps")
    compare(centers, q[history.deposit_steps], 1e-12, "centers nm")
    np.testing.assert_allclose(sigma, 0.05)
    np.testing.assert_allclose(factor, 6)
    compare(
        scaled * (factor - 1) / factor,
        puw.get_value(history.heights, to_unit="kJ/mol"),
        5e-8,
        "applied hills kJ/mol",
    )
    compare(
        values,
        puw.get_value(history.before, to_unit="kJ/mol"),
        5e-8,
        "PLUMED energy kJ/mol",
    )
    force = puw.get_value(history.forces, to_unit="kJ/mol/nm")
    expected = np.zeros_like(measured)
    expected[:, 0], expected[:, 3] = -force, force
    compare(measured, expected, 1e-6, "GROMACS forces kJ/mol/nm")


def openmm(xyz, history):
    import openmm as mm
    from openmm import unit as u

    n = len(history.deposit_steps)
    sys = mm.System()
    sys.addParticle(12)
    sys.addParticle(12)
    f = mm.CustomBondForce("0.5*100*(r-center)^2")
    f.addGlobalParameter("center", 0.3)
    f.addBond(0, 1, [])
    sys.addForce(f)
    terms = [
        f"h{i}*max(0,exp(-0.5*((r-x{i})/0.05)^2)-exp(-6.25))/(1-exp(-6.25))"
        for i in range(n)
    ]
    hills = mm.CustomBondForce("+".join(terms))
    for i, step in enumerate(history.deposit_steps):
        hills.addGlobalParameter(f"h{i}", 0)
        hills.addGlobalParameter(f"x{i}", float(xyz[step, 1, 0]))
    hills.addBond(0, 1, [])
    hills.setForceGroup(1)
    sys.addForce(hills)
    ctx = mm.Context(
        sys, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    centers = np.linspace(0.22, 0.38, len(xyz))
    work = bias.pulling_work(
        puw.quantity(xyz[None, :, 1, 0], "nm"),
        centers=puw.quantity(centers, "nm"),
        stiffness="100 kJ/mol/nm**2",
    )

    def energy(mask):
        return (
            ctx.getState(energy=True, groups=mask)
            .getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole)
        )

    before, after, forces, changes = [], [], [], []
    for j, point in enumerate(xyz):
        ctx.setPositions(point * u.nanometer)
        before.append(energy(2))
        assert energy(2) == before[-1]
        state = ctx.getState(forces=True, groups=2)
        forces.append(
            state.getForces(asNumpy=True).value_in_unit(
                u.kilojoule_per_mole / u.nanometer
            )[1, 0]
        )
        if j in history.deposit_steps:
            i = int(np.searchsorted(history.deposit_steps, j))
            ctx.setParameter(
                f"h{i}", float(puw.get_value(history.heights, to_unit="kJ/mol")[i])
            )
        after.append(energy(2))
        if j < len(centers) - 1:
            ctx.setParameter("center", float(centers[j]))
            old = energy(1)
            ctx.setParameter("center", float(centers[j + 1]))
            changes.append(energy(1) - old)
    for name, observed, target, unit in (
        ("before", before, history.before, "kJ/mol"),
        ("after", after, history.after, "kJ/mol"),
        ("forces", forces, history.forces, "kJ/mol/nm"),
        ("work", changes, work.increments, "kJ/mol"),
    ):
        compare(
            np.asarray(observed),
            puw.get_value(target, to_unit=unit).ravel(),
            1e-11,
            "OpenMM " + name + " " + unit,
        )


def pulls():
    """Equilibrate the first spring exactly. Each propagation is an exact OU step."""
    kT = R * 0.3
    k0, k = 30.0, 50.0
    edges = np.linspace(-1.6, 1.6, 81)
    target = np.diff(ndtr(edges * np.sqrt(k0 / kT)))
    n = 1024
    for count in (8, 32, 128):
        rng = np.random.default_rng(73200 + count)
        c = np.linspace(-0.45, 0.45, count + 1)
        mu = k * c / (k + k0)
        std = np.sqrt(kT / (k + k0))
        x = np.empty((n, count + 1))
        x[:, 0] = rng.normal(mu[0], std, n)
        for i in range(count):
            x[:, i + 1] = (
                mu[i + 1]
                + 0.75 * (x[:, i] - mu[i + 1])
                + rng.normal(size=n) * std * np.sqrt(1 - 0.75**2)
            )
        work = bias.pulling_work(
            puw.quantity(x, "nm"),
            centers=puw.quantity(c, "nm"),
            stiffness="50 kJ/mol/nm**2",
        )
        profile = bias.pulling_profile(
            work,
            edges=puw.quantity(edges, "nm"),
            temperature="300 K",
            initial_equilibrium=True,
            n_bootstrap=100,
            seed=48,
        )
        print(
            "Moves",
            count,
            "TV",
            0.5 * np.abs(profile.probabilities - target).sum(),
            "final ESS",
            profile.weight_ess[-1],
            "central bin and interval",
            profile.probabilities[40],
            profile.mass_interval[:, 40],
        )


def checkpoint_trial(executable, root, cut, *, near_edge=False):
    """Start 12 MD steps from the same velocities and optionally resume a CPT."""
    root.mkdir()
    xyz = np.full((1, 2, 3), 0.0 if near_edge else 0.8)
    xyz[0, 1, 0] += 0.3
    args = write_gromacs_inputs(root, xyz, "gromacs-plumed", "distance")
    (root / "plumed.dat").write_text(SCRIPT)
    mdp = root / "grompp.mdp"
    mdp.write_text(
        mdp.read_text()
        .replace("comm-mode = None", "comm-mode = Linear")
        .replace("nsteps = 0", "nsteps = 12")
        + "gen-vel = yes\ngen-temp = 300\n"
    )
    invoke(executable, root, "grompp", "-n", "index.ndx")
    options = ["-ntmpi", "1", "-ntomp", "1", "-pin", "off", "-nb", "cpu", *args]
    invoke(
        executable,
        root,
        "mdrun",
        *options,
        *([] if cut is None else ["-nsteps", str(cut)]),
    )
    if cut is not None:
        invoke(executable, root, "mdrun", *options, "-cpi", "state.cpt", "-append")
    invoke(
        executable,
        root,
        "traj",
        "-f",
        "traj.trr",
        "-ox",
        "x.xvg",
        "-of",
        "f.xvg",
        "-fp",
        "-xvg",
        "none",
        stdin="0\n",
    )
    return (
        np.loadtxt(root / "COLVAR"),
        np.loadtxt(root / "HILLS"),
        read_rows(root / "x.xvg", 13, 6),
        read_rows(root / "f.xvg", 13, 6),
    )


def check_checkpoints(executable, root):
    full, hills, coords, forces = checkpoint_trial(executable, root / "full", None)
    assert full.shape == (13, 3) and hills.shape == (4, 5)
    for cut in (5, 6, 7):
        data, events, x, f = checkpoint_trial(executable, root / f"cut{cut}", cut)
        np.testing.assert_array_equal(events, hills)
        np.testing.assert_allclose(x, coords, atol=1e-12, rtol=0)
        np.testing.assert_allclose(f, forces, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(np.delete(data, cut + 1, axis=0), full)
        np.testing.assert_array_equal(data[cut, :2], data[cut + 1, :2])
        change = data[cut + 1, 2] - data[cut, 2]
        applied = hills[hills[:, 0] == data[cut, 0], 3].sum() * 5 / 6
        np.testing.assert_allclose(change, applied, atol=1e-12, rtol=0)
        print("CPT step", cut, "repeated COLVAR row bias change kJ/mol", change)
    # Negative control for a nonperiodic distance when a point changes images.
    edge = checkpoint_trial(executable, root / "edge", 5, near_edge=True)[0]
    print("NOPBC distance jump at the edge in nm", abs(edge[5, 1] - edge[6, 1]))


def main(executable):
    xyz = np.zeros((13, 2, 3))
    xyz[:, 1, 0] = 0.3 + 0.04 * np.sin(np.arange(len(xyz)))
    history = bias.well_tempered_history(
        puw.quantity(xyz[:, 1, 0], "nm"), steps=np.arange(len(xyz)), **PROTOCOL
    )
    openmm(xyz, history)
    if executable is not None:
        with TemporaryDirectory() as tmp:
            gromacs(executable.resolve(strict=True), Path(tmp), xyz, history)
            check_checkpoints(executable.resolve(strict=True), Path(tmp))
    pulls()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", type=Path)
    main(parser.parse_args().gmx)
