"""Short, independent OpenMM temperature and volume checks on two Aib9 boxes.

This study only accepts the four deposited topology files used for the audit.
Run from the checkout with the CPU plugin and one thread per worker.
"""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import molsysmt as msm
import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit as u

from ._quantities import put, read_values
from .check_aib9 import N_ATOMS, angles, cells, core

DATA = Path(__file__).resolve().parents[2] / "docs/content/benchlab/molecular/aib9"
TOPOLOGY = "98afee9c38cd0fff50ff8d739cfcdb237cc6dbebefa1b07b9030b2d7e4aa6b9d"
ONSET, CUTOFF = 1.0, 1.2
TEMP = 500 * u.kelvin
PRESSURE = 1 * u.bar
DT = 2 * u.femtosecond
STRIDE = 100
NVT = 10
NPT = 40
FREQUENCY = 25
ENERGY = u.kilojoule_per_mole


def inputs(work):
    archive = DATA / "aib9_topology.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != TOPOLOGY:
        raise ValueError("Use the checked Aib9 topology archive")
    with ZipFile(archive) as z:
        for name in ("topol.top", "PROA.itp", "TIP3.itp", "forcefield.itp"):
            (work / name).write_bytes(z.read(name))
    with np.load(DATA / "aib9.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["example_indices"], [717, 3092])
        xyz = read_values(data, "positions", "nm").astype(float)
        boxes = read_values(data, "boxes", "nm").astype(float)
        return xyz, boxes, data["quartets"]


def build(work, box, *, potential_switch=False):
    """Preserve the deposited pair exceptions and CMAP terms."""
    top = app.GromacsTopFile(
        str(work / "topol.top"), periodicBoxVectors=box * u.nanometer
    )
    system = top.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=CUTOFF * u.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        ewaldErrorTolerance=1e-4,
        switchDistance=ONSET * u.nanometer if potential_switch else None,
        useDispersionCorrection=False,
    )
    nb = system.getForce(0)
    maps = [f for f in system.getForces() if isinstance(f, mm.CMAPTorsionForce)]
    if (
        system.getNumParticles() != N_ATOMS
        or system.getNumConstraints() != 4690
        or not isinstance(nb, mm.NonbondedForce)
        or nb.getNumExceptions() != 5304
        or nb.getUseDispersionCorrection()
        or nb.getUseSwitchingFunction() != potential_switch
        or len(maps) != 1
        or maps[0].getNumTorsions() != 9
        or any(isinstance(f, mm.CustomNonbondedForce) for f in system.getForces())
    ):
        raise ValueError("Unexpected force layout for the audited Aib9 model")
    if not potential_switch:
        force_switch(system)
    return system


def force_switch(system):
    """GROMACS 2023 force-switch restricted to the deposited LJ pair rule."""
    nb = system.getForce(0)
    # For each inverse power use the unique cubic force correction with
    # zero value and slope at onset and matching the negative force and
    # slope at cutoff. Integrate inward with zero energy at cutoff.
    pieces = []
    for n in (6, 12):
        width = CUTOFF - ONSET
        force = n / CUTOFF ** (n + 1)
        slope = -(n + 1) * force / CUTOFF
        a = (slope * width - 3 * force) / width**2
        b = (2 * force - slope * width) / width**3
        shift = CUTOFF ** (-n) - a / 3 * width**3 - b / 4 * width**4
        pieces.append(f"v{n}=r^(-{n})-({a / 3})*x^3-({b / 4})*x^4-({shift})")
    lj = mm.CustomNonbondedForce(
        ";".join(["e1*e2*z*(z*v12-v6)", "z=(s1+s2)^6", *pieces, f"x=max(0,r-{ONSET})"])
    )
    lj.setName("GROMACS force-switch")
    lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    lj.setCutoffDistance(CUTOFF * u.nanometer)
    lj.setUseLongRangeCorrection(False)
    lj.addPerParticleParameter("s")
    lj.addPerParticleParameter("e")
    for k in range(system.getNumParticles()):
        charge, sigma, eps = nb.getParticleParameters(k)
        lj.addParticle(
            [
                sigma.value_in_unit(u.nanometer) / 2,
                2 * eps.value_in_unit(u.kilojoule_per_mole) ** 0.5,
            ]
        )
        nb.setParticleParameters(k, charge, sigma, 0 * eps)
    for k in range(nb.getNumExceptions()):
        i, j, *_ = nb.getExceptionParameters(k)
        lj.addExclusion(i, j)
    system.addForce(lj)


def seeds(index):
    """Independent velocities, NVT noise, NPT noise and box proposals."""
    return np.arange(930001, 930005) + 10 * index


def thermostat(seed):
    integrator = mm.LangevinMiddleIntegrator(TEMP, 1 / u.picosecond, DT)
    integrator.setRandomNumberSeed(int(seed))
    integrator.setConstraintTolerance(1e-6)
    return integrator


def context(system, seed):
    return mm.Context(
        system,
        thermostat(seed),
        mm.Platform.getPlatformByName("CPU"),
        {"Threads": "1", "DeterministicForces": "true"},
    )


def pressure_context(system, noise, pressure):
    barostat = mm.MonteCarloBarostat(PRESSURE, TEMP, FREQUENCY)
    barostat.setRandomNumberSeed(int(pressure))
    system.addForce(barostat)
    return context(system, noise)


def energy_pair(state):
    return [
        state.getPotentialEnergy().value_in_unit(ENERGY),
        state.getKineticEnergy().value_in_unit(ENERGY),
    ]


def saved_states(archive, checkpoint_ps):
    """Match a full coordinate state to its box and energy on the local clock."""
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["frames"], [717, 717, 3092, 3092])
        np.testing.assert_array_equal(data["energy_terms"], ["potential", "kinetic"])
        rows = data["checkpoint_rows"]
        times = data["steps"][rows] * read_values(data, "dt", "ps")
        expected = [0, 2, 10] if checkpoint_ps == 10 else [0, 100, 200]
        np.testing.assert_allclose(times, expected, rtol=0, atol=1e-10)
        index = expected.index(checkpoint_ps)
        x = read_values(data, "positions", "nm")[:, index]
        v = read_values(data, "velocities", "nm/ps")[:, index]
        boxes = read_values(data, "boxes", "nm")[:, rows[index]]
        recorded = read_values(data, "energies", "kJ/mol")[:, rows[index]]
    return x, v, boxes, recorded


def verify_states(work, archive, checkpoint_ps=10):
    """Load complete states into fresh CPU contexts and advance a single step."""
    _, initial_boxes, _ = inputs(work)
    x, v, boxes, recorded = saved_states(archive, checkpoint_ps)
    seed_base = {10: 940001, 100: 970001, 200: 980001}[checkpoint_ps]
    for i in range(4):
        # Preserve the initial box used to set up the automatic PME mesh.
        system = build(work, initial_boxes[i // 2])
        seed = seed_base + 10 * i
        ctx = pressure_context(system, seed, seed + 1)
        state = load_state(ctx, x[i], v[i], boxes[i])
        observed = energy_pair(state)
        print(
            i,
            "Reloaded minus saved energies (kJ/mol)",
            observed - recorded[i],
            flush=True,
        )
        # Cross-platform reloads use the same potential tolerance as transfer.
        tolerance = 0.01 if checkpoint_ps == 10 else 0.1
        np.testing.assert_allclose(observed[0], recorded[i, 0], rtol=0, atol=tolerance)
        np.testing.assert_allclose(observed[1], recorded[i, 1], rtol=0, atol=0.01)
        ctx.getIntegrator().step(1)
        if not np.isfinite(energy_pair(ctx.getState(energy=True))).all():
            raise ValueError(f"Nonfinite first step for path {i}")
        del ctx


def load_state(ctx, x, v, box, *, forces=False):
    ctx.setPeriodicBoxVectors(*(box * u.nanometer))
    ctx.setPositions(x * u.nanometer)
    ctx.setVelocities(v * u.nanometer / u.picosecond)
    state = ctx.getState(positions=True, velocities=True, energy=True, forces=forces)
    for field, expected, unit in (
        (state.getPositions, x, u.nanometer),
        (state.getVelocities, v, u.nanometer / u.picosecond),
        (state.getPeriodicBoxVectors, box, u.nanometer),
    ):
        np.testing.assert_array_equal(field(asNumpy=True).value_in_unit(unit), expected)
    return state


def simulate(work, index, output):
    xyz, boxes, q = inputs(work)
    root = index // 2
    system = build(work, boxes[root])
    velocity, thermal, noise, pressure = seeds(index)
    ctx = context(system, thermal)
    dof = msm.molecular_mechanics.get_degrees_of_freedom(
        ctx, definition="kinetic_temperature"
    )
    if dof != 3 * N_ATOMS - system.getNumConstraints() - 3:
        raise ValueError("Unexpected kinetic temperature convention")
    ctx.setPositions(xyz[root] * u.nanometer)
    ctx.applyConstraints(1e-6)
    ctx.setVelocitiesToTemperature(TEMP, int(velocity))
    rg = u.MOLAR_GAS_CONSTANT_R.value_in_unit(ENERGY / u.kelvin)
    positions, cell, energies = [], [], []
    checkpoints, velocities = [], []
    for i in range(NVT + NPT + 1):
        if i:
            ctx.getIntegrator().step(STRIDE)
        state = ctx.getState(positions=True, velocities=True, energy=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        energies.append(energy_pair(state))
        if not np.isfinite(energies[-1]).all() or not np.all(np.diag(box) > 2 * CUTOFF):
            raise ValueError(f"Unstable path at observation {i}")
        positions.append(pos[:129].copy())
        cell.append(box)
        if i in (0, NVT, NVT + NPT):
            checkpoints.append(pos)
            velocities.append(
                state.getVelocities(asNumpy=True).value_in_unit(
                    u.nanometer / u.picosecond
                )
            )
        if i == NVT:
            del ctx
            ctx = pressure_context(system, noise, pressure)
            ctx.setState(state)
            copied = ctx.getState(positions=True, velocities=True)
            for attr in ("getPositions", "getVelocities", "getPeriodicBoxVectors"):
                before = getattr(state, attr)(asNumpy=True)
                after = getattr(copied, attr)(asNumpy=True)
                np.testing.assert_array_equal(
                    before.value_in_unit(before.unit), after.value_in_unit(before.unit)
                )
        if i % 5 == 0:
            print(
                index,
                i,
                "T (K)",
                round(2 * energies[-1][1] / (rg * dof), 2),
                "V (nm^3)",
                round(np.linalg.det(box), 3),
                flush=True,
            )
    del ctx
    backbone = angles(np.stack(positions), q)
    result = dict(
        index=index,
        seeds=seeds(index),
        dof=dof,
        steps=np.arange(len(cell)) * STRIDE,
        labels=cells(backbone[:, ::2]),
        cores=core(backbone[:, 4:14]),
    )
    put(result, "angles", backbone, "rad")
    put(result, "boxes", np.stack(cell), "nm")
    put(result, "energies", np.array(energies), "kJ/mol")
    put(result, "temperatures", 2 * np.array(energies)[:, 1] / (rg * dof), "K")
    put(result, "positions", np.stack(checkpoints), "nm")
    put(result, "velocities", np.stack(velocities), "nm/ps")
    put(result, "dt", np.array(DT.value_in_unit(u.picosecond)), "ps")
    with (output / f"path{index}.npz").open("xb") as stream:
        np.savez_compressed(stream, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--path", choices=range(4), type=int)
    mode.add_argument("--verify-states", type=Path, metavar="ARCHIVE")
    parser.add_argument("--checkpoint-ps", type=int, choices=(10, 100, 200))
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    with TemporaryDirectory() as folder:
        if options.verify_states is not None:
            if options.output is not None:
                parser.error("--verify-states does not write output")
            verify_states(
                Path(folder), options.verify_states, options.checkpoint_ps or 10
            )
        else:
            if options.checkpoint_ps is not None:
                parser.error("--checkpoint-ps requires --verify-states")
            if options.output is None:
                parser.error("--path requires --output")
            options.output.mkdir(exist_ok=True)
            simulate(Path(folder), options.path, options.output)
