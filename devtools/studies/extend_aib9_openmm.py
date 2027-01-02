"""Extend the four saved Aib9 states on one OpenMM OpenCL device in sequence."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import molsysmt as msm
import numpy as np
import openmm as mm
from openmm import unit as u

from ._quantities import put
from .check_aib9 import N_ATOMS, angles, cells, core
from .check_aib9_openmm import (
    CUTOFF,
    DATA,
    DT,
    ENERGY,
    STRIDE,
    build,
    energy_pair,
    inputs,
    load_state,
    pressure_context,
    saved_states,
    thermostat,
)

PARENT = "725b4f27d8d02d5cc2e255b7e5ce0c4c9c7dae2fc514393ef25d01b4ad9d28da"
ROWS = 1000
STATES = (0, 500, 1000)
SPEED = u.nanometer / u.picosecond
FORCE = ENERGY / u.nanometer


def transfer(system, device, source, i, result, seed, *, from_opencl=False):
    """Check the physical state before taking any steps on the new platform."""
    x, v, boxes, saved = source
    noise, pressure = seed + 10 * i, seed + 10 * i + 1
    cpu = pressure_context(system, noise, pressure)
    state = load_state(cpu, x[i], v[i], boxes[i], forces=True)
    nb = system.getForce(0)
    pme = nb.getPMEParametersInContext(cpu)
    cpu_energy = energy_pair(state)
    np.testing.assert_allclose(
        cpu_energy[0], saved[i, 0], rtol=0, atol=0.1 if from_opencl else 0.01
    )
    np.testing.assert_allclose(cpu_energy[1], saved[i, 1], rtol=0, atol=0.01)
    cpu_force = state.getForces(asNumpy=True).value_in_unit(FORCE)
    del cpu

    platform = mm.Platform.getPlatformByName("OpenCL")
    ctx = mm.Context(
        system,
        thermostat(noise),
        platform,
        {"DeviceIndex": str(device), "Precision": "mixed", "UseCpuPme": "false"},
    )
    ctx.setState(state)
    initial = ctx.getState(positions=True, velocities=True, energy=True, forces=True)
    np.testing.assert_allclose(
        nb.getPMEParametersInContext(ctx), pme, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        initial.getPositions(asNumpy=True).value_in_unit(u.nanometer),
        x[i],
        atol=2e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        initial.getVelocities(asNumpy=True).value_in_unit(SPEED),
        v[i],
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_array_equal(
        initial.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer), boxes[i]
    )
    gpu_energy = energy_pair(initial)
    gpu_force = initial.getForces(asNumpy=True).value_in_unit(FORCE)
    relative = np.linalg.norm(gpu_force - cpu_force) / np.linalg.norm(cpu_force)
    if (
        not relative < 3e-5
        or abs(gpu_energy[0] - cpu_energy[0]) > 0.1
        or abs(gpu_energy[1] - cpu_energy[1]) > 0.01
    ):
        raise ValueError(
            f"Failed transfer on path {i}: {cpu_energy}, {gpu_energy}, {relative}"
        )
    print(
        i,
        "energy differences (kJ/mol)",
        np.subtract(gpu_energy, cpu_energy),
        "relative RMS force difference",
        relative,
        flush=True,
    )
    result.update(
        seeds=[noise, pressure],
        platform=platform.getName(),
        device=platform.getPropertyValue(ctx, "DeviceName"),
        precision=platform.getPropertyValue(ctx, "Precision"),
        mesh=np.array(pme[1:], dtype=int),
    )
    put(result, "alpha", np.array(pme[0]), "1/nm")
    put(result, "launch_forces", np.stack([cpu_force, gpu_force]), "kJ/mol/nm")
    put(result, "launch_energies", np.array([cpu_energy, gpu_energy]), "kJ/mol")
    return ctx


def extend(work, device, source, initial_boxes, quartets, i, seed):
    # Set up the automatic mesh with the same default box as the CPU pilot.
    system = build(work, initial_boxes[i // 2])
    result = dict(
        index=i,
        version=mm.__version__,
        parent_sha256=PARENT,
        checkpoint_rows=STATES,
        steps=np.arange(ROWS + 1) * STRIDE,
    )
    ctx = transfer(system, device, source, i, result, seed)
    dof = msm.molecular_mechanics.get_degrees_of_freedom(
        ctx, definition="kinetic_temperature"
    )
    if dof != 3 * N_ATOMS - system.getNumConstraints() - 3:
        raise ValueError("Unexpected kinetic degrees of freedom")
    rg = u.MOLAR_GAS_CONSTANT_R.value_in_unit(ENERGY / u.kelvin)
    peptide = np.empty((ROWS + 1, 129, 3))
    boxes = np.empty((ROWS + 1, 3, 3))
    energies = np.empty((ROWS + 1, 2))
    x, v = [], []
    for row in range(ROWS + 1):
        if row:
            ctx.getIntegrator().step(STRIDE)
        state = ctx.getState(positions=True, velocities=row in STATES, energy=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        peptide[row] = pos[:129]
        boxes[row] = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(
            u.nanometer
        )
        energies[row] = energy_pair(state)
        if (
            not np.isfinite(energies[row]).all()
            or not np.isfinite(pos).all()
            or not (np.diag(boxes[row]) > 2 * CUTOFF).all()
        ):
            raise ValueError(f"Invalid sample on path {i} at observation {row}")
        if row in STATES:
            x.append(pos)
            v.append(state.getVelocities(asNumpy=True).value_in_unit(SPEED))
        if row % 100 == 0:
            print(
                i,
                row,
                "V (nm^3)",
                round(np.linalg.det(boxes[row]), 3),
                "T (K)",
                round(2 * energies[row, 1] / (rg * dof), 2),
                flush=True,
            )
    del ctx
    torsions = angles(peptide, quartets)
    result.update(
        dof=dof, labels=cells(torsions[:, ::2]), cores=core(torsions[:, 4:14])
    )
    put(result, "dt", np.array(DT.value_in_unit(u.picosecond)), "ps")
    put(result, "positions", np.stack(x), "nm")
    put(result, "velocities", np.stack(v), "nm/ps")
    put(result, "angles", torsions, "rad")
    put(result, "boxes", boxes, "nm")
    put(result, "energies", energies, "kJ/mol")
    put(result, "temperatures", 2 * energies[:, 1] / (rg * dof), "K")
    return result


def run(archive, output, device, indices, *, replicate=False):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PARENT:
        raise ValueError("Use the archived 10 ps pilot states")
    source = saved_states(archive, 10)
    output.mkdir(exist_ok=True)
    if any((output / f"path{i}.npz").exists() for i in indices):
        raise FileExistsError(
            "Preserve the completed paths and select only missing indices"
        )
    with TemporaryDirectory() as folder:
        work = Path(folder)
        _, initial_boxes, quartets = inputs(work)
        for i in indices:
            result = extend(
                work,
                device,
                source,
                initial_boxes,
                quartets,
                i,
                960001 if replicate else 950001,
            )
            with (output / f"path{i}.npz").open("xb") as stream:
                np.savez_compressed(stream, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True, help="OpenCL device index")
    parser.add_argument(
        "--path", type=int, choices=range(4), help="Only generate one path"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replicate",
        action="store_true",
        help="Use the second set of stochastic streams",
    )
    args = parser.parse_args()
    run(
        DATA / "relaxation.npz",
        args.output,
        args.device,
        range(4) if args.path is None else [args.path],
        replicate=args.replicate,
    )
