"""Collect conventional Aib9 controls from the four 100 ps replication states.

Use a private local output directory. Reload only your own OpenMM checkpoints,
on the same software and hardware. Run one worker per assigned device.
"""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import molsysmt as msm
import numpy as np
import openmm as mm
from openmm import unit as u

from ._quantities import put, read_values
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
    saved_states,
)
from .extend_aib9_openmm import SPEED, transfer
from .summarize_aib9_reference import LIMIT, verified_prefix

PARENT = "67c3b99aaeecd32d59e23bf0df78f713dd89d422a5da3be9df0c158d33bb038a"
ROWS = 500
CHUNKS = 100
SAVE = 50
SEED = 990001
GAS_CONSTANT = u.MOLAR_GAS_CONSTANT_R.value_in_unit(ENERGY / u.kelvin)


def commit(folder, number, arrays):
    """Publish data and checkpoint together without replacing any completed file."""
    target = folder / f"block{number:03d}.npz"
    with NamedTemporaryFile(dir=folder) as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, target)


def restore(ctx, paths, identity):
    """Reject missing blocks, a wrong path or a state inconsistent with its data."""
    for number, path in enumerate(paths):
        if path.name != f"block{number:03d}.npz":
            raise ValueError("Nonconsecutive blocks")
        with np.load(path, allow_pickle=False) as data:
            for key, value in identity.items():
                np.testing.assert_array_equal(data[key], value)
            np.testing.assert_array_equal(
                data["steps"], (number * ROWS + np.arange(ROWS + 1)) * STRIDE
            )
    with np.load(paths[-1], allow_pickle=False) as data:
        raw = data["checkpoint"].tobytes()
        if hashlib.sha256(raw).hexdigest() != data["checkpoint_sha256"].item():
            raise ValueError("Checkpoint digest mismatch")
        ctx.loadCheckpoint(raw)
        if ctx.getStepCount() != len(paths) * ROWS * STRIDE:
            raise ValueError("Checkpoint step mismatch")
        state = ctx.getState(positions=True, velocities=True)
        np.testing.assert_allclose(
            state.getTime().value_in_unit(u.picosecond),
            ctx.getStepCount() * DT.value_in_unit(u.picosecond),
            rtol=0,
            atol=2e-5,
        )
        for key, getter, unit, symbol in (
            ("positions", state.getPositions, u.nanometer, "nm"),
            ("velocities", state.getVelocities, SPEED, "nm/ps"),
            ("boxes", state.getPeriodicBoxVectors, u.nanometer, "nm"),
        ):
            actual = getter(asNumpy=True).value_in_unit(unit)
            np.testing.assert_allclose(
                actual, read_values(data, key, symbol)[-1], rtol=0, atol=1e-9
            )


def sample(ctx, number, quartets, identity, restored):
    """Overlapping boundaries allow continuity checks without duplicating time."""
    peptide = np.empty((ROWS + 1, 129, 3))
    boxes = np.empty((ROWS + 1, 3, 3))
    energies = np.empty((ROWS + 1, 2))
    xyz, vel = [], []
    steps = (number * ROWS + np.arange(ROWS + 1)) * STRIDE
    start = perf_counter()
    for row in range(ROWS + 1):
        if row:
            ctx.getIntegrator().step(STRIDE)
        full = row % SAVE == 0
        state = ctx.getState(positions=True, velocities=full, energy=True)
        if state.getStepCount() != steps[row]:
            raise ValueError("Engine and planned step differ")
        x = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        boxes[row] = box
        peptide[row] = x[:129]
        energies[row] = energy_pair(state)
        if (
            not np.isfinite(energies[row]).all()
            or not (np.diag(box) > 2 * CUTOFF).all()
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid state at step {steps[row]}")
        if full:
            xyz.append(x)
            vel.append(state.getVelocities(asNumpy=True).value_in_unit(SPEED))
    elapsed = perf_counter() - start
    if not np.isfinite(vel).all():
        raise ValueError("Nonfinite velocity")
    torsions = angles(peptide, quartets)
    raw = ctx.createCheckpoint()
    result = dict(
        identity,
        block=number,
        steps=steps,
        full_rows=np.arange(0, ROWS + 1, SAVE),
        restored=restored,
        labels=cells(torsions[:, ::2]),
        cores=core(torsions[:, 4:14]),
        checkpoint=np.frombuffer(raw, dtype=np.uint8),
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
    )
    for name, values, unit in [
        ("dt", np.array(DT.value_in_unit(u.picosecond)), "ps"),
        ("elapsed", np.array(elapsed), "s"),
        ("positions", np.stack(xyz), "nm"),
        ("velocities", np.stack(vel), "nm/ps"),
        ("angles", torsions, "rad"),
        ("boxes", boxes, "nm"),
        ("energies", energies, "kJ/mol"),
        ("temperatures", 2 * energies[:, 1] / (identity["dof"] * GAS_CONSTANT), "K"),
    ]:
        put(result, name, values, unit)
    return result, elapsed


def run(
    work, output, i, device, stop, *, resume=False, prefix=None, seed=SEED, parent=None
):
    archive = DATA / "replication.npz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PARENT:
        raise ValueError("Use the deposited replication archive")
    if prefix is None:
        if not 1 <= stop <= CHUNKS:
            raise ValueError("Use a verified 10 ns prefix to extend to 50 ns")
        original = []
    else:
        if (
            not resume
            or not CHUNKS < stop <= LIMIT
            or prefix.resolve() == output.resolve()
            or parent is not None
            or seed != SEED
        ):
            raise ValueError("Resume the reference in a fresh directory past block 100")
        original = verified_prefix(prefix, i)
    folder = output / f"path{i}"
    folder.mkdir(exist_ok=True, parents=True)
    paths = original + sorted(folder.glob("block*.npz"))
    if paths and not resume:
        raise FileExistsError(
            "Existing blocks. Use --resume only for trusted local checkpoints."
        )
    if len(paths) >= stop:
        raise ValueError("The requested target has already been reached")
    _, boxes, q = inputs(work)
    if parent is None:
        source = saved_states(archive, 100)
        digest = PARENT
    else:
        source = tuple(
            parent[k] for k in ("positions", "velocities", "boxes", "energies")
        )
        digest = parent["parent_sha256"]
    system = build(work, boxes[i // 2])
    launch = {}
    ctx = transfer(system, device, source, i, launch, seed, from_opencl=True)
    dof = msm.molecular_mechanics.get_degrees_of_freedom(
        ctx, definition="kinetic_temperature"
    )
    if dof != 3 * N_ATOMS - system.getNumConstraints() - 3:
        raise ValueError("Unexpected kinetic degrees of freedom")
    identity = dict(
        index=i,
        version=mm.__version__,
        parent_sha256=digest,
        dof=dof,
        **{
            k: launch.pop(k)
            for k in ("seeds", "platform", "device", "precision", "mesh")
        },
    )
    if paths:
        restore(ctx, paths, identity)
    for number in range(len(paths), stop):
        start = perf_counter()
        data, elapsed = sample(
            ctx, number, q, identity, bool(paths) and number == len(paths)
        )
        if number == 0:
            data.update(launch)
        commit(folder, number, data)
        print(
            f"path {i} block {number + 1}/{stop} step {ctx.getStepCount()} sample_s {elapsed:.6f} total_s {perf_counter() - start:.6f}",
            flush=True,
        )
    del ctx


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--path", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefix", type=Path, help="Verified 10 ns directory for --resume"
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        default=CHUNKS,
        help="Target total number of 100 ps blocks",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Load last trusted local checkpoint"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        run(
            Path(tmp),
            args.output,
            args.path,
            args.device,
            args.stop_after,
            resume=args.resume,
            prefix=args.prefix,
        )
