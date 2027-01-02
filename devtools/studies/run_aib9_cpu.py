"""Short CPU rehearsal of the Aib9 branch workflow with distinct seeds."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import openmm as mm
from openmm import unit as u

from ._quantities import put, read_values
from .check_aib9 import angles, cells, core
from .check_aib9_openmm import build, energy_pair, inputs, load_state, pressure_context
from .run_aib9_branches import ARMS, ROOT, plans, report
from .run_aib9_reference import GAS_CONSTANT, PARENT
from .summarize_aib9_reference import DOF, NAMES, STRIDE, parent_states

WIDTH = 50
SAVED = np.arange(5, WIDTH + 1, 5)
BASE = ROOT + 100000


def state_arrays(state):
    return (
        state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
        state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond),
        state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer),
    )


def walk(ctx, q):
    steps = ctx.getStepCount()
    states = {}
    peptide, temperatures, volumes = [], [], []
    start = perf_counter()
    for j in range(WIDTH + 1):
        if j:
            ctx.getIntegrator().step(STRIDE)
        state = ctx.getState(positions=True, velocities=j % 5 == 0, energy=True)
        if state.getStepCount() != steps + j * STRIDE:
            raise ValueError("Unexpected step")
        x = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        if (
            not np.isfinite(x).all()
            or not np.isfinite(energy_pair(state)).all()
            or np.linalg.det(box) <= 0
        ):
            raise ValueError("Invalid state")
        peptide.append(x[:129])
        temperatures.append(2 * energy_pair(state)[1] / (DOF * GAS_CONSTANT))
        volumes.append(np.linalg.det(box))
        if j % 5 == 0:
            states[j] = state_arrays(state)
    elapsed = perf_counter() - start
    torsions = angles(np.array(peptide), q)
    return dict(
        labels=cells(torsions[:, ::2]),
        cores=core(torsions[:, 4:14]),
        temperatures=temperatures,
        volumes=volumes,
        elapsed=elapsed,
    ), states


def run_one(i, folder):
    source = parent_states()
    if source["parent_sha256"] != PARENT:
        raise ValueError("Changed parent archive")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        _, boxes, q = inputs(work)

        def launch(seed, state):
            system = build(work, boxes[i // 2])
            if 3 * system.getNumParticles() - system.getNumConstraints() - 3 != DOF:
                raise ValueError("Wrong system size")
            ctx = pressure_context(system, seed, seed + 1)
            first = load_state(ctx, *state)
            return ctx, first

        seed = BASE + 10 * i
        ctx, initial = launch(
            seed, tuple(source[k][i] for k in ("positions", "velocities", "boxes"))
        )
        np.testing.assert_allclose(
            energy_pair(initial), source["energies"][i], atol=0.1, rtol=0
        )
        pilot, states = walk(ctx, q)
        print(NAMES[i], "pilot seconds", pilot["elapsed"], flush=True)
        digest = hashlib.sha256()
        for state in states.values():
            for field in state:
                digest.update(field.tobytes())
        digest.update(pilot["labels"].tobytes())
        binding = digest.hexdigest()
        decisions = list(plans(i, pilot["labels"], binding, short=True))
        for arm, plan in zip(ARMS[1:], decisions, strict=True):
            plan.save(folder / f"{NAMES[i]}-{arm}.json")
        extension, _ = walk(ctx, q)
        del ctx
        rows, frames, seeds = [pilot, extension], [WIDTH], [seed]
        for plan in decisions:
            frame = int(plan.replay().source_indices[0, 1])
            noise = plan.child_seeds[0]
            ctx, _ = launch(noise, states[frame])
            child, _ = walk(ctx, q)
            del ctx
            for key in ("labels", "cores"):
                assert child[key][0] == pilot[key][frame]
            frames.append(frame)
            seeds.append(noise)
            rows.append(child)
        data = dict(
            frames=frames,
            seeds=np.column_stack((seeds, np.array(seeds) + 1)),
            pilot_sha256=binding,
        )
        for field in ("labels", "cores"):
            data[field] = np.stack([r[field] for r in rows])
        for field, unit in (
            ("temperatures", "K"),
            ("volumes", "nm**3"),
            ("elapsed", "s"),
        ):
            put(data, field, np.array([r[field] for r in rows]), unit)
        with (folder / f"{NAMES[i]}.npz").open("xb") as stream:
            np.savez_compressed(stream, **data)
        for arm, plan in zip(ARMS[1:], decisions, strict=True):
            receipt = plan.with_attempt(
                0,
                completed_steps=plan.steps_per_child,
                output_file=folder / f"{NAMES[i]}.npz",
            )
            receipt.save(folder / f"{NAMES[i]}-{arm}-complete.json")
        print(NAMES[i], "complete", flush=True)


def pack(folder, output):
    from landscapemt import sampling

    parts = []
    for i, name in enumerate(NAMES):
        with np.load(folder / f"{name}.npz", allow_pickle=False) as part:
            parts.append(dict(part))
        expected = plans(
            i, parts[-1]["labels"][0], parts[-1]["pilot_sha256"].item(), short=True
        )
        for arm, plan in zip(ARMS[1:], expected, strict=True):
            saved = sampling.load_adaptive_round(folder / f"{name}-{arm}-complete.json")
            if saved != plan.with_attempt(
                0,
                completed_steps=plan.steps_per_child,
                output_file=folder / f"{name}.npz",
            ):
                raise ValueError("Changed short run")
    data = dict(
        names=NAMES,
        arms=ARMS,
        eligible=SAVED,
        step_stride=STRIDE,
        openmm=mm.__version__,
    )
    for key in ("frames", "seeds", "pilot_sha256", "labels", "cores"):
        data[key] = np.stack([p[key] for p in parts])
    for key, unit in (("temperatures", "K"), ("volumes", "nm**3"), ("elapsed", "s")):
        put(data, key, np.stack([read_values(p, key, unit) for p in parts]), unit)
    put(data, "dt", np.array(0.2), "ps")
    with output.open("xb") as stream:
        np.savez_compressed(stream, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.runs:
        if args.archive.exists():
            raise FileExistsError(args.archive)
        args.runs.mkdir(parents=True, exist_ok=args.resume)
        for i, name in enumerate(NAMES):
            if not (args.resume and (args.runs / f"{name}.npz").exists()):
                run_one(i, args.runs)
        pack(args.runs, args.archive)
    report(args.archive, short=True)
