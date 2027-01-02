"""Short physical controls for the frozen CLN025 hairpin criteria."""

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from landscapemt import kinetics

from ._quantities import put, read_values
from .check_cln025 import CRYSTAL, DIGEST, SEQUENCE, assignments, read

DATA = Path(__file__).resolve().parents[2] / "docs/content/benchlab/molecular"
STARTS = ("2RVD-11", "2RVD-17", "5AWL", "2RVD-11-rotated")
STEPS = 2500
STRIDE = 50


def prepare(source, index, *, crystal=False, rotate=False):
    from openmm import app
    from openmm import unit as u
    from scipy.spatial.transform import Rotation

    if hashlib.sha256(source.read_bytes()).hexdigest() != (
        CRYSTAL if crystal else DIGEST
    ):
        raise ValueError("Changed source structure")
    pdb = app.PDBFile(str(source))
    model = app.Modeller(pdb.topology, pdb.getPositions(frame=index))
    model.delete(
        [
            a
            for a in model.topology.atoms()
            if a.element == app.element.hydrogen or a.residue.name == "HOH"
        ]
    )
    residues = list(model.topology.residues())
    assert [r.name for r in residues] == SEQUENCE
    xyz = np.array(model.positions.value_in_unit(u.nanometer))
    ca = [a.index for a in model.topology.atoms() if a.name == "CA"]
    ref = read(DATA / ("5awl.npz" if crystal else "cln025.npz"), crystal=crystal)
    np.testing.assert_allclose(xyz[ca], ref[index], atol=1e-6)
    if not crystal:
        # Complete the terminal carboxylate along the third planar bond.
        atoms = {a.name: a for a in residues[-1].atoms()}
        carbon = atoms["C"]
        v = xyz[[atoms["CA"].index, atoms["O"].index]] - xyz[carbon.index]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        direction = -v.sum(axis=0)
        terminal = xyz[carbon.index] + 0.125 * direction / np.linalg.norm(direction)
        oxygen = model.topology.addAtom("OXT", app.element.oxygen, residues[-1])
        model.topology.addBond(carbon, oxygen)
        xyz = np.vstack((xyz, terminal))
    if rotate:
        # Displace the distal strand by changing the glycine backbone torsion.
        gly = {a.name: a.index for a in residues[6].atoms()}
        origin = xyz[gly["CA"]]
        axis = origin - xyz[gly["N"]]
        turn = Rotation.from_rotvec(np.deg2rad(120) * axis / np.linalg.norm(axis))
        downstream = [
            a.index
            for a in model.topology.atoms()
            if a.residue.index > 6 or a.index in (gly["C"], gly["O"])
        ]
        xyz[downstream] = turn.apply(xyz[downstream] - origin) + origin
    model.positions = xyz * u.nanometer
    return model


def simulate(nmr, crystal, output):
    import openmm as mm
    from openmm import app
    from openmm import unit as u

    field = app.ForceField("amber14/protein.ff14SB.xml", "implicit/obc2.xml")
    platform = mm.Platform.getPlatformByName("Reference")
    traces = []
    energies = []
    for i, (source, index) in enumerate(
        [(nmr, 10), (nmr, 16), (crystal, 0), (nmr, 10)]
    ):
        model = prepare(source, index, crystal=i == 2, rotate=i == 3)
        seed = 1150000 + 10 * i
        random.seed(seed)
        model.addHydrogens(field, pH=7.0, platform=platform)
        ca = [a.index for a in model.topology.atoms() if a.name == "CA"]
        system = field.createSystem(
            model.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds
        )
        method = mm.LangevinMiddleIntegrator(
            300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds
        )
        method.setRandomNumberSeed(seed + 1)
        ctx = mm.Context(system, method, platform)
        ctx.setPositions(model.positions)
        mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=500)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, seed + 2)
        path, energy = [], []
        for step in range(0, STEPS + 1, STRIDE):
            if step:
                method.step(STRIDE)
            state = ctx.getState(positions=True, energy=True)
            assert state.getStepCount() == step
            path.append(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)[ca])
            energy.append(
                state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            )
        del ctx, method
        if not np.isfinite(path).all() or not np.isfinite(energy).all():
            raise ValueError("Nonfinite path")
        traces.append(path)
        energies.append(energy)
        print("Completed", STARTS[i], flush=True)
    data = dict(
        starts=STARTS,
        steps=np.arange(0, STEPS + 1, STRIDE),
        openmm=mm.__version__,
        seeds=np.arange(1150000, 1150040, 10),
        source_sha256=[DIGEST, CRYSTAL],
    )
    put(data, "coordinates", np.array(traces), "nm")
    put(data, "potential", np.array(energies), "kJ/mol")
    put(data, "dt", np.array(2.0), "fs")
    put(data, "temperature", np.array(300.0), "K")
    with output.open("xb") as stream:
        np.savez_compressed(stream, **data)


def analyze(path):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["starts"], STARTS)
        np.testing.assert_array_equal(data["steps"], np.arange(0, STEPS + 1, STRIDE))
        xyz = read_values(data, "coordinates", "nm")
        energy = read_values(data, "potential", "kJ/mol")
        assert xyz.shape == (4, 51, 10, 3) and energy.shape == (4, 51)
    result = assignments(xyz.reshape(-1, 10, 3), read(DATA / "cln025.npz")[:10])
    labels = result.labels.reshape(4, -1)
    paths = [
        kinetics.StateTrajectory(i, row, np.arange(len(row)))
        for i, row in enumerate(labels)
    ]
    events = kinetics.extract_passages(
        paths, endpoints=(0, 1), dt="0.1 ps", min_dwell=11
    )
    for i, row in enumerate(labels):
        print(
            STARTS[i],
            np.bincount(row, minlength=4),
            "first last",
            row[0],
            row[-1],
            "changes",
            np.count_nonzero(np.diff(row)),
            "templates",
            np.unique(result.template_indices.reshape(4, -1)[i]) + 1,
            "RMSD nm",
            np.round(
                puw.get_value(result.rmsd, to_unit="nm").reshape(4, -1)[i, [0, -1]], 4
            ),
        )
    print("Passages", events.passages)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--nmr", type=Path)
    parser.add_argument("--crystal", type=Path)
    args = parser.parse_args()
    if args.nmr or args.crystal:
        if not (args.nmr and args.crystal):
            parser.error("Supply both source files")
        simulate(args.nmr, args.crystal, args.archive)
    analyze(args.archive)
