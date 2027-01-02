"""Check signed φ and ψ on the first 32 saved frames of each BenchLab alanine run."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mdtraj as md
import molsysmt as msm
import numpy as np
import openmm as mm
import pyunitwizard as puw
from openmm import app, unit

import landscapemt as lmt


def trajectory(folder, seed):
    """Use the matched_reference.ipynb protocol and its DCD precision."""
    source = msm.systems["alanine dipeptide"]["alanine_dipeptide.h5msm"]
    topology = msm.convert(source, to_form="openmm.Topology")
    xyz = puw.get_value(msm.get(source, coordinates=True), to_unit="nm")[0]
    system = app.ForceField("amber14/protein.ff14SB.xml").createSystem(
        topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        removeCMMotion=True,
    )
    integrator = mm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtoseconds
    )
    integrator.setRandomNumberSeed(seed)
    sim = app.Simulation(
        topology, system, integrator, mm.Platform.getPlatformByName("Reference")
    )
    sim.context.setPositions(xyz * unit.nanometer)
    sim.minimizeEnergy()
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, seed + 1)
    sim.step(10000)
    path = str(folder / "sample.dcd")
    sim.reporters.append(app.DCDReporter(path, 100))
    sim.step(3200)
    sim.reporters.clear()
    return md.load_dcd(path, top=md.Topology.from_openmm(topology))


def plumed_angles(executable, folder, xyz, quartets):
    # PLUMED uses one-based indices. Keep the same Cartesian rows and no PBC.
    actions = ["UNITS LENGTH=nm ENERGY=kj/mol TIME=ps"]
    for label, quartet in zip(("phi", "psi"), quartets, strict=True):
        mapping = ",".join(str(i + 1) for i in quartet)
        actions.append(f"{label}: TORSION ATOMS={mapping} NOPBC")
    actions.append("PRINT ARG=phi,psi STRIDE=1 FILE=angles FMT=%24.16e")
    (folder / "plumed.dat").write_text("\n".join(actions) + "\n")
    with (folder / "coords.xyz").open("w") as stream:
        for frame in xyz:
            print(len(frame), file=stream)
            print("0 0 0", file=stream)
            for row in frame:
                print("X", *row, file=stream)
    proc = subprocess.run(
        [executable, "driver", "--ixyz", "coords.xyz", "--length-units", "nm"],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-600:] + proc.stderr[-600:])
    rows = np.loadtxt(folder / "angles")
    np.testing.assert_array_equal(rows[:, 0], np.arange(len(xyz)))
    return rows[:, 1:]


def openmm_angles(xyz, quartets):
    # One group per angle with a known scale of 1 kJ/mol per radian.
    system = mm.System()
    for _ in range(xyz.shape[1]):
        system.addParticle(12 * unit.dalton)
    for i, quartet in enumerate(quartets):
        force = mm.CustomTorsionForce("scale*theta")
        force.addGlobalParameter("scale", 1.0)
        force.addTorsion(*quartet, [])
        force.setForceGroup(i)
        system.addForce(force)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    angles = np.empty((len(xyz), 2))
    for row, frame in enumerate(xyz):
        context.setPositions(frame * unit.nanometer)
        for group in range(2):
            state = context.getState(getEnergy=True, groups={group})
            angles[row, group] = state.getPotentialEnergy().value_in_unit(
                unit.kilojoule_per_mole
            )
    return angles


def check(executable, seed):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        traj = trajectory(folder, seed)
        pair = lmt.equilibrium.extract_backbone_dihedrals(traj, residue_index=0)
        np.testing.assert_array_equal(pair.structure_indices, np.arange(32))
        quartets = pair.metadata["dihedral_quartets"][0]
        coords = msm.get(traj, coordinates=True)
        xyz = np.asarray(puw.get_value(coords, to_unit="nm"), dtype=float)
        assert xyz.shape == (32, 22, 3)
        results = [
            lmt.bias.harmonic_restraint(
                coords,
                coordinate="dihedral",
                atom_indices=indices,
                center="179 degrees",
                stiffness="100 kJ/mol/radian**2",
            )
            for indices in quartets
        ]
        observed = np.column_stack(
            [puw.get_value(r.values, to_unit="rad") for r in results]
        )
        print("seed", seed, "ordered quartets", quartets)
        for label, angles in (
            ("MolSysMT", puw.get_value(pair.angles, to_unit="rad")),
            ("OpenMM", openmm_angles(xyz, quartets)),
            ("PLUMED driver", plumed_angles(executable, folder, xyz, quartets)),
        ):
            error = (observed - angles + np.pi) % (2 * np.pi) - np.pi
            print(label, "max |phi, psi| error (rad)", np.max(abs(error), axis=0))
            np.testing.assert_allclose(error, 0, atol=1e-5, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plumed", type=Path, required=True)
    args = parser.parse_args()
    for seed in (31, 73):
        check(args.plumed.resolve(strict=True), seed)
