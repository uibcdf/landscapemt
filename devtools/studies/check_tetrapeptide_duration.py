"""Calibrate sustained departures from both minimized tetrapeptide structures.

Use fresh velocity and noise seeds per path. Save angles at the pilot stride,
including time zero. Each path is uninterrupted and has its own run ID.
The two start IDs refer to minimized structures in the parent pilot.
"""

import argparse
import csv
import json
from pathlib import Path

import mdtraj as md
import molsysmt as msm
import numpy as np
import openmm as mm
import pyunitwizard as puw
from molsysmt.native import Structures
from openmm import app, unit

import landscapemt as lmt

DATA = (
    Path(__file__).resolve().parents[2]
    / "docs/content/benchlab/molecular/alanine_tetrapeptide"
)
ROOTS = (0, 22)
LABELS = (0, 2)
REPLICAS = 8
LENGTH = 2000
STRIDE = 500
STEP = 2 * unit.femtoseconds
TEMPERATURE = 400 * unit.kelvin


def model():
    peptide = msm.build.build_peptide("ACEALAALAALANME")
    top = msm.convert(peptide, to_form="openmm.Topology")
    with np.load(DATA / "paths.npz", allow_pickle=False) as data:
        order = [f"{a.residue.index}:{a.residue.name}:{a.name}" for a in top.atoms()]
        np.testing.assert_array_equal(order, data["atom_order"])
        record = puw.QuantityRecord.from_array(
            data["positions"], metadata=json.loads(data["positions_metadata"].item())
        )
        xyz = puw.get_value(
            record.to_quantity(field="positions", unit="nm"), to_unit="nm"
        )
        roots = [xyz[data["run"] == i] for i in ROOTS]
    system = app.ForceField("amber14/protein.ff14SB.xml").createSystem(
        top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds, removeCMMotion=True
    )
    assert (system.getNumParticles(), system.getNumConstraints()) == (42, 22)
    return peptide, md.Topology.from_openmm(top), system, roots


def simulate(system, xyz, duration_ps, velocity_seed, noise_seed, *, checkpoint=None):
    integrator = mm.LangevinMiddleIntegrator(TEMPERATURE, 1 / unit.picosecond, STEP)
    integrator.setRandomNumberSeed(noise_seed)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(xyz * unit.nanometer)
    context.setVelocitiesToTemperature(TEMPERATURE, velocity_seed)
    assert (STRIDE * STEP).value_in_unit(unit.picosecond) == 1
    frames = np.empty((duration_ps + 1, *xyz.shape))
    for k in range(duration_ps + 1):
        if k:
            integrator.step(STRIDE)
        state = context.getState(positions=True)
        frames[k] = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    np.testing.assert_array_equal(frames[0], xyz)
    assert np.isfinite(frames).all()
    if checkpoint is not None:
        checkpoint.write_bytes(context.createCheckpoint())
    return frames


def measure_backbone(peptide, topology, frames):
    """Check both sets of selection torsions against MDTraj in topology order."""
    positions = Structures(coordinates=puw.quantity(frames, "nm"))
    trajectory = msm.convert([peptide.topology, peptide.chemical_states, positions])
    chirality = msm.structure.get_alpha_carbon_chirality(
        trajectory, group_indices=[1, 2, 3]
    )
    assert np.all(chirality["status"] == "l_like")
    angles = lmt.equilibrium.extract_backbone_dihedrals(trajectory)
    degrees = puw.get_value(angles.angles, to_unit="degree")
    reference = md.Trajectory(frames, topology)
    phi_atoms, phi = md.compute_phi(reference, periodic=False)
    psi_atoms, psi = md.compute_psi(reference, periodic=False)
    np.testing.assert_array_equal(
        np.stack([phi_atoms, psi_atoms], axis=1), angles.metadata["dihedral_quartets"]
    )
    other = np.rad2deg(np.stack([phi, psi], axis=-1))
    errors = np.max(np.abs((degrees - other + 180) % 360 - 180), axis=(0, 1))
    assert np.all(errors < 0.002)
    return degrees, errors


def measure(peptide, topology, frames):
    degrees, errors = measure_backbone(peptide, topology, frames)
    return degrees[:, :, 0], errors[0]


def seeds(start, replica):
    velocity = 81001 + 1000 * start + 2 * replica
    return velocity, velocity + 1


def first_exit(phi, dwell):
    labels = (phi > 0) @ [4, 2, 1]
    discovery = lmt.diagnostics.basin_discovery(
        labels[None], n_basins=8, min_dwell=dwell, initially_visited=[int(labels[0])]
    )
    hits = discovery.first_confirmation
    return int(hits[hits > 0].min()) if np.any(hits > 0) else -1


def generate(start, output):
    """Save each completed path independently so an interruption remains visible."""
    peptide, topology, system, roots = model()
    output.mkdir()
    for replica in range(REPLICAS):
        velocity, noise = seeds(start, replica)
        xyz = simulate(
            system,
            roots[start][0],
            LENGTH,
            velocity,
            noise,
            checkpoint=output / f"{replica}.chk",
        )
        degrees, error = measure(peptide, topology, xyz)
        assert (degrees[0] > 0) @ [4, 2, 1] == LABELS[start]
        record = puw.QuantityRecord.from_quantity(
            puw.quantity(degrees, "degree"), field="phi"
        )
        np.savez_compressed(
            output / f"{replica}.npz",
            start=start,
            replica=replica,
            velocity_seed=velocity,
            noise_seed=noise,
            phi=record.values,
            phi_metadata=json.dumps(record.to_metadata()),
        )
        print(
            start,
            replica,
            "confirmation frames",
            [first_exit(degrees, d) for d in (1, 3, 10, 50)],
            "error in degrees",
            error,
            flush=True,
        )


def assemble(folders, output):
    """Verify both sets and write the downloadable calibration data."""
    angles = np.empty((len(ROOTS), REPLICAS, LENGTH + 1, 3))
    rows = []
    for start, folder in enumerate(folders):
        for i in range(REPLICAS):
            velocity, noise = seeds(start, i)
            with np.load(folder / f"{i}.npz", allow_pickle=False) as path:
                assert int(path["start"]) == start and int(path["replica"]) == i
                assert (int(path["velocity_seed"]), int(path["noise_seed"])) == (
                    velocity,
                    noise,
                )
                record = puw.QuantityRecord.from_array(
                    path["phi"], metadata=json.loads(path["phi_metadata"].item())
                )
                values = puw.get_value(
                    record.to_quantity(field="phi", unit="degree"), to_unit="degree"
                )
                assert values.shape == angles.shape[2:] and np.all(
                    np.abs(values) <= 180
                )
                angles[start, i] = values
        labels = (angles[start] > 0) @ [4, 2, 1]
        assert np.all(labels[:, 0] == LABELS[start])
        reports = {
            dwell: lmt.diagnostics.discovery_probability(
                labels, n_basins=8, initially_visited=[LABELS[start]], min_dwell=dwell
            )
            for dwell in (1, 3, 10, 50)
        }
        for i in range(REPLICAS):
            velocity, noise = seeds(start, i)
            rows.append(
                dict(
                    start=start,
                    root_run=ROOTS[start],
                    replica=i,
                    velocity_seed=velocity,
                    noise_seed=noise,
                    last_frame=LENGTH,
                    first_basin_3=reports[3].first_basin[i],
                    **{
                        f"frame_{d}": r.first_confirmation[i]
                        for d, r in reports.items()
                    },
                )
            )
        print(
            "start",
            start,
            "hits per horizon",
            reports[3].n_confirmed[[250, 500, 1000, 2000]],
        )
    arrays = {}
    for field, quantity in (
        ("phi", puw.quantity(angles, "degree")),
        (
            "elapsed",
            puw.quantity(
                np.arange(LENGTH + 1) * (STRIDE * STEP).value_in_unit(unit.picosecond),
                "ps",
            ),
        ),
    ):
        record = puw.QuantityRecord.from_quantity(quantity, field=field)
        arrays[field] = record.values
        arrays[field + "_metadata"] = json.dumps(record.to_metadata())
    output.mkdir()
    np.savez_compressed(output / "duration.npz", **arrays)
    with (output / "duration.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", type=int, choices=(0, 1))
    action.add_argument("--assemble", type=Path, nargs=2, metavar=("START0", "START1"))
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    if args.start is not None:
        generate(args.start, args.output)
    else:
        assemble(args.assemble, args.output)
