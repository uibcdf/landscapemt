"""Two independent panels of short, unrestrained alanine dipeptide runs.

Protocol fixed before propagation. Compare coarse joint angle masses at
20, 50 and 100 ps after minimization and 20 ps relaxation. Require the
upper percentile bound on total variation below 0.1 for agreement.
The second panel provides an estimated reference. A subsequent check
uses 30-degree bins to assess sensitivity to the choice of partition.
"""

import argparse
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from landscapemt import diagnostics, equilibrium

from ._quantities import put, read_values


def collect(output, count=8):
    import mdtraj as md
    import molsysmt as msm
    import openmm as mm
    from openmm import app, unit

    molecule = msm.convert(msm.systems["alanine dipeptide"]["alanine_dipeptide.h5msm"])
    topology = msm.convert(molecule, to_form="openmm.Topology")
    angles = equilibrium.extract_backbone_dihedrals(molecule, residue_index=0)
    q = np.array(angles.metadata["dihedral_quartets"][0])
    forcefield = app.ForceField("amber14/protein.ff14SB.xml")
    system = forcefield.createSystem(
        topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds
    )
    poses = {}
    for psi in (-45, 135):
        initial = molecule
        for quartet, target in zip(q, [-75, psi], strict=True):
            initial = msm.structure.set_dihedral_angles(
                initial,
                dihedral_quartets=[quartet.tolist()],
                angles=puw.quantity(target, "degree"),
                pbc=False,
            )
        poses[psi] = puw.get_value(msm.get(initial, coordinates=True), to_unit="nm")[0]
    seeds = 720101 + np.arange(count) * 10
    starts = np.random.default_rng(725).choice([-45, 135], size=count)
    steps = np.arange(10100, 60001, 100)
    xyz = np.empty((count, len(steps), system.getNumParticles(), 3))
    for i, (seed, psi) in enumerate(zip(seeds, starts, strict=True)):
        integrator = mm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond
        )
        integrator.setRandomNumberSeed(int(seed))
        sim = app.Simulation(
            topology, system, integrator, mm.Platform.getPlatformByName("Reference")
        )
        sim.context.setPositions(poses[psi] * unit.nanometer)
        sim.minimizeEnergy()
        sim.context.setVelocitiesToTemperature(300 * unit.kelvin, int(seed + 1))
        sim.step(10000)
        for j, step in enumerate(steps):
            sim.step(100)
            assert sim.currentStep == step
            xyz[i, j] = (
                sim.context.getState(positions=True)
                .getPositions(asNumpy=True)
                .value_in_unit(unit.nanometer)
            )
        print("Run", i, "completed", sim.currentStep, flush=True)
        del sim, integrator
    flat = xyz.reshape(-1, xyz.shape[-2], 3)
    rad = puw.get_value(
        msm.structure.get_dihedral_angles(
            puw.quantity(flat, "nm"), dihedral_quartets=q.tolist(), pbc=False
        ),
        to_unit="rad",
    )
    independently = md.compute_dihedrals(
        md.Trajectory(flat, md.Topology.from_openmm(topology)), q, periodic=False
    )
    error = np.max(np.abs((rad - independently + np.pi) % (2 * np.pi) - np.pi))
    assert error < 1e-5
    data = dict(seeds=seeds, quartets=q, steps=steps, openmm_version=mm.__version__)
    for name, values, symbol in (
        ("coordinates", xyz, "nm"),
        ("initial_psi", starts, "degree"),
        ("angles", rad.reshape(count, -1, 2), "rad"),
        ("dt", np.array(2.0), "fs"),
        ("temperature", np.array(300.0), "K"),
        ("max_error", np.array(error), "rad"),
    ):
        put(data, name, values, symbol)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **data)


def grid_check(angles):
    """Contrast the sign partition with a finer joint distribution."""
    period = puw.quantity([-np.pi, np.pi], "rad")

    def mass(x):
        profile = equilibrium.free_energy_profile(
            puw.quantity(x, "rad"),
            bins=12,
            period=(period, period),
            temperature="300 K",
            uncertainty=None,
        )
        return profile.weight_sum / profile.weight_sum.sum()

    def distance(a, b):
        return 0.5 * np.abs(a - b).sum(axis=(-2, -1))

    histograms = np.stack(
        [
            np.histogram2d(*row.T, bins=12, range=[[-np.pi, np.pi]] * 2)[0] / len(row)
            for row in angles
        ]
    )
    a, b = histograms[:4], histograms[4:]
    for panel, reference in zip((angles[:4], angles[4:]), (a, b), strict=True):
        np.testing.assert_allclose(mass(panel), reference.mean(axis=0), atol=1e-15)
    rng = np.random.default_rng(725)
    delta = distance(
        a[rng.integers(4, size=(2000, 4))].mean(axis=1),
        b[rng.integers(4, size=(2000, 4))].mean(axis=1),
    )
    return (
        distance(a.mean(axis=0), b.mean(axis=0)),
        np.quantile(delta, [0.025, 0.975]),
        np.count_nonzero(a.sum(axis=0)),
        np.count_nonzero(b.sum(axis=0)),
    )


def analyze(path):
    with np.load(path, allow_pickle=False) as data:
        angles = read_values(data, "angles", "rad")
        print(
            "Starting psi",
            read_values(data, "initial_psi", "degree"),
            "largest discrepancy",
            read_values(data, "max_error", "rad"),
        )
    assert angles.shape == (8, 500, 2)
    regions = {
        a + b: (puw.quantity(x, "rad"), puw.quantity(y, "rad"))
        for a, x in [("-", (-np.pi, 0)), ("+", (0, np.pi))]
        for b, y in [("-", (-np.pi, 0)), ("+", (0, np.pi))]
    }
    for n in [100, 250, 500]:
        panels = [
            equilibrium.basin_populations(
                puw.quantity(group[:, :n], "rad"),
                regions,
                temperature="300 K",
                uncertainty=None,
            )
            for group in (angles[:4], angles[4:])
        ]
        q = diagnostics.sampling_quality(
            panels[0],
            projection="joint phi/psi signs",
            target_masses=panels[1],
            independent_runs=True,
            seed=725,
            n_bootstrap=2000,
        )
        print(
            n / 5,
            "ps",
            q.masses,
            q.target,
            q.total_variation,
            q.tv_interval,
            q.max_run_tv,
        )
        print("Free energies", [r.free_energy for r in panels])
        print("Grid", grid_check(angles[:, :n]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.generate:
        collect(args.path, 1 if args.probe else 8)
    if not args.probe:
        analyze(args.path)
