"""Check sparse coordinate checkpoints in a short OpenMMTools exchange run."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import mdtraj as md
import numpy as np
import openmm as mm
import pyunitwizard as puw
from openmm import unit
from openmmtools import cache, mcmc, states, testsystems
from openmmtools.multistate import MultiStateReporter, ReplicaExchangeSampler

import landscapemt as lmt

TEMPERATURES = (300, 340)
TARGET = 320
INTERVAL = 3
STEPS = 26


def simulate(path, model, platform):
    """Use the engine's swap decisions and storage, including the initial frame."""
    np.random.seed(129)  # Neighbor proposals. OpenMM chooses the Langevin seeds.
    cache.global_context_cache.platform = platform
    thermo = [
        states.ThermodynamicState(system=model.system, temperature=t * unit.kelvin)
        for t in (*TEMPERATURES, TARGET)
    ]
    sampler = ReplicaExchangeSampler(
        mcmc_moves=mcmc.LangevinDynamicsMove(n_steps=25, reassign_velocities=True),
        replica_mixing_scheme="swap-neighbors",
        number_of_iterations=STEPS,
        online_analysis_interval=None,
    )
    with closing(MultiStateReporter(path, checkpoint_interval=INTERVAL)) as reporter:
        sampler.create(
            thermodynamic_states=thermo[:-1],
            unsampled_thermodynamic_states=thermo[-1:],
            sampler_states=states.SamplerState(positions=model.positions),
            storage=reporter,
        )
        sampler.run()


def read_checkpoints(path):
    with closing(MultiStateReporter(path, open_mode="r")) as reader:
        u, evaluated, target = reader.read_energies()
        states_by_replica = reader.read_replica_thermodynamic_states()
        steps = reader.read_checkpoint_iterations()
        np.testing.assert_array_equal(steps, np.arange(0, STEPS + 1, INTERVAL))
        assert u.shape == evaluated.shape == (STEPS + 1, 2, 2)
        assert np.all(evaluated == 1) and target.shape == (STEPS + 1, 2, 1)
        assert reader.read_sampler_states(1) is None
        assert reader.read_sampler_states(STEPS) is None
        np.testing.assert_array_equal(
            np.sort(states_by_replica, axis=1), np.tile([0, 1], (STEPS + 1, 1))
        )
        exchanges = np.count_nonzero(np.diff(states_by_replica[:, 0]))
        assert exchanges > 0
        xyz = np.array(
            [
                [
                    s.positions.value_in_unit(unit.nanometer)
                    for s in reader.read_sampler_states(int(i))
                ]
                for i in steps
            ]
        )
    print(
        f"{exchanges} exchanges, {len(u) * 2} observations, {len(steps) * 2} structures"
    )
    return steps, xyz, states_by_replica[steps], u[steps], target[steps, :, 0]


def check():
    model = testsystems.AlanineDipeptideVacuum()
    platform = mm.Platform.getPlatformByName("Reference")
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "exchange.nc")
        simulate(path, model, platform)
        steps, xyz, ids, u, target = read_checkpoints(path)
        run = lmt.reweighting.read_openmmtools(
            path, checkpoint_file=Path(tmp) / "exchange_checkpoint.nc"
        )
    np.testing.assert_array_equal(run.state_indices, ids.ravel())
    np.testing.assert_array_equal(run.source_indices[:, 0], np.tile([0, 1], len(steps)))
    np.testing.assert_array_equal(run.source_indices[:, 1], np.repeat(steps, 2))
    np.testing.assert_array_equal(
        run.structure_indices, np.repeat(np.arange(len(steps)), 2)
    )
    np.testing.assert_allclose(run.reduced_potentials, u.reshape(-1, 2).T)
    np.testing.assert_allclose(run.unsampled_reduced_potentials[0], target.ravel())

    # Re-evaluate each saved structure from the checkpoint, independently
    # of the reporter. Its coordinates have single precision.
    context = mm.Context(model.system, mm.VerletIntegrator(0.001), platform)
    beta = 1 / (
        unit.MOLAR_GAS_CONSTANT_R * np.array([*TEMPERATURES, TARGET]) * unit.kelvin
    )
    flat = xyz.reshape(-1, xyz.shape[-2], 3)
    recomputed = []
    for frame in flat:
        context.setPositions(frame * unit.nanometer)
        e = context.getState(getEnergy=True).getPotentialEnergy()
        recomputed.append(e * beta)
    reference = np.asarray(recomputed)
    recorded = np.column_stack([u.reshape(-1, 2), target.ravel()])
    np.testing.assert_allclose(recorded, reference, rtol=0, atol=1e-3)
    assert np.max(np.abs(recorded - np.roll(reference, 2, axis=0))) > 0.1

    # Discard iteration zero, where both replicas have the same initial position.
    frames = run.select(run.source_indices[:, 1] > 0)
    fit = lmt.reweighting.multistate_weights(frames, unsampled_state=0)
    counts = np.bincount(ids[1:].ravel())
    np.testing.assert_array_equal(fit.sample_counts, counts)
    weights = fit.weights.reshape(ids[1:].shape)
    # Rebuild the fit from checkpoint energies in replica-major order.
    # Comparing per-frame weights also detects a permutation within a basin.
    row = np.arange(len(fit.weights)).reshape(ids[1:].shape).T.ravel()
    grouped = np.concatenate([row[ids[1:].T.ravel() == k] for k in range(2)])
    independent = reference[2:][grouped]
    refit = lmt.reweighting.mbar_weights(
        independent[:, :2].T, counts, independent[:, 2]
    )
    np.testing.assert_allclose(
        weights.ravel()[grouped], refit.weights, atol=2e-6, rtol=0
    )
    trajectory = md.Trajectory(flat[2:], md.Topology.from_openmm(model.topology))
    angles = lmt.equilibrium.extract_backbone_dihedrals(trajectory)
    phi = puw.get_value(angles.phi, to_unit="radians").reshape(weights.shape)
    delta = phi.ravel() - md.compute_phi(trajectory)[1].ravel()
    assert np.max(np.abs(np.angle(np.exp(1j * delta)))) < 2e-6
    observable = np.cos(phi.ravel())
    estimate = lmt.reweighting.exchange_jackknife(
        frames, observable=observable, unsampled_state=0, n_blocks=4, stride=INTERVAL
    )
    np.testing.assert_allclose(estimate.mean, fit.weights @ observable)
    for j in range(4):
        keep = ~np.isin(frames.source_indices[:, 1], steps[1 + 2 * j : 3 + 2 * j])
        direct = lmt.reweighting.multistate_weights(
            frames.select(keep), unsampled_state=0
        )
        np.testing.assert_allclose(
            estimate.omissions[j], direct.weights @ observable[keep]
        )
    print(
        "Synchronized cos(phi) estimate and standard error",
        estimate.mean,
        estimate.standard_error,
    )
    result = lmt.equilibrium.basin_populations(
        list(phi.T),
        {"negative": (-np.pi, 0), "positive": (0, np.pi)},
        weights=weights.T,
        source_indices=frames.source_indices[row],
        weight_source=fit.metadata["weight_source"],
        uncertainty=None,
    )
    for basin, mask in (("negative", phi < 0), ("positive", phi >= 0)):
        replica, i = np.where(mask.T)
        expected = np.column_stack([replica, steps[1:][i]])
        np.testing.assert_array_equal(result.source_indices[basin], expected)
        np.testing.assert_allclose(result.populations[basin], weights[mask].sum())
    print(
        f"{counts.tolist()} retained per state, max reduced energy error {np.max(abs(recorded - reference)):.3g}"
    )


if __name__ == "__main__":
    check()
