"""Transfer five selectors to matched alanine campaigns and full Aib9 states."""

import argparse
from pathlib import Path

import numpy as np
import pyunitwizard as puw
from scipy.spatial.distance import cdist

from landscapemt import diagnostics, kinetics, sampling

from ._quantities import put, read_values

POLICIES = (
    "extend",
    "uniform",
    "least_counts",
    "fast",
    "adaptive_bandit",
    "knn_as",
    "reap",
)
ROOT = Path(__file__).resolve().parents[2] / "docs/content/benchlab/molecular"
STRIDE = 100
WIDTH = 100
ROUNDS = 4


def symmetric_mass(sources, cells, dt):
    """Use empirical symmetrization only to construct a proposal."""
    paths = []
    for i in np.unique(sources[:, 0]):
        keep = sources[:, 0] == i
        paths.append(kinetics.StateTrajectory(int(i), cells[keep], sources[keep, 1]))
    mapped = kinetics.build_transition_network(paths, dt=dt)
    graph = mapped.network.copy()
    graph.add_trajectories([row[::-1] for row in mapped.state_ids])
    law = graph.to_stochastic_network()
    mass = law.get_origin_probabilities()
    np.testing.assert_allclose(law.propagate(mass), mass, rtol=1e-12)
    return mass[np.argsort(law.original_ids)]


def choose(policy, angles, sources, seed, *, weights=None, helix=None):
    """Select from post-launch observations only. Input angles are in radians."""
    opts = dict(n_starts=1, seed=seed)
    if policy == "uniform":
        return sampling.select_starting_frames(sources, **opts), None
    features = np.column_stack([np.cos(angles), np.sin(angles)])
    grid = sampling.assign_angular_cells(puw.quantity(angles, "rad"), n_bins=8)
    _, first = np.unique(grid.cells, return_index=True)
    if policy in ("knn_as", "reap"):
        if policy == "knn_as":
            options = dict(n_neighbors=4)
        else:
            if weights is None:
                weights = np.full(features.shape[1], 1 / features.shape[1])
            options = dict(
                feature_cells=grid.cells,
                n_candidates=min(8, len(first)),
                previous_weights=weights,
                max_change=0.1,
            )
        selection = sampling.select_frontier_frames(
            sources, features=features, frontier=policy, **opts, **options
        )
        return selection, selection.feature_weights
    if policy == "adaptive_bandit":
        mass = symmetric_mass(
            sources, grid.cells, "0.2 ps" if helix is None else "10 ps"
        )
        opts.update(state_probabilities=mass, exploration=1.0)
    if policy == "fast":
        centers = grid.bin_indices[first] * (np.pi / 4)
        points = np.column_stack([np.cos(centers), np.sin(centers)])
        goal = (
            np.cos(centers[:, 1] + np.pi / 4)
            if helix is None
            else np.cos(centers - helix * np.pi / 3).mean(axis=1)
        )
        opts.update(goal_scores=(1 + goal) / 2, scaled_distances=cdist(points, points))
    return sampling.select_adaptive_frames(
        sources, cells=grid.cells, policy=policy, **opts
    ), None


def propose(policy, history, seed, weights):
    r = len(history)
    sources = np.column_stack(
        [np.repeat(np.arange(r), WIDTH), np.tile(np.arange(1, WIDTH + 1), r)]
    )
    points = np.concatenate([a[1:] for a in history])
    decision, weights = choose(policy, points, sources, seed, weights=weights)
    return decision.source_indices[0], weights


def campaign(system, initial, topology, quartets, campaign_id):
    import mdtraj as md
    import openmm as mm
    from openmm import unit as u

    base = 410000 + campaign_id * 100

    def launch(seed, pos, velocity=None):
        method = mm.LangevinMiddleIntegrator(
            300 * u.kelvin, 1 / u.picosecond, 2 * u.femtosecond
        )
        method.setRandomNumberSeed(seed)
        ctx = mm.Context(system, method, mm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(pos * u.nanometer)
        if velocity is None:
            ctx.setVelocitiesToTemperature(300 * u.kelvin, base + 1)
            method.step(WIDTH * STRIDE)
        else:
            ctx.setVelocities(velocity * u.nanometer / u.picosecond)
        return ctx, method

    def walk(ctx, method):
        xyz = np.empty((WIDTH + 1, len(initial), 3))
        vel = np.empty_like(xyz)
        for j in range(WIDTH + 1):
            if j:
                method.step(STRIDE)
            state = ctx.getState(positions=True, velocities=True)
            xyz[j] = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            vel[j] = state.getVelocities(asNumpy=True).value_in_unit(
                u.nanometer / u.picosecond
            )
        angles = md.compute_dihedrals(
            md.Trajectory(xyz, topology), quartets, periodic=False
        )
        return xyz, vel, angles

    live = launch(base, initial)
    pilot = walk(*live)
    for policy in POLICIES:
        blocks = [pilot]
        parents = []
        weights = None
        for r in range(1, ROUNDS + 1):
            if policy == "extend":
                parent = (r - 1, WIDTH)
                child = walk(*live)
            else:
                parent, weights = propose(
                    policy, [b[2] for b in blocks], base + 10 + r, weights
                )
                segment, j = parent
                child = walk(
                    *launch(base + 20 + r, blocks[segment][0][j], blocks[segment][1][j])
                )
            for field in (0, 1, 2):
                np.testing.assert_array_equal(
                    child[field][0], blocks[parent[0]][field][parent[1]]
                )
            blocks.append(child)
            parents.append(parent)
        yield np.stack([b[2] for b in blocks]), parents


def simulate(folder, ids):
    import mdtraj as md
    import molsysmt as msm
    import openmm as mm
    from openmm import app

    folder.mkdir(exist_ok=True, parents=True)
    molecule = msm.convert(msm.systems["alanine dipeptide"]["alanine_dipeptide.h5msm"])
    topology = msm.convert(molecule, to_form="openmm.Topology")
    system = app.ForceField("amber14/protein.ff14SB.xml").createSystem(
        topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds
    )
    with np.load(ROOT / "alanine_dipeptide/panels.npz", allow_pickle=False) as f:
        initial = read_values(f, "coordinates", "nm")[1, -1]
        quartets = f["quartets"]
        angles = read_values(f, "angles", "rad")[1, -1]
    mdtop = md.Topology.from_openmm(topology)
    np.testing.assert_allclose(
        md.compute_dihedrals(
            md.Trajectory(initial[None], mdtop), quartets, periodic=False
        )[0],
        angles,
        atol=1e-5,
    )
    for i in ids:
        path = folder / f"pilot{i:02d}.npz"
        if path.exists():
            raise FileExistsError(path)
        angles, parents = zip(
            *campaign(system, initial, mdtop, quartets, i), strict=True
        )
        data = dict(
            campaign=i,
            parents=np.array(parents),
            policies=POLICIES,
            openmm_version=mm.__version__,
            quartets=quartets,
        )
        put(data, "angles", np.array(angles), "rad")
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
        print("Completed", i, flush=True)


def pack(folder, output):
    parents = []
    observations = []
    for i in range(24):
        with np.load(folder / f"pilot{i:02d}.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["policies"], POLICIES)
            assert int(f["campaign"]) == i
            if not i:
                version = f["openmm_version"]
                quartets = f["quartets"]
            assert f["openmm_version"] == version
            np.testing.assert_array_equal(f["quartets"], quartets)
            observations.append(read_values(f, "angles", "rad"))
            parents.append(f["parents"])
    data = dict(
        campaigns=np.arange(24),
        parents=np.stack(parents),
        policies=POLICIES,
        openmm_version=version,
        quartets=quartets,
        seeds=np.arange(410000, 412400, 100),
        stride=STRIDE,
    )
    put(data, "angles", np.stack(observations), "rad")
    put(data, "dt", np.array(2.0), "fs")
    put(data, "temperature", np.array(300.0), "K")
    with output.open("xb") as f:
        np.savez_compressed(f, **data)


def load_panel(path):
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["policies"], POLICIES)
        np.testing.assert_array_equal(f["campaigns"], np.arange(24))
        np.testing.assert_array_equal(f["seeds"], np.arange(410000, 412400, 100))
        assert (
            f["stride"] == STRIDE
            and read_values(f, "dt", "fs") == 2
            and read_values(f, "temperature", "K") == 300
        )
        angles = read_values(f, "angles", "rad")
        parents = f["parents"]
    assert angles.shape == (24, len(POLICIES), ROUNDS + 1, WIDTH + 1, 2)
    assert parents.shape == (24, len(POLICIES), ROUNDS, 2)
    assert np.all(angles[:, :, 0] == angles[:, :1, 0])
    return angles, parents


def replay(angles, parents, ids=range(24)):
    for i in ids:
        for j, policy in enumerate(POLICIES):
            weights = None
            blocks = angles[i, j]
            for r, (segment, frame) in enumerate(parents[i, j], 1):
                expected = (r - 1, WIDTH)
                if policy != "extend":
                    expected, weights = propose(
                        policy, blocks[:r], 410010 + i * 100 + r, weights
                    )
                np.testing.assert_array_equal([segment, frame], expected)
                np.testing.assert_array_equal(blocks[r, 0], blocks[segment, frame])


def outcome(angles, parents, dwell, grid=False):
    if grid:
        values = sampling.assign_angular_cells(
            puw.quantity(angles.reshape(-1, 2), "rad"), n_bins=12
        )
        labels = values.cells.reshape(angles.shape[:-1])
    else:
        labels = np.where(angles[..., 1] < 0, 0, -1)
    visits = np.empty(labels.shape[:2], int)
    for i, j in np.ndindex(visits.shape):
        result = diagnostics.campaign_discovery(
            labels[i, j, :, None, :],
            continuous=j == 0,
            n_basins=144 if grid else 1,
            min_dwell=dwell,
            parent_frames=None if j == 0 else parents[i, j, :, None, :],
        )
        visits[i, j] = result.n_discoveries
    if grid:
        return visits
    return diagnostics.compare_discovery_strategies(
        visits.ravel() > 0,
        strategies=np.tile(POLICIES, len(angles)),
        campaign_ids=np.repeat(np.arange(len(angles)), len(POLICIES)),
        integration_steps=np.full(visits.size, (ROUNDS + 1) * STRIDE * WIDTH),
    )


def aib_parents(angles, eligible, *, seed=1021001):
    """Audit selections on four paths. Keep original source row numbers."""
    if len(angles) != 4 or not np.array_equal(
        eligible, np.arange(50, angles.shape[1], 50)
    ):
        raise ValueError("Expected the four complete 10 ps state grids without launch")
    selections = []
    for i, a in enumerate(angles):
        sources = np.column_stack([np.full(len(eligible), i), eligible])
        selected = []
        for policy in POLICIES[1:]:
            d, _ = choose(
                policy, a[eligible, ::2], sources, seed + i, helix=1 if i < 2 else -1
            )
            selected.append(int(d.source_indices[0, 1]))
        selections.append(selected)
    return np.array(selections)


def report(path):
    angles, parents = load_panel(path)
    replay(angles, parents)
    for dwell in (3, 5):
        r = outcome(angles, parents, dwell)
        print("dwell", dwell, r.strategy_names, r.successes.sum(axis=0))
        for control in ("extend", "uniform"):
            j = r.strategy_names.index(control)
            print(
                control,
                "wins",
                r.wins[:, j],
                "losses",
                r.wins[j],
                "p",
                r.p_values[:, j],
            )
    print(POLICIES, "grid discoveries", outcome(angles, parents, 3, True).mean(axis=0))
    power = diagnostics.discovery_power(
        [24, 96, 192, 384], discordance=0.3, true_gain=0.15, family_size=10
    )
    print("Power", power.test_power)
    with (
        np.load(ROOT / "aib9/reference_angles.npz", allow_pickle=False) as a,
        np.load(ROOT / "aib9/reference.npz", allow_pickle=False) as r,
    ):
        print(
            "Aib9",
            aib_parents(read_values(a, "central_angles", "rad"), r["full_rows"][1:]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--generate", type=Path, help="Fresh scratch directory for new campaigns"
    )
    parser.add_argument(
        "--pack", type=Path, help="Previously completed pilot directory"
    )
    args = parser.parse_args()
    if args.generate:
        simulate(args.generate, range(24))
    if args.generate or args.pack:
        pack(args.generate or args.pack, args.archive)
    report(args.archive)
