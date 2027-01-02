"""Paired tetrapeptide campaigns for comparison or longer budget calibration.

See devguide/ADAPTIVE_SAMPLING_PLAN.md for the frozen comparison.
Select only from completed, eligible observations in the current strategy.
The default experiment tests six strategies. Use --controls for the new
two-strategy calibration with a fixed interval and more restart rounds.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyunitwizard as puw

import landscapemt as lmt

STRATEGIES = (
    "extend",
    "uniform",
    "least_counts/phi",
    "least_counts/psi",
    "adaptive_bandit/phi",
    "adaptive_bandit/psi",
)
SLOTS, WIDTH = 2, 50


@dataclass(frozen=True)
class Panel:
    """A fixed set of campaigns with disjoint IDs and seed blocks."""

    first_id: int
    per_start: int
    rounds: int
    strategies: tuple[str, ...]

    @property
    def horizon(self):
        return (self.rounds + 1) * WIDTH

    @property
    def trials(self):
        return range(self.first_id, self.first_id + 2 * self.per_start)

    def start(self, index):
        if index not in self.trials:
            raise ValueError(f"Campaign {index} outside the selected panel")
        return (index - self.first_id) // self.per_start


COMPARISON = Panel(0, 12, 4, STRATEGIES)
CONTROLS = Panel(24, 9, 19, STRATEGIES[:2])


def base_seed(campaign, epoch):
    return 100000 + 1000 * campaign + 10 * epoch


def state_mass(sources, cells):
    """Use endpoint counts to check the Metabasis symmetric count model."""
    rows = cells.reshape(-1, WIDTH)
    segments = [
        lmt.kinetics.StateTrajectory(i, row, frames[:, 1])
        for i, (row, frames) in enumerate(
            zip(rows, sources.reshape(-1, WIDTH, 2), strict=True)
        )
    ]
    mapped = lmt.kinetics.build_transition_network(segments, dt="1 ps")
    assert mapped.network.n_transitions == len(rows) * (WIDTH - 1)
    graph = mapped.network.copy()
    graph.add_trajectories([row[::-1] for row in mapped.state_ids])
    model = graph.to_stochastic_network()
    mass = model.get_origin_probabilities()
    np.testing.assert_allclose(model.propagate(mass), mass)
    ids, counts = np.unique(np.hstack([rows[:, :-1], rows[:, 1:]]), return_counts=True)
    np.testing.assert_array_equal(np.sort(model.original_ids), ids)
    ordered = mass[np.argsort(model.original_ids)]
    np.testing.assert_allclose(ordered, counts / counts.sum())
    return ordered


def select(history, name, seed):
    """Cost and time are fixed. Only this arm's eligible angle rows are exposed."""
    segment, frame = np.indices((len(history), WIDTH)).reshape(2, -1)
    sources = np.column_stack((segment, frame + 1))
    if name == "uniform":
        draw = lmt.sampling.select_starting_frames(sources, n_starts=SLOTS, seed=seed)
        return draw.source_indices, 1 / (len(sources) - np.arange(SLOTS))
    policy, axis = name.split("/")
    values = np.stack(history)[:, 1:, :, {"phi": 0, "psi": 1}[axis]]
    cells = lmt.sampling.assign_angular_cells(
        puw.quantity(values.reshape(-1, 3), "degree"), n_bins=6
    ).cells
    params = {}
    if policy == "adaptive_bandit":
        params = dict(state_probabilities=state_mass(sources, cells), exploration=1.0)
    draw = lmt.sampling.select_adaptive_frames(
        sources, cells=cells, n_starts=SLOTS, policy=policy, seed=seed, **params
    )
    return draw.source_indices, draw.draw_probabilities


def campaign(index, model, output, panel=COMPARISON):
    from . import check_tetrapeptide_duration as md

    peptide, topology, system, roots = model
    start = panel.start(index)
    errors = []

    def propagate(launches, epoch):
        seed = base_seed(index, epoch)
        duration = WIDTH if epoch else panel.horizon
        frames = np.stack(
            [
                md.simulate(
                    system, parent, duration, seed + 2 * slot + 1, seed + 2 * slot + 2
                )
                for slot, parent in enumerate(launches)
            ]
        )
        np.testing.assert_array_equal(frames[:, 0], launches)
        angles, error = md.measure_backbone(
            peptide, topology, frames.reshape(-1, 42, 3)
        )
        errors.append(error)
        return frames, angles.reshape(SLOTS, duration + 1, 3, 2)

    # Generate the continuous control in a single context for each path.
    x, angles = propagate(np.stack([roots[start][0]] * SLOTS), 0)
    assert np.all((angles[:, 0, :, 0] > 0) @ [4, 2, 1] == md.LABELS[start])
    coords = [x.reshape(-1, 42, 3)]
    measured = [angles.reshape(-1, 3, 2)]
    parents, probabilities = [], []
    for name in panel.strategies[1:]:
        positions = list(x[:, : WIDTH + 1])
        history = list(angles[:, : WIDTH + 1])
        for epoch in range(1, panel.rounds + 1):
            sources, prob = select(history, name, base_seed(index, epoch))
            assert np.all((sources[:, 1] >= 1) & (sources[:, 1] <= WIDTH))
            launches = np.stack([positions[run][frame] for run, frame in sources])
            child, torsions = propagate(launches, epoch)
            np.testing.assert_allclose(
                torsions[:, 0], [history[i][j] for i, j in sources], atol=1e-10
            )
            parents.append(sources)
            probabilities.append(prob)
            positions.extend(child)
            history.extend(torsions)
            coords.append(child.reshape(-1, 42, 3))
            measured.append(torsions.reshape(-1, 3, 2))

    arrays = dict(
        campaign=index,
        start=start,
        strategies=panel.strategies,
        parents=np.array(parents).reshape(-1, panel.rounds, SLOTS, 2),
        draw_probabilities=np.array(probabilities).reshape(-1, panel.rounds, SLOTS),
    )
    for field, values, unit in (
        ("angles", np.concatenate(measured), "degree"),
        ("positions", np.concatenate(coords), "nm"),
        ("max_error", np.max(errors, axis=0), "degree"),
    ):
        record = puw.QuantityRecord.from_quantity(
            puw.quantity(values, unit), field=field
        )
        arrays[field] = record.values
        arrays[field + "_metadata"] = json.dumps(record.to_metadata())
    with (output / f"{index}.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print("complete", index, "max error in degrees", np.max(errors), flush=True)


def generate(indices, output, panel=COMPARISON):
    if (
        not indices
        or len(set(indices)) != len(indices)
        or not set(indices) <= set(panel.trials)
    ):
        raise ValueError(f"Supply distinct campaign IDs in {panel.trials}")
    from . import check_tetrapeptide_duration as md

    output.mkdir()
    system = md.model()
    for index in indices:
        campaign(index, system, output, panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaigns", nargs="+", type=int, required=True)
    parser.add_argument(
        "--controls", action="store_true", help="Two controls, IDs 24 to 41"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    generate(args.campaigns, args.output, CONTROLS if args.controls else COMPARISON)
