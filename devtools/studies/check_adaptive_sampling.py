"""Fixed-budget discovery with policies that never see the reference labels.

Primary comparison: 48 new funnel pilots, 4 paths, 500 steps in the pilot
and each of 8 rounds. At 18,000 aggregate steps compare inverse_count to
extension and uniform restarts. Require both simultaneous 95% lower bounds
to exceed 0.05 of all six basins. Require three successive observations.
Least counts, directed FAST, other dwell times and the hidden-axis control
are descriptive checks, outside the primary decision. A separate confirmation
uses 96 fresh funnel pilots for least_counts and fast against both baselines
with four simultaneous paired intervals and the same margin.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t

import landscapemt as lmt

if __package__:
    from .check_hidden_coordinate import AXIS, rotated_well
else:
    from check_hidden_coordinate import AXIS, rotated_well

POLICIES = ("extend", "uniform", "inverse_count", "least_counts", "fast")
PATHS, ROUNDS, STEPS, STRIDE = 4, 8, 500, 10
CAMPAIGNS = {"funnel": range(2000, 2048), "hidden": range(3000, 3048)}
CONFIRMATION = range(4000, 4096)
MIN_GAIN = 0.05
MINIMA = np.array(
    [
        [0.14023388174465018, 0.24931205515516247],
        [0.45101041497681077, 0.23814033699490023],
        [0.13675301743564075, -0.6625303361005682],
        [-0.3312244018001688, 0.24716793552045657],
        [-0.7166561190052047, 0.21431294950526952],
        [-0.7084005310405586, -0.569669705891534],
    ]
)


def propagate(potential, x, v, kt, seed):
    run = lmt.benchlab.integrate_langevin(
        potential,
        x,
        initial_velocities=v,
        n_steps=STEPS,
        dt=0.003,
        kT=kt,
        damping=10,
        integrator="baoab",
        save_every=STRIDE,
        include_initial=True,
        save_velocities=True,
        seed=seed,
        n_threads=1,
    )
    assert run.metadata["n_steps"] * run.n_trajectories == PATHS * STEPS
    np.testing.assert_array_equal(run.positions[:, 0], x)
    np.testing.assert_array_equal(run.velocities[:, 0], v)
    return run


def pool(blocks, dimensions):
    """Only post-launch observations are eligible. Each block gets new IDs."""
    positions = np.stack([b.positions[:, 1:] for b in blocks])
    points = positions.reshape(-1, 2)
    ids, frames = np.indices((len(blocks) * PATHS, STEPS // STRIDE)).reshape(2, -1)
    sources = np.column_stack((ids, STRIDE * (frames + 1)))
    bins = np.floor(points[:, :dimensions] / 0.4).astype(int)
    centers, cells = np.unique(bins, axis=0, return_inverse=True)
    return points, sources, cells, centers


def choose(policy, sources, cells, centers, seed):
    """Use coarse labels only. Return the chosen indices and conditional probabilities."""
    if policy == "extend":
        idx = np.arange(len(cells)).reshape(-1, STEPS // STRIDE)[-PATHS:, -1]
        return idx, np.ones((PATHS, 3))
    if policy == "uniform":
        draw = lmt.sampling.select_starting_frames(sources, n_starts=PATHS, seed=seed)
        remaining = np.bincount(cells)
        choices = []
        for slot, c in enumerate(cells[draw.indices]):
            n = remaining[c]
            choices.append((n, n / (len(cells) - slot), 1 / n))
            remaining[c] -= 1
        return draw.indices, np.array(choices)
    options = {}
    if policy == "fast":
        # Prefer smaller x, using only the observed grid and a width of one cell.
        x = centers[:, 0]
        options["goal_scores"] = (x.max() - x) / max(1, np.ptp(x))
        options["scaled_distances"] = np.linalg.norm(
            centers[:, None, :] - centers[None, :, :], axis=2
        )
    draw = lmt.sampling.select_adaptive_frames(
        sources, cells=cells, n_starts=PATHS, seed=seed, policy=policy, **options
    )
    return draw.indices, np.column_stack(
        (draw.scores, draw.cell_probabilities, draw.within_cell_probabilities)
    )


def campaign(case, campaign_id, policies=POLICIES, *, initial_basin=0, selectors=None):
    """Share the pilot and propagation protocol across studies and selection rules."""
    if case == "funnel":
        potential, x0, kt, dims = (
            lmt.benchlab.HierarchicalFunnel2D(),
            MINIMA[initial_basin],
            0.9,
            2,
        )
    else:
        potential, x0, kt, dims = rotated_well(), AXIS, 1.0, 1
    pilot_seed = 1000 * campaign_id
    initial = np.tile(x0, (PATHS, 1))
    pilot = propagate(potential, initial, np.zeros_like(initial), kt, pilot_seed)
    arms = {}
    for name in policies:
        # Custom selectors may share their random streams for a paired control.
        if selectors and name in selectors:
            k, selector = selectors[name]
        else:
            k, selector = POLICIES.index(name) + 1, None
        blocks = [pilot]
        history = {}
        parents, probabilities, seeds = [], [], []
        for r in range(1, ROUNDS + 1):
            seed = pilot_seed + 100 * k + 10 * r
            points, sources, cells, centers = pool(blocks, dims)
            if selector is None:
                idx, decisions = choose(name, sources, cells, centers, seed)
            else:
                draw = selector(sources, cells, centers, seed)
                idx = draw.indices
                decisions = np.column_stack(
                    (
                        draw.scores,
                        draw.cell_probabilities,
                        draw.within_cell_probabilities,
                    )
                )
                history[f"round_{r}_masses"] = draw.bandit.state_probabilities
            v = (
                blocks[-1].velocities[:, -1]
                if name == "extend"
                else (
                    np.random.default_rng(seed + 1).normal(size=(PATHS, 2))
                    * np.sqrt(kt)
                )
            )
            blocks.append(propagate(potential, points[idx], v, kt, seed + 2))
            parents.append(sources[idx])
            probabilities.append(decisions)
            seeds.append([seed, seed + 1, seed + 2])
        arms[name] = dict(
            positions=np.stack([b.positions for b in blocks]),
            velocities=np.stack([b.velocities for b in blocks]),
            parents=np.stack(parents),
            decisions=np.stack(probabilities),
            seeds=np.array(seeds),
            pilot_seed=pilot_seed,
            **history,
        )
    return arms


def labels(case, positions):
    if case == "hidden":
        return (positions @ AXIS < 0).astype(int)
    return np.argmin(np.sum((positions[..., None, :] - MINIMA) ** 2, axis=-1), axis=-1)


def evaluate(assignments, n_basins, continuous, dwell, initial_basin=0):
    """Recover first confirmation cost and revisits on the aggregate step clock."""
    result = lmt.diagnostics.campaign_discovery(
        assignments,
        continuous=continuous,
        n_basins=n_basins,
        min_dwell=dwell,
        initially_visited=[initial_basin],
    )
    width = assignments.shape[2] - 1
    first = result.first_confirmation.copy()
    first[first > 0] *= assignments.shape[1] * STRIDE
    return result.coverage[width::width], first, result.n_revisits


def measure(case, campaign_id, name, data, *, initial_basin=0):
    code = labels(case, data["positions"])
    n_basins = 6 if case == "funnel" else 2

    def score(dwell):
        return evaluate(code, n_basins, name == "extend", dwell, initial_basin)

    coverage, first, revisits = score(3)
    after = first[first > PATHS * STEPS]
    return dict(
        campaign=campaign_id,
        strategy=name,
        steps=PATHS * STEPS * len(code),
        **{f"coverage_{r}": p for r, p in enumerate(coverage)},
        first_new=int(after.min()) if after.size else -1,
        revisits=revisits,
        dwell_1=score(1)[0][-1],
        dwell_5=score(5)[0][-1],
        **{f"first_{i}": v for i, v in enumerate(first)},
    )


def report(rows, candidates, policies):
    final = {}
    ids = sorted({row["campaign"] for row in rows})
    for name in policies:
        arm = sorted(
            [row for row in rows if row["strategy"] == name],
            key=lambda row: row["campaign"],
        )
        assert [row["campaign"] for row in arm] == ids
        assert all(row["steps"] == 18_000 for row in arm)
        cover = np.array(
            [[row[f"coverage_{r}"] for r in range(ROUNDS + 1)] for row in arm]
        )
        final[name] = cover[:, -1]
        costs = np.array([row["first_new"] for row in arm])
        print(
            name,
            "coverage",
            cover.mean(axis=0).round(5),
            "sd",
            cover[:, -1].std(ddof=1),
            "complete",
            (cover[:, -1] == 1).sum(),
            "reached",
            (costs > 0).sum(),
            "median cost among hits",
            np.median(costs[costs > 0]) if (costs > 0).any() else None,
        )
        print(
            {
                key: round(float(np.mean([row[key] for row in arm])), 5)
                for key in ("revisits", "dwell_1", "dwell_5")
            }
        )
    for candidate in candidates:
        lowers = []
        for name in ("extend", "uniform"):
            diff = final[candidate] - final[name]
            critical = t.isf(0.025 / (2 * len(candidates)), len(diff) - 1)
            half = critical * diff.std(ddof=1) / np.sqrt(len(diff))
            print(
                candidate,
                "gain over",
                name,
                diff.mean(),
                diff.mean() - half,
                diff.mean() + half,
            )
            lowers.append(diff.mean() - half)
        print("Clears both margins", min(lowers) > MIN_GAIN)


def main(output=None, confirmation=False):
    if output:
        output.mkdir()
    cases = {"funnel": CONFIRMATION} if confirmation else CAMPAIGNS
    candidates = ("least_counts", "fast") if confirmation else ("inverse_count",)
    policies = ("extend", "uniform", *candidates) if confirmation else POLICIES
    for case, ids in cases.items():
        rows = []
        for s in ids:
            arms = campaign(case, s, policies)
            if output:
                np.savez_compressed(
                    output / f"{s}.npz",
                    **{
                        f"{name}_{key}": value
                        for name, data in arms.items()
                        for key, value in data.items()
                    },
                )
            rows.extend(measure(case, s, name, data) for name, data in arms.items())
        name = "confirmation" if confirmation else case
        if output:
            with (output / f"{name}.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(name)
        report(rows, candidates, policies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for replay files")
    parser.add_argument(
        "--confirmation",
        action="store_true",
        help="Run the 96 reserved funnel campaigns",
    )
    args = parser.parse_args()
    main(args.output, args.confirmation)
