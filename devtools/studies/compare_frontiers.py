"""Paired exploratory screen. Freeze the arms, grid, starts and budgets.

Sixteen independent pilots per panel. First use start a and width 0.4,
then fresh pilots from f at width 0.3. The hidden-axis control exposes
only x. Use the same streams for competing restart arms. Report all
results, including unsupported cold starts. No winner is prespecified.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import landscapemt as lmt

from . import check_adaptive_sampling as s
from .check_adaptive_bandit import online_masses, reference_masses

PANELS = (("a", 6100, 0, 0.4), ("f", 6200, 5, 0.3), ("hidden", 6300, 0, 0.4))
POLICIES = (
    "extend",
    "uniform",
    "least_counts",
    "fast",
    "adaptive_bandit",
    "knn_as",
    "reap",
    "knn_noise",
    "reap_noise",
)


def run(panel, campaign, start, width):
    hidden = panel == "hidden"
    case = "hidden" if hidden else "funnel"
    if hidden:
        potential, x, kt, d = s.rotated_well(), s.AXIS, 1.0, 1
    else:
        potential, x, kt, d = (
            lmt.benchlab.HierarchicalFunnel2D(),
            s.MINIMA[start],
            0.9,
            2,
        )
    seed = 1000 * campaign
    x = np.tile(x, (s.PATHS, 1))
    pilot = s.propagate(potential, x, np.zeros_like(x), kt, seed)
    noise = np.random.default_rng(seed + 900).normal(
        0, 0.4, size=(s.PATHS * s.ROUNDS * s.STEPS // s.STRIDE, 1)
    )
    for policy in POLICIES:
        blocks = [pilot]
        weights = None
        fallback = 0
        for r in range(1, s.ROUNDS + 1):
            key = seed + 10 * r
            points, source, _, _ = s.pool(blocks, d)
            features = points[:, :d]
            if policy.endswith("_noise"):
                features = np.column_stack((features, noise[: len(points)]))
            centers, cells = np.unique(
                np.floor(features / width).astype(int), axis=0, return_inverse=True
            )
            if policy == "adaptive_bandit":
                mass = online_masses(source, cells)
                draw = lmt.sampling.select_adaptive_frames(
                    source,
                    cells=cells,
                    policy=policy,
                    state_probabilities=mass,
                    exploration=1,
                    n_starts=s.PATHS,
                    seed=key,
                )
                idx = draw.indices
            elif policy.startswith("knn"):
                idx = lmt.sampling.select_frontier_frames(
                    source,
                    features=features,
                    frontier="knn_as",
                    n_neighbors=4,
                    n_starts=s.PATHS,
                    seed=key,
                ).indices
            elif policy.startswith("reap") and len(centers) >= s.PATHS:
                if weights is None:
                    weights = np.full(features.shape[1], 1 / features.shape[1])
                decision = lmt.sampling.select_frontier_frames(
                    source,
                    features=features,
                    frontier="reap",
                    feature_cells=cells,
                    n_candidates=min(8, len(centers)),
                    previous_weights=weights,
                    max_change=0.1,
                    n_starts=s.PATHS,
                    seed=key,
                )
                weights = decision.feature_weights
                idx = decision.indices
            else:
                rule = policy
                if policy.startswith("reap"):
                    rule = "uniform"
                    fallback += 1
                if policy == "fast" and start == 5:
                    centers = -centers
                idx = s.choose(rule, source, cells, centers, key)[0]
            v = (
                blocks[-1].velocities[:, -1]
                if policy == "extend"
                else np.random.default_rng(key + 1).normal(size=x.shape) * np.sqrt(kt)
            )
            blocks.append(s.propagate(potential, points[idx], v, kt, key + 2))
        out = s.measure(
            case,
            campaign,
            policy,
            dict(positions=np.stack([b.positions for b in blocks])),
            initial_basin=start,
        )
        yield dict(
            panel=panel,
            campaign=campaign,
            policy=policy,
            steps=out["steps"],
            fallback=fallback,
            coverage=out["coverage_8"],
            first_new=out["first_new"],
            revisits=out["revisits"],
            dwell1=out["dwell_1"],
            dwell5=out["dwell_5"],
        )


def model_check():
    """Known two-state law with selected starts, and a relabeled funnel pilot."""
    # Rows conditional on source have p(0->1)=0.1 and p(1->0)=0.3.
    for a, b in ((1, 1), (9, 1), (1, 9)):
        rows = np.repeat(
            [[0, 0], [0, 1], [1, 0], [1, 1]], [9 * a, a, 3 * b, 7 * b], axis=0
        )
        graph = lmt.kinetics.build_transition_network(
            [
                lmt.kinetics.StateTrajectory(i, row, [0, 1])
                for i, row in enumerate(rows)
            ],
            dt=1,
        )
        model = graph.network.to_stochastic_network()
        ids = np.asarray(model.original_ids)
        known = np.array([0.75, 0.25])[ids]
        law = model.propagate(np.full(2, 0.5), steps=100)
        np.testing.assert_allclose(law, known, atol=1e-10, rtol=0)
        print(
            "Selected starts", a, b, "pooled", rows.mean(), "directed", law[ids == 1][0]
        )
    for start in (0, 5):
        error = []
        for i in range(16):
            x = np.tile(s.MINIMA[start], (s.PATHS, 1))
            block = s.propagate(
                lmt.benchlab.HierarchicalFunnel2D(),
                x,
                np.zeros_like(x),
                0.9,
                6500000 + 100 * start + i,
            )
            _, sources, cells, centers = s.pool([block], 2)
            target = reference_masses(centers)
            emp = np.bincount(cells) / len(cells)
            estimated = online_masses(sources, cells)
            error.append([0.5 * np.abs(x - target).sum() for x in (emp, estimated)])
        print(
            "Funnel start",
            start,
            "mean conditional TV for counts and symmetric model",
            np.mean(error, axis=0),
        )


def report(path):
    """Exploratory paired intervals. Power concerns a separate binary endpoint."""
    from scipy.stats import t

    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    comparison = ("fast", "adaptive_bandit", "knn_as", "reap")
    contrasts = len(comparison) * len(PANELS) * 2
    for panel, begin, _, _ in PANELS:

        def values(policy):
            group = sorted(
                (int(r["campaign"]), float(r["coverage"]))
                for r in rows
                if r["panel"] == panel and r["policy"] == policy
            )
            if [n for n, _ in group] != list(range(begin, begin + 16)):
                raise ValueError("Expected one outcome per pilot")
            return np.array([v for _, v in group])

        for arm in comparison:
            for control in ("extend", "uniform"):
                diff = values(arm) - values(control)
                half = (
                    t.ppf(1 - 0.025 / contrasts, len(diff) - 1)
                    * diff.std(ddof=1)
                    / np.sqrt(len(diff))
                )
                print(
                    panel,
                    arm,
                    control,
                    np.round([diff.mean(), diff.mean() - half, diff.mean() + half], 4),
                )
    power = lmt.diagnostics.discovery_power(
        [16, 96, 384], discordance=0.3, true_gain=0.1, family_size=10
    )
    print("Binary power", power.test_power)


def main(output):
    model_check()
    with output.open("x", newline="") as stream:
        writer = None
        for panel, begin, start, width in PANELS:
            results = []
            for campaign in range(begin, begin + 16):
                for row in run(panel, campaign, start, width):
                    if writer is None:
                        writer = csv.DictWriter(
                            stream, fieldnames=row, lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    results.append(row)
            for name in POLICIES:
                group = [r for r in results if r["policy"] == name]
                print(
                    panel,
                    name,
                    round(np.mean([r["coverage"] for r in group]), 5),
                    sum(r["fallback"] for r in group),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--report", action="store_true", help="Read a completed CSV without propagating"
    )
    args = parser.parse_args()
    if not args.report:
        main(args.output)
    report(args.output)
