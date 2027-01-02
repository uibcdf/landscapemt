"""AdaptiveBandit on the hierarchical funnel with two sources of state mass.

Primary contrast: mean six-basin coverage from a after 18,000 steps on
pilots 5000..5047. Require both paired simultaneous 95% lower bounds for
the online policy versus extension and uniform restart to exceed 0.05.
Change only the mass source in a matched quadrature control. On pilots
5100..5147 start from f and describe arrival in a at the same budget.
Fix c=1 in reduced units, with no goal or pseudocounts, for both starts.
"""

import argparse
import csv
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

import landscapemt as lmt

if __package__:
    from . import check_adaptive_sampling as study
else:
    import check_adaptive_sampling as study

PILOTS = {"a": range(5000, 5048), "f": range(5100, 5148)}
INITIAL = {"a": 0, "f": 5}
EXPLORATION = 1.0
WIDTH = study.STEPS // study.STRIDE


def online_masses(sources, cells):
    """Symmetrize counts on a separate model graph, never the physical record."""
    rows = cells.reshape(-1, WIDTH)
    np.testing.assert_array_equal(sources[:, 0], np.repeat(np.arange(len(rows)), WIDTH))
    frames = sources[:, 1].reshape(rows.shape)
    runs = [
        lmt.kinetics.StateTrajectory(i, row, frames[i]) for i, row in enumerate(rows)
    ]
    mapped = lmt.kinetics.build_transition_network(runs, dt=0.003 * study.STRIDE)
    graph = mapped.network.copy()
    graph.add_trajectories([row[::-1] for row in mapped.state_ids])
    assert graph.n_transitions == 2 * len(rows) * (WIDTH - 1)
    model = graph.to_stochastic_network()
    # With symmetric edge weights the normalized row sums are stationary.
    mass = model.get_origin_probabilities()
    np.testing.assert_allclose(model.propagate(mass), mass, rtol=1e-12, atol=0)
    return mass[np.argsort(model.original_ids)]


@lru_cache(maxsize=512)
def cell_integral(i, j, order):
    """Integrate the known Boltzmann factor over just one occupied square."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    grid = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2)
    points = 0.4 * (np.array([i, j]) + (grid + 1) / 2)
    energies = lmt.benchlab.HierarchicalFunnel2D().energy(points)
    return 0.2**2 * np.dot(np.outer(weights, weights).ravel(), np.exp(-energies / 0.9))


def reference_masses(centers):
    """Boltzmann masses conditional on the currently occupied grid cells."""

    def masses(order):
        integrals = np.array([cell_integral(i, j, order) for i, j in centers])
        return integrals / integrals.sum()

    mass = masses(32)
    np.testing.assert_allclose(masses(16), mass, rtol=1e-8, atol=1e-14)
    return mass


def choose(sources, cells, centers, seed, *, reference):
    mass = reference_masses(centers) if reference else online_masses(sources, cells)
    return lmt.sampling.select_adaptive_frames(
        sources,
        cells=cells,
        policy="adaptive_bandit",
        state_probabilities=mass,
        exploration=EXPLORATION,
        n_starts=study.PATHS,
        seed=seed,
    )


SELECTORS = {
    "adaptive_bandit": (6, partial(choose, reference=False)),
    "reference_bandit": (6, partial(choose, reference=True)),
}


def policies(start):
    # The previous FAST goal points towards decreasing x, away from a when starting at f.
    directed = ("fast",) if start == "a" else ()
    return ("extend", "uniform", "least_counts", *directed, *SELECTORS)


def run(start, campaign_id):
    return study.campaign(
        "funnel",
        campaign_id,
        policies(start),
        initial_basin=INITIAL[start],
        selectors=SELECTORS,
    )


def main(start, output):
    output.mkdir()
    rows = []
    for campaign_id in PILOTS[start]:
        arms = run(start, campaign_id)
        online, reference = (arms[key] for key in SELECTORS)
        np.testing.assert_array_equal(online["positions"][0], reference["positions"][0])
        np.testing.assert_array_equal(online["seeds"], reference["seeds"])
        # Compare probability sources only on the pilot, before histories diverge.
        tv = 0.5 * np.abs(online["round_1_masses"] - reference["round_1_masses"]).sum()
        shared = len(
            set(map(tuple, online["parents"][0]))
            & set(map(tuple, reference["parents"][0]))
        )
        np.savez_compressed(
            output / f"{campaign_id}.npz",
            **{
                f"{name}_{k}": v for name, data in arms.items() for k, v in data.items()
            },
        )
        for name, data in arms.items():
            row = study.measure(
                "funnel", campaign_id, name, data, initial_basin=INITIAL[start]
            )
            rows.append(dict(row, pilot_model_tv=tv, pilot_shared_parents=shared))

    with (output / f"bandit_{start}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if start == "a":
        study.report(rows, ("adaptive_bandit",), policies(start))
    else:
        for name in policies(start):
            subset = [row for row in rows if row["strategy"] == name]
            first = np.array([row["first_0"] for row in subset])
            print(
                name,
                "pilot hits",
                np.sum((first > 0) & (first <= 2000)),
                "all hits",
                np.sum(first > 0),
                "mean coverage",
                np.mean([row["coverage_8"] for row in subset]),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", choices=PILOTS, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    main(args.start, args.output)
