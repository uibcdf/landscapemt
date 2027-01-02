"""Compare three responses to start dependence on a fresh, matched pilot.

Fixed design: 16 campaigns, 450,000 steps per strategy per campaign,
absolute error in P(u >= 0 | -0.5 <= x < 0.5) against quadrature.
Individual 95% upper limit below 0.10 for accuracy, paired simultaneous
lower limits above 0.02 against both alternatives for relative preference.
"""

import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

import landscapemt as lmt

if __package__:
    from .check_hidden_coordinate import (
        AXIS,
        CENTERS,
        SPRING,
        STARTS,
        reference,
        window,
    )
else:
    from check_hidden_coordinate import AXIS, CENTERS, SPRING, STARTS, reference, window

CAMPAIGNS = range(900, 916)
STRATEGIES = ("extend", "restart", "restrain")
PILOT, EXTRA, DISCARD, STRIDE = 5000, 10000, 2000, 100
K_U = 8.0
TOLERANCE, MIN_GAIN = 0.10, 0.02


def second_bias():
    return lmt.benchlab.CustomPotential(
        "0.5*k*sq(c*x+s*y)",
        variables=("x", "y"),
        parameters={"k": K_U, "c": AXIS[0], "s": AXIS[1]},
    )


def eligible_frames(positions, center):
    """Return the common candidate mask using only x and pilot time."""
    steps = STRIDE * np.arange(1, positions.shape[1] + 1)
    return (steps > DISCARD) & (steps < PILOT) & (abs(positions[..., 0] - center) < 0.5)


def select_starts(positions, center, seed):
    """Draw distinct earlier pilot frames near the center, balancing signs if possible."""
    eligible = eligible_frames(positions, center)
    if eligible.sum() < len(STARTS):
        raise ValueError(
            f"Insufficient distinct starts at center {center}, seed {seed}"
        )
    draw = lmt.sampling.select_starting_frames(
        np.argwhere(eligible),
        n_starts=len(STARTS),
        strata=(positions[eligible] @ AXIS >= 0).astype(int),
        seed=seed,
    )
    return draw.source_indices, draw.inclusion_probabilities[draw.indices], eligible


def propagate(potential, x, v, steps, seed):
    start = process_time()
    run = lmt.benchlab.integrate_langevin(
        potential,
        x,
        initial_velocities=v,
        n_steps=steps,
        dt=0.01,
        kT=1,
        damping=2,
        integrator="baoab",
        save_every=STRIDE,
        include_initial=False,
        save_velocities=steps == PILOT,
        seed=seed,
        n_threads=1,
    )
    elapsed = process_time() - start
    np.testing.assert_allclose(run.times, np.arange(STRIDE, steps + 1, STRIDE) * 0.01)
    return run, run.metadata["n_steps"] * run.n_trajectories, elapsed


def sample(campaign):
    """Keep the full parent mapping and fresh branch seeds, with no stitched paths."""
    bias = second_bias()
    arrays = {}
    costs = np.zeros(1 + len(STRATEGIES), dtype=int)
    seconds = np.zeros_like(costs, dtype=float)
    for j, center in enumerate(CENTERS):
        seed = 100 * campaign + j
        base, initial = window(center)
        pilot, steps, cpu = propagate(
            base, initial, np.zeros_like(initial), PILOT, seed
        )
        costs[0] += steps
        seconds[0] += cpu
        positions, velocities = pilot.positions, pilot.velocities
        parents, probabilities, eligible = select_starts(positions, center, seed + 40)
        chosen = positions[tuple(parents.T)]
        fresh = np.random.default_rng(seed + 50).normal(size=chosen.shape)
        last = np.column_stack((np.arange(len(initial)), np.full(len(initial), PILOT)))

        data = dict(
            pilot=positions,
            pilot_velocities=velocities,
            eligible=eligible,
            restart_probabilities=probabilities,
            restart_velocities=fresh,
            seeds=seed + 10 * np.arange(6),
        )
        for i, name in enumerate(STRATEGIES, start=1):
            x, v = positions[:, -1], velocities[:, -1]
            data[name + "_parents"] = last
            if name == "restart":
                x, v = chosen, fresh
                data[name + "_parents"] = np.column_stack(
                    (parents[:, 0], (parents[:, 1] + 1) * STRIDE)
                )
            potential = base + bias if name == "restrain" else base
            run, steps, cpu = propagate(potential, x, v, EXTRA, seed + 10 * i)
            costs[i] += steps
            seconds[i] += cpu
            data[name] = run.positions
        for key, value in data.items():
            arrays.setdefault(key, []).append(value)
    return {k: np.stack(v) for k, v in arrays.items()}, costs, seconds


def estimate(trajectories, restrained):
    """Fit one campaign and cross-check the conditional ratio and its sources."""
    kept = trajectories[:, :, DISCARD // STRIDE :]
    windows, paths, frames = np.indices(kept.shape[:3]).reshape(3, -1)
    source = np.column_stack(
        (windows * len(STARTS) + paths, DISCARD + STRIDE * (frames + 1))
    )
    points = kept.reshape(-1, 2)
    x, u = points[:, 0], points @ AXIS
    reduced = 0.5 * SPRING * (x - CENTERS[:, None]) ** 2
    if restrained:
        energy, grad = second_bias().energy_and_gradient(points)
        extra = 0.5 * K_U * u**2
        np.testing.assert_allclose(energy, extra, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grad, K_U * u[:, None] * AXIS, rtol=0, atol=1e-12)
        reduced += extra
    fit = lmt.reweighting.mbar_weights(
        reduced, np.bincount(windows), np.zeros_like(x), min_overlap=0.05
    )
    options = dict(kT=1.0, uncertainty=None, source_indices=source)
    outcomes = lmt.equilibrium.basin_populations(
        u,
        {"negative": lambda a: a < 0, "positive": lambda a: a >= 0},
        weights=fit.weights,
        weight_source="pymbar.MBAR",
        **options,
    )
    strip = lmt.equilibrium.basin_populations(x, {"middle": (-0.5, 0.5)}, **options)
    result = lmt.diagnostics.conditional_populations(
        outcomes,
        given=strip,
        groups=np.zeros(len(x), dtype=int),
        min_effective_count=20,
    )
    inside = (x >= -0.5) & (x < 0.5)
    np.testing.assert_array_equal(result.sources(0, "middle"), source[inside])
    p = result.populations["positive"][0, 0]
    np.testing.assert_allclose(
        p, np.average(u[inside] >= 0, weights=fit.weights[inside]), rtol=0, atol=1e-12
    )
    return p, fit.overlap, result.effective_sample_size[0, 0]


def compare(rows):
    """Use the same conditional target and decision thresholds in both studies."""
    return lmt.diagnostics.compare_sampling_strategies(
        [r["estimate"] for r in rows],
        strategies=[r["strategy"] for r in rows],
        campaign_ids=[r["campaign"] for r in rows],
        integration_steps=[r["steps"] for r in rows],
        reference_probability=reference(1.0),
        tolerance=TOLERANCE,
        min_gain=MIN_GAIN,
    )


def write_estimates(output, rows):
    with (output / "estimates.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(output=None):
    if output:
        output.mkdir()
    rows = []
    timings = []
    for campaign in CAMPAIGNS:
        arrays, costs, seconds = sample(campaign)
        timings.append(seconds)
        if output:
            np.savez_compressed(output / f"{campaign}.npz", **arrays, costs=costs)
        for i, name in enumerate(STRATEGIES, start=1):
            budget = costs[0] + costs[i]
            assert budget == 450_000
            p, gap, ess = estimate(arrays[name], name == "restrain")
            rows.append(
                dict(
                    campaign=campaign,
                    strategy=name,
                    steps=budget,
                    estimate=p,
                    gap=gap,
                    effective_count=ess,
                )
            )
    report = compare(rows)
    if output:
        write_estimates(output, rows)
    print("Target", report.reference_probability, "campaigns", report.campaign_ids)
    print("Estimates", report.strategy_names, report.estimates, sep="\n")
    print(
        "Integration CPU ms (pilot and branches), quartiles",
        np.percentile(timings, [25, 50, 75], axis=0) * 1000,
    )
    for i, name in enumerate(report.strategy_names):
        arm = [r for r in rows if r["strategy"] == name]
        print(
            name,
            "mean",
            report.estimates[:, i].mean(),
            "absolute error",
            report.mean_errors[i],
            report.error_intervals[i],
            report.accuracy[i],
        )
        print(
            "gap range",
            np.percentile([r["gap"] for r in arm], [0, 100]),
            "effective count",
            np.percentile([r["effective_count"] for r in arm], [0, 50, 100]),
        )
        for j in range(i):
            print(
                "gain over",
                report.strategy_names[j],
                report.mean_gains[i, j],
                report.gain_intervals[i, j],
            )
    print("Leader", report.leading_strategy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for replay files")
    main(parser.parse_args().output)
