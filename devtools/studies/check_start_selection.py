"""What does knowledge of the hidden coordinate add to a restart?

Fixed design: 48 new matched campaigns, 450,000 steps per strategy, no
interim decisions. Primary contrast: uniform minus balanced absolute error
in P(u >= 0 | -0.5 <= x < 0.5) against quadrature. Keep extension as a third
arm. Use all three paired contrasts for simultaneous 95% bounds, a minimum
useful gain of 0.02 and individual mean absolute error tolerance of 0.10.
"""

import argparse
from pathlib import Path

import numpy as np

import landscapemt as lmt

if __package__:
    from . import check_sampling_budget as protocol
else:
    import check_sampling_budget as protocol

CAMPAIGNS = range(1100, 1148)
STRATEGIES = ("extend", "uniform", "balanced")


def match_slots(uniform, balanced):
    """Keep shared frames in the same child slots without changing either set."""
    paired = uniform.copy()
    paired[~np.isin(uniform, balanced)] = balanced[~np.isin(balanced, uniform)]
    return paired


def sample_window(center, seed):
    """Fork one pilot, matching velocities and thermostat streams across restarts."""
    potential, initial = protocol.window(center)
    pilot, pilot_cost, _ = protocol.propagate(
        potential, initial, np.zeros_like(initial), protocol.PILOT, seed
    )
    positions = pilot.positions
    eligible = protocol.eligible_frames(positions, center)
    sources = np.argwhere(eligible)
    sources[:, 1] = (sources[:, 1] + 1) * protocol.STRIDE
    n = len(initial)
    # The uniform draw can see only the eligible IDs. Compute signs afterwards.
    select = lmt.sampling.select_starting_frames
    uniform = select(sources, n_starts=n, seed=seed + 20)
    signs = (positions[eligible] @ protocol.AXIS >= 0).astype(int)
    balanced = select(sources, n_starts=n, seed=seed + 30, strata=signs)
    paired = match_slots(uniform.indices, balanced.indices)
    fresh = np.random.default_rng(seed + 40).normal(size=initial.shape)
    last = np.column_stack((np.arange(n), np.full(n, protocol.PILOT)))
    data = dict(
        pilot=positions,
        pilot_velocities=pilot.velocities,
        eligible=eligible,
        restart_velocities=fresh,
        seeds=seed + 10 * np.arange(6),
        extend_parents=last,
        uniform_parents=uniform.source_indices,
        balanced_parents=sources[paired],
    )
    for name, draw in (("uniform", uniform), ("balanced", balanced)):
        probabilities = np.zeros_like(eligible, dtype=float)
        probabilities[eligible] = draw.inclusion_probabilities
        data[name + "_probabilities"] = probabilities

    costs = [pilot_cost]
    for name in STRATEGIES:
        paths, steps = data[name + "_parents"].T
        x = positions[paths, steps // protocol.STRIDE - 1]
        extend = name == "extend"
        child, cost, _ = protocol.propagate(
            potential,
            x,
            pilot.velocities[:, -1] if extend else fresh,
            protocol.EXTRA,
            seed + (10 if extend else 50),
        )
        data[name] = child.positions
        costs.append(cost)
    data["costs"] = np.array(costs)
    common = uniform.indices == paired
    np.testing.assert_array_equal(data["uniform"][common], data["balanced"][common])
    return data


def parent_summary(data, name):
    """Measure shared ancestry and post-discard similarity within each start sign."""
    paths, steps = data[name + "_parents"].T
    starts = data["pilot"][paths, steps // protocol.STRIDE - 1] @ protocol.AXIS >= 0
    child = data[name][:, protocol.DISCARD // protocol.STRIDE :]
    fraction = (child @ protocol.AXIS >= 0).mean(axis=1)
    i, j = np.triu_indices(len(paths), k=1)
    shared = paths[i] == paths[j]
    delta = np.abs(fraction[i] - fraction[j])
    # Compare both pair types within exactly the same window and starting sign.
    same, different = [], []
    for sign in (False, True):
        group = (starts[i] == sign) & (starts[j] == sign)
        if (group & shared).any() and (group & ~shared).any():
            same.append(delta[group & shared].mean())
            different.append(delta[group & ~shared].mean())
    return dict(
        even_windows=int(2 * starts.sum() == len(paths)),
        one_sided_windows=int(starts.all() or not starts.any()),
        shared_pairs=int(shared.sum()),
        matched_groups=len(same),
        same_gap_sum=sum(same),
        different_gap_sum=sum(different),
    )


def sample(campaign):
    windows = [
        sample_window(center, 100 * campaign + j)
        for j, center in enumerate(protocol.CENTERS)
    ]
    return {key: np.stack([w[key] for w in windows]) for key in windows[0]}


def analyze(campaign, arrays):
    costs = arrays["costs"].sum(axis=0)
    rows = []
    for i, name in enumerate(STRATEGIES, 1):
        steps = costs[0] + costs[i]
        assert steps == 450_000
        p, gap, ess = protocol.estimate(arrays[name], restrained=False)
        windows = [
            parent_summary({key: value[j] for key, value in arrays.items()}, name)
            for j in range(len(protocol.CENTERS))
        ]
        rows.append(
            dict(
                campaign=campaign,
                strategy=name,
                steps=steps,
                estimate=p,
                gap=gap,
                effective_count=ess,
                **{key: sum(w[key] for w in windows) for key in windows[0]},
            )
        )
    return rows


def main(output=None):
    if output:
        output.mkdir()
    rows = []
    for campaign in CAMPAIGNS:
        arrays = sample(campaign)
        if output:
            np.savez_compressed(output / f"{campaign}.npz", **arrays)
        rows.extend(analyze(campaign, arrays))
    report = protocol.compare(rows)
    if output:
        protocol.write_estimates(output, rows)
    print("Campaigns", len(report.campaign_ids), "target", report.reference_probability)
    for i, name in enumerate(report.strategy_names):
        arm = [r for r in rows if r["strategy"] == name]
        worst = np.argmax(report.absolute_errors[:, i])
        print(
            name,
            "mean",
            report.estimates[:, i].mean(),
            "MAE",
            report.mean_errors[i],
            report.error_intervals[i],
            report.accuracy[i],
            "worst",
            report.absolute_errors[worst, i],
            report.campaign_ids[worst],
        )
        for key in ("gap", "effective_count"):
            print(key, np.percentile([r[key] for r in arm], [0, 50, 100]))
        print(
            {
                key: float(sum(r[key] for r in arm))
                for key in arm[0]
                if key.endswith(("_windows", "_pairs", "_groups", "_sum"))
            }
        )
        for j in range(i + 1, len(report.strategy_names)):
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
