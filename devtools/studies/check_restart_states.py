"""Measure restart availability using the fine observations of four Aib9 paths."""

import numpy as np

from landscapemt import diagnostics, kinetics, sampling

from .summarize_aib9_reference import DATA

POLICIES = ("uniform", "least_counts", "fast")
DWELL = 101
HORIZONS = (1, 2, 5, 10, 20, 30, 40, 50)


def sources(rows, stride, offset=0):
    frames = np.arange(offset or stride, rows.shape[1], stride)
    return np.column_stack(
        (np.repeat(np.arange(len(rows)), len(frames)), np.tile(frames, len(rows)))
    )


def candidates(rows, stride=50, offset=0):
    return diagnostics.restart_candidates(
        rows,
        source_indices=sources(rows, stride, offset),
        n_basins=32,
        min_dwell=DWELL,
        initially_visited=[0, 31],
    )


def availability(rows, stride, offset=0):
    result = candidates(rows, stride, offset)
    labels = result.discovery.visits[:, 1]
    keep = ~np.isin(labels, [0, 31])
    selected = keep & result.eligible
    return (
        np.unique(labels[selected & result.first]).size,
        np.unique(labels[selected]).size,
        int(selected.sum()),
        int(keep.sum()),
    )


def select(policy, path, row, frames, seed):
    """Count eligible states in each observed cell. Direct FAST at the opposite helix."""
    pool = np.column_stack((np.full(len(frames), path), frames))
    if policy == "uniform":
        return sampling.select_starting_frames(pool, n_starts=1, seed=seed)
    cells = row[frames]
    options = {}
    if policy == "fast":
        labels = np.unique(cells)
        bits = (labels[:, None] >> np.arange(5)) & 1
        goal = bits.mean(axis=1)
        if path >= 2:
            goal = 1 - goal
        options = dict(
            goal_scores=goal,
            scaled_distances=np.count_nonzero(
                bits[:, None, :] != bits[None, :, :], axis=2
            ).astype(float),
        )
    return sampling.select_adaptive_frames(
        pool, cells=cells, policy=policy, n_starts=1, seed=seed, **options
    )


def audit(rows):
    """Compare the same seeds with all saved states or one state per sustained visit."""
    outcomes = []
    for ns in HORIZONS:
        prefix = rows[:, : ns * 5000 + 1]
        result = candidates(prefix)
        eligible = result.source_indices
        for i, row in enumerate(prefix):
            saved = np.arange(50, len(row), 50)
            sustained = eligible[eligible[:, 0] == i, 1]
            for policy in POLICIES:
                picks = []
                for frames in (saved, sustained):
                    if not len(frames):
                        picks.append(-1)
                        continue
                    draw = select(policy, i, row, frames, 1100000 + i)
                    frame = int(draw.source_indices[0, 1])
                    assert frame in frames
                    picks.append(frame)
                outcomes.append((ns, i, policy, len(sustained), *picks))
    return outcomes


def inversion(cores):
    """Vary the hypothetical storage clock without changing the fine endpoint test."""
    paths = [
        kinetics.StateTrajectory(i, r, np.arange(len(r))) for i, r in enumerate(cores)
    ]
    events = kinetics.extract_passages(
        paths, endpoints=(0, 31), dt="0.2 ps", min_dwell=DWELL
    )
    (event,) = events.passages
    row = cores[event.trajectory_index]
    offsets = np.arange(50)
    saved = event.confirmation + (offsets - event.confirmation) % 50
    usable = [np.all(row[event.confirmation : f + 1] == event.route[-1]) for f in saved]
    return event, offsets[usable]


def power():
    counts = np.arange(4, 401, 4)
    for discordance in (0.2, 0.3, 0.5):
        result = diagnostics.discovery_power(
            counts, discordance=discordance, true_gain=0.15, family_size=4, min_gain=0.1
        )
        j = np.flatnonzero(result.decision_power >= 0.8)[0]
        yield discordance, int(counts[j]), float(result.decision_power[j])


def report():
    with np.load(DATA / "continuation.npz", allow_pickle=False) as data:
        rows, cores = data["labels"], data["cores"]
    for stride in (5, 10, 25, 50, 100):
        print("grid ps", stride / 5, availability(rows, stride))
    print("R2 core offsets", inversion(cores)[1])
    offsets = np.array([availability(rows, 50, i) for i in range(50)])
    print("10 ps ranges", offsets.min(axis=0), offsets.max(axis=0))
    results = audit(rows)
    for policy in POLICIES:
        selected = [(i, a, b) for _, i, p, _, a, b in results if p == policy]
        print(
            policy,
            "empty",
            sum(b < 0 for _, a, b in selected),
            "same frame",
            sum(a == b for _, a, b in selected),
            "same label",
            sum(rows[i, a] == rows[i, b] for i, a, b in selected if b >= 0),
        )
    print("Power", list(power()))


if __name__ == "__main__":
    report()
