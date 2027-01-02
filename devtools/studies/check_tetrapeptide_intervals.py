"""Generate matched tetrapeptide campaigns for the restart interval experiment.

Only a completed interval is eligible for selection. The first restart
is common to all schedules. Store each physical path once, even when a
different arm exposes only a prefix of it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyunitwizard as puw

import landscapemt as lmt

from .check_tetrapeptide_policies import SLOTS, WIDTH, base_seed

TRIALS = range(42, 51)
END = 1000
INTERVALS = (50, 190, 475, 950)
TIMES = tuple(sorted({0} | {t for step in INTERVALS for t in range(WIDTH, END, step)}))


def widths(interval):
    """Duration in saved intervals of each segment of one arm."""
    if interval is None:
        return (END,)
    if interval not in INTERVALS or (END - WIDTH) % interval:
        raise ValueError("Expected one of the planned restart intervals")
    return (WIDTH,) + (interval,) * ((END - WIDTH) // interval)


def layout():
    """Physical time of launch and duration for each stored trajectory pair."""
    durations = {0: END, WIDTH: END - WIDTH}
    for interval in INTERVALS:
        for t in range(WIDTH + interval, END, interval):
            if t in durations:
                raise ValueError("Only the pilot and first restart may be shared")
            durations[t] = interval
    return [(t, durations[t]) for t in TIMES]


def select(sizes, seed):
    """Draw two parents in local segment order, omitting every copied launch."""
    pool = np.array(
        [
            (2 * r + slot, frame)
            for r, size in enumerate(sizes)
            for slot in range(SLOTS)
            for frame in range(1, size + 1)
        ]
    )
    return lmt.sampling.select_starting_frames(
        pool, n_starts=SLOTS, seed=seed
    ).source_indices


def campaign(index, model, output):
    from . import check_tetrapeptide_duration as md

    peptide, topology, system, roots = model
    coords, parents = {}, {}

    def propagate(launches, start, length):
        seed = base_seed(index, TIMES.index(start))
        result = np.stack(
            [
                md.simulate(
                    system, parent, length, seed + 2 * slot + 1, seed + 2 * slot + 2
                )
                for slot, parent in enumerate(launches)
            ]
        )
        np.testing.assert_array_equal(result[:, 0], launches)
        return result

    coords[0] = propagate(np.stack([roots[1][0]] * SLOTS), 0, END)
    for interval in INTERVALS:
        sizes = widths(interval)
        history = list(coords[0][:, : WIDTH + 1])
        for r, t in enumerate(range(WIDTH, END, interval), 1):
            draws = select(sizes[:r], base_seed(index, TIMES.index(t)))
            launches = np.stack([history[seg][frame] for seg, frame in draws])
            if t == WIDTH and t in coords:
                np.testing.assert_array_equal(parents[t], draws)
                np.testing.assert_array_equal(coords[t][:, 0], launches)
            else:
                if t in coords:
                    raise ValueError("Unexpected reuse of another arm's path")
                parents[t] = draws
                coords[t] = propagate(
                    launches, t, END - WIDTH if t == WIDTH else interval
                )
            history.extend(coords[t][:, : interval + 1])

    # Keep time zero for every physical run. Measure in bounded batches.
    positions, angles, errors = [], [], []
    for t, length in layout():
        pair = coords[t]
        assert pair.shape == (SLOTS, length + 1, 42, 3)
        measured, error = md.measure_backbone(
            peptide, topology, pair.reshape(-1, 42, 3)
        )
        angles.append(measured.reshape(SLOTS, length + 1, 3, 2))
        errors.append(error)
        positions.append(pair)
    np.testing.assert_array_equal((angles[0][:, 0, :, 0] > 0) @ [4, 2, 1], md.LABELS[1])
    arrays = dict(
        campaign=index,
        layout=layout(),
        parents=np.stack([parents[t] for t in TIMES[1:]]),
    )
    for field, values, unit in (
        ("positions", np.concatenate(positions, axis=1), "nm"),
        ("angles", np.concatenate(angles, axis=1), "degree"),
        ("max_error", np.max(errors, axis=0), "degree"),
    ):
        rec = puw.QuantityRecord.from_quantity(puw.quantity(values, unit), field=field)
        arrays[field] = rec.values
        arrays[field + "_metadata"] = json.dumps(rec.to_metadata())
    with (output / f"{index}.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print("complete", index, "max error in degrees", np.max(errors), flush=True)


def generate(indices, output):
    if (
        not indices
        or len(set(indices)) != len(indices)
        or not set(indices) <= set(TRIALS)
    ):
        raise ValueError(f"Supply distinct campaign IDs in {TRIALS}")
    from . import check_tetrapeptide_duration as md

    output.mkdir()
    model = md.model()
    for index in indices:
        campaign(index, model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaigns", type=int, nargs="+", choices=TRIALS, required=True
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    generate(args.campaigns, args.output)
