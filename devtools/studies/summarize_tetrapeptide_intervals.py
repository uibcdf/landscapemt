"""Check the shared prefixes and export the restart interval experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyunitwizard as puw

import landscapemt as lmt

from ._quantities import read_values
from .check_tetrapeptide_intervals import (
    END,
    INTERVALS,
    SLOTS,
    TIMES,
    TRIALS,
    WIDTH,
    base_seed,
    layout,
    select,
    widths,
)
from .summarize_tetrapeptide_policies import DATA, STRIDE, write_rows


def physical_paths(values):
    """Split the frame axis, retaining every launch in column zero."""
    limits = np.cumsum([length + 1 for _, length in layout()])
    if values.shape[:2] != (SLOTS, limits[-1]):
        raise ValueError("Unexpected physical path lengths")
    return dict(zip(TIMES, np.split(values, limits[:-1], axis=1), strict=True))


def schedule(interval, paths, sources):
    """Expose only this schedule's prefix of each physical pair."""
    if interval is None:
        return [paths[0]], None
    launches = range(WIDTH, END, interval)
    blocks = [paths[0][:, : WIDTH + 1]] + [
        paths[t][:, : interval + 1] for t in launches
    ]
    parents = np.stack([sources[TIMES.index(t) - 1] for t in launches])
    return blocks, parents


def audit_draws(index, name, blocks, parents, angles):
    """Replay each selection and check its physical and angular copies."""
    lengths = [block.shape[1] - 1 for block in blocks]
    if sum(lengths) != END:
        raise ValueError("Unequal integration budget")
    for r, draws in enumerate(parents, 1):
        t = sum(lengths[:r])
        physical = TIMES.index(t)
        seed = base_seed(index, physical)
        np.testing.assert_array_equal(draws, select(lengths[:r], seed))
        for slot, (segment, frame) in enumerate(draws):
            source_round, source_slot = divmod(segment, SLOTS)
            if not (0 <= source_round < r and 1 <= frame <= lengths[source_round]):
                raise ValueError("Source outside this arm's eligible history")
            np.testing.assert_array_equal(
                blocks[r][slot, 0], blocks[source_round][source_slot, frame]
            )
            np.testing.assert_allclose(
                angles[r][slot, 0],
                angles[source_round][source_slot, frame],
                rtol=0,
                atol=1e-10,
            )
            yield dict(
                campaign=index,
                strategy=name,
                segment=SLOTS * r + slot,
                slot=slot,
                pair_index=physical,
                start_column=t,
                intervals=lengths[r],
                parent_segment=segment,
                parent_frame=frame,
                selection_seed=seed,
                draw_probability=1 / (SLOTS * t - slot),
                velocity_seed=seed + 2 * slot + 1,
                noise_seed=seed + 2 * slot + 2,
            )


def ordered_pair(visits):
    """Return segment IDs for first confirmed --- then +--, if in that order."""
    first = visits[visits[:, 1] == 0]
    second = visits[visits[:, 1] == 4]
    if first.size and second.size and first[0, 3] < second[0, 3]:
        return int(first[0, 0]), int(second[0, 0])
    return None


def trace_order(result, blocks):
    """Return one witness per route type, using -1 for absence."""
    within, ancestor, child = -1, -1, -1
    for segment, launch in enumerate(
        label for block in blocks for label in block[:, 0]
    ):
        own = result.visits[result.visits[:, 0] == segment]
        if launch == 2 and within < 0 and ordered_pair(own) is not None:
            within = segment
        if segment < SLOTS or child >= 0 or not np.any(own[:, 1] == 4):
            continue
        branch = lmt.diagnostics.trace_campaign_lineage(result, segment_id=segment)
        pair = ordered_pair(branch.visits)
        if pair is not None and pair[0] != pair[1] and pair[1] == segment:
            ancestor, child = pair
    return within, ancestor, child


def score(index, name, angles, parents):
    blocks = [(block[..., 0] > 0) @ [4, 2, 1] for block in angles]
    np.testing.assert_array_equal(blocks[0][:, 0], 2)
    row = dict(
        campaign=index,
        strategy=name,
        integration_steps=END * SLOTS * STRIDE,
        root_seed_base=base_seed(index, 0),
        selections=len(blocks) - 1,
    )
    for dwell in (3, 10):
        result = lmt.diagnostics.campaign_discovery(
            blocks,
            continuous=parents is None,
            n_basins=8,
            min_dwell=dwell,
            initially_visited=[2],
            parent_frames=parents,
        )
        first = result.first_confirmation
        hits = np.sort(first[first > 0])
        row[f"regions_{dwell}"] = result.n_discoveries + 1
        row[f"second_{dwell}"] = hits[0] if hits.size else -1
        row[f"third_{dwell}"] = hits[1] if hits.size >= 2 else -1
        same, ancestor, child = trace_order(result, blocks)
        row[f"same_segment_{dwell}"] = same
        row[f"ancestor_{dwell}"] = ancestor
        row[f"child_{dwell}"] = child
    return row


def summarize(inputs, output):
    files = [path for directory in inputs for path in directory.glob("*.npz")]
    if sorted(int(path.stem) for path in files) != list(TRIALS):
        raise ValueError("Require exactly one file per campaign, IDs 42 to 50")
    with np.load(DATA / "paths.npz", allow_pickle=False) as pilot:
        root = read_values(pilot, "positions", "nm")[pilot["run"] == 22][0]

    rows, ledger, maps = [], [], []
    fields = dict(angles=[], launch_positions=[], max_error=[])
    for path in sorted(files, key=lambda p: int(p.stem)):
        i = int(path.stem)
        with np.load(path, allow_pickle=False) as data:
            if data["campaign"].item() != i:
                raise ValueError("Campaign ID mismatch")
            np.testing.assert_array_equal(data["layout"], layout())
            positions = physical_paths(read_values(data, "positions", "nm"))
            np.testing.assert_array_equal(positions[0][:, 0], np.stack([root] * SLOTS))
            angles = read_values(data, "angles", "degree")
            error = read_values(data, "max_error", "degree")
            if np.any(np.abs(angles) > 180) or not np.all(
                (0 <= error) & (error < 0.002)
            ):
                raise ValueError("Torsions outside expected limits")
            measured = physical_paths(angles)
            sources = data["parents"]
            if (
                sources.shape != (len(TIMES) - 1, SLOTS, 2)
                or sources.dtype.kind not in "iu"
            ):
                raise ValueError("Invalid physical parent table")
            maps.append(sources)
            for interval in (None, *INTERVALS):
                name = "extend" if interval is None else f"uniform_{interval}"
                blocks, parents = schedule(interval, positions, sources)
                torsions, _ = schedule(interval, measured, sources)
                if tuple(block.shape[1] - 1 for block in blocks) != widths(interval):
                    raise ValueError("Unexpected schedule")
                if parents is not None:
                    ledger.extend(audit_draws(i, name, blocks, parents, torsions))
                rows.append(score(i, name, torsions, parents))
            fields["angles"].append(angles)
            fields["launch_positions"].append(
                np.stack([positions[t][:, 0] for t in TIMES])
            )
            fields["max_error"].append(error)

    arrays = dict(campaign_ids=list(TRIALS), layout=layout(), parents=np.stack(maps))
    for field, values in fields.items():
        unit = "nm" if field == "launch_positions" else "degree"
        rec = puw.QuantityRecord.from_quantity(
            puw.quantity(np.stack(values), unit), field=field
        )
        arrays[field] = rec.values
        arrays[field + "_metadata"] = json.dumps(rec.to_metadata())
    output.mkdir()
    write_rows(output / "intervals.csv", rows)
    write_rows(output / "interval_parents.csv", ledger)
    with (output / "intervals.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print(len(rows), "outcome rows,", len(ledger), "parent copies checked")
    print("Maximum angular errors in degrees", np.max(fields["max_error"], axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    summarize(args.inputs, args.output)
