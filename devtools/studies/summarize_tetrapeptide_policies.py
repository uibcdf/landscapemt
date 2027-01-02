"""Verify a complete set of paired campaigns and export the BenchLab evidence.

Requires only LandscapeMT core dependencies. Keep the continuous paths and
the short children separate so a reset can never become a trajectory join.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import landscapemt as lmt

from ._quantities import put, read_values
from .check_tetrapeptide_policies import (
    COMPARISON,
    CONTROLS,
    SLOTS,
    WIDTH,
    base_seed,
)

DATA = (
    Path(__file__).resolve().parents[2]
    / "docs/content/benchlab/molecular/alanine_tetrapeptide"
)
STARTS = ("---", "-+-")
STRIDE = 500
PREFIXES = (250, 500, 750, 1000)


def unpack(values, panel=COMPARISON):
    root = SLOTS * (panel.horizon + 1)
    return (
        values[:root].reshape(SLOTS, panel.horizon + 1, *values.shape[1:]),
        values[root:].reshape(
            len(panel.strategies) - 1, panel.rounds, SLOTS, WIDTH + 1, *values.shape[1:]
        ),
    )


def audit_parents(
    index, data, starts, controls, children, roots, restarts, panel=COMPARISON
):
    """Check exact Cartesian copies and match every launch to an eligible frame."""
    parents, probs = data["parents"], data["draw_probabilities"]
    shape = (len(panel.strategies) - 1, panel.rounds, SLOTS)
    if (
        parents.shape != (*shape, 2)
        or probs.shape != shape
        or not np.all((probs > 0) & (probs <= 1))
    ):
        raise ValueError("Invalid parent ledger")
    np.testing.assert_array_equal(controls[:, 0], np.stack([starts] * SLOTS))
    for arm, name in enumerate(panel.strategies[1:]):
        history = list(controls[:, : WIDTH + 1])
        angles = list(roots[:, : WIDTH + 1])
        for r, draws in enumerate(parents[arm]):
            if len(np.unique(draws, axis=0)) != SLOTS:
                raise ValueError("Duplicate frame in one batch")
            seed = base_seed(index, r + 1)
            for slot, (segment, frame) in enumerate(draws):
                if not (0 <= segment < len(history) and 1 <= frame <= WIDTH):
                    raise ValueError("Ineligible source frame")
                np.testing.assert_array_equal(
                    children[arm, r, slot, 0], history[segment][frame]
                )
                np.testing.assert_allclose(
                    restarts[arm, r, slot, 0],
                    angles[segment][frame],
                    rtol=0,
                    atol=1e-10,
                )
                yield dict(
                    start=STARTS[panel.start(index)],
                    campaign=index,
                    strategy=name,
                    round=r + 1,
                    slot=slot,
                    parent_segment=segment,
                    parent_frame=frame,
                    draw_probability=probs[arm, r, slot],
                    selection_seed=seed,
                    velocity_seed=seed + 2 * slot + 1,
                    noise_seed=seed + 2 * slot + 2,
                )
            history.extend(children[arm, r])
            angles.extend(restarts[arm, r])


def outcomes(index, roots, restarts, panel=COMPARISON):
    start = panel.start(index)
    known = (0, 2)[start]
    controls = (roots[..., 0] > 0) @ [4, 2, 1]
    children = (restarts[..., 0] > 0) @ [4, 2, 1]
    np.testing.assert_array_equal(controls[:, 0], known)
    continuous = np.stack(
        [controls[:, i : i + WIDTH + 1] for i in range(0, panel.horizon, WIDTH)]
    )
    for arm, name in enumerate(panel.strategies):
        extend = arm == 0
        labels = (
            continuous
            if extend
            else np.concatenate((continuous[:1], children[arm - 1]))
        )
        horizons = PREFIXES if panel == CONTROLS else (panel.horizon,)
        for horizon in horizons:
            row = dict(
                start=STARTS[start],
                campaign=index,
                strategy=name,
                integration_steps=horizon * SLOTS * STRIDE,
                root_seed_base=base_seed(index, 0),
            )
            # Truncate first. A later continuation must never resolve an
            # unfinished visit in the data for a shorter prefix.
            row.update(
                score(labels[: horizon // WIDTH], extend, known, panel == CONTROLS)
            )
            yield row


def score(labels, extend, known, calibration):
    row = {}
    options = dict(continuous=extend, n_basins=8, initially_visited=[known])
    if calibration:
        row["path_intervals"] = len(labels) * WIDTH
    for dwell in (3, 10):
        result = lmt.diagnostics.campaign_discovery(labels, min_dwell=dwell, **options)
        first = result.first_confirmation
        new = first[first > 0]
        row[f"first_{dwell}"] = int(new.min()) if new.size else -1
        row[f"regions_{dwell}"] = result.n_discoveries + 1
        if calibration:
            status = result.pending_visits[:, 4]
            row[f"pending_{dwell}"] = len(status)
            row[f"completed_{dwell}"] = np.count_nonzero(status > 0)
            row[f"exited_{dwell}"] = np.count_nonzero(status == 0)
            row[f"censored_{dwell}"] = np.count_nonzero(status < 0)
        elif dwell == 3:
            for end in range(WIDTH, len(labels) * WIDTH + 1, WIDTH):
                row[f"regions_at_{end}"] = round(8 * result.coverage[end])
    if calibration:
        return row
    # Sensitivity only. Forgetting the copied label allows the very
    # first post-launch observation to start a visit in that region.
    if extend:
        row["first_allow_residence"] = row["first_3"]
    else:
        relaxed = labels.copy()
        relaxed[1:, :, 0] = -1
        result = lmt.diagnostics.campaign_discovery(relaxed, min_dwell=3, **options)
        new = result.first_confirmation[result.first_confirmation > 0]
        row["first_allow_residence"] = int(new.min()) if new.size else -1
    return row


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(inputs, output, panel=COMPARISON):
    files = [path for directory in inputs for path in directory.glob("*.npz")]
    if sorted(int(path.stem) for path in files) != list(panel.trials):
        raise ValueError(f"Require exactly one file per campaign ID in {panel.trials}")
    with np.load(DATA / "paths.npz", allow_pickle=False) as pilot:
        xyz = read_values(pilot, "positions", "nm")
        starts = [xyz[pilot["run"] == run][0] for run in (0, 22)]
    records, ledger = [], []
    fields = dict(
        control_angles=[], restart_angles=[], launch_positions=[], max_error=[]
    )
    for path in sorted(files, key=lambda p: int(p.stem)):
        i = int(path.stem)
        with np.load(path, allow_pickle=False) as data:
            if data["campaign"].item() != i or data["start"].item() != panel.start(i):
                raise ValueError("Campaign or start mismatch")
            np.testing.assert_array_equal(data["strategies"], panel.strategies)
            angles = read_values(data, "angles", "degree")
            error = read_values(data, "max_error", "degree")
            if np.any(np.abs(angles) > 180) or not np.all(
                (error >= 0) & (error < 0.002)
            ):
                raise ValueError("Torsions outside expected limits")
            roots, restarts = unpack(angles, panel)
            controls, children = unpack(read_values(data, "positions", "nm"), panel)
            ledger.extend(
                audit_parents(
                    i,
                    data,
                    starts[panel.start(i)],
                    controls,
                    children,
                    roots,
                    restarts,
                    panel,
                )
            )
            records.extend(outcomes(i, roots, restarts, panel))
            fields["control_angles"].append(roots)
            fields["restart_angles"].append(restarts)
            fields["launch_positions"].append(children[:, :, :, 0].copy())
            fields["max_error"].append(error)

    arrays = dict(campaign_ids=list(panel.trials), strategies=panel.strategies)
    for field, rows in fields.items():
        unit = "nm" if field == "launch_positions" else "degree"
        put(arrays, field, np.stack(rows), unit)
    output.mkdir()
    calibration = panel == CONTROLS
    write_rows(output / ("controls.csv" if calibration else "policies.csv"), records)
    write_rows(
        output / ("control_parents.csv" if calibration else "parents.csv"), ledger
    )
    with (output / ("controls.npz" if calibration else "comparison.npz")).open(
        "xb"
    ) as stream:
        np.savez_compressed(stream, **arrays)
    print(len(records), "outcome rows,", len(ledger), "parent copies checked")
    print(
        "Maximum absolute errors in degrees for phi and psi",
        np.max(fields["max_error"], axis=0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--controls", action="store_true", help="Two controls, IDs 24 to 41"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    summarize(args.inputs, args.output, CONTROLS if args.controls else COMPARISON)
