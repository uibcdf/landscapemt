"""Publish compact observations after checking every local restart and frame."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from landscapemt import diagnostics, kinetics

from ._quantities import put, read_values
from .check_molecular_policies import aib_parents
from .run_aib9_pairs import BLOCKS, proposal, score, verified_pairs
from .summarize_aib9_reference import (
    CHUNKS,
    DATA,
    DT,
    LIMIT,
    MANIFEST,
    N_ATOMS,
    NAMES,
    ROWS,
    SAVE,
    STRIDE,
    parent_states,
    read_path,
)


def worker_times(folder, data, target):
    """Include setup and checkpoint overhead. Keep retries in the recorded cost."""
    file = folder / "workers.jsonl"
    if not file.exists():
        return
    workers = [json.loads(row) for row in file.read_text().splitlines()]
    # A shorter matched export can be requested after more work has run.
    # Keep every attempt through the last matching completion, in exit order.
    finished = set()
    for stop, row in enumerate(workers, 1):
        if (
            row["unit"] != "s"
            or not np.isfinite(row["start_epoch"])
            or not np.isfinite(row["elapsed"])
            or row["elapsed"] <= 0
            or row["path"] not in range(len(NAMES))
        ):
            raise ValueError(
                "Expected a known path and finite worker timing in seconds"
            )
        if row["target"] == target and row["exit"] == 0:
            finished.add(row["path"])
        if len(finished) == len(NAMES):
            workers = workers[:stop]
            break
    else:
        raise ValueError("No complete worker record at the requested horizon")
    for i in range(len(NAMES)):
        path = [row for row in workers if row["path"] == i]
        occupied = sum(row["elapsed"] for row in path)
        if "child_sample_times" in data:
            sampled = sum(
                read_values(data, t + "sample_times", "s")[i].sum()
                for t in ("", "child_")
            )
        else:
            sampled = read_values(data, "sample_times", "s")[i, CHUNKS:].sum()
        if occupied < sampled:
            raise ValueError("Worker duration must cover the accepted sampling time")
    for name in ("path", "device_index", "exit", "target"):
        data["worker_" + name] = np.array([row[name] for row in workers])
    starts = np.array([row["start_epoch"] for row in workers])
    put(data, "worker_offsets", starts - starts.min(), "s")
    put(data, "worker_times", np.array([row["elapsed"] for row in workers]), "s")


def compact(data, runs, tag, block):
    """Preserve the full observation cadence for labels and all launchable torsions."""

    def stack(field):
        return np.stack([row[field] for row in runs])

    for field in ("labels", "cores", "restored", "seeds", "parent_sha256", "mesh"):
        data[tag + field] = stack(field)
    data[tag + "steps"] = np.arange(stack("labels").shape[1]) * STRIDE
    eligible = np.arange(SAVE, len(data[tag + "steps"]), SAVE)
    data[tag + "eligible"] = eligible
    put(data, tag + "eligible_angles", stack("angles")[:, eligible], "rad")
    put(data, tag + "sample_times", stack("elapsed"), "s")
    put(data, tag + "max_angle_error", stack("max_angle_error"), "rad")
    put(data, tag + "launch_gap", stack("launch_gap"), "kJ/mol")
    data[tag + "launch_relative_rms"] = stack("relative")
    drift = diagnostics.npt_block_drift(
        puw.quantity(stack("temperatures"), "K"),
        puw.quantity(stack("volumes"), "nm**3"),
        puw.quantity(stack("potential"), "kJ/mol"),
        block_size=block,
        n_atoms=N_ATOMS,
    )
    data[tag + "thermal_ends"] = drift.block_ends
    data[tag + "volume_changes"] = drift.volume_changes
    for field, u in [
        ("mean_temperature", "K"),
        ("mean_potential_energy", "kJ/mol"),
        ("mean_volume", "nm**3"),
    ]:
        put(data, tag + field, puw.get_value(getattr(drift, field), to_unit=u), u)


def pack(folder, output, prefix, *, blocks=None):
    data = dict(names=NAMES, n_atoms=N_ATOMS)
    put(data, "dt", np.array(DT), "ps")
    put(data, "relaxation", np.array(100.0), "ps")
    put(data, "thermostat", np.array(500.0), "K")
    put(data, "pressure", np.array(1.0), "bar")
    if prefix is None:
        if blocks is not None:
            raise ValueError("Only a reference continuation has a variable horizon")
        paths, children, frames = verified_pairs(folder)
        data["parent_frames"] = np.array(frames)
        data["selection_seeds"] = np.arange(1021001, 1021005)
        compact(data, paths, "", ROWS)
        compact(data, children, "child_", ROWS)
        for i, frame in enumerate(frames):
            assert int(proposal(i).replay().source_indices[0, 1]) == frame
            for key in ("labels", "cores"):
                np.testing.assert_array_equal(paths[i][key][frame], children[i][key][0])
        pilot = np.stack([p["angles"][: BLOCKS * ROWS + 1] for p in paths])
        data["proposals"] = aib_parents(pilot, np.arange(SAVE, pilot.shape[1], SAVE))
        np.testing.assert_array_equal(data["proposals"][:, 0], frames)
    else:
        blocks = LIMIT if blocks is None else blocks
        if blocks <= CHUNKS or blocks > LIMIT or blocks % 10:
            raise ValueError("Specify whole ns after the 10 ns prefix up to 50 ns")
        parent = parent_states()
        paths = [read_path(folder, i, parent, blocks, prefix=prefix) for i in range(4)]
        compact(data, paths, "", 10 * ROWS)
        data["planned_blocks"] = LIMIT
        data["completed_blocks"] = blocks
        data["prefix_manifest"] = MANIFEST
        data["prefix_sha256"] = hashlib.sha256(
            (DATA / "reference.npz").read_bytes()
        ).hexdigest()
        with np.load(DATA / "reference.npz", allow_pickle=False) as old:
            for key in ("cores", "labels"):
                np.testing.assert_array_equal(
                    data[key][:, : CHUNKS * ROWS + 1], old[key]
                )
            np.testing.assert_array_equal(
                data["sample_times"][:, :CHUNKS], read_values(old, "elapsed", "s")
            )
            for timing in ("start_offsets", "wall_times"):
                put(data, "prefix_" + timing, read_values(old, timing, "s"), "s")
    for key in ("platform", "version", "precision", "device"):
        data[key] = paths[0][key]
        for row in paths + children if prefix is None else paths:
            np.testing.assert_array_equal(row[key], data[key])
    worker_times(folder, data, 3 * BLOCKS if prefix is None else blocks)
    with output.open("xb") as f:
        np.savez_compressed(f, **data)


def report(path):
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    dt = float(read_values(data, "dt", "ps")) * STRIDE
    pairs = "parent_frames" in data
    if "worker_times" in data:
        t = read_values(data, "worker_times", "s")
        start = read_values(data, "worker_offsets", "s")
        print(
            "Worker total and makespan in s", t.sum(), (start + t).max() - start.min()
        )
    if "prefix_wall_times" in data:
        t = read_values(data, "prefix_wall_times", "s")
        start = read_values(data, "prefix_start_offsets", "s")
        print(
            "Original worker total and makespan in s",
            t.sum(),
            (start + t).max() - start.min(),
        )
    for tag in ("", "child_") if pairs else ("",):
        elapsed = read_values(data, tag + "sample_times", "s")
        print(tag, "seconds", elapsed.sum(axis=1))
        if not pairs:
            print("extension seconds", elapsed[:, CHUNKS:].sum(axis=1))
        for key, unit in [
            ("mean_temperature", "K"),
            ("mean_volume", "nm**3"),
            ("mean_potential_energy", "kJ/mol"),
        ]:
            x = read_values(data, tag + key, unit)
            print(
                tag, key, unit, np.column_stack((x.min(axis=1), x.max(axis=1))).round(5)
            )
    if pairs:
        print("Proposals", data["proposals"])
        for key in ("labels", "cores"):
            a, b, lineages, d, e = score(
                data[key],
                data["child_" + key],
                data["parent_frames"],
                strict_cores=key == "cores",
            )
            print(
                key,
                "new",
                a.n_discoveries,
                b.n_discoveries,
                "crossings",
                len(d),
                len(e),
            )
            print(
                "ancestry", [(r.last_frames.tolist(), len(r.visits)) for r in lineages]
            )
        return
    horizons = [
        n for n in (1, 2, 5, 10, 20, 30, 40, 50) if 10 * n <= data["completed_blocks"]
    ]
    completed_ns = int(data["completed_blocks"]) // 10
    if horizons[-1] < completed_ns:
        horizons.append(completed_ns)
    print("Matched horizons in ns", horizons)
    for stride, dwell in ((1, 1), (1, 101), (SAVE, 3)):
        r = diagnostics.basin_discovery(
            data["labels"][:, ::stride],
            n_basins=32,
            min_dwell=dwell,
            initially_visited=[0, 31],
        )
        first = r.first_confirmation
        print(
            "New signs at stride",
            stride,
            "dwell",
            dwell,
            [
                int(((first > 0) & (first * stride * dt <= 1000 * n)).sum())
                for n in horizons
            ],
        )
        if dwell == 101:
            print("First sustained confirmation, in saved intervals", first)
    for key in ("labels", "cores"):
        rows = data[key]
        runs = [
            kinetics.StateTrajectory(i, row, np.arange(len(row)))
            for i, row in enumerate(rows)
        ]
        p = kinetics.extract_passages(
            runs, endpoints=(0, 31), dt=puw.quantity(dt, "ps"), min_dwell=101
        )
        for source in (0, 31):
            confirmed = [v.confirmation for v in p.passages if v.route[0] == source]
            print(
                key,
                source,
                "to",
                31 - source,
                [sum(t * dt <= 1000 * n for t in confirmed) for n in horizons],
            )
        for v in p.passages:
            print(
                NAMES[v.trajectory_index],
                v.route[0],
                v.route[-1],
                np.array([v.departure, v.arrival, v.confirmation]) * dt,
            )
        print("start fraction", (rows[:, 1:] == rows[:, 0, None]).mean(axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument(
        "--blocks",
        type=int,
        help="Completed blocks per path including the reference prefix",
    )
    args = parser.parse_args()
    if args.runs:
        pack(args.runs, args.archive, args.prefix, blocks=args.blocks)
    report(args.archive)
