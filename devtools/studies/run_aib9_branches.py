"""Matched Aib9 pilots with uninterrupted controls and three independent branches."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from landscapemt import diagnostics, kinetics, sampling

from ._quantities import put, read_values
from .check_restart_states import DWELL, POLICIES, select
from .run_aib9_pairs import recover
from .summarize_aib9_reference import (
    NAMES,
    ROWS,
    SAVE,
    STRIDE,
    parent_states,
    read_path,
)

PILOT = 5
WIDTH = PILOT * ROWS
ROOT = 1160001
ARMS = ("extend", *POLICIES)
FRAMES = np.arange(SAVE, WIDTH + 1, SAVE)


def plans(i, signs, binding, *, short=False):
    """Freeze each selection against its complete pilot."""
    width = 50 if short else WIDTH
    frames = np.arange(5, 51, 5) if short else FRAMES
    platform = "CPU short control" if short else "mixed OpenCL"
    offset = 100000 if short else 0
    if signs.shape != (width + 1,):
        raise ValueError("Expected a complete pilot")
    for j, policy in enumerate(POLICIES):
        draw = select(policy, i, signs, frames, 1170001 + 10 * i + j + offset)
        yield sampling.plan_adaptive_round(
            draw,
            campaign_id=f"{NAMES[i]}-{policy}",
            round_id=1,
            protocol=f"Aib9 500 K 1 bar {platform}. Full state, fresh streams. Pilot SHA256 {binding}",
            steps_per_child=width * STRIDE,
            seed=1180001 + 10 * i + j + offset,
        )


def binding(folder, i):
    digest = hashlib.sha256()
    for number in range(PILOT):
        path = folder / f"path{i}" / f"block{number:03d}.npz"
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def paths(output, i, *, device=None, resume=False):
    """Inspect or run a single matched set. Verify every saved child against its parent."""
    name = NAMES[i]
    continuous = output / "extend"

    def complete(folder, blocks, seed, parent):
        target = folder / f"path{i}" / f"block{blocks - 1:03d}.npz"
        if device is not None and not (resume and target.exists()):
            from .run_aib9_reference import run

            with TemporaryDirectory() as tmp:
                run(
                    Path(tmp),
                    folder,
                    i,
                    device,
                    blocks,
                    seed=seed,
                    parent=parent,
                    resume=resume or blocks == 2 * PILOT,
                )
        return read_path(
            folder,
            i,
            parent if parent is not None else parent_states(),
            blocks,
            seed=seed,
        )

    def verify_snapshot(file, plan):
        if device is not None and not file.exists():
            plan.save(file)
        if sampling.load_adaptive_round(file) != plan:
            raise ValueError("Changed decision or receipt")

    pilot = complete(continuous, PILOT, ROOT, None)
    digest = binding(continuous, i)
    decisions = list(plans(i, pilot["labels"], digest))
    for policy, plan in zip(POLICIES, decisions, strict=True):
        verify_snapshot(output / f"{name}-{policy}.json", plan)
    whole = complete(continuous, 2 * PILOT, ROOT, None)
    rows = [whole]
    frames = [WIDTH]
    for policy, plan in zip(POLICIES, decisions, strict=True):
        frame = int(plan.replay().source_indices[0, 1])
        parent = recover(continuous, i, frame, seed=ROOT, blocks=PILOT)
        child = complete(output / policy, PILOT, plan.child_seeds[0] - 10 * i, parent)
        for key in ("labels", "cores", "angles"):
            np.testing.assert_allclose(
                child[key][0], pilot[key][frame], rtol=0, atol=1e-8
            )
        final = output / policy / f"path{i}" / f"block{PILOT - 1:03d}.npz"
        done = plan.with_attempt(
            0, completed_steps=plan.steps_per_child, output_file=final
        )
        verify_snapshot(output / f"{name}-{policy}-complete.json", done)
        rows.append(child)
        frames.append(frame)
    return rows, frames, digest


def pack(output, archive):
    sets = [paths(output, i) for i in range(4)]
    raw = [s[0] for s in sets]
    data = dict(
        names=NAMES,
        arms=ARMS,
        frames=np.array([s[1] for s in sets]),
        pilot_sha256=[s[2] for s in sets],
        eligible=FRAMES,
        step_stride=STRIDE,
        seeds=np.array([[p["seeds"] for p in seq] for seq in raw]),
    )
    for key in ("labels", "cores"):
        data[key] = np.array(
            [
                [
                    seq[0][key][: WIDTH + 1],
                    seq[0][key][WIDTH:],
                    *(child[key] for child in seq[1:]),
                ]
                for seq in raw
            ]
        )
    for field, unit in (("elapsed", "s"), ("temperatures", "K"), ("volumes", "nm**3")):
        series = []
        for seq in raw:
            cut = PILOT if field == "elapsed" else WIDTH + 1
            start = PILOT if field == "elapsed" else WIDTH
            whole = seq[0][field]
            series.append(
                [whole[:cut], whole[start:], *(child[field] for child in seq[1:])]
            )
        put(data, field, np.array(series), unit)
    put(data, "dt", np.array(0.2), "ps")
    with archive.open("xb") as stream:
        np.savez_compressed(stream, **data)


def outcomes(labels, frames, *, dwell=DWELL):
    """Separate campaign coverage from visits retained at each copied parent."""
    extra = np.zeros((len(labels), len(ARMS)), int)
    retained = np.zeros_like(extra)
    for i, seq in enumerate(labels):
        opts = dict(n_basins=32, min_dwell=dwell, initially_visited=[0, 31])
        pilot = diagnostics.basin_discovery(seq[0:1], **opts)
        for j, frame in enumerate(frames[i]):
            result = diagnostics.campaign_discovery(
                [seq[0:1], seq[j + 1 : j + 2]],
                continuous=j == 0,
                parent_frames=None if j == 0 else [[[0, frame]]],
                **opts,
            )
            extra[i, j] = result.n_discoveries - pilot.n_discoveries
            branch = diagnostics.trace_campaign_lineage(result, segment_id=int(j > 0))
            retained[i, j] = np.unique(
                branch.visits[~np.isin(branch.visits[:, 1], [0, 31]), 1]
            ).size
    return extra, retained


def passages(rows, j, *, dwell=DWELL):
    trajectories = []
    for i, seq in enumerate(rows):
        segments = [np.r_[seq[0], seq[1, 1:]]] if not j else [seq[0], seq[j + 1]]
        trajectories.extend(
            kinetics.StateTrajectory(i, r, np.arange(len(r)), segment_id=k)
            for k, r in enumerate(segments)
        )
    return kinetics.extract_passages(
        trajectories, endpoints=(0, 31), min_dwell=dwell, dt="0.2 ps"
    ).passages


def report(archive, *, short=False):
    width = 50 if short else WIDTH
    dwell = 11 if short else DWELL
    root = ROOT + 100000 if short else ROOT
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["arms"], ARMS)
        np.testing.assert_array_equal(data["names"], NAMES)
        np.testing.assert_array_equal(
            data["eligible"], np.arange(5, 51, 5) if short else FRAMES
        )
        frames = data["frames"]
        labels = data["labels"]
        np.testing.assert_array_equal(
            data["seeds"][:, :, 1], data["seeds"][:, :, 0] + 1
        )
        if np.unique(data["seeds"]).size != data["seeds"].size:
            raise ValueError("Reused stochastic seed")
        if read_values(data, "dt", "ps") != 0.2 or int(data["step_stride"]) != STRIDE:
            raise ValueError("Unexpected observation clock")
        assert labels.shape == (4, 5, width + 1)
        for i, seq in enumerate(labels):
            expected = list(plans(i, seq[0], data["pilot_sha256"][i], short=short))
            np.testing.assert_array_equal(
                frames[i], [width, *(p.replay().source_indices[0, 1] for p in expected)]
            )
            np.testing.assert_array_equal(
                data["seeds"][i, :, 0],
                [root + 10 * i, *(p.child_seeds[0] for p in expected)],
            )
            for key in ("labels", "cores"):
                np.testing.assert_array_equal(
                    data[key][i, 0, frames[i]], data[key][i, 1:, 0]
                )
        print("Parents ps", frames / 5)
        print("Parent labels", np.take_along_axis(labels[:, 0], frames, axis=1))
        extra, retained = outcomes(labels, frames, dwell=dwell)
        print("Additional labels", extra)
        print("Retained", retained)
        matched = diagnostics.compare_discovery_strategies(
            (extra > 0).ravel(),
            strategies=np.tile(ARMS, len(labels)),
            campaign_ids=np.repeat(np.arange(len(labels)), len(ARMS)),
            integration_steps=np.full(extra.size, 2 * width * STRIDE),
        )
        print(
            "Successful",
            matched.strategy_names,
            matched.success_fractions * len(labels),
        )
        print("Paired wins", matched.wins)
        for key in ("labels", "cores"):
            for j, arm in enumerate(ARMS):
                events = passages(data[key], j, dwell=dwell)
                print(
                    key,
                    arm,
                    "R to L, L to R",
                    [sum(v.route[0] == s for v in events) for s in (0, 31)],
                )
        for key, unit in (
            ("elapsed", "s"),
            ("temperatures", "K"),
            ("volumes", "nm**3"),
        ):
            values = read_values(data, key, unit)
            if np.any(values <= 0):
                raise ValueError(f"Nonpositive {key}")
            print(
                key,
                values.sum()
                if key == "elapsed"
                else (
                    values[:, :, 1:].mean(axis=2).min(),
                    values[:, :, 1:].mean(axis=2).max(),
                ),
            )
        return extra, retained


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.device is not None:
        if args.runs is None or args.archive.exists():
            parser.error("Use a run directory and new archive")
        if not args.resume:
            args.runs.mkdir(parents=True, exist_ok=False)
        for i in range(4):
            paths(args.runs, i, device=args.device, resume=args.resume)
    if args.runs:
        pack(args.runs, args.archive)
    report(args.archive)
