"""Paired conventional and single-restart pilot from four fresh Aib9 launches."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from landscapemt import diagnostics, kinetics, sampling

from .summarize_aib9_reference import (
    DOF,
    NAMES,
    ROWS,
    SAVE,
    STRIDE,
    parent_states,
    read_block,
    read_path,
)

BLOCKS = 10
ROOT_SEED = 1020001


def proposal(i):
    """Draw one of 100 non-launch states of this replica at a 10 ps stride."""
    rows = np.arange(SAVE, BLOCKS * ROWS + 1, SAVE)
    draw = sampling.select_starting_frames(
        np.column_stack((np.full(len(rows), i), rows)), n_starts=1, seed=1021001 + i
    )
    return sampling.plan_adaptive_round(
        draw,
        campaign_id=NAMES[i],
        round_id=1,
        protocol="Aib9 fresh 500 K 1 bar OpenCL mixed. Retain positions, velocities and box. "
        "Use dynamics seed and seed plus one for pressure. Source is the matched 1 ns prefix.",
        steps_per_child=BLOCKS * ROWS * STRIDE,
        seed=1022001 + i,
    )


def recover(folder, i, frame, seed=ROOT_SEED, *, blocks=BLOCKS):
    if not 0 < frame <= blocks * ROWS or frame % SAVE:
        raise ValueError("Ineligible state")
    number = (frame - 1) // ROWS
    offset = frame - number * ROWS
    path = folder / f"path{i}" / f"block{number:03d}.npz"
    parent = parent_states()
    with np.load(path, allow_pickle=False) as data:
        block = read_block(
            data,
            dict(
                index=i,
                dof=DOF,
                parent_sha256=parent["parent_sha256"],
                seeds=[seed + 10 * i, seed + 10 * i + 1],
                platform="OpenCL",
                precision="mixed",
            ),
            number,
        )
    for key in ("positions", "velocities", "boxes", "energies"):
        index = offset // SAVE if key in ("positions", "velocities") else offset
        parent[key][i] = block[key][index]
    # The invocation uses slot i only. Include both block and slot in the binding.
    parent["parent_sha256"] = hashlib.sha256(
        path.read_bytes() + str(frame).encode()
    ).hexdigest()
    return parent


def score(whole, children, frames, *, dwell=101, strict_cores=False):
    """Return continuous, campaign and lineage observations for either partition."""
    split = (whole.shape[1] - 1) // 2
    paths = len(whole)
    if whole.shape != (paths, 2 * split + 1) or children.shape != (paths, split + 1):
        raise ValueError("Two equal durations required")
    prefix = whole[:, : split + 1]

    # The archive uses 32 for a measured point outside both strict cores.
    # It can lie on a physical passage but cannot count as a discovery.
    def codes(rows):
        if not strict_cores:
            return rows
        if not np.isin(rows, [0, 31, 32]).all():
            raise ValueError("Unknown strict core label")
        return np.select([rows == 0, rows == 31], [0, 1], default=-1)

    size = 2 if strict_cores else 32
    common = dict(n_basins=size, min_dwell=dwell, initially_visited=[0, size - 1])
    extension = diagnostics.campaign_discovery(
        [codes(prefix), codes(whole[:, split:])], continuous=True, **common
    )
    parents = np.column_stack((np.arange(paths), frames))[None, :, :]
    restart = diagnostics.campaign_discovery(
        [codes(prefix), codes(children)],
        continuous=False,
        parent_frames=parents,
        **common,
    )
    ancestry = [
        diagnostics.trace_campaign_lineage(restart, segment_id=paths + i)
        for i in range(paths)
    ]

    def passages(rows):
        segments = [
            kinetics.StateTrajectory(j, r, np.arange(len(r)))
            for j, r in enumerate(rows)
        ]
        return kinetics.extract_passages(
            segments, endpoints=(0, 31), dt="0.2 ps", min_dwell=dwell
        ).passages

    return extension, restart, ancestry, passages(whole), passages([*prefix, *children])


def pilot(output, i, device, resume):
    from .run_aib9_reference import run

    plan = proposal(i)
    continuous = output / "continuous"
    restart = output / "restart"
    output.mkdir(exist_ok=True, parents=True)
    snapshot = output / f"{NAMES[i]}.json"
    if resume and snapshot.exists():
        if sampling.load_adaptive_round(snapshot) != plan:
            raise ValueError("Changed plan")
    else:
        plan.save(snapshot)
    with TemporaryDirectory() as tmp:

        def complete(folder, blocks, seed, parent=None):
            last = folder / f"path{i}" / f"block{blocks - 1:03d}.npz"
            if not (resume and last.exists()):
                run(
                    Path(tmp),
                    folder,
                    i,
                    device,
                    blocks,
                    resume=resume,
                    seed=seed,
                    parent=parent,
                )
            return read_path(
                folder,
                i,
                parent if parent is not None else parent_states(),
                blocks,
                seed=seed,
            )

        first = complete(continuous, 2 * BLOCKS, ROOT_SEED)
        frame = int(plan.replay().source_indices[0, 1])
        chosen = recover(continuous, i, frame)
        child = complete(restart, BLOCKS, plan.child_seeds[0] - 10 * i, chosen)
        for key in ("labels", "cores"):
            np.testing.assert_array_equal(first[key][frame], child[key][0])
        receipt = output / f"{NAMES[i]}-complete.json"
        last = restart / f"path{i}" / f"block{BLOCKS - 1:03d}.npz"
        done = plan.with_attempt(
            0, completed_steps=plan.steps_per_child, output_file=last
        )
        if receipt.exists():
            if sampling.load_adaptive_round(receipt, resolve_links=True) != done:
                raise ValueError("Changed receipt")
        else:
            done.save(receipt)


def verified_pairs(output):
    """Check completed receipts and the archived initial conditions of every child."""
    frames = []
    paths = []
    children = []
    for i, name in enumerate(NAMES):
        plan = proposal(i)
        receipt = sampling.load_adaptive_round(
            output / f"{name}-complete.json", resolve_links=True
        )
        if receipt.pending or receipt != plan.with_attempt(
            0,
            completed_steps=plan.steps_per_child,
            output_file=output / "restart" / f"path{i}" / f"block{BLOCKS - 1:03d}.npz",
        ):
            raise ValueError("Incomplete pilot")
        frame = int(plan.replay().source_indices[0, 1])
        frames.append(frame)
        paths.append(
            read_path(
                output / "continuous", i, parent_states(), 2 * BLOCKS, seed=ROOT_SEED
            )
        )
        parent = recover(output / "continuous", i, frame)
        children.append(
            read_path(
                output / "restart", i, parent, BLOCKS, seed=plan.child_seeds[0] - 10 * i
            )
        )
    return paths, children, frames


def report(output):
    paths, children, frames = verified_pairs(output)
    for key in ("labels", "cores"):
        ext, restart, lineages, a, b = score(
            np.stack([r[key] for r in paths]),
            np.stack([r[key] for r in children]),
            frames,
            strict_cores=key == "cores",
        )
        print(
            key,
            "matched frames",
            frames,
            "discoveries",
            ext.n_discoveries,
            restart.n_discoveries,
            "continuous passages",
            len(a),
            len(b),
            "lineage visits",
            [len(t.visits) for t in lineages],
        )
        for i, name in enumerate(NAMES):
            per = score(
                paths[i][key][None, :],
                children[i][key][None, :],
                [frames[i]],
                strict_cores=key == "cores",
            )
            print(
                name,
                "discoveries",
                per[0].n_discoveries,
                per[1].n_discoveries,
                "passages",
                len(per[3]),
                len(per[4]),
                "directions",
                [[(p.route[0], p.route[-1]) for p in arm] for arm in per[3:]],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--path", type=int, choices=range(4))
    parser.add_argument("--device", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.path is None:
        report(args.output)
    elif args.device is None:
        parser.error("Supply the assigned device to propagate a path")
    else:
        pilot(args.output, args.path, args.device, args.resume)
