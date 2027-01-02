"""Restart a partial round without changing past decisions or duplicating credit."""

import json
from dataclasses import replace

import numpy as np
import pytest

from landscapemt import sampling as s
from landscapemt._private.smonitor import ArgumentError


def plan(selection):
    return s.plan_adaptive_round(
        selection,
        campaign_id="campaign-9",
        round_id=2,
        protocol="NVT saved velocities",
        steps_per_child=100,
        seed=98,
    )


def test_relocated_output_behind_link_preserves_receipt_and_payload(tmp_path):
    source = tmp_path / "runs"
    source.mkdir()
    output = source / "child"
    output.write_bytes(b"trajectory")
    draw = s.select_starting_frames([[0, 1]], n_starts=1)
    original = plan(draw).with_attempt(0, completed_steps=100, output_file=output)
    receipt = source / "receipt.json"
    original.save(receipt)
    recorded = receipt.read_bytes()
    moved = tmp_path / "external"
    source.rename(moved)
    source.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ArgumentError):
        s.load_adaptive_round(receipt)
    recovered = s.load_adaptive_round(receipt, resolve_links=True)
    assert recovered == plan(draw).with_attempt(
        0, completed_steps=100, output_file=moved / "child"
    )
    assert receipt.read_bytes() == recorded
    output.write_bytes(b"changed")
    with pytest.raises(ArgumentError):
        s.load_adaptive_round(receipt, resolve_links=True)


@pytest.mark.parametrize(
    "policy",
    ["uniform", "balanced", "least_counts", "fast", "adaptive_bandit", "inverse_count"],
)
def test_round_trip(tmp_path, policy):
    pool = np.column_stack((np.zeros(8, int), np.arange(8)))
    cells = np.arange(8) % 2
    params = {
        "fast": dict(goal_scores=[0.0, 1.0], scaled_distances=[[0.0, 2.0], [2.0, 0.0]]),
        "adaptive_bandit": dict(state_probabilities=[0.6, 0.4], exploration=0.3),
    }
    if policy in ("uniform", "balanced"):
        draw = s.select_starting_frames(
            pool, n_starts=2, strata=None if policy == "uniform" else cells
        )
    else:
        draw = s.select_adaptive_frames(
            pool, n_starts=2, cells=cells, policy=policy, **params.get(policy, {})
        )
    p = plan(draw)
    first, second = tmp_path / "1", tmp_path / "2"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    p = p.with_attempt(1, completed_steps=25).with_attempt(
        0, completed_steps=100, output_file=first
    )
    path = tmp_path / "progress.json"
    p.save(path)
    with pytest.raises(FileExistsError):
        p.save(path)
    q = s.load_adaptive_round(path)
    assert p == q and p.pending == (1,) and len(set(p.child_seeds)) == 2
    np.testing.assert_array_equal(q.replay().source_indices, draw.source_indices)
    for child, steps, file in [
        (0, 100, second),
        (1, 100, first),
        (1, 90, second),
        (1, 101, None),
    ]:
        with pytest.raises(ArgumentError):
            q.with_attempt(child, completed_steps=steps, output_file=file)
    done = q.with_attempt(1, completed_steps=100, output_file=second)
    assert (
        done.pending == ()
        and done.accepted_steps == 200
        and done.attempted_steps == 225
    )
    first.write_bytes(b"changed")
    with pytest.raises(ArgumentError):
        s.load_adaptive_round(path)
    first.unlink()
    with pytest.raises(ArgumentError):
        s.load_adaptive_round(path)
    data = json.loads(path.read_text())
    data["version"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ArgumentError):
        s.load_adaptive_round(path)
    with pytest.raises(ArgumentError):
        plan(replace(draw, indices=draw.indices[::-1]))
