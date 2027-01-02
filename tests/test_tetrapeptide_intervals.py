"""Replay the interval experiment using only core dependencies and saved frames."""

import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw
from pyunitwizard.record import RecordError

import landscapemt as lmt

DATA = (
    Path(__file__).resolve().parents[1]
    / "docs/content/benchlab/molecular/alanine_tetrapeptide"
)
STEPS = (50, 190, 475, 950)
STARTS = sorted({0} | {t for gap in STEPS for t in range(50, 1000, gap)})


def rows(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def read(data, field, unit):
    record = puw.QuantityRecord.from_array(
        data[field], metadata=json.loads(data[field + "_metadata"].item())
    )
    return puw.get_value(record.to_quantity(field=field, unit=unit), to_unit=unit)


@pytest.fixture(scope="module")
def study():
    with (
        puw.context(standard_units=["angstrom", "rad", "ns"]),
        np.load(DATA / "intervals.npz", allow_pickle=False) as data,
        np.load(DATA / "paths.npz", allow_pickle=False) as pilot,
    ):
        np.testing.assert_array_equal(data["campaign_ids"], np.arange(42, 51))
        layout, parents = data["layout"], data["parents"]
        np.testing.assert_array_equal(layout[:, 0], STARTS)
        assert len(layout) == 25 and layout[:, 1].sum() == 4085
        assert parents.shape == (9, 24, 2, 2)
        angles = read(data, "angles", "degree")
        assert angles.shape == (9, 2, 4110, 3, 2) and np.all(np.abs(angles) <= 180)
        assert np.all(read(data, "max_error", "degree") < 0.002)
        xyz = read(data, "launch_positions", "nm")
        assert xyz.shape == (9, 25, 2, 42, 3) and np.isfinite(xyz).all()
        with pytest.raises(RecordError):
            read(data, "launch_positions", "ps")
        original = read(pilot, "positions", "nm")[pilot["run"] == 22][0]
        np.testing.assert_allclose(
            xyz[:, 0], np.broadcast_to(original, (9, 2, 42, 3)), atol=1e-12
        )
        quartets = pilot["quartets"]
    cuts = np.cumsum(layout[:, 1] + 1)[:-1]
    segments = np.split(angles, cuts, axis=2)
    return dict(zip(STARTS, segments, strict=True)), parents, xyz, quartets


def test_launch_torsions_agree_with_cartesian_geometry(study):
    segments, _, xyz, quartets = study
    a, b, c, d = np.moveaxis(xyz[..., quartets, :], -2, 0)
    direction = c - b
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    assert np.all((0.12 < length) & (length < 0.18))
    direction /= length
    n1, n2 = np.cross(b - a, direction), np.cross(direction, d - c)
    x = (n1 * n2).sum(axis=-1)
    y = (np.cross(n1, n2) * direction).sum(axis=-1)
    observed = np.rad2deg(np.arctan2(y, x))
    expected = np.stack([seg[:, :, 0] for seg in segments.values()], axis=1)
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-9)


def test_every_copy_comes_from_the_eligible_prefix(study):
    segments, parents, _, _ = study
    ledger = rows("interval_parents.csv")
    assert len(ledger) == 486
    draws = iter(ledger)
    used = set()
    for i in range(9):
        for gap in STEPS:
            history = list(segments[0][i, :, :51])
            for r, t in enumerate(range(50, 1000, gap), 1):
                pair = STARTS.index(t)
                assert segments[t].shape[2] == (951 if r == 1 else gap + 1)
                seed = 100000 + 1000 * (i + 42) + 10 * pair
                pool = [
                    (seg, f)
                    for seg, path in enumerate(history)
                    for f in range(1, len(path))
                ]
                assert len(pool) == 2 * t
                selected = np.random.default_rng(seed).choice(2 * t, 2, replace=False)
                for slot, idx in enumerate(selected):
                    row = next(draws)
                    p, f = pool[idx]
                    assert row["strategy"] == f"uniform_{gap}"
                    assert int(row["campaign"]) == i + 42
                    assert int(row["segment"]) == 2 * r + slot
                    assert int(row["slot"]) == slot
                    assert (
                        int(row["start_column"]) == t and int(row["intervals"]) == gap
                    )
                    assert int(row["pair_index"]) == pair
                    assert (int(row["parent_segment"]), int(row["parent_frame"])) == (
                        p,
                        f,
                    )
                    np.testing.assert_array_equal(parents[i, pair - 1, slot], [p, f])
                    assert int(row["selection_seed"]) == seed
                    assert int(row["velocity_seed"]) == seed + 1 + 2 * slot
                    assert int(row["noise_seed"]) == seed + 2 + 2 * slot
                    assert float(row["draw_probability"]) == pytest.approx(
                        1 / (2 * t - slot)
                    )
                    np.testing.assert_allclose(
                        segments[t][i, slot, 0], history[p][f], atol=1e-10, rtol=0
                    )
                    used.add((i, pair, slot))
                history.extend(segments[t][i, :, : gap + 1])
    assert len(used) == 432


def confirmations(labels, dwell, stop):
    """Count local sustained entries only up to the last accessible frame."""
    index = 0
    for basin, run in groupby(labels[: stop + 1]):
        length = sum(1 for _ in run)
        if index > 0 and length >= dwell:
            yield index + dwell - 1, int(basin)
        index += length


def scan(segments, parents, offsets, dwell):
    first = {2: 0}
    within, ancestor, child = -1, -1, -1
    for node, labels in enumerate(segments):
        own = {}
        for confirmation, basin in confirmations(labels, dwell, len(labels) - 1):
            own.setdefault(basin, confirmation)
            t = offsets[node] + confirmation
            first[basin] = min(t, first.get(basin, t))
        if within < 0 and labels[0] == 2 and 0 in own and 4 in own and own[0] < own[4]:
            within = node
        if child >= 0 or 4 not in own:
            continue
        # Recompute on each actual prefix, without the public visit ledger.
        chain = [(node, len(labels) - 1)]
        while chain[-1][0] >= 2:
            chain.append(parents[chain[-1][0]])
        order = {}
        for s, stop in reversed(chain):
            for _, basin in confirmations(segments[s], dwell, stop):
                order.setdefault(basin, s)
        if 0 in order and order.get(4) == node and order[0] != node:
            ancestor, child = order[0], node
    times = sorted(first.values()) + [-1, -1]
    return dict(
        regions=len(first),
        second=times[1],
        third=times[2],
        same_segment=within,
        ancestor=ancestor,
        child=child,
    )


def test_outcomes_match_independent_truncated_ancestry(study):
    segments, parents, _, _ = study
    table = rows("intervals.csv")
    assert len(table) == 45
    for j, row in enumerate(table):
        i, arm = divmod(j, 5)
        assert (
            int(row["campaign"]) == 42 + i and int(row["integration_steps"]) == 1000000
        )
        assert int(row["root_seed_base"]) == 100000 + 1000 * (42 + i)
        gap = (None, *STEPS)[arm]
        assert row["strategy"] == ("extend" if gap is None else f"uniform_{gap}")
        frames = list(segments[0][i, :, : 51 if gap else 1001])
        source = {}
        offsets = [0, 0]
        if gap:
            for t in range(50, 1000, gap):
                for slot in range(2):
                    source[len(frames)] = tuple(parents[i, STARTS.index(t) - 1, slot])
                    frames.append(segments[t][i, slot, : gap + 1])
                    offsets.append(t)
        assert int(row["selections"]) == len(source) // 2
        labels = [(values[..., 0] > 0) @ [4, 2, 1] for values in frames]
        for dwell in (3, 10):
            values = scan(labels, source, offsets, dwell)
            for name, expected in values.items():
                assert int(row[f"{name}_{dwell}"]) == expected


def test_ancestry_stops_at_drawn_frame_even_if_the_parent_later_succeeds(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    from devtools.studies.summarize_tetrapeptide_intervals import trace_order

    blocks = [
        np.array([[2, 0, 0, 0, 1], [2, 2, 2, 2, 2]]),
        np.array([[0, 4, 4, 4], [0, 0, 0, 0]]),
    ]
    for frame, expected in [(2, (-1, -1, -1)), (3, (-1, 0, 2))]:
        result = lmt.diagnostics.campaign_discovery(
            blocks,
            continuous=False,
            n_basins=8,
            initially_visited=[2],
            parent_frames=[[[0, frame], [0, 1]]],
        )
        assert trace_order(result, blocks) == expected


def test_protocol_seeds_cost_and_missing_campaigns(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    from devtools.studies.check_tetrapeptide_intervals import (
        TIMES,
        TRIALS,
        base_seed,
        generate,
        layout,
        widths,
    )
    from devtools.studies.summarize_tetrapeptide_intervals import summarize

    assert list(TIMES) == STARTS
    assert [len(widths(step)) - 1 for step in STEPS] == [19, 5, 2, 1]
    assert all(sum(widths(step)) == 1000 for step in (None, *STEPS))
    assert sum(k for _, k in layout()) * len(TRIALS) * 2 == 73530
    seeds = {base_seed(i, r) + j for i in TRIALS for r in range(25) for j in range(5)}
    assert len(seeds) == 9 * 25 * 5
    assert min(seeds) > max(int(r["noise_seed"]) for r in rows("control_parents.csv"))
    target = tmp_path / "evidence"
    for ids in ([41], [42, 42], [51], []):
        with pytest.raises(ValueError, match="distinct campaign"):
            generate(ids, target)
    for i in range(42, 50):
        (tmp_path / f"{i}.npz").touch()
    with pytest.raises(ValueError, match="exactly one"):
        summarize([tmp_path], target)
    with pytest.raises(ValueError, match="exactly one"):
        summarize([tmp_path, tmp_path], target)
    assert not target.exists()
