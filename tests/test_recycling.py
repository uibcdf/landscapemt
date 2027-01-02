"""Analytic recycling, coordinate ancestry and corrupt weight records."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

rare = lmt.rare_events


def test_optional_parser_is_separate_from_flux(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "depdigest.core.checker.is_installed", lambda name: name != "h5py"
    )
    with pytest.raises(lmt.LibraryNotFoundError, match="h5py"):
        rare.read_westpa(tmp_path / "missing.h5", progress_unit="nm")
    assert rare.recycling_flux([0.5], iteration_time="2 ps").mfpt is None


def test_changing_target_and_progress_jump(tmp_path):
    h5 = pytest.importorskip("h5py")
    path = tmp_path / "west.h5"
    for key in ("tstates/pcoord", "pcoord"):
        archive(path)
        with h5.File(path, "r+") as f:
            table = f["iterations/iter_00000002/" + key]
            table[0] = np.zeros(table.shape[1:])
        with pytest.raises(lmt.ArgumentError):
            rare.read_westpa(path, progress_unit="nm")


def test_two_transient_states_with_immediate_recycling():
    # Each step starts in A or I. The sink returns to A at the step boundary.
    a, b = 1.0, 0.0
    hits = []
    for _ in range(40):
        hits.append(0.25 * b)
        a, b = 0.75 * a + 0.5 * b, 0.25 * a + 0.5 * b
        assert a + b == pytest.approx(1)
    np.testing.assert_allclose(hits, (1 - 0.25 ** np.arange(40)) / 12)
    result = rare.recycling_flux(
        hits, iteration_time="2 ps", discard=30, block_size=5, stationary_recycling=True
    )
    assert puw.get_value(result.mfpt, to_unit="ps") == pytest.approx(24.0)
    assert puw.get_value(result.mean_rate, to_unit="1/ps") == pytest.approx(1 / 24)


def test_missing_iteration_and_component_balance(tmp_path):
    h5 = pytest.importorskip("h5py")
    path = tmp_path / "west.h5"
    archive(path)
    with h5.File(path, "r+") as f:
        f["iterations/iter_00000002/wtgraph"][:] = [1, 1]
    with pytest.raises(lmt.ArgumentError):
        rare.read_westpa(path, progress_unit="nm")
    with h5.File(path, "r+") as f:
        del f["iterations/iter_00000002"]
    with pytest.raises(lmt.ArgumentError):
        rare.read_westpa(path, progress_unit="nm")


def test_flux_and_zero_intervals():
    # A geometric wait with success probability 1/4 per 2 ps interval.
    for a in ([0.25] * 8, [0, 0, 0, 1] * 2):
        r = rare.recycling_flux(
            [0.8, *a],
            iteration_time="0.002 ns",
            block_size=4,
            discard=1,
            stationary_recycling=True,
        )
        assert puw.get_value(r.mfpt, to_unit="ps") == pytest.approx(8)
        assert puw.get_value(r.standard_error, to_unit="1/ps") == 0
    assert rare.recycling_flux([0.5], iteration_time="1 ps").mfpt is None
    assert (
        rare.recycling_flux([0], iteration_time="1 ps", stationary_recycling=True).mfpt
        is None
    )
    for bad in ([-1], [2], [np.nan], []):
        with pytest.raises(lmt.ArgumentError):
            rare.recycling_flux(bad, iteration_time="1 ps")
    with pytest.raises(lmt.UnitContractError):
        rare.recycling_flux([1], iteration_time=2)


def archive(path):
    h5 = pytest.importorskip("h5py")
    with h5.File(path, "w") as f:
        f.attrs.update(west_current_iteration=3, west_file_format_version=7)
        for i in (1, 2, 3):
            g = f.create_group(f"iterations/iter_{i:08d}")
            g.attrs["n_iter"] = i
            g["tstates/index"] = np.array([(b"target",)], dtype=[("label", "S10")])
            g["tstates/pcoord"] = [[4.0]]
            g["pcoord"] = np.array(
                [[[0.0], [1.0]], [[0.0], [2.0]]] if i == 1 else [[[2.0], [4.0]]]
            )
            g["wtgraph"] = [-1, -1] if i == 1 else [0, 1]
            g["seg_index"] = np.array(
                {
                    1: [(0.25, -1, 1, 0, 2, 2), (0.75, -1, 1, 1, 1, 2)],
                    2: [(1.0, 1, 2, 0, 3, 2)],
                    3: [(1.0, -1, 1, 0, 0, 1)],
                }[i],
                dtype=[
                    ("weight", "f8"),
                    ("parent_id", "i8"),
                    ("wtg_n_parents", "u8"),
                    ("wtg_offset", "u8"),
                    ("endpoint_type", "u1"),
                    ("status", "u1"),
                ],
            )
        g["new_weights/index"] = np.array(
            [(0, 1.0, 0, 0)],
            dtype=[
                ("source_type", "u1"),
                ("weight", "f8"),
                ("prev_seg_id", "i8"),
                ("target_state_id", "i8"),
            ],
        )


def test_replica_archives_need_distinct_runs_and_identical_targets(tmp_path):
    from dataclasses import replace

    path = tmp_path / "one.h5"
    archive(path)
    first = rare.read_westpa(path, progress_unit="nm")
    opts = dict(iteration_time="2 ps", independent_runs=True)
    for other in (
        first,
        replace(first, target="other"),
        replace(first, target_coordinate=puw.quantity([5.0], "nm")),
    ):
        with pytest.raises(lmt.ArgumentError):
            rare.recycling_ensemble([first, other], **opts)
    second = replace(first, target_coordinate=puw.quantity([40.0], "angstrom"))
    r = rare.recycling_ensemble([first, second], **opts)
    assert puw.get_value(r.mean_rate, to_unit="1/ps") == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("name", "field", "bad"),
    [
        ("02/seg_index", "parent_id", 7),
        ("02/seg_index", "status", 1),
        ("02/seg_index", "weight", 0.5),
        ("03/new_weights/index", "weight", 0.9),
        ("03/new_weights/index", "target_state_id", 1),
        ("01/seg_index", "wtg_offset", 1),
        ("03/seg_index", "status", 2),
    ],
)
def test_ancestry_and_consistency(tmp_path, name, field, bad):
    h5 = pytest.importorskip("h5py")
    path = tmp_path / "west.h5"
    archive(path)
    data = rare.read_westpa(path, progress_unit="nm")
    assert data.trace(2, 0) == ((1, 1), (2, 0))
    np.testing.assert_array_equal(data.iterations[1].contributors[0], [0, 1])
    np.testing.assert_array_equal(data.arrivals, [0, 1])
    assert (
        puw.get_value(
            rare.recycling_flux(data, iteration_time="2 ps").mean_rate, to_unit="1/ps"
        )
        == 0.25
    )
    with h5.File(path, "r+") as f:
        table = f["iterations/iter_000000" + name]
        rows = table[:]
        rows[field][0] = bad
        table[:] = rows
    with pytest.raises(lmt.ArgumentError):
        rare.read_westpa(path, progress_unit="nm")
