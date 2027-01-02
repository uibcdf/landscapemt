"""An NPT window must be continuous and extend to the final observation."""

from itertools import product

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

window = lmt.diagnostics.npt_stability_window
LIMITS = dict(
    target_temperature="300 K",
    temperature_tolerance="2 K",
    max_relative_volume_change=0.125,
    max_energy_change_per_atom="500 J/mol",
)


def drift_for(t, v, e):
    return lmt.diagnostics.npt_block_drift(
        puw.quantity(t, "K"),
        puw.quantity(v, "nm**3"),
        puw.quantity(e, "kJ/mol"),
        block_size=2,
        n_atoms=4,
    )


def sample():
    # Both paths have four two-observation blocks with nonzero volume motion.
    return drift_for(
        [
            [300, 300, 300, 300, 300, 298, 298, 302, 302],
            [300, 300, 300, 300, 300, 300, 300, 300, 300],
        ],
        [[8, 7, 9, 8, 10, 8, 10, 8, 10], [8, 7, 9, 7, 9, 7, 9, 7, 9]],
        [[0] * 9, [0, 0, 0, 0, 0, 2, 2, 2, 2]],
    )


def test_failed_pairs_keep_the_later_block_and_limits_are_explicit():
    with puw.context(standard_units=["angstrom", "kcal/mol"]):
        report = sample()
        out = window(report, **LIMITS)
    assert isinstance(out, lmt.diagnostics.NPTStabilityWindow)
    np.testing.assert_array_equal(out.start_indices, [2, 4])
    assert out.common_start == 4
    assert out.temperature_ok.all() and out.volume_changed.all()
    # Exactly at either change limit fails, exactly at a temperature limit passes.
    np.testing.assert_array_equal(np.argwhere(~out.volume_change_ok), [[0, 0]])
    np.testing.assert_array_equal(np.argwhere(~out.energy_change_ok), [[1, 1]])
    assert out.metadata["min_blocks"] == 2
    assert out.metadata["n_atoms"] == 4
    assert "attribution" in out.metadata
    for a in (
        out.start_indices,
        out.temperature_ok,
        out.volume_changed,
        out.volume_change_ok,
        out.energy_change_ok,
    ):
        assert not a.flags.writeable
    assert window(report, min_blocks=3, **LIMITS).common_start is None
    np.testing.assert_array_equal(
        window(report, min_blocks=3, **LIMITS).start_indices, [2, -1]
    )
    np.testing.assert_array_equal(
        window(report, min_blocks=5, **LIMITS).start_indices, [-1, -1]
    )


def test_a_quiet_prefix_cannot_hide_a_failing_final_block():
    out = window(drift_for([300] * 7, [8, 7, 9, 7, 9, 9, 9], [0] * 7), **LIMITS)
    np.testing.assert_array_equal(out.volume_changed, [[True, True, False]])
    assert out.common_start is None
    np.testing.assert_array_equal(out.start_indices, [-1])


def test_compare_every_candidate_with_an_exhaustive_scan():
    # Enumerate all temperature/energy histories with four blocks.
    rows = np.array(list(product([0, 1], repeat=8)))
    temp = np.column_stack(
        [np.full(len(rows), 300), 300 + 3 * np.repeat(rows[:, :4], 2, axis=1)]
    )
    e = np.column_stack([np.zeros(len(rows)), 2 * np.repeat(rows[:, 4:], 2, axis=1)])
    v = np.tile([8, 7, 9, 7, 9, 7, 9, 7, 9], (len(rows), 1))
    report = drift_for(temp, v, e)
    for required in (2, 3, 4):
        computed = window(report, **LIMITS, min_blocks=required)
        expected = []
        for row in rows:
            ok = [
                2 * i
                for i in range(5 - required)
                if not row[i:4].any() and len(set(row[4 + i :])) == 1
            ]
            expected.append(min(ok, default=-1))
        np.testing.assert_array_equal(computed.start_indices, expected)


def test_zero_is_valid_and_the_initial_column_has_no_temperature_vote():
    result = window(
        drift_for([1, 299, 301, 299, 301], [8, 7, 9, 7, 9], [1, 0, 0, 0, 0]), **LIMITS
    )
    assert result.common_start == 0
    assert result.start_indices.tolist() == [0]


@pytest.mark.parametrize(
    "override",
    [
        dict(target_temperature="0 K"),
        dict(temperature_tolerance="-1 K"),
        dict(temperature_tolerance=puw.quantity(1, "degree_Celsius")),
        dict(max_energy_change_per_atom="0 kJ/mol"),
        dict(max_relative_volume_change=0),
        dict(max_relative_volume_change=np.inf),
        dict(max_relative_volume_change=True),
        dict(min_blocks=1),
        dict(min_blocks=2.0),
        dict(target_temperature=puw.quantity([300], "K")),
    ],
)
def test_invalid_window_settings(override):
    with pytest.raises(lmt.ArgumentError):
        window(sample(), **(LIMITS | override))


def test_wrong_input_type():
    with pytest.raises(lmt.ArgumentError):
        window(None, **LIMITS)


@pytest.mark.parametrize(
    "override",
    [
        dict(target_temperature=300),
        dict(temperature_tolerance="2 ps"),
        dict(max_energy_change_per_atom="500 J"),
    ],
)
def test_dimensional_limits(override):
    with pytest.raises(lmt.UnitContractError):
        window(sample(), **(LIMITS | override))
