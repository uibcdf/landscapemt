"""Use independent run clocks and account for overlap and idle periods."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

throughput = lmt.diagnostics.simulation_throughput


def test_single_run_keeps_axis_and_converts_units():
    with puw.context(standard_units=["fs"]):
        r = throughput("100 ps", "16 s")
    assert isinstance(r, lmt.diagnostics.SimulationThroughput)
    np.testing.assert_allclose(puw.get_value(r.run_rates, to_unit="ns/day"), [540])
    assert puw.get_value(r.pooled_rate, to_unit="ns/day") == pytest.approx(540)
    assert puw.get_value(r.campaign_rate, to_unit="ns/day") == pytest.approx(540)
    assert puw.get_value(r.campaign_duration, to_unit="s") == pytest.approx(16)
    assert (
        r.metadata["attribution"]["operation"]
        == "landscapemt.diagnostics.simulation_throughput"
    )


def test_weighted_pool_does_not_assume_a_schedule():
    sim = puw.quantity([2, 1], "ns")
    wall = puw.quantity([12, 24], "hour")
    r = throughput(sim, wall)
    np.testing.assert_allclose(puw.get_value(r.run_rates, to_unit="ns/day"), [4, 1])
    assert puw.get_value(r.total_simulated_time, to_unit="ps") == pytest.approx(3000)
    assert puw.get_value(r.total_run_time, to_unit="day") == pytest.approx(1.5)
    assert puw.get_value(r.pooled_rate, to_unit="ns/day") == pytest.approx(2)
    assert r.campaign_rate is None and r.campaign_duration is None


@pytest.mark.parametrize(
    "starts,span",
    [
        ([0, 0, 0], 4),
        ([2, 3, 0], 6),
        ([0, 2, 5], 9),
        ([8, 10, 15], 11),
        ([30, 10, 10], 22),
        ([60, 60, 60], 4),
    ],
)
def test_overlapping_staggered_and_serial_launches(starts, span):
    # The third run lasts four seconds. The first and second last two and three.
    with puw.context(standard_units=["ns"]):
        result = throughput(
            puw.quantity([10, 30, 80], "ps"),
            puw.quantity([2, 3, 4], "s"),
            start_offsets=puw.quantity(np.array(starts) * 1000, "ms"),
        )
    assert puw.get_value(result.campaign_duration, to_unit="s") == pytest.approx(span)
    assert puw.get_value(result.campaign_rate, to_unit="ns/day") == pytest.approx(
        0.12 * 86400 / span
    )
    assert puw.get_value(result.pooled_rate, to_unit="ns/day") == pytest.approx(
        0.12 * 86400 / 9
    )


@pytest.mark.parametrize(
    "wrong",
    [
        dict(simulated_times=puw.quantity([], "ps")),
        dict(simulated_times=puw.quantity([[1]], "ps")),
        dict(wall_times=puw.quantity([2], "s")),
        dict(start_offsets=puw.quantity([1], "day")),
        dict(simulated_times="0 ns"),
        dict(wall_times="-1 s"),
        dict(start_offsets="-3 s"),
        dict(wall_times=puw.quantity(np.inf, "day")),
        dict(
            simulated_times=puw.quantity(1e300, "ns"),
            wall_times=puw.quantity(1e-20, "day"),
        ),
    ],
)
def test_bad_shapes_signs_and_overflow(wrong):
    with pytest.raises(lmt.ArgumentError):
        throughput(**(dict(simulated_times="5 ns", wall_times="30 s") | wrong))


@pytest.mark.parametrize(
    "wrong",
    [dict(simulated_times=10), dict(wall_times="300 K"), dict(start_offsets="1 nm")],
)
def test_require_units(wrong):
    with pytest.raises(lmt.UnitContractError):
        throughput(**(dict(simulated_times="5 ns", wall_times="30 s") | wrong))
