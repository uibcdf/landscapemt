"""Known switches, restarts around hill updates and a stationary pull."""

from dataclasses import replace

import numpy as np
import pytest
import pyunitwizard as puw
from scipy.constants import R

import landscapemt as lmt

bias = lmt.bias


def hills(steps, values=None, **kw):
    inputs = dict(
        height=puw.quantity(0.3 * R, "kJ/mol"),
        sigma="1 angstrom",
        bias_factor=6,
        temperature="300 K",
        pace=3,
    )
    return bias.well_tempered_history(
        puw.quantity(np.ones(len(steps)) if values is None else values, "nm"),
        steps=steps,
        **(inputs | kw),
    )


@pytest.mark.parametrize("stop", [2, 3, 4, 6])
def test_depositions_replay_and_overlap(stop):
    data = hills(np.arange(9))
    np.testing.assert_array_equal(data.deposit_steps, [3, 6])
    np.testing.assert_allclose(
        puw.get_value(data.heights, to_unit="kJ/mol"),
        0.3 * R * np.array([1, np.exp(-0.2)]),
    )
    before = hills(np.arange(stop + 1))
    repeat = hills([stop], history=before)
    np.testing.assert_array_equal(
        puw.get_value(repeat.heights, to_unit="kJ/mol"),
        puw.get_value(before.heights, to_unit="kJ/mol"),
    )
    after = hills(np.arange(stop, 9), history=before)
    np.testing.assert_array_equal(
        puw.get_value(after.after, to_unit="kJ/mol"),
        puw.get_value(data.after, to_unit="kJ/mol"),
    )
    assert np.all(puw.get_value(after.forces) == 0)
    with pytest.raises(lmt.ArgumentError):
        hills([stop + 1], history=before)
    with pytest.raises(lmt.ArgumentError):
        hills([stop], history=before, sigma="2 angstrom")
    with pytest.raises(lmt.ArgumentError):
        hills(
            [stop],
            history=replace(before, after=before.after * 2 + puw.quantity(1, "kJ/mol")),
        )


def test_force_and_schedule_failures():
    with pytest.raises(lmt.ArgumentError):
        hills([0, 2, 3])
    for kernel in ("gaussian", "plumed_stretched"):

        def evaluate(offset):
            return hills(
                np.arange(5), [1.0, 1.0, 1.0, 1.0, 1.1 + offset], kernel=kernel
            )

        force = puw.get_value(evaluate(0).forces, to_unit="kJ/mol/nm")[-1]
        slope = (
            puw.get_value(
                evaluate(1e-6).before - evaluate(-1e-6).before, to_unit="kJ/mol"
            )[-1]
            / 2e-6
        )
        assert force == pytest.approx(-slope, rel=1e-8)


def test_work_order_and_equilibrium_contract():
    x = puw.quantity([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]], "nm")
    result = bias.pulling_work(
        x, centers=puw.quantity([0, 10, 20], "angstrom"), stiffness="2 kJ/mol/nm**2"
    )
    np.testing.assert_allclose(
        puw.get_value(result.cumulative), [[0, 1, 2], [0, -3, -2]]
    )
    p = bias.pulling_work(
        x, centers=puw.quantity(np.zeros(3), "nm"), stiffness="2 kJ/mol/nm**2"
    )
    np.testing.assert_array_equal(puw.get_value(p.cumulative), 0)
    opts = dict(
        edges=puw.quantity([-0.5, 0.5, 1.5, 2.5], "nm"),
        temperature="300 K",
        n_bootstrap=10,
    )
    with pytest.raises(lmt.ArgumentError):
        bias.pulling_profile(p, initial_equilibrium=False, **opts)
    with pytest.raises(lmt.ArgumentError):
        bias.pulling_profile(
            replace(result, cumulative=p.cumulative), initial_equilibrium=True, **opts
        )
    profile = bias.pulling_profile(p, initial_equilibrium=True, **opts)
    ref = np.exp(np.array([0, 1, 4]) / (R * 0.3))
    np.testing.assert_allclose(profile.probabilities, ref / ref.sum())
    np.testing.assert_allclose(profile.weight_ess, 2)
