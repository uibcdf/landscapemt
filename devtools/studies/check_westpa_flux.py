"""Compare WESTPA recycling records with endpoints and an exact first passage."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from westpa.analysis import Run
from westpa.cli.tools.w_fluxanl import extract_fluxes
from westpa.core.data_manager import WESTDataManager
from westpa.core.states import TargetState
from westpa.core.systems import WESTSystem
from westpa.core.we_driver import NewWeightEntry

if __package__:
    from .check_westpa_archive import check
else:
    from check_westpa_archive import check


def read_flux(path, target, iterations):
    reader = WESTDataManager()
    reader.we_h5filename = str(path)
    reader.open_backing("r")
    try:
        fluxes = extract_fluxes(1, iterations + 1, data_manager=reader)
        assert set(fluxes) == {target}
        return fluxes[target]
    finally:
        reader.close_backing()


def check_fixture(path):
    check(path)
    hits, weights = [], []
    with Run.open(path) as run:
        for it in run:
            (target,) = it.target_states
            assert target.label == "bound" and target.state_id == 0
            np.testing.assert_allclose(target.pcoord, [1.2])
            events = [
                (it.number, walker.index, walker.weight)
                for walker in it.recycled_walkers
            ]
            hits.extend(events)
            weights.append(sum(event[2] for event in events))
    # The separately supplied w_succ output contains only successful events.
    reference = np.loadtxt(path.with_name("w_succ_ref.txt"))
    np.testing.assert_array_equal(np.asarray(hits)[:, :2], reference[:, :2])
    np.testing.assert_allclose(
        np.asarray(hits)[:, 2], reference[:, 2], rtol=1e-11, atol=0
    )
    counts = np.bincount(reference[:, 0].astype(int), minlength=51)[1:]
    weights = np.asarray(weights)
    assert len(weights) == 50
    reported = read_flux(path, "bound", len(weights))
    # This version starts at the first stored recycling record. Independently
    # verify every omitted zero from completed segments with a defined target.
    np.testing.assert_array_equal(reported["n_iter"], np.arange(40, 51))
    idx = reported["n_iter"].astype(int) - 1
    np.testing.assert_array_equal(reported["count"], counts[idx])
    np.testing.assert_allclose(reported["flux"], weights[idx], atol=0, rtol=1e-12)
    np.testing.assert_array_equal(weights[: idx[0]], 0)
    np.testing.assert_allclose(
        reported["flux"].sum(), weights.sum(), atol=0, rtol=1e-12
    )
    print(
        f"Target bound: {len(hits)} hits, weight {weights.sum():.12g}, "
        f"mean per complete iteration {weights.mean():.12g}, "
        f"mean over returned rows {reported['flux'].mean():.12g}"
    )


def write_recycling_records(path, arrivals):
    """Write only the native WESTPA fields needed by the flux reader."""
    writer = WESTDataManager()
    writer.we_h5filename = str(path)
    writer.system = WESTSystem()
    writer.prepare_backing()
    try:
        writer.save_target_states([TargetState("sink", [2.0])], n_iter=1)
        for i, incoming in enumerate(arrivals, 1):
            writer.require_iter_group(i + 1)
            if incoming > 0:
                events = [
                    NewWeightEntry(
                        NewWeightEntry.NW_SOURCE_RECYCLED,
                        weight=incoming * fraction,
                        prev_seg_id=j,
                        prev_init_pcoord=[1],
                        prev_final_pcoord=[2],
                        new_init_pcoord=[0],
                        target_state_id=0,
                        initial_state_id=0,
                    )
                    for j, fraction in enumerate((0.25, 0.75))
                ]
                writer.save_new_weight_data(i + 1, events)
        writer.current_iteration = len(arrivals) + 1
    finally:
        writer.close_backing()


def check_intermittent_arrivals():
    """Expose the effect of missing output rows even when the target persists."""
    # A deterministic two-step cycle reaches the sink every other step.
    arrivals = np.tile([0.0, 1.0], 4)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "alternating.h5"
        write_recycling_records(path, arrivals)
        events = read_flux(path, "sink", len(arrivals))
    np.testing.assert_array_equal(events["n_iter"], [8])
    np.testing.assert_array_equal(events["flux"], [1.0])
    # Missing entries cannot be filled with zeros from this output alone.
    assert events["flux"].sum() != arrivals.sum()
    print(
        f"Alternating events: {len(events)}/{len(arrivals)} iterations returned, "
        f"weight {events['flux'].sum()} of {arrivals.sum()}"
    )


def check_first_passage():
    # A -> I with probability 1/4. I -> A and I -> sink each have probability
    # 1/4. All remaining probability stays put. Each step takes 2 ps.
    transient = np.array([[0.75, 0.25], [0.25, 0.5]])
    tau_ps = 2.0
    time_to_sink = tau_ps * np.linalg.solve(np.eye(2) - transient, np.ones(2))
    np.testing.assert_allclose(time_to_sink, [24, 16])
    # Independent forward propagation with immediate recycling to A.
    a, intermediate = 1.0, 0.0
    arrivals = []
    for _ in range(40):
        hit = intermediate / 4
        arrivals.append(hit)
        a, intermediate = (
            0.75 * a + 0.25 * intermediate + hit,
            0.25 * a + 0.5 * intermediate,
        )
        np.testing.assert_allclose(a + intermediate, 1.0, atol=1e-15, rtol=0)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.h5"
        write_recycling_records(path, arrivals)
        events = read_flux(path, "sink", len(arrivals))
    np.testing.assert_array_equal(events["n_iter"], np.arange(2, 41))
    np.testing.assert_array_equal(events["count"], 2)
    np.testing.assert_allclose(events["flux"], arrivals[1:], atol=1e-15, rtol=0)
    # The known recurrence gives an exact convergence check for this chain.
    expected = (1 - 0.25 ** np.arange(40)) / 12
    np.testing.assert_allclose(arrivals, expected, atol=1e-15, rtol=0)
    stationary = events["flux"][-10:] / tau_ps
    np.testing.assert_allclose(stationary, 1 / 24, rtol=1e-12, atol=0)
    mfpt = 1 / stationary.mean()
    np.testing.assert_allclose(mfpt, time_to_sink[0], rtol=1e-12, atol=0)
    # Early flux is transient. An unqualified reciprocal is biased here.
    assert abs(tau_ps / np.mean(arrivals[:3]) - mfpt) > 5
    print(
        f"Stationary flux {stationary.mean():.9f} /ps, first passage from A {mfpt:.6f} ps"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="WESTPA v2022.16 tests/refs/west_ref.h5"
    )
    check_fixture(parser.parse_args().archive)
    check_intermittent_arrivals()
    check_first_passage()
