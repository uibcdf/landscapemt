"""Check multistate input and solver candidates against a two-state reference."""

import argparse
import hashlib
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.constants import R
from scipy.special import softmax

import landscapemt as lmt

if __package__:
    from ._timing import time_pair
else:
    from _timing import time_pair

# Four iterations, three replicas. The sampled distributions of x=0 and
# x=1 have odds 3:1 and 1:3. The target has odds 2:1. All energies are reduced.
STATES = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 0, 1]])
X = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 1]])
ENERGIES = np.log(3.0) * np.stack((X, 1 - X), axis=-1)
TARGET = np.log(2.0) * X


def check_weights(ids, potentials, target, *, weights=None, samples=None):
    """Recover source identity after grouping samples by thermodynamic state."""
    np.testing.assert_array_equal(ids, STATES)
    np.testing.assert_allclose(potentials, ENERGIES)
    np.testing.assert_allclose(target, TARGET)
    order = np.argsort(ids.ravel(), kind="stable")
    counts = np.bincount(ids.ravel())
    np.testing.assert_array_equal(counts, [4, 8])
    u = potentials.reshape(-1, 2)[order].T
    ref = lmt.reweighting.mbar_weights(u, counts, target.ravel()[order])
    if weights is None:
        source = "pymbar.MBAR"
        if samples is None:
            weights = ref.weights
        else:
            mapped = lmt.reweighting.multistate_weights(samples, unsampled_state=0)
            weights = mapped.weights[order]
            np.testing.assert_allclose(weights, ref.weights)
    else:
        source = "FastMBAR.log_prob_mix"
        np.testing.assert_allclose(weights, ref.weights, rtol=1e-7, atol=0)
    by_frame = np.empty_like(X, dtype=float)
    by_frame.flat[order] = weights
    np.testing.assert_allclose(by_frame, np.where(X == 0, 2 / 15, 1 / 21))
    # Infer x from the recovered energy for this specific model. Reserve
    # the original X for independent checks of the two source tables.
    coordinate = potentials[..., 0] / np.log(3.0)
    result = lmt.equilibrium.basin_populations(
        list(coordinate.T),
        {"left": (-0.5, 0.5), "right": (0.5, 1.5)},
        weights=by_frame.T,
        weight_source=source,
        uncertainty=None,
    )
    np.testing.assert_array_equal(result.source_indices["left"], np.argwhere(X.T == 0))
    np.testing.assert_array_equal(result.source_indices["right"], np.argwhere(X.T == 1))
    np.testing.assert_allclose(result.populations["left"], 2 / 3)
    print("State counts", counts, "left fraction", result.populations["left"])


def check_openmmtools():
    import openmmtools
    from openmmtools.multistate import MultiStateReporter

    print("OpenMMTools", openmmtools.__version__)
    # This upstream archive contains 20 evaluations per sample but only
    # one sampled state. It is a reader check, not a multistate fit.
    folder = Path(openmmtools.__file__).parent / "data/reporter-examples"
    path = folder / "alanine_dipeptide_legacy.nc"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "8adfd9837f97d87c1db35ac47e6118462a4db56759967f13795f46996f4c4285"
        )
    with closing(MultiStateReporter(str(path), open_mode="r")) as reader:
        u, mask, unsampled = reader.read_energies()
        states = reader.read_replica_thermodynamic_states()
        assert u.shape == mask.shape == (3, 1, 20)
        assert np.all(mask == 1) and unsampled.shape == (3, 1, 0)
        np.testing.assert_array_equal(states, np.zeros((3, 1), dtype=int))
    saved = lmt.reweighting.read_openmmtools(
        path, checkpoint_file=folder / "alanine_dipeptide_legacy_checkpoint.nc"
    )
    np.testing.assert_allclose(saved.reduced_potentials, u[:, 0].T)
    np.testing.assert_array_equal(saved.state_indices, states.ravel())
    with np.testing.assert_raises_regex(
        lmt.ArgumentError, "at least two sampled states"
    ):
        lmt.reweighting.multistate_weights(saved, target_state=0)

    def roundtrip(path, evaluated):
        with closing(MultiStateReporter(path, open_mode="w")) as writer:
            for i, row in enumerate(STATES):
                writer.write_replica_thermodynamic_states(row, i)
                writer.write_energies(ENERGIES[i], evaluated[i], TARGET[i, :, None], i)
                writer.write_last_iteration(i)
        with closing(MultiStateReporter(path, open_mode="r")) as reader:
            u, mask, unsampled = reader.read_energies()
            states = reader.read_replica_thermodynamic_states()
        np.testing.assert_array_equal(mask, evaluated)
        np.testing.assert_allclose(u, ENERGIES)
        saved = lmt.reweighting.read_openmmtools(path)
        np.testing.assert_array_equal(saved.evaluation_mask, mask.reshape(-1, 2).T)
        check_weights(states, u, unsampled[..., 0], samples=saved)

    with TemporaryDirectory() as tmp:
        evaluated = np.ones_like(ENERGIES, dtype=np.int8)
        roundtrip(str(Path(tmp) / "exchange.nc"), evaluated)
        # Repeat with the same numeric values but one missing evaluation.
        evaluated[0, 0, 1] = 0
        with np.testing.assert_raises_regex(lmt.ArgumentError, "dense MBAR"):
            roundtrip(str(Path(tmp) / "incomplete.nc"), evaluated)


def check_alchemlyb():
    from alchemlyb.parsing.gmx import extract_u_nk

    print("alchemlyb", version("alchemlyb"))
    temperature = 300.0
    # Write a separate ordered XVG series for each state. Preserve a side
    # table of original row IDs because the time axes restart in each file.
    recovered = np.full_like(ENERGIES.reshape(-1, 2), np.nan)
    assignments = np.full(STATES.size, -1)
    with TemporaryDirectory() as tmp:
        for state in (1, 0):
            rows = np.flatnonzero(STATES.ravel() == state)
            time = np.arange(len(rows)) * 2.0
            energy = ENERGIES.reshape(-1, 2)[rows] * (R * temperature / 1000)
            data = np.column_stack(
                (time, energy[:, state], energy - energy[:, state, None])
            )
            header = rf'''@ subtitle "T = 300 (K) \xl\f{{}} state {state}: fep-lambda = {state}.0"
@ xaxis label "Time (ps)"
@ s0 legend "Potential Energy (kJ/mol)"
@ s1 legend "\xD\f{{}}H \xl\f{{}} to 0.0"
@ s2 legend "\xD\f{{}}H \xl\f{{}} to 1.0"'''
            path = Path(tmp) / f"state{state}.xvg"
            np.savetxt(path, data, header=header, comments="")
            frame = extract_u_nk(str(path), T=temperature, filter=False)
            assert frame.attrs["energy_unit"] == "kT"
            assert frame.attrs["temperature"] == temperature
            np.testing.assert_array_equal(frame.index.get_level_values("time"), time)
            labels = frame.index.get_level_values("fep-lambda")
            np.testing.assert_array_equal(labels, state)
            assignments[rows] = labels
            recovered[rows] = frame[[0.0, 1.0]].to_numpy()
    check_weights(
        assignments.reshape(STATES.shape), recovered.reshape(ENERGIES.shape), TARGET
    )


def check_fastmbar(timings=False):
    import torch
    from FastMBAR import FastMBAR

    print("FastMBAR", version("FastMBAR"), "torch", torch.__version__)
    order = np.argsort(STATES.ravel(), kind="stable")
    u = ENERGIES.reshape(-1, 2)[order].T
    fit = FastMBAR(u, np.bincount(STATES.ravel()), cuda=False, method="Newton")
    np.testing.assert_allclose(fit.DeltaF, 0.0, atol=1e-8)
    weights = softmax(-TARGET.ravel()[order] - fit.log_prob_mix)
    check_weights(STATES, ENERGIES, TARGET, weights=weights)
    for n_states in (7, 21):
        compare_harmonic_states(n_states, timings)


def compare_harmonic_states(n_states, timings):
    """Compare independent normal samples with equal exact partition functions."""
    import pymbar
    from FastMBAR import FastMBAR

    centers = np.linspace(-2, 2, n_states)
    counts = np.full(n_states, 512)
    x = np.random.default_rng(98).normal(np.repeat(centers, counts), 1.0)
    u = 0.5 * (x - centers[:, None]) ** 2
    target = 0.5 * (x - 0.25) ** 2

    def fastmbar_cpu():
        fit = FastMBAR(u, counts, cuda=False, method="Newton")
        return fit.DeltaF, fit.DeltaF_std, fit.log_prob_mix

    def pymbar_cpu():
        fit = pymbar.MBAR(u, counts)
        result = fit.compute_free_energy_differences()
        return result["Delta_f"], result["dDelta_f"]

    delta, std, log_mix = fastmbar_cpu()
    delta_ref, std_ref = pymbar_cpu()
    np.testing.assert_allclose(delta, delta_ref, rtol=0, atol=1e-6)
    np.testing.assert_allclose(std, std_ref, rtol=0, atol=1e-7)
    # The target check is outside the sampled-state fit timings.
    weights = softmax(-target - log_mix)
    reference = lmt.reweighting.mbar_weights(u, counts, target)
    error = np.abs(weights - reference.weights).sum()
    assert error < 1e-6
    assert abs(x @ weights - 0.25) < 0.08
    print(
        f"{n_states} states, {len(x)} samples, mean={x @ weights:.6f}, "
        f"L1 weight difference={error:.3g}, max |Δf difference|={np.max(abs(delta - delta_ref)):.3g}, "
        f"max |SE difference|={np.max(abs(std - std_ref)):.3g}"
    )
    if timings:
        time_pair(pymbar_cpu, fastmbar_cpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "providers", nargs="+", choices=("openmmtools", "alchemlyb", "fastmbar")
    )
    parser.add_argument(
        "--timings", action="store_true", help="Time sampled-state fits with fastmbar"
    )
    args = parser.parse_args()
    for name in args.providers:
        if name == "openmmtools":
            check_openmmtools()
        elif name == "alchemlyb":
            check_alchemlyb()
        else:
            check_fastmbar(args.timings)
