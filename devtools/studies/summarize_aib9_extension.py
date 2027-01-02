"""Pack the four OpenCL controls and test the predeclared NPT window offline."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from landscapemt.diagnostics import npt_block_drift, npt_stability_window

from ._quantities import put, read_values
from .summarize_aib9_openmm import N_ATOMS, UNITS

DATA = Path(__file__).resolve().parents[2] / "docs/content/benchlab/molecular/aib9"
FIELDS = dict(UNITS, alpha="1/nm", launch_energies="kJ/mol", launch_forces="kJ/mol/nm")
LIMITS = dict(
    target_temperature="500 K",
    temperature_tolerance="15 K",
    max_relative_volume_change=0.05,
    max_energy_change_per_atom="0.25 kJ/mol",
)


def pack(paths, output, *, replicate=False):
    seed = 960001 if replicate else 950001
    parent = DATA / "relaxation.npz"
    sha = hashlib.sha256(parent.read_bytes()).hexdigest()
    with np.load(parent, allow_pickle=False) as data:
        launch = read_values(data, "positions", "nm")[:, -1]
        speed = read_values(data, "velocities", "nm/ps")[:, -1]
        box = read_values(data, "boxes", "nm")[:, -1]
        arrays = dict(
            parent_sha256=sha,
            frames=data["frames"],
            parent_step=data["steps"][-1],
            energy_terms=data["energy_terms"],
            dof=data["dof"],
            launch_platforms=["CPU", "OpenCL"],
            checkpoint_rows=[0, 500, 1000],
            steps=np.arange(1001) * 100,
        )
        dt = read_values(data, "dt", "ps")
        put(arrays, "dt", dt, "ps")
    keys = (*FIELDS, "seeds", "labels", "cores", "mesh")
    rows = {field: [] for field in keys}
    for i in range(4):
        with np.load(paths / f"path{i}.npz", allow_pickle=False) as path:
            np.testing.assert_array_equal(path["index"], i)
            np.testing.assert_array_equal(
                path["seeds"], [seed + 10 * i, seed + 10 * i + 1]
            )
            for field in ("platform", "device", "precision", "version"):
                if i == 0:
                    arrays[field] = path[field]
            for field in (
                "platform",
                "device",
                "precision",
                "version",
                "parent_sha256",
                "dof",
                "steps",
                "checkpoint_rows",
            ):
                np.testing.assert_array_equal(path[field], arrays[field])
            np.testing.assert_array_equal(read_values(path, "dt", "ps"), dt)
            for field in keys:
                rows[field].append(
                    read_values(path, field, FIELDS[field])
                    if field in FIELDS
                    else path[field]
                )
    collected = {field: np.stack(values) for field, values in rows.items()}
    np.testing.assert_allclose(collected["positions"][:, 0], launch, rtol=0, atol=2e-6)
    np.testing.assert_allclose(collected["velocities"][:, 0], speed, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(collected["boxes"][:, 0], box)
    np.testing.assert_allclose(
        collected["energies"][:, 0],
        collected["launch_energies"][:, 1],
        atol=1e-6,
        rtol=0,
    )
    for field, values in collected.items():
        if field in FIELDS:
            put(arrays, field, values, FIELDS[field])
        else:
            arrays[field] = values
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def screen(t, v, u):
    """The initial column is a boundary. Each 5 ps block has 25 samples."""
    reports = {}
    for size in (50, 25):
        drift = npt_block_drift(
            puw.quantity(t, "K"),
            puw.quantity(v, "nm**3"),
            puw.quantity(u, "kJ/mol"),
            block_size=size,
            n_atoms=N_ATOMS,
        )
        reports[size] = npt_stability_window(drift, min_blocks=250 // size, **LIMITS)
    return reports


def endpoint_changes(v, u, start, end):
    """Compare the first and last 20 ps of a fixed candidate interval."""

    def means(x):
        return x[:, start + 1 : start + 101].mean(axis=1), x[
            :, end - 99 : end + 1
        ].mean(axis=1)

    v1, v2 = means(v)
    u1, u2 = means(u)
    dv = (v2 - v1) / v1
    du = (u2 - u1) / N_ATOMS
    return dv, du, bool((np.abs(dv) < 0.05).all() and (np.abs(du) < 0.25).all())


def confirm(t, v, u, start):
    """Do not move a fixed boundary past a later failure."""
    extended = screen(t[:, start:], v[:, start:], u[:, start:])
    passed = all(report.common_start == 0 for report in extended.values())
    return passed and endpoint_changes(v, u, start, 1000)[2]


def evaluate(t, v, u):
    """Fit on the first 100 ps, then preserve that boundary or veto it."""
    training = screen(t[:, :501], v[:, :501], u[:, :501])
    candidates = [report.common_start for report in training.values()]
    if None in candidates:
        return training, None, False
    start = ((max(candidates) + 49) // 50) * 50
    if start > 250 or not endpoint_changes(v, u, start, 500)[2]:
        return training, None, False
    return training, start, confirm(t, v, u, start)


def summarize(archive):
    with np.load(archive, allow_pickle=False) as data:
        t = read_values(data, "temperatures", "K")
        v = np.linalg.det(read_values(data, "boxes", "nm"))
        u = read_values(data, "energies", "kJ/mol")[:, :, 0]
        dt = read_values(data, "dt", "ps")
        times = data["steps"] * dt
        fixed = data["seeds"][0, 0] == 960001
        if fixed:
            start = 500
            confirmed = confirm(t, v, u, start)
            training = screen(t[:, :501], v[:, :501], u[:, :501])
        else:
            training, start, confirmed = evaluate(t, v, u)
        print(
            "Fixed boundary (ps)" if fixed else "Candidate (ps)",
            None if start is None else times[start],
            "confirmed",
            confirmed,
        )
        for label, reports in (
            ("first half", training),
            ("second half", screen(t[:, 500:], v[:, 500:], u[:, 500:])),
        ):
            for size, report in reports.items():
                print(
                    label,
                    "block size",
                    times[size],
                    "ps, starting rows within half",
                    report.start_indices,
                )
        if start is not None:
            for end in [1000] if fixed else [500, 1000]:
                print(
                    "Endpoint shifts through",
                    times[end],
                    "ps",
                    endpoint_changes(v, u, start, end),
                )
        for part in (slice(1, 501), slice(501, 1001)):
            print(
                "Core fractions",
                np.mean(data["cores"][:, part] == data["cores"][:, :1], axis=1),
            )
            print(
                "Observed sign labels",
                [np.unique(row).tolist() for row in data["labels"][:, part]],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicate", action="store_true")
    options = parser.parse_args()
    pack(options.paths, options.output, replicate=options.replicate)
    summarize(options.output)
