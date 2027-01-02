"""Pack the four independent Aib9 paths and report every NPT screen."""

import argparse
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from landscapemt.diagnostics import npt_block_drift

from ._quantities import put, read_values

UNITS = dict(
    angles="rad",
    boxes="nm",
    energies="kJ/mol",
    temperatures="K",
    positions="nm",
    velocities="nm/ps",
)
N_ATOMS = 4749


def summarize(folder, output):
    fields = {key: [] for key in (*UNITS, "seeds", "labels", "cores")}
    steps = np.arange(0, 5001, 100)
    data = dict(
        frames=[717, 717, 3092, 3092],
        steps=steps,
        checkpoint_rows=[0, 10, 50],
        dof=9554,
        energy_terms=["potential", "kinetic"],
    )
    put(data, "dt", np.array(0.002), "ps")
    for i in range(4):
        with np.load(folder / f"path{i}.npz", allow_pickle=False) as path:
            np.testing.assert_equal(int(path["index"]), i)
            np.testing.assert_array_equal(path["steps"], steps)
            np.testing.assert_array_equal(
                path["seeds"], np.arange(930001, 930005) + 10 * i
            )
            np.testing.assert_equal(int(path["dof"]), data["dof"])
            np.testing.assert_allclose(read_values(path, "dt", "ps"), 0.002)
            for key, rows in fields.items():
                rows.append(
                    read_values(path, key, UNITS[key]) if key in UNITS else path[key]
                )
    a = {key: np.stack(rows) for key, rows in fields.items()}
    for key, values in a.items():
        if key in UNITS:
            put(data, key, values, UNITS[key])
        else:
            data[key] = values
    assert a["positions"].shape == a["velocities"].shape == (4, 3, N_ATOMS, 3)
    np.testing.assert_array_equal(a["positions"][::2, 0], a["positions"][1::2, 0])
    np.testing.assert_array_equal(a["cores"][:, 0], [0, 0, 31, 31])
    boxes = a["boxes"]
    np.testing.assert_array_equal(boxes[:, :11], np.repeat(boxes[:, :1], 11, axis=1))
    v = np.linalg.det(boxes)
    if np.any(v <= 0):
        raise ValueError("Invalid periodic volume")
    report = npt_block_drift(
        puw.quantity(a["temperatures"][:, 10:], "K"),
        puw.quantity(v[:, 10:], "nm**3"),
        puw.quantity(a["energies"][:, 10:, 0], "kJ/mol"),
        block_size=20,
        n_atoms=N_ATOMS,
    )
    t = puw.get_value(report.mean_temperature, to_unit="K")
    dv = report.relative_volume_change[:, 0]
    du = puw.get_value(report.energy_change_per_atom, to_unit="kJ/mol")[:, 0]
    passed = (
        (np.abs(t - 500) <= 15).all(axis=1)
        & (report.volume_changes > 0).all(axis=1)
        & (np.abs(dv) < 0.05)
        & (np.abs(du) < 0.25)
    )
    for i in range(4):
        print(
            i,
            "T (K)",
            t[i],
            "dV (%)",
            100 * dv[i],
            "dU/N (kJ/mol)",
            du[i],
            "changes",
            report.volume_changes[i],
            "pass",
            passed[i],
            "sign states",
            np.unique(a["labels"][i], return_counts=True),
            "core states",
            np.unique(a["cores"][i], return_counts=True),
        )
    with output.open("xb") as stream:
        np.savez_compressed(stream, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    summarize(options.paths, options.output)
