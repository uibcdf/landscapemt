"""Audit the four conventional Aib9 runs without opening an engine checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from landscapemt.diagnostics import (
    basin_discovery,
    npt_block_drift,
    simulation_throughput,
)
from landscapemt.kinetics import StateTrajectory, extract_passages

from ._quantities import put, read_values

DATA = Path(__file__).resolve().parents[2] / "docs/content/benchlab/molecular/aib9"
NAMES = ("R1", "R2", "L1", "L2")
N_ATOMS = 4749
ROWS = 500
STRIDE = 100
SAVE = 50
CHUNKS = 100
LIMIT = 500
MANIFEST = "9759cadda653688be5ced6bb4de5fe2d0a1a5b7f3009b54f4b5c2c40e1dfccd8"
DT = 0.002
DOF = 9554
FIELDS = dict(
    angles="rad",
    boxes="nm",
    energies="kJ/mol",
    temperatures="K",
    positions="nm",
    velocities="nm/ps",
    elapsed="s",
)


def parent_states():
    """Read the four matched 100 ps states, including velocity and box."""
    parent = DATA / "replication.npz"
    with np.load(parent, allow_pickle=False) as data:
        slot = 1
        row = data["checkpoint_rows"][slot]
        np.testing.assert_array_equal(data["frames"], [717, 717, 3092, 3092])
        np.testing.assert_allclose(
            data["steps"][row] * read_values(data, "dt", "ps"), 100
        )
        states = {
            k: read_values(data, k, FIELDS[k])[
                :, slot if k in ("positions", "velocities") else row
            ]
            for k in ("positions", "velocities", "boxes", "energies")
        }
    states["parent_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
    with np.load(DATA / "aib9.npz", allow_pickle=False) as source:
        states["quartets"] = source["quartets"]
    return states


def check_overlap(previous, current):
    """Compare both observations before dropping the duplicate boundary."""
    for key, tolerance in (
        ("positions", 1e-9),
        ("velocities", 1e-9),
        ("boxes", 1e-10),
        ("angles", 1e-8),
        ("energies", 1e-5),
        ("temperatures", 1e-7),
    ):
        np.testing.assert_allclose(
            current[key][0], previous[key][-1], atol=tolerance, rtol=0, err_msg=key
        )
    for key in ["labels", "cores"]:
        np.testing.assert_equal(current[key][0], previous[key][-1])


def check_launch(data, first, parent, i):
    for key, tol in (("positions", 2e-6), ("velocities", 1e-6), ("boxes", 0)):
        np.testing.assert_allclose(first[key][0], parent[key][i], rtol=0, atol=tol)
    energy = read_values(data, "launch_energies", "kJ/mol")
    forces = read_values(data, "launch_forces", "kJ/mol/nm")
    if energy.shape != (2, 2) or forces.shape != (2, N_ATOMS, 3):
        raise ValueError("Unexpected launch comparison axes")
    np.testing.assert_allclose(energy[1], first["energies"][0], rtol=0, atol=1e-5)
    np.testing.assert_allclose(energy[:, 0], energy[0, 0], rtol=0, atol=0.1)
    np.testing.assert_allclose(energy[:, 1], energy[0, 1], rtol=0, atol=0.01)
    np.testing.assert_allclose(energy[0, 0], parent["energies"][i, 0], rtol=0, atol=0.1)
    np.testing.assert_allclose(
        energy[0, 1], parent["energies"][i, 1], rtol=0, atol=0.01
    )
    relative = np.linalg.norm(forces[1] - forces[0]) / np.linalg.norm(forces[0])
    if not relative < 3e-5:
        raise ValueError("Relative RMS error on launch")
    return relative, energy[1] - energy[0]


def read_block(data, expected, number):
    for key, value in expected.items():
        np.testing.assert_array_equal(data[key], value, err_msg=key)
    np.testing.assert_equal(data["block"].item(), number)
    np.testing.assert_array_equal(
        data["steps"], (number * ROWS + np.arange(ROWS + 1)) * STRIDE
    )
    np.testing.assert_array_equal(data["full_rows"], np.arange(0, ROWS + 1, SAVE))
    np.testing.assert_allclose(read_values(data, "dt", "ps"), DT, rtol=0, atol=1e-12)
    if (
        hashlib.sha256(data["checkpoint"].tobytes()).hexdigest()
        != data["checkpoint_sha256"].item()
    ):
        raise ValueError("Invalid checkpoint digest")
    block = {key: read_values(data, key, unit) for key, unit in FIELDS.items()}
    if block["elapsed"].ndim != 0 or block["elapsed"] <= 0:
        raise ValueError("Expected positive measured duration")
    sizes = dict(
        positions=(ROWS // SAVE + 1, N_ATOMS, 3),
        velocities=(ROWS // SAVE + 1, N_ATOMS, 3),
        boxes=(ROWS + 1, 3, 3),
        energies=(ROWS + 1, 2),
        temperatures=(ROWS + 1,),
        angles=(ROWS + 1, 18),
    )
    for field, shape in sizes.items():
        if block[field].shape != shape:
            raise ValueError(f"Unexpected shape of {field}")
    np.testing.assert_allclose(
        block["temperatures"],
        2 * block["energies"][:, 1] / (DOF * 0.00831446261815324),
        rtol=1e-8,
    )
    if (
        not (np.linalg.det(block["boxes"]) > 0).all()
        or not (block["temperatures"] > 0).all()
    ):
        raise ValueError("Nonpositive box volume or temperature")
    block["labels"] = data["labels"]
    block["cores"] = data["cores"]
    block["restored"] = bool(data["restored"])
    return block


def decode(angles):
    """Read the five central φ signs and the stricter ten-angle core in radians."""
    labels = (angles[..., ::2] > 0) @ np.array([16, 8, 4, 2, 1], dtype=np.uint8)
    right = ((angles < 0) & (angles > -np.pi / 2)).all(axis=-1)
    left = ((angles > 0) & (angles < np.pi / 2)).all(axis=-1)
    return labels, np.where(right, 0, np.where(left, 31, 32)).astype(np.uint8)


def check_full_states(block, quartets):
    """Check all 18 recorded angles against each available Cartesian state."""
    a, b, c, d = np.moveaxis(block["positions"][:, quartets, :], -2, 0)
    axis = c - b
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    u, v = np.cross(b - a, axis), np.cross(axis, d - c)
    measured = np.arctan2((np.cross(u, v) * axis).sum(axis=-1), (u * v).sum(axis=-1))
    error = (measured - block["angles"][::SAVE] + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-5)
    return np.max(np.abs(error))


def verified_prefix(prefix, i):
    """Bind the exact December 10 ns blocks before a continuation."""
    manifest = (prefix / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Wrong 10 ns campaign manifest")
    entries = {
        k: v for v, k in (line.split() for line in manifest.decode().splitlines())
    }
    paths = []
    for j in range(CHUNKS):
        key = f"path{i}/block{j:03d}.npz"
        path = prefix / key
        if hashlib.sha256(path.read_bytes()).hexdigest() != entries[key]:
            raise ValueError(f"Changed prefix at {key}")
        paths.append(path)
    return paths


def read_path(folder, i, parent, n_blocks=CHUNKS, *, prefix=None, seed=990001):
    """Check and join a consecutive path across optional continuation files."""
    if not 1 <= n_blocks <= LIMIT or (prefix is not None and n_blocks <= CHUNKS):
        raise ValueError("Invalid number of study blocks")
    original = [] if prefix is None else verified_prefix(prefix, i)
    expected = dict(
        index=i,
        parent_sha256=parent["parent_sha256"],
        dof=DOF,
        platform="OpenCL",
        precision="mixed",
        seeds=[seed + 10 * i, seed + 1 + 10 * i],
    )
    pieces = {
        k: []
        for k in ("angles", "volumes", "temperatures", "potential", "labels", "cores")
    }
    elapsed, restored, errors = [], [], []
    previous = None
    for number in range(n_blocks):
        path = (
            original[number]
            if number < len(original)
            else folder / f"path{i}" / f"block{number:03d}.npz"
        )
        with np.load(path, allow_pickle=False) as data:
            if number == 0:
                for key in ("version", "device", "mesh"):
                    expected[key] = data[key]
            block = read_block(data, expected, number)
            if original and number == CHUNKS and not block["restored"]:
                raise ValueError("Missing checkpoint continuation at 10 ns")
            if previous is None:
                relative, gap = check_launch(data, block, parent, i)
                alpha = read_values(data, "alpha", "1/nm")
                if block["restored"]:
                    raise ValueError("A new launch cannot be a resumed chunk")
            else:
                check_overlap(previous, block)
        errors.append(check_full_states(block, parent["quartets"]))
        rows = slice(int(number > 0), None)
        for key in ("temperatures", "cores", "labels"):
            pieces[key].append(block[key][rows])
        pieces["angles"].append(block["angles"][rows, 4:14])
        pieces["volumes"].append(np.linalg.det(block["boxes"][rows]))
        pieces["potential"].append(block["energies"][rows, 0])
        elapsed.append(block["elapsed"])
        restored.append(block["restored"])
        previous = block
    result = {k: np.concatenate(v) for k, v in pieces.items()}
    labels, cores = decode(result["angles"])
    np.testing.assert_array_equal(labels, result["labels"])
    np.testing.assert_array_equal(cores, result["cores"])
    if labels.shape != (n_blocks * ROWS + 1,):
        raise ValueError("Unexpected number of observations")
    result.update(
        expected,
        elapsed=np.array(elapsed),
        restored=np.array(restored),
        relative=relative,
        alpha=alpha,
        max_angle_error=max(errors),
        launch_gap=gap,
        final_positions=previous["positions"][-1],
        final_velocities=previous["velocities"][-1],
        final_box=previous["boxes"][-1],
    )
    return result


def schedule(folder):
    """Read optional, externally measured worker intervals on one monotonic clock."""
    files = [folder / f"timing{i}.json" for i in range(4)]
    if not any(p.exists() for p in files):
        return None
    if not all(p.exists() for p in files):
        raise ValueError("Missing worker time. Supply every interval or omit all four.")
    timings = []
    for i, path in enumerate(files):
        record = json.loads(path.read_text())
        if record["unit"] != "s" or record["path"] != i:
            raise ValueError(f"Wrong clock or worker ID in {path}")
        timings.append((record["offset"], record["elapsed"]))
    result = np.asarray(timings)
    if (
        result.shape != (4, 2)
        or result.dtype.kind not in "ifu"
        or not np.isfinite(result).all()
        or np.any(result[:, 0] < 0)
        or np.any(result[:, 1] <= 0)
    ):
        raise ValueError("Invalid worker times")
    return result.T


def pack(folder, output, *, n_blocks=CHUNKS, prefix=None):
    """Validate all four runs before writing the compact, portable evidence."""
    paths = output / "reference.npz", output / "reference_angles.npz"
    if any(p.exists() for p in paths):
        raise FileExistsError("Choose a fresh output directory")
    parent = parent_states()
    if n_blocks not in (CHUNKS, LIMIT) or (n_blocks == LIMIT) != (prefix is not None):
        raise ValueError("Publish the full 10 ns control or its 50 ns extension")
    runs = [read_path(folder, i, parent, n_blocks, prefix=prefix) for i in range(4)]
    for key in ("version", "platform", "precision", "device"):
        for run in runs[1:]:
            np.testing.assert_array_equal(run[key], runs[0][key])

    def stack(key):
        return np.stack([run[key] for run in runs])

    size = ROWS * n_blocks
    arrays = dict(
        names=NAMES,
        frames=[717, 717, 3092, 3092],
        parent_sha256=parent["parent_sha256"],
        steps=np.arange(size + 1) * STRIDE,
        full_rows=np.arange(0, size + 1, SAVE),
        block_ends=np.arange(1, n_blocks + 1) * ROWS,
        dof=DOF,
        n_atoms=N_ATOMS,
        launch_terms=["potential", "kinetic"],
        launch_relative_rms=stack("relative"),
        **{key: runs[0][key] for key in ("version", "platform", "device", "precision")},
        **{key: stack(key) for key in ("seeds", "restored", "labels", "cores", "mesh")},
    )
    put(arrays, "dt", np.array(DT), "ps")
    put(arrays, "parent_time", np.array(100.0), "ps")
    for key, unit in [
        ("volumes", "nm**3"),
        ("temperatures", "K"),
        ("potential", "kJ/mol"),
        ("launch_gap", "kJ/mol"),
        ("max_angle_error", "rad"),
        ("alpha", "1/nm"),
        ("elapsed", "s"),
        ("final_positions", "nm"),
        ("final_velocities", "nm/ps"),
        ("final_box", "nm"),
    ]:
        put(arrays, key, stack(key), unit)
    times = schedule(folder) if prefix is None else None
    if times is not None:
        offset, duration = times
        if np.any(duration < stack("elapsed").sum(axis=1)):
            raise ValueError(
                "Worker wall time cannot be shorter than its sampling intervals"
            )
        put(arrays, "start_offsets", offset, "s")
        put(arrays, "wall_times", duration, "s")

    # Store the ten angles used by the endpoint rules. Use compact precision
    # only when it preserves every observed cell and core assignment.
    central = stack("angles")
    compact = central.astype(np.float32)
    codes = decode(compact)
    if not all(
        np.array_equal(c, arrays[k])
        for c, k in zip(codes, ("labels", "cores"), strict=True)
    ):
        compact = central
    torsions = dict(
        names=NAMES,
        steps=arrays["steps"],
        residues=np.arange(3, 8),
        pairs=["phi", "psi"],
        quartets=parent["quartets"][4:14],
    )
    put(torsions, "central_angles", compact, "rad")
    output.mkdir(exist_ok=True, parents=True)
    for path, archive in zip(paths, (arrays, torsions), strict=True):
        with path.open("xb") as stream:
            np.savez_compressed(stream, **archive)


def report(path):
    with np.load(path, allow_pickle=False) as data:
        labels, cores = data["labels"], data["cores"]
        times = read_values(data, "dt", "ps") * data["steps"]
        sample = read_values(data, "elapsed", "s").sum(axis=1)
        work = puw.quantity(np.full(len(labels), times[-1]), "ps")
        rates = simulation_throughput(work, puw.quantity(sample, "s"))
        blocks = npt_block_drift(
            *[
                puw.quantity(read_values(data, k, u), u)
                for k, u in (
                    ("temperatures", "K"),
                    ("volumes", "nm**3"),
                    ("potential", "kJ/mol"),
                )
            ],
            block_size=5000,
            n_atoms=N_ATOMS,
        )
        for metric, unit in [
            (blocks.mean_temperature, "K"),
            (blocks.mean_volume, "nm**3"),
            (blocks.mean_potential_energy, "kJ/mol"),
        ]:
            x = puw.get_value(metric, to_unit=unit)
            print(
                "1 ns block ranges by path",
                unit,
                np.column_stack((x.min(axis=1), x.max(axis=1))),
            )
        if len(times) > ROWS * CHUNKS + 1:
            print(
                "Extra 40 ns sampling seconds per path",
                read_values(data, "elapsed", "s")[:, CHUNKS:].sum(axis=1),
            )
        print(
            "Sampling per path (ns/day)",
            puw.get_value(rates.run_rates, to_unit="ns/day"),
        )
        if "wall_times" in data:
            full = simulation_throughput(
                work,
                puw.quantity(read_values(data, "wall_times", "s"), "s"),
                start_offsets=puw.quantity(
                    read_values(data, "start_offsets", "s"), "s"
                ),
            )
            print(
                "End to end per path (ns/day)",
                puw.get_value(full.run_rates, to_unit="ns/day"),
            )
            print(
                "Campaign (ns/day)", puw.get_value(full.campaign_rate, to_unit="ns/day")
            )
        for dwell in (1, 101):
            visits = basin_discovery(
                labels, n_basins=32, min_dwell=dwell, initially_visited=[0, 31]
            )
            first = visits.first_confirmation
            for ns in (1, 2, 5, 10, 20, 30, 40, 50):
                if ns * 1000 > times[-1]:
                    continue
                hit = (first > 0) & (first <= np.searchsorted(times, ns * 1000))
                print(
                    "Dwell",
                    dwell,
                    "observations at",
                    ns,
                    "ns per path",
                    int(hit.sum()),
                    np.flatnonzero(hit),
                )
        for name, series in (("signs", labels), ("cores", cores)):
            runs = [
                StateTrajectory(NAMES[i], row, np.arange(len(row)))
                for i, row in enumerate(series)
            ]
            events = extract_passages(
                runs, endpoints=(0, 31), dt=puw.quantity(times[1], "ps"), min_dwell=101
            )
            print(name, "passages", len(events.passages))
            for p in events.passages:
                print(
                    NAMES[p.trajectory_index],
                    (p.route[0], p.route[-1]),
                    times[[p.departure, p.arrival, p.confirmation]],
                    "ps",
                )
        print("Starting core occupancy", (cores[:, 1:] == cores[:, :1]).mean(axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, choices=(CHUNKS, LIMIT), default=CHUNKS)
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args()
    pack(args.runs, args.output, n_blocks=args.blocks, prefix=args.prefix)
    report(args.output / "reference.npz")
