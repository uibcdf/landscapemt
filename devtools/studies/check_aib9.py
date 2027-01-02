"""Audit two Zenodo deposits of Aib9 and trace observed helix inversions.

Run from the checkout with the three original ZIPs. Only the named files in
the checked archives are read. No deposited program or PLUMED input is run.
"""

import argparse
import hashlib
import io
import re
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mdtraj as md
import molsysmt as msm
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pyunitwizard as puw

from landscapemt.kinetics import StateTrajectory, extract_passages

from ._quantities import put

CHECKSUMS = {
    "aib9.zip": "dd96e7f2e42921d0b3c2ce71570aac52",
    "aib9_openmm.zip": "19d8ed738407e5a320894e514b584604",
    "aib9.out.zip": "403e5394d950ad76ecc7059fa6535453",
}
N_ATOMS = 4749
N_FRAMES = 22277


def check_inputs(folder):
    for name, checksum in CHECKSUMS.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != checksum:
                raise ValueError(f"Unexpected archive for {name}")


def cells(phi):
    """Encode the signs of the central five φ angles in residue order."""
    if not np.all(np.isfinite(phi)) or np.any(np.abs(phi) > np.pi):
        raise ValueError("Invalid φ values in radians")
    return (phi[:, 2:7] > 0).astype("u1") @ np.array([16, 8, 4, 2, 1], dtype="u1")


def quartets(script):
    rows = re.findall(rb"(?m)^(phi|psi)_(\d+): TORSION ATOMS=([\d,]+)", script)
    expected = [
        (name, str(i).encode()) for i in range(1, 10) for name in (b"phi", b"psi")
    ]
    if [(name, idx) for name, idx, _ in rows] != expected:
        raise ValueError("Unexpected PLUMED definitions")
    return np.array([list(map(int, ids.split(b","))) for _, _, ids in rows]) - 1


def topology(gmx, omm, work, arrays):
    """Reconcile the three topologies, cap names, torsions and CMAP grid."""
    for name in ("PROA.itp", "TIP3.itp", "forcefield.itp", "topol.top"):
        raw = gmx.read("aib9/test/" + name)
        if raw != gmx.read("aib9/ref/" + name):
            raise ValueError(f"GROMACS models differ at {name}")
        prefix = "" if name == "topol.top" else "toppar/"
        other = omm.read("aib9_openmm/" + prefix + name)
        if other.replace(b"toppar/", b"").strip() != raw.strip():
            raise ValueError(f"OpenMM model differs at {name}")
        (work / name).write_bytes(raw)

    ff = (work / "forcefield.itp").read_text()
    grid = ff.split("[ cmaptypes ]")[1].split("24 24")[1].replace("\\", " ")
    grid = np.array(grid.split(), dtype=float).reshape(24, 24)
    mirror = (-np.arange(24)) % 24
    np.testing.assert_array_equal(grid, grid[np.ix_(mirror, mirror)])

    top = app.GromacsTopFile(str(work / "topol.top"))
    atoms = list(top.topology.atoms())
    # Read cap names before OpenMM applies its PDB hydrogen aliases.
    protein = (work / "PROA.itp").read_text()
    atom_rows = protein.split("[ atoms ]")[1].split("[ bonds ]")[0].splitlines()
    names = [
        line.split()[4]
        for line in atom_rows
        if line.strip() and not line.startswith(";")
    ]
    for raw in (gmx.read("aib9/test/step5_1.gro"), omm.read("aib9_openmm/aib9.gro")):
        gro_names = [line[10:15].strip().decode() for line in raw.splitlines()[2:-1]]
        if gro_names != names + ["OH2", "H1", "H2"] * 1540:
            raise ValueError("GRO atom ordering differs from topology")
    if len(atoms) != N_ATOMS or [a.residue.name for a in atoms[:129]] != ["AIB"] * 129:
        raise ValueError("Unexpected composition")
    if (
        names[:6] != "CAY HY1 HY2 HY3 CY OY".split()
        or names[123:129] != "NT HNT CAT HT1 HT2 HT3".split()
    ):
        raise ValueError("Unexpected cap names")
    # Build a separate imaging graph. The topology reader omits SETTLES
    # edges on rigid waters. This leaves all force-field parameters intact.
    graph = md.Topology.from_openmm(top.topology)
    for i in range(129, N_ATOMS, 3):
        graph.add_bond(graph.atom(i), graph.atom(i + 1))
        graph.add_bond(graph.atom(i), graph.atom(i + 2))

    q = quartets(omm.read("aib9_openmm/plumed_script.dat"))
    np.testing.assert_array_equal(
        q, quartets(gmx.read("aib9/ref/Aib9_structural_round_2.dat"))
    )
    cmap = protein.split("[ cmap ]")[1].split("#ifdef")[0]
    ids = np.loadtxt(cmap.splitlines(), comments=";", dtype=int)[:, :5] - 1
    np.testing.assert_array_equal(ids[:, :4], q[::2])
    np.testing.assert_array_equal(ids[:, 1:], q[1::2])
    for index, row in enumerate(ids):
        expected = [
            "CY" if index == 0 else "C",
            "N",
            "CA",
            "C",
            "NT" if index == 8 else "N",
        ]
        if [names[k] for k in row] != expected:
            raise ValueError("Backbone mapping inconsistent with caps")
    arrays["quartets"] = q
    return top, graph


def angles(xyz, q):
    """MolSysMT on whole peptide coordinates in nm, returning radians."""
    measured = msm.structure.get_dihedral_angles(
        puw.quantity(xyz[:, :129], "nm"), dihedral_quartets=q.tolist(), pbc=False
    )
    return puw.get_value(measured, to_unit="rad")


def error(a, b):
    return np.max(np.abs((a - b + np.pi) % (2 * np.pi) - np.pi))


def check_structure(top, graph, frame, q):
    """Compare MIC and whole-molecule torsions and invert all atoms together."""
    bonds = np.array([(a.index, b.index) for a, b in graph.bonds])

    def lengths(xyz):
        return np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1)

    split = lengths(frame.xyz[0]) > 0.20
    whole = frame.make_molecules_whole()
    xyz = whole.xyz[0].astype(float)
    if not np.all((lengths(xyz) > 0.07) & (lengths(xyz) < 0.20)):
        raise ValueError("Broken bonds after imaging")
    angle_error = error(
        angles(whole.xyz, q), md.compute_dihedrals(frame, q, periodic=True)
    )
    if angle_error > 0.00002:
        raise ValueError("Dihedral disagreement after imaging")

    # A static diagnostic Hamiltonian. No integration or equilibration.
    top.topology.setPeriodicBoxVectors(
        whole.unitcell_vectors[0].astype(float) * unit.nanometer
    )
    system = top.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.2 * unit.nanometer,
        constraints=app.HBonds,
    )
    if sum(isinstance(f, mm.CMAPTorsionForce) for f in system.getForces()) != 1:
        raise ValueError("Missing CMAP force")
    for i, force in enumerate(system.getForces()):
        force.setForceGroup(i)
        if isinstance(force, mm.NonbondedForce):
            charges = np.array(
                [
                    force.getParticleParameters(j)[0].value_in_unit(
                        unit.elementary_charge
                    )
                    for j in range(N_ATOMS)
                ]
            )
            np.testing.assert_allclose(charges[:129].sum(), 0, atol=1e-9)
            np.testing.assert_allclose(
                charges[129:].reshape(-1, 3).sum(axis=1), 0, atol=1e-9
            )
        if isinstance(force, mm.CMAPTorsionForce) and force.getNumTorsions() != 9:
            raise ValueError("Missing CMAP correction")
    ctx = mm.Context(
        system,
        mm.VerletIntegrator(2 * unit.femtosecond),
        mm.Platform.getPlatformByName("Reference"),
    )

    def energies(positions):
        ctx.setPositions(positions * unit.nanometer)
        return [
            ctx.getState(energy=True, groups=1 << i)
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
            for i in range(system.getNumForces())
        ]

    pair = np.array([energies(xyz), energies(-xyz)])
    if not np.isfinite(pair).all() or np.max(np.abs(pair[0] - pair[1])) > 1e-6:
        raise ValueError("Mirror check failed")
    print(
        "Split peptide bonds (1-based)",
        (bonds[split & (bonds[:, 0] < 129)] + 1).tolist(),
        "total splits",
        split.sum(),
        "torsion error (rad)",
        angle_error,
        "max parity error (kJ/mol)",
        np.abs(pair[0] - pair[1]).max(),
    )
    return whole, pair, np.array([f.getName() for f in system.getForces()])


def check_seeds(gmx, omm, work, top, graph, arrays):
    energies, seeds = [], []
    for archive, name in [
        (gmx, "aib9/test/step5_1.gro"),
        (omm, "aib9_openmm/aib9.gro"),
    ]:
        path = work / "seed.gro"
        path.write_bytes(archive.read(name))
        gro = app.GromacsGroFile(str(path))
        xyz = np.array(gro.positions.value_in_unit(unit.nanometer))
        box = np.array(gro.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
        np.testing.assert_array_equal(box, np.eye(3) * box[0, 0])
        frame = md.Trajectory(
            xyz[None],
            graph,
            unitcell_lengths=np.diag(box)[None],
            unitcell_angles=np.full((1, 3), 90.0),
        )
        whole, pair, names = check_structure(top, graph, frame, arrays["quartets"])
        seeds.append(angles(whole.xyz, arrays["quartets"])[0])
        energies.append(pair)
    arrays["force_groups"] = names
    put(arrays, "seed_angles", np.stack(seeds), "rad")
    put(arrays, "seed_energies", np.stack(energies), "kJ/mol")


def inventory(gmx, arrays):
    with gmx.open("aib9/test/traj_all.npy") as stream:
        trajectory = np.load(stream, allow_pickle=False)
    if trajectory.shape != (4000001, 18):
        raise ValueError("Unexpected GROMACS array")
    arrays["gromacs_labels"] = cells(trajectory[:, ::2])
    print("GROMACS histogram", np.bincount(arrays["gromacs_labels"]))
    print(
        "GROMACS first row vs seed (rad)",
        error(trajectory[0], arrays["seed_angles"][0]),
    )


def coordinates(omm, work, graph, arrays):
    """Read the 10 ps frames and map the DCD header to the logged step clock."""
    path = work / "production.dcd"
    with omm.open("aib9_openmm/production_run_0.dcd") as src, path.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=2**20)
    with path.open("rb") as stream:
        tag, frames, start, stride = struct.unpack("<4s3i", stream.read(20)[4:])
    if (tag, frames, start, stride) != (b"CORD", N_FRAMES, 1505000, 5000):
        raise ValueError("Unexpected OpenMM DCD clock")
    steps = start + np.arange(frames) * stride
    arrays["dcd_steps"] = steps
    with md.formats.DCDTrajectoryFile(str(path)) as tr:
        xyz, lengths, angles_deg = tr.read(atom_indices=np.arange(129))
    if xyz.shape != (N_FRAMES, 129, 3) or not np.all(angles_deg == 90):
        raise ValueError("DCD completeness or cell error")
    put(arrays, "dcd_volumes", np.prod(lengths.astype(float) / 10, axis=1), "nm**3")
    peptide = graph.subset(np.arange(129))
    traj = md.Trajectory(
        xyz / 10, peptide, unitcell_lengths=lengths / 10, unitcell_angles=angles_deg
    )
    q = arrays["quartets"]
    ref = md.compute_dihedrals(traj, q, periodic=True)
    # Test that every peptide bond lies within the same image before using
    # nonperiodic MolSysMT angles. The supplied DCD saves whole molecules.
    distances = md.compute_distances(
        traj, [(a.index, b.index) for a, b in peptide.bonds], periodic=False
    )
    if not np.all((distances > 0.07) & (distances < 0.20)):
        raise ValueError("Broken peptide in DCD")
    values = angles(traj.xyz, q)
    err = error(values, ref)
    print("All DCD angles vs MDTraj (rad)", err)
    if not err < 2e-5:
        raise ValueError("DCD torsions disagree")
    put(arrays, "mdtraj_max_error", np.array(err), "rad")
    put(arrays, "dcd_angles", values, "rad")
    arrays["dcd_labels"] = cells(values[:, ::2])
    return path


def log_records(archive, arrays):
    lines = archive.read("aib9.out").decode().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith('#"Step"'))
    names = lines[header].replace('"', "").split(",")
    if (
        names[4:6] != ["Temperature (K)", "Box Volume (nm^3)"]
        or "TIME LIMIT" not in lines[-1]
    ):
        raise ValueError("Unexpected log layout or termination")
    values = np.loadtxt(lines[header + 1 : -1], delimiter=",")
    indices = np.arange(1, len(arrays["dcd_steps"]), 2)
    np.testing.assert_array_equal(arrays["dcd_steps"][indices], values[:, 0])
    np.testing.assert_allclose(values[:, 0] * 0.002, values[:, 1], rtol=0, atol=0.0005)
    diffs = arrays["dcd_volumes"][indices] - values[:, 5]
    print("DCD vs logged volumes (nm^3)", np.max(np.abs(diffs)))
    np.testing.assert_allclose(diffs, 0, rtol=0, atol=2.5e-5)
    arrays["log_steps"] = values[:, 0].astype(np.int64)
    put(arrays, "temperatures", values[:, 4], "K")
    put(arrays, "logged_volumes", values[:, 5], "nm**3")
    print(
        "Logged observations and mean temperature (K)",
        len(indices),
        values[:, 4].mean(),
    )


def passages(labels, dt_ps, dwell):
    """Hold the observation cadence fixed within each call."""
    run = StateTrajectory("production", labels, np.arange(len(labels)))
    return extract_passages(
        [run], endpoints=(0, 31), min_dwell=dwell, dt=puw.quantity(dt_ps, "ps")
    ).passages


def report(labels, step, dwell):
    events = passages(labels, step, dwell)
    many = sum(
        any((a ^ b).bit_count() > 1 for a, b in zip(e.route, e.route[1:]))
        for e in events
    )
    print(
        "stride (ps), dwell, R to L, L to R, multi-bit",
        step,
        dwell,
        sum(e.route[0] == 0 for e in events),
        sum(e.route[0] == 31 for e in events),
        many,
    )
    return events


def core(angles):
    """Post hoc endpoint check for a matrix of central backbone angles."""
    right = np.all((-np.pi / 2 < angles) & (angles < 0), axis=1)
    left = np.all((0 < angles) & (angles < np.pi / 2), axis=1)
    return np.where(right, 0, np.where(left, 31, 32)).astype("u1")


def examples(path, graph, arrays):
    """Choose full boxes after 20 ps in a stricter φ and ψ endpoint."""
    rows = arrays["dcd_rows"]
    windows = np.lib.stride_tricks.sliding_window_view(arrays["plumed_core"], 101)
    # Only consider windows bounded at both ends by coordinate frames.
    candidates = windows[rows[:-2]]
    frames = [
        int(np.flatnonzero(np.all(candidates == state, axis=1))[0]) + 2
        for state in (0, 31)
    ]
    xyz, boxes = [], []
    with md.formats.DCDTrajectoryFile(str(path)) as f:
        for frame in frames:
            f.seek(frame)
            positions, box, angles_deg = f.read(n_frames=1)
            if positions.shape != (1, N_ATOMS, 3):
                raise ValueError("Unexpected DCD atom count")
            t = md.Trajectory(
                positions / 10,
                graph,
                unitcell_lengths=box / 10,
                unitcell_angles=angles_deg,
            ).make_molecules_whole()
            xyz.append(t.xyz[0])
            boxes.append(t.unitcell_vectors[0])
    positions = np.stack(xyz)
    if (
        error(angles(positions, arrays["quartets"]), arrays["dcd_angles"][frames])
        > 2e-5
    ):
        raise ValueError("Endpoint structures differ from DCD angles")
    arrays["example_indices"] = np.array(frames)
    put(arrays, "positions", positions, "nm")
    put(arrays, "boxes", np.stack(boxes), "nm")
    print("Example DCD indices", frames)


def torsions(omm, arrays):
    """Join the two PLUMED tables on the engine clock and verify every DCD angle."""
    first, stride = 1500000, 100
    indices, rem = np.divmod(arrays["dcd_steps"] - first, stride)
    np.testing.assert_array_equal(rem, 0)
    arrays["dcd_rows"] = indices
    errors = []
    for col, name in enumerate(("phi", "psi")):
        raw = omm.read("aib9_openmm/COLVAR_" + name)
        fields = "#! FIELDS time " + " ".join(f"{name}_{i}" for i in range(1, 10))
        if not raw.startswith(fields.encode() + b"\n"):
            raise ValueError("Unexpected PLUMED column order")
        # Both files end in an incomplete record at 225776.4 ps. Even the
        # last ψ row has ten tokens but the final token has been cut short.
        stop = raw.rindex(b"\n") + 1
        if not raw[stop:].strip().startswith(b"225776.4"):
            raise ValueError("Unexpected PLUMED tail")
        values = np.loadtxt(io.BytesIO(raw[:stop]))
        if values.shape != (1113882, 10):
            raise ValueError("Missing PLUMED rows")
        steps = first + stride * np.arange(len(values))
        np.testing.assert_allclose(values[:, 0], steps * 0.002, rtol=0, atol=1e-6)
        selected = values[indices, 1:]
        err = error(arrays["dcd_angles"][:, col::2], selected)
        errors.append(err)
        print("DCD vs PLUMED", name, "(rad)", err)
        if not err < 0.0001:
            raise ValueError("PLUMED and DCD mismatched")
        if col == 0:
            phi_core = core(values[:, 3:8])
            labels = cells(values[:, 1:])
            np.testing.assert_array_equal(labels[indices], arrays["dcd_labels"])
            arrays["plumed_labels"] = labels
            arrays["plumed_first_step"] = first
            arrays["plumed_stride"] = stride
            jumps = []
            coarse = arrays["dcd_labels"]
            for event in passages(coarse, 10, 3):
                for i in range(event.departure, event.arrival):
                    if int(coarse[i] ^ coarse[i + 1]).bit_count() > 1:
                        jumps.append(i)
            windows = indices[jumps, None] + np.arange(51)
            arrays["jump_indices"] = np.array(jumps)
            put(arrays, "jump_phi", values[windows, 1:], "rad")
        else:
            psi_core = core(values[:, 3:8])
            filtered = np.where(phi_core == psi_core, phi_core, 32).astype("u1")
            np.testing.assert_array_equal(
                filtered[indices], core(arrays["dcd_angles"][:, 4:14])
            )
            arrays["plumed_core"] = filtered
        del raw, values
    put(arrays, "plumed_max_errors", np.array(errors), "rad")
    put(arrays, "time_step", np.array(0.002), "ps")


def study(folder, output):
    check_inputs(folder)
    arrays = {}
    with (
        TemporaryDirectory() as tmp,
        ZipFile(folder / "aib9.zip") as gmx,
        ZipFile(folder / "aib9_openmm.zip") as omm,
        ZipFile(folder / "aib9.out.zip") as log,
    ):
        work = Path(tmp)
        top, graph = topology(gmx, omm, work, arrays)
        check_seeds(gmx, omm, work, top, graph, arrays)
        inventory(gmx, arrays)
        path = coordinates(omm, work, graph, arrays)
        log_records(log, arrays)
        torsions(omm, arrays)
        examples(path, graph, arrays)

    idx = arrays["dcd_rows"]
    fine = arrays["plumed_labels"][idx[0] : idx[-1] + 1]
    for dwell in (1, 3, 10):
        report(arrays["dcd_labels"], 10, dwell)
        report(fine, 0.2, 1 + 50 * (dwell - 1))
    strict = arrays["plumed_core"]
    for labels, delay, count in [
        (strict[idx], 10, 3),
        (strict[idx[0] : idx[-1] + 1], 0.2, 101),
    ]:
        print(
            "Stricter endpoints, stride (ps) and passages",
            delay,
            len(passages(labels, delay, count)),
        )
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    study(args.archives, args.output)
