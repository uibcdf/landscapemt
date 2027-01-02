"""Compare the 2RVD solution ensemble to a fixed native model and artificial controls."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from landscapemt import equilibrium, kinetics

from ._quantities import put, read_values

DIGEST = "616f6d21a4c97d9192df9ee39a07b3c8898e9f79ac17990bef4445da5a7e71a4"
SEQUENCE = "TYR TYR ASP PRO GLU THR GLY THR TRP TYR".split()
PAIRS = [[0, 9], [1, 8], [2, 7], [3, 6]]
CRYSTAL = "a7ca2d14d01d297397be01bacbc81ea343faa36b7b34ca564a5174c6b6fc2ccb"


def extract(source, output, *, crystal=False):
    import molsysmt as msm

    digest = CRYSTAL if crystal else DIGEST
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Use the pinned PDB deposition")
    model = msm.convert(str(source))
    ca = msm.select(model, selection="atom_name=='CA'")
    names = msm.get(model, selection=ca, group_name=True)
    np.testing.assert_array_equal(names, SEQUENCE)
    coords = puw.get_value(msm.get(model, selection=ca, coordinates=True), to_unit="nm")
    count = 1 if crystal else 20
    assert coords.shape == (count, 10, 3)
    arrays = dict(
        atom_indices=ca,
        sequence=names,
        pdb_sha256=digest,
        models=np.arange(1, count + 1),
        pdb_id="5AWL" if crystal else "2RVD",
    )
    put(arrays, "coordinates", coords, "nm")
    with output.open("xb") as f:
        np.savez_compressed(f, **arrays)


def read(path, *, crystal=False):
    with np.load(path, allow_pickle=False) as data:
        assert data["pdb_sha256"].item() == (CRYSTAL if crystal else DIGEST)
        assert data["pdb_id"].item() == ("5AWL" if crystal else "2RVD")
        np.testing.assert_array_equal(data["sequence"], SEQUENCE)
        np.testing.assert_array_equal(
            data["models"], np.arange(1, 2 if crystal else 21)
        )
        return read_values(data, "coordinates", "nm")


def controls(native):
    """Out-of-register site permutations, a reflection and a straight chain."""
    shifted = []
    for shift in (-1, 1):
        x = native.copy()
        x[6:] = np.roll(native[6:], -shift, axis=0)
        shifted.append(x)
    return np.stack(
        [*shifted, native * [-1, 1, 1], np.arange(10)[:, None] * np.array([0.38, 0, 0])]
    )


def classify(xyz, ref):
    f = equilibrium.hairpin_features(
        puw.quantity(xyz, "nm"),
        native_coordinates=puw.quantity(ref, "nm"),
        strand_pairs=PAIRS,
        contact_cutoff="0.65 nm",
    )
    rmsd = puw.get_value(f.rmsd, to_unit="nm")
    errors = puw.get_value(f.registry_error, to_unit="nm")
    delta = errors[:, 1] - np.min(errors[:, [0, 2]], axis=1)
    folded = (rmsd <= 0.15) & (f.contact_fraction >= 0.75) & (delta <= -0.03)
    shifted = (f.contact_fraction >= 0.5) & (delta >= 0.03)
    extended = (f.contact_fraction <= 0.25) & (rmsd >= 0.3)
    return f, np.select((folded, shifted, extended), (1, 2, 0), default=3)


def assignments(xyz, templates, structure_indices=None):
    """Apply the frozen CLN025 thresholds to a common site ordering."""
    return equilibrium.assign_hairpins(
        puw.quantity(xyz, "nm"),
        templates=puw.quantity(templates, "nm"),
        strand_pairs=PAIRS,
        contact_cutoff="0.65 nm",
        folded_rmsd="0.15 nm",
        extended_rmsd="0.30 nm",
        registry_margin="0.03 nm",
        folded_contacts=0.75,
        shifted_contacts=0.5,
        extended_contacts=0.25,
        structure_indices=structure_indices,
    )


def ensemble(xyz, templates):
    result = assignments(xyz, templates)
    return result.template_indices, result.labels


def passages(labels):
    # Scripted paths illustrate dwell, an incomplete visit and censoring.
    rows = [
        [0, 0, 0, 1, 1, 2, 1, 1, 1],
        [0, 0, 0, 2, 2, 2, 1, 1, 2],
        [1, 1, 1, 2, 2, 0, 0, 0, 0],
    ]
    trajectories = [
        kinetics.StateTrajectory(i, labels[row], np.arange(len(row)))
        for i, row in enumerate(rows)
    ]
    return kinetics.extract_passages(
        trajectories, endpoints=[0, 1], dt="1 ps", min_dwell=3
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pdb", type=Path)
    parser.add_argument("--crystal", type=Path, required=True)
    parser.add_argument("--crystal-pdb", type=Path)
    args = parser.parse_args()
    if args.pdb:
        extract(args.pdb, args.archive)
    if args.crystal_pdb:
        extract(args.crystal_pdb, args.crystal, crystal=True)
    xyz = read(args.archive)
    f, labels = classify(np.concatenate([xyz, controls(xyz[0])]), xyz[0])
    print(f.native_contacts, labels)
    print(
        np.round(
            np.column_stack(
                [
                    puw.get_value(f.rmsd, to_unit="nm"),
                    f.contact_fraction,
                    puw.get_value(f.registry_error, to_unit="nm"),
                ]
            ),
            3,
        )
    )
    print(passages(labels[[-1, 0, -4]]).passages)
    print(
        "Ensemble",
        ensemble(
            np.concatenate(
                [xyz[10:], controls(xyz[0]), read(args.crystal, crystal=True)]
            ),
            xyz[:10],
        ),
    )
