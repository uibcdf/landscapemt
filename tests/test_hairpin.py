"""Reference order, unit policy and registry controls for the folding study."""

from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from devtools.studies.check_cln025 import (
    PAIRS,
    assignments,
    classify,
    controls,
    ensemble,
    passages,
    read,
)

pytest.importorskip("molsysmt")
DATA = Path(__file__).parents[1] / "docs/content/benchlab/molecular"


def test_structural_controls_and_censored_trial():
    xyz = read(DATA / "cln025.npz")
    decoys = controls(xyz[0])
    f, labels = classify(np.concatenate([xyz, decoys]), xyz[0])
    assert np.count_nonzero(labels[1:20] == 1) == 4
    np.testing.assert_array_equal(labels[20:], [2, 2, 3, 0])
    assert f.contact_fraction[-2] == 1 and puw.get_value(f.rmsd, to_unit="nm")[-2] > 0.2
    np.testing.assert_array_equal(
        np.argmin(puw.get_value(f.registry_error, to_unit="nm"), axis=1)[-4:-2], [0, 2]
    )
    check = passages(labels[[-1, 0, -4]])
    assert [(p.trajectory_index, p.confirmation) for p in check.passages] == [
        (0, 8),
        (2, 7),
    ]
    assert len(check.trajectories) == 3
    crystal = read(DATA / "5awl.npz", crystal=True)
    _, other = ensemble(np.concatenate([xyz[10:], decoys, crystal]), xyz[:10])
    np.testing.assert_array_equal(other, [1] * 10 + [2, 2, 3, 0, 3])


def test_nearest_template_retains_original_ids_and_distances():
    xyz = read(DATA / "cln025.npz")
    obs = xyz[[3, 1, 11]]
    result = assignments(obs, xyz[:10], [87, 5, 99])
    assert result.structure_indices.tolist() == [87, 5, 99]
    for i, j in enumerate(result.template_indices):
        ref, label = classify(obs[i : i + 1], xyz[j])
        assert result.labels[i] == label[0]
        assert result.contact_fraction[i] == ref.contact_fraction[0]
        np.testing.assert_allclose(
            puw.get_value(result.registry_error, to_unit="nm")[i],
            puw.get_value(ref.registry_error, to_unit="nm")[0],
        )
    assert result.template_indices[:2].tolist() == [3, 1]


def test_pair_order_structure_mapping_and_units():
    ref = read(DATA / "cln025.npz")[0]
    opts = dict(
        native_coordinates=puw.quantity(ref, "nm"),
        strand_pairs=PAIRS,
        contact_cutoff="6.5 angstrom",
        structure_indices=[37],
    )
    obs = puw.quantity(10 * ref[None] + 5, "angstrom")
    f = lmt.equilibrium.hairpin_features(obs, **opts)
    expected = np.linalg.norm(ref[:4, None, :] - ref[None, 9:5:-1, :], axis=-1)
    np.testing.assert_array_equal(f.native_contacts, expected <= 0.65)
    assert f.structure_indices.tolist() == [37]
    assert puw.get_value(f.rmsd, to_unit="angstrom")[0] < 1e-5
    for bad in (
        {"strand_pairs": [[1, 2], [3, 4], [1, 5]]},
        {"contact_cutoff": "0.01 nm"},
        {"structure_indices": [0.5]},
    ):
        with pytest.raises(lmt.ArgumentError):
            lmt.equilibrium.hairpin_features(obs, **(opts | bad))
    with pytest.raises(lmt.UnitContractError):
        lmt.equilibrium.hairpin_features(ref[None], **opts)
