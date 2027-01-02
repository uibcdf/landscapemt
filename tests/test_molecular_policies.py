"""Guard against selection leakage and duplicated pilot successes."""

import numpy as np
import pytest

from devtools.studies import check_molecular_policies as study

pytest.importorskip("metabasis")


def test_propagated_campaigns_preserve_every_pilot_and_parent():
    angles, parents = study.load_panel(study.ROOT / "alanine_dipeptide/screen.npz")
    assert np.unique(angles[:, 0, 0, 0, 1]).size == 24
    study.replay(angles, parents, ids=[0, 6, 13])
    r = study.outcome(angles, parents, 3)
    assert r.successes[13].all()
    assert (
        r.successes[6].sum() == 1 and r.successes[6, r.strategy_names.index("uniform")]
    )
    assert r.successes.sum() == 8 and r.integration_steps == 50_000
    assert not study.outcome(angles, parents, 5).successes.any()
    assert study.outcome(angles, parents, 3, True).shape == (24, 7)
    parents[0, 1, 0, 1] = 0
    with pytest.raises(AssertionError):
        study.replay(angles, parents, ids=[0])


def test_eligible_helix_parents_and_uniform_seeds():
    from devtools.studies._quantities import read_values

    with np.load(study.ROOT / "aib9/reference_angles.npz", allow_pickle=False) as a:
        angles = read_values(a, "central_angles", "rad")[:, :5001]
    rows = np.arange(50, 5001, 50)
    selected = study.aib_parents(angles, rows)
    assert np.isin(selected, rows).all()
    np.testing.assert_array_equal(selected[:, 0], [2400, 3350, 2950, 900])
    with pytest.raises(ValueError):
        study.aib_parents(angles, rows[1:])
