"""Check the frozen pilot choices and the distinction between copies and crossings."""

import numpy as np
import pytest

from devtools.studies.run_aib9_pairs import proposal, recover, score
from devtools.studies.summarize_aib9_reference import pack, verified_prefix


def test_design_and_prefix_safeguards(tmp_path):
    for i, j in enumerate([2400, 3350, 2950, 900]):
        p = proposal(i)
        np.testing.assert_array_equal(p.replay().source_indices, [[i, j]])
        np.testing.assert_allclose(p.replay().inclusion_probabilities, 0.01)
        assert p.steps_per_child == 500000
    for j in (0, 5, 5001):
        with pytest.raises(ValueError):
            recover(tmp_path, 0, j)
    (tmp_path / "SHA256SUMS").write_text("bad")
    with pytest.raises(ValueError):
        verified_prefix(tmp_path, 1)
    with pytest.raises(ValueError):
        pack(tmp_path, tmp_path, n_blocks=500)


def test_outside_cores_is_observed_without_becoming_a_discovery():
    whole = np.array([[0, 0, 32, 32, 31, 31, 31]])
    child = np.array([[32, 32, 31, 31]])
    e, r, _, a, b = score(whole, child, [2], dwell=2, strict_cores=True)
    assert e.n_discoveries == r.n_discoveries == 0
    assert a[0].route == (0, 32, 31) and not b


def test_no_passage_over_a_restart():
    first = np.array([[0, 0, 1, 1, 31, 31, 31]])
    e, r, t, a, b = score(first, np.array([[1, 1, 31, 31]]), [2], dwell=2)
    assert len(a) == 1 and not b
    assert e.n_discoveries == r.n_discoveries == 1
    np.testing.assert_array_equal(t[0].last_frames, [2, 3])
    assert 1 not in t[0].visits[:, 1]
