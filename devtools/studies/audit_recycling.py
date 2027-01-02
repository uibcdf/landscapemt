"""Compare the public reader with WESTPA v2022.16 w_succ events."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from landscapemt import rare_events


def audit(path):
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "b5a46d66cdeb541f2b399ad44c8b4d417a81cdb5ecb28ad9dc937ee4d0d14ea4"
    ):
        raise ValueError("Expected west_ref.h5 from WESTPA v2022.16")
    w = rare_events.read_westpa(path, progress_unit="dimensionless")
    ref = np.loadtxt(path.with_name("w_succ_ref.txt"))
    rows = np.array(
        [(it.number, k, it.weights[k]) for it in w.iterations for k in it.recycled]
    )
    np.testing.assert_array_equal(rows[:, :2], ref[:, :2])
    np.testing.assert_allclose(rows[:, 2], ref[:, 2], rtol=1e-11, atol=0)
    np.testing.assert_array_equal(w.arrivals[:39], 0)
    assert w.trace(4, 14) == ((1, 3), (2, 14), (3, 17), (4, 14))
    assert len(w.iterations) == 50 and w.pending_iteration == 51 and w.target == "bound"
    print(
        "Segments",
        sum(len(it.weights) for it in w.iterations),
        "merges",
        sum(len(c) > 1 for it in w.iterations for c in it.contributors),
    )
    print(
        "Arrivals",
        len(rows),
        "total weight",
        w.arrivals.sum(),
        "per interval",
        w.arrivals.mean(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    audit(parser.parse_args().path)
