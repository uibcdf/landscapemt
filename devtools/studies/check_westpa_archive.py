"""Check WESTPA v2022.16's west_ref.h5 fixture against its public analysis API."""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
from westpa.analysis import Run

REFERENCE = "b5a46d66cdeb541f2b399ad44c8b4d417a81cdb5ecb28ad9dc937ee4d0d14ea4"


def check(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != REFERENCE:
            raise ValueError(
                "Expected the WESTPA v2022.16 tests/refs/west_ref.h5 fixture"
            )
    with Run.open(path) as run, h5py.File(path, "r") as archive:
        groups = archive["iterations"]
        assert archive.attrs["west_file_format_version"] == 7
        assert len(groups) == 51 and run.num_iterations == 50
        assert np.all(groups["iter_00000051/seg_index"]["status"] != 2)
        segments = multiple = recycled = continuations = 0
        largest_drift = 0.0
        previous = None
        for iteration in run:
            group = groups[f"iter_{iteration.number:08d}"]
            records = group["seg_index"][:]
            assert np.all(records["status"] == 2)
            segments += len(records)
            multiple += np.count_nonzero(records["wtg_n_parents"] > 1)
            weights = iteration.weights
            np.testing.assert_array_equal(weights, records["weight"])
            assert np.all(weights >= 0)
            np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-12)
            parents = records["parent_id"]
            np.testing.assert_array_equal(
                iteration.segment_summaries["parent_id"], parents
            )
            indices = np.flatnonzero(records["endpoint_type"] == 3)
            np.testing.assert_array_equal(
                [w.index for w in iteration.recycled_walkers], indices
            )
            recycled += len(indices)
            coords = iteration.pcoords
            np.testing.assert_array_equal(coords, group["pcoord"][:])
            # Progress coordinates are compressed to four decimal places
            # in this fixture. Use segment IDs to join, then check continuity.
            assert group["pcoord"].scaleoffset == 4
            keep = parents >= 0
            if previous is None:
                assert not np.any(keep)
            else:
                drift = np.abs(coords[keep, 0] - previous[parents[keep], -1])
                largest_drift = max(largest_drift, drift.max())
                continuations += len(drift)
            previous = coords

        assert (segments, multiple, recycled, continuations) == (9985, 1652, 39, 9980)
        assert largest_drift < 1e-4
        print(
            f"WESTPA {version('westpa')}, {run.num_iterations} complete iterations, {segments} segments"
        )
        print(f"{recycled} recycled, {multiple} with multiple weight contributors")
        print(
            f"{continuations} parent links, max progress coordinate mismatch {largest_drift:.8g}"
        )

        # One actual path survives a merge. Other contributors transfer
        # statistical weight without creating additional physical paths.
        walker = run.iteration(4).walker(14)
        trace = [(w.iteration.number, int(w.index)) for w in walker.trace()]
        assert trace == [(1, 3), (2, 14), (3, 17), (4, 14)]
        group = groups["iter_00000004"]
        row = group["seg_index"][14]
        start, count = int(row["wtg_offset"]), int(row["wtg_n_parents"])
        contributors = sorted(map(int, group["wtgraph"][start : start + count]))
        assert contributors == [0, 16, 17, 19]
        # For this merge the contributors each transfer their entire weight.
        # IDs alone need not determine allocation in a general split/merge.
        np.testing.assert_allclose(
            walker.weight, run.iteration(3).weights[contributors].sum()
        )
        print(f"Path {trace}, last weight {walker.weight:.9f} from {contributors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check(parser.parse_args().archive)
