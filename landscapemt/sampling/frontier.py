"""Boundary and coordinate-reward selectors on a dimensionless feature table."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy
from argdigest import arg_digest
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .starts import _candidate_pool


@dataclass(frozen=True, eq=False)
class FrontierSelection:
    """Scores per candidate frame, draw probabilities and replay inputs.

    For REAP every frame in a cell has its center's reward. Only eligible
    low-count cells participate. For kNN-AS every frame competes individually.
    """

    candidate_sources: np.ndarray
    features: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    draw_probabilities: np.ndarray
    eligible: np.ndarray
    policy: str
    seed: int
    n_neighbors: int | None
    feature_cells: np.ndarray | None
    n_candidates: int | None
    previous_weights: np.ndarray | None
    feature_weights: np.ndarray | None
    max_change: float | None
    metadata: dict

    @property
    def source_indices(self):
        return self.candidate_sources[self.indices]


def _boundary(features, k):
    """Vector imbalance at each query. Exclude self even among duplicates."""
    n = len(features)
    if k is None or k >= n:
        _invalid("n_neighbors", "fewer neighbors than the number of candidate frames")
    tree = cKDTree(features)
    distances, rows = tree.query(features, k=min(n, k + 2), workers=1)
    if not np.isfinite(distances).all():
        _invalid("features", "finite distances after scaling")
    # A cutoff tie can exclude a lower row. Resolve it by original row ID.
    tied = np.flatnonzero(distances[:, k] == distances[:, k + 1]) if k + 1 < n else []
    for i in tied:
        found = np.asarray(
            tree.query_ball_point(features[i], np.nextafter(distances[i, k], np.inf))
        )
        d = np.linalg.norm(features[found] - features[i], axis=1)
        rows[i] = found[np.lexsort((found, d))[: rows.shape[1]]]
    # Move the query to the end, retaining the order of all other neighbors.
    order = np.argsort(rows == np.arange(n)[:, None], kind="stable")
    other = np.take_along_axis(rows, order[:, :k], axis=1)
    return np.linalg.norm((features[other] - features[:, None, :]).sum(axis=1), axis=1)


def _reward(features, groups, counts, m, weights, delta):
    if m is None or m > len(counts) or delta is None or not 0 < delta < 1:
        _invalid("n_candidates", "an observed candidate count and 0 < max_change < 1")
    if (
        weights is None
        or weights.shape != (features.shape[1],)
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10)
    ):
        _invalid(
            "previous_weights", "one nonnegative weight per feature summing to one"
        )
    centers = np.zeros((len(counts), features.shape[1]))
    np.add.at(centers, groups, features)
    centers /= counts[:, None]
    scale = centers.std(axis=0)
    z = np.divide(
        np.abs(centers - centers.mean(axis=0)),
        scale,
        out=np.zeros_like(centers),
        where=scale > 0,
    )
    eligible = counts <= np.partition(counts, m - 1)[m - 1]
    gain = z[eligible].mean(axis=0)
    # A flat objective must leave the feature weights unchanged.
    result = minimize(
        lambda w: -w @ gain,
        weights,
        jac=lambda w: -gain,
        method="SLSQP",
        bounds=[(max(0, w - delta), min(1, w + delta)) for w in weights],
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones_like(w),
        },
        options={"ftol": 1e-12},
    )
    if (
        not result.success
        or abs(result.x.sum() - 1) > 1e-9
        or (abs(result.x - weights) > delta + 1e-9).any()
    ):
        _invalid("features", "a feasible coordinate weight update")
    return z @ result.x, eligible, result.x


@signal(tags=["sampling"])
@arg_digest()
def select_frontier_frames(
    source_indices,
    *,
    features,
    frontier: str,
    n_starts: int,
    n_neighbors: int | None = None,
    feature_cells=None,
    n_candidates: int | None = None,
    previous_weights=None,
    max_change: float | None = None,
    seed: int = 0,
    skip_digestion: bool = False,
) -> FrontierSelection:
    """Select distinct parents by kNN-AS vector imbalance or REAP rewards.

    Provide complete, dimensionless Euclidean features in source order.
    Scale distances deliberately and embed periodic axes before calling.
    For 'knn_as', n_neighbors excludes the query frame. Break distance
    ties by input order. For 'reap', supply feature_cells, initial or
    previous feature weights, a per-coordinate change bound and the
    number of least-sampled candidate cells (include all cutoff ties).
    Compute center deviations over observed cells and maximize summed
    reward on the candidates. Sample a uniform member of each selected
    cell. Both rules choose uniformly between tied highest scores.
    """
    sources = _candidate_pool(source_indices, n_starts)
    if features is None or len(features) != len(sources) or not features.shape[1]:
        _invalid("features", "one feature row per source")
    features = features.copy()
    rng = np.random.default_rng(seed)
    weights = None
    if frontier == "knn_as":
        if any(
            x is not None
            for x in (feature_cells, n_candidates, previous_weights, max_change)
        ):
            _invalid("frontier", "only n_neighbors for knn_as")
        rank = _boundary(features, n_neighbors)
        eligible = np.ones(len(rank), bool)
        groups = np.arange(len(rank))
        method = "rovers_2025"
    elif frontier == "reap":
        if (
            n_neighbors is not None
            or feature_cells is None
            or len(feature_cells) != len(features)
        ):
            _invalid("feature_cells", "one cell per row and no neighbor count for reap")
        feature_cells = feature_cells.copy()
        _, groups, counts = np.unique(
            feature_cells, return_inverse=True, return_counts=True
        )
        rank, eligible, weights = _reward(
            features, groups, counts, n_candidates, previous_weights, max_change
        )
        previous_weights = previous_weights.copy()
        method = "shamsi_2018"
    else:
        _invalid("frontier", "'knn_as' or 'reap'")
    if not np.isfinite(rank).all() or eligible.sum() < n_starts:
        _invalid("n_starts", "enough distinct eligible actions with finite scores")
    selected = np.empty(n_starts, dtype=int)
    probs = np.empty(n_starts)
    available = eligible.copy()
    for slot in range(n_starts):
        best = np.flatnonzero(available & (rank == rank[available].max()))
        c = rng.choice(best)
        rows = np.flatnonzero(groups == c)
        selected[slot] = rng.choice(rows)
        probs[slot] = 1 / (len(best) * len(rows))
        available[c] = False
    scores = rank[groups]
    allowed = eligible[groups]
    for arr in (
        sources,
        features,
        selected,
        scores,
        probs,
        allowed,
        feature_cells,
        previous_weights,
        weights,
    ):
        if arr is not None:
            arr.setflags(write=False)
    return FrontierSelection(
        sources,
        features,
        selected,
        scores,
        probs,
        allowed,
        frontier,
        seed,
        n_neighbors,
        feature_cells,
        n_candidates,
        previous_weights,
        weights,
        max_change,
        dict(
            numpy_version=np.__version__,
            scipy_version=scipy.__version__,
            bit_generator=type(rng.bit_generator).__name__,
            attribution=record(
                "landscapemt.sampling.select_frontier_frames",
                (method, f"scipy:{scipy.__version__}"),
            ),
        ),
    )
