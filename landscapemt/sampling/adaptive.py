"""Adaptive restarts from a recorded pool of molecular structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .starts import _candidate_pool


@dataclass(frozen=True, eq=False)
class BanditScores:
    """Snapshot of a reduced-unit AdaptiveBandit calculation.

    Rewards align with candidate rows. The other arrays use cell_ids order.
    Values are the means of the rewards starting in each cell. Adding the
    exploration bonuses gives the ranking used throughout the batch.
    """

    state_probabilities: np.ndarray
    exploration: float
    rewards: np.ndarray
    values: np.ndarray
    bonuses: np.ndarray


@dataclass(frozen=True, eq=False)
class AdaptiveFrameSelection:
    """One adaptive batch, including the history used to choose each child.

    Cell IDs and counts are in ascending ID order. The two probability
    vectors and scores refer to the selected cell at each successive draw.
    """

    candidate_sources: np.ndarray
    cells: np.ndarray
    cell_ids: np.ndarray
    counts: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    cell_probabilities: np.ndarray
    within_cell_probabilities: np.ndarray
    policy: str
    seed: int
    goal_scores: np.ndarray | None
    scaled_distances: np.ndarray | None
    metadata: dict[str, Any]
    bandit: BanditScores | None = None

    @property
    def source_indices(self):
        """Selected (trajectory, frame) pairs in launch order."""
        return self.candidate_sources[self.indices]

    @property
    def draw_probabilities(self):
        """Probability of each chosen parent conditional on earlier choices."""
        return self.cell_probabilities * self.within_cell_probabilities


def _bandit_scores(sources, groups, counts, probabilities, exploration):
    """Pérez et al. (2020), Eqs. 5 and 6, using each observed suffix once."""
    if (
        probabilities is None
        or probabilities.shape != counts.shape
        or not np.all((probabilities > 0) & (probabilities <= 1))
        or not np.isclose(probabilities.sum(), 1.0, rtol=1e-10, atol=0)
    ):
        _invalid(
            "state_probabilities",
            "positive masses summing to one in ascending cell ID order",
        )
    if exploration is None:
        _invalid("exploration", "an explicit coefficient for 'adaptive_bandit'")

    # Group segments stably so interleaved replica output retains its time order.
    order = np.argsort(sources[:, 0], kind="stable")
    segment, frame = sources[order].T
    changes = segment[1:] != segment[:-1]
    steps = np.diff(frame)[~changes]
    if steps.size and (steps[0] <= 0 or not np.all(steps == steps[0])):
        _invalid(
            "source_indices",
            "increasing frames at a common stride, with new IDs at gaps and restarts",
        )
    log_mass = np.log(probabilities)[groups]
    # Center before summing so a flat law gives exactly tied values even
    # when the segments or cells contain different numbers of observations.
    offset = log_mass.max()
    log_mass -= offset
    rewards = np.empty_like(log_mass)
    for run in np.split(order, np.flatnonzero(changes) + 1):
        # Include the action frame itself, even at a segment's right endpoint.
        reverse = run[::-1]
        rewards[reverse] = np.cumsum(log_mass[reverse]) / np.arange(1, len(run) + 1)
    values = np.bincount(groups, weights=rewards) / counts + offset
    rewards += offset
    with np.errstate(over="ignore"):
        bonuses = exploration * np.sqrt(np.log(len(groups)) / counts)
    if not np.isfinite(bonuses).all():
        _invalid("exploration", "a coefficient resulting in finite bonuses")
    for array in (probabilities, rewards, values, bonuses):
        array.setflags(write=False)
    return BanditScores(probabilities, exploration, rewards, values, bonuses)


def _ranking(policy, counts, goal, distances, bandit):
    if policy != "fast":
        if goal is not None or distances is not None:
            _invalid("policy", "'fast' when supplying goals or distances")
        if policy == "inverse_count":
            return 1 / (1.0 + counts), None
        if bandit is not None:
            return bandit.values + bandit.bonuses, None
        return -counts.astype(float), None

    k = len(counts)
    if goal is None or goal.shape != (k,) or np.any((goal < 0) | (goal > 1)):
        _invalid("goal_scores", "one score in [0, 1] per cell in ascending ID order")
    if (
        distances is None
        or distances.shape != (k, k)
        or np.any(distances < 0)
        or np.any(distances.diagonal() != 0)
        or not np.allclose(distances, distances.T, rtol=1e-12, atol=0)
    ):
        _invalid(
            "scaled_distances",
            "a symmetric nonnegative distance matrix with zero diagonal in cell ID order",
        )
    span = np.ptp(counts)
    exploration = (counts.max() - counts) / span if span else np.zeros(k)
    # Zimmerman et al. (2018), Eqs. 11-12, alpha = beta = 1.
    # At 40 widths the Gaussian already underflows in float64.
    diversity = -np.expm1(-0.5 * np.minimum(distances, 40.0) ** 2)
    return goal + exploration, diversity


@signal(tags=["sampling"])
@arg_digest()
def select_adaptive_frames(
    source_indices: Any,
    *,
    cells: Any,
    n_starts: int,
    policy: str = "inverse_count",
    goal_scores: Any = None,
    scaled_distances: Any = None,
    state_probabilities: Any = None,
    exploration: float | None = None,
    seed: int = 0,
    skip_digestion: bool = False,
) -> AdaptiveFrameSelection:
    """Select distinct parents using the accumulated observations of one policy.

    Provide unique (trajectory, frame) pairs at a common stride and one
    nonnegative cell ID per row. Only observed cells can supply parents.
    Recompute after each round. Hold counts fixed during this batch.

    inverse_count gives each nonempty cell weight 1/(1+count). least_counts
    ranks cells by increasing count. fast adds a directed score, scaled
    low-count preference and diversity relative to previously chosen cells.
    For fast, supply higher-is-better goal_scores in [0, 1] and pairwise
    distances divided by the Gaussian width, both in sorted cell order.

    For adaptive_bandit supply the current positive state_probabilities
    summing to one in ascending cell ID order and a nonnegative exploration
    coefficient in kBT units. Pass all observations at a common stride in
    chronological order per segment, with distinct segment IDs at restarts
    or gaps. Each observation is an action. Its reduced reward is the mean
    log probability from that frame through the end of the segment. Refit
    the model externally and resupply the entire relabeled history each round.

    Ranked policies break ties uniformly and use each available cell once
    before revisiting it. Each draw takes a uniform remaining frame within
    the selected cell. Probabilities are conditional on earlier draws.
    """
    sources = _candidate_pool(source_indices, n_starts)
    if cells.shape != (len(sources),):
        _invalid("cells", "one observed cell ID per eligible frame")
    if skip_digestion:
        cells = cells.copy()
        goal_scores = None if goal_scores is None else goal_scores.copy()
        scaled_distances = None if scaled_distances is None else scaled_distances.copy()
        state_probabilities = (
            None if state_probabilities is None else state_probabilities.copy()
        )
    ids, groups, counts = np.unique(cells, return_inverse=True, return_counts=True)
    bandit = None
    if policy == "adaptive_bandit":
        bandit = _bandit_scores(
            sources, groups, counts, state_probabilities, exploration
        )
    elif state_probabilities is not None or exploration is not None:
        _invalid(
            "policy",
            "'adaptive_bandit' when supplying state probabilities or exploration",
        )
    base, diversity = _ranking(policy, counts, goal_scores, scaled_distances, bandit)
    remaining = counts.copy()
    offsets = counts.cumsum() - counts
    order = np.argsort(groups, kind="stable")
    rng = np.random.default_rng(seed)
    used = np.zeros(len(ids), dtype=bool)
    bonus = np.zeros(len(ids))
    chosen = np.empty(n_starts, dtype=np.int64)
    scores, cell_p, frame_p = np.empty((3, n_starts))

    for slot in range(n_starts):
        available = remaining > 0
        if policy == "inverse_count":
            probabilities = base * available
            probabilities /= probabilities.sum()
            c = rng.choice(len(ids), p=probabilities)
            scores[slot], cell_p[slot] = base[c], probabilities[c]
        else:
            if not (available & ~used).any():
                used.fill(False)
            rank = np.where(available & ~used, base + bonus / max(slot, 1), -np.inf)
            best = np.flatnonzero(rank == rank.max())
            c = rng.choice(best)
            scores[slot], cell_p[slot] = rank[c], 1 / len(best)
            used[c] = True
            if diversity is not None:
                bonus += diversity[c]
        # Swap the chosen row out of the available prefix of this cell.
        frame_p[slot] = 1 / remaining[c]
        pick = offsets[c] + rng.integers(remaining[c])
        chosen[slot] = order[pick]
        remaining[c] -= 1
        order[pick] = order[offsets[c] + remaining[c]]

    for array in (
        sources,
        cells,
        ids,
        counts,
        chosen,
        scores,
        cell_p,
        frame_p,
        goal_scores,
        scaled_distances,
    ):
        if array is not None:
            array.setflags(write=False)
    methods = {
        "inverse_count": (),
        "least_counts": ("zimmerman_2018",),
        "fast": ("zimmerman_bowman_2015", "zimmerman_2018"),
        "adaptive_bandit": ("perez_2020",),
    }
    return AdaptiveFrameSelection(
        candidate_sources=sources,
        cells=cells,
        cell_ids=ids,
        counts=counts,
        indices=chosen,
        scores=scores,
        cell_probabilities=cell_p,
        within_cell_probabilities=frame_p,
        policy=policy,
        seed=seed,
        goal_scores=goal_scores,
        scaled_distances=scaled_distances,
        bandit=bandit,
        metadata={
            "numpy_version": np.__version__,
            "bit_generator": type(rng.bit_generator).__name__,
            "attribution": record(
                "landscapemt.sampling.select_adaptive_frames", methods[policy]
            ),
        },
    )
