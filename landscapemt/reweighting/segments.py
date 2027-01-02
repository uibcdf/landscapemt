"""Verify restart boundaries and refit the complete estimator on block omissions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .multistate import MultistateSamples, multistate_weights


def _compatible(first, part):
    for key in ("format", "run_id", "checkpoint_interval", "bias", "unsampled_states"):
        if first.metadata.get(key) != part.metadata.get(key):
            _invalid("segments", "a common run, bias, output schedule and target order")
    for key in ("temperature", "centers", "stiffness"):
        x, y = first.metadata.get(key), part.metadata.get(key)
        if x is None and y is None:
            continue
        if (
            x is None
            or y is None
            or not np.array_equal(
                puw.get_value(x), puw.get_value(y, to_unit=puw.get_unit(x))
            )
        ):
            _invalid("segments", "identical bias and temperature definitions")
    for key in (
        "reduced_potentials",
        "unsampled_reduced_potentials",
        "evaluation_mask",
        "structure_indices",
    ):
        x, y = getattr(first, key), getattr(part, key)
        if (x is None) != (y is None) or (
            x is not None and x.shape[:-1] != y.shape[:-1]
        ):
            _invalid(
                "segments", "matching energy rows, evaluation masks and structure maps"
            )


def _same_column(a, j, b, k):
    for key in (
        "state_indices",
        "structure_indices",
        "evaluation_mask",
        "reduced_potentials",
        "unsampled_reduced_potentials",
    ):
        x, y = getattr(a, key), getattr(b, key)
        if x is not None and not np.array_equal(x[..., j], y[..., k], equal_nan=True):
            _invalid("segments", "identical records at any repeated restart boundary")


@signal(tags=["reweighting"])
@arg_digest()
def join_multistate_segments(
    segments, *, stride: int, protocol: str, skip_digestion: bool = False
) -> MultistateSamples:
    """Join parts of one run on global replica, frame and structure IDs.

    Verify the Hamiltonians, replica identities and energy row order before
    supplying a common protocol description. Use increasing frames within
    each replica at the declared stride. Interleaving is allowed. A single
    repeated boundary record per replica must agree exactly. Reject gaps,
    incompatible metadata, local numbering resets and extra overlaps.
    """
    if (
        not isinstance(segments, (list, tuple))
        or len(segments) < 2
        or not all(isinstance(s, MultistateSamples) for s in segments)
    ):
        _invalid("segments", "at least two multistate segments")
    if not isinstance(protocol, str) or not protocol.strip():
        _invalid("protocol", "the shared state order and run protocol")
    first = segments[0]
    last = {}
    replicas = set(first.source_indices[:, 0])
    parts = []
    origin = []
    for i, segment in enumerate(segments):
        _compatible(first, segment)
        if set(segment.source_indices[:, 0]) != replicas:
            _invalid("segments", "the same replicas in every segment")
        keep = np.ones(len(segment.state_indices), bool)
        for k, (rep, t) in enumerate(segment.source_indices):
            if rep in last:
                j, pos, previous = last[rep]
                if t == previous and j == i - 1:
                    _same_column(segments[j], pos, segment, k)
                    keep[k] = False
                elif int(t) - int(previous) != stride:
                    _invalid("segments", "one regular global clock per replica")
            last[rep] = i, k, t
        if set(segment.source_indices[keep, 0]) != replicas:
            _invalid("segments", "new observations for every replica in every file")
        origin.extend((i, int(k)) for k in np.flatnonzero(keep))
        parts.append(segment.select(keep))

    def cat(key):
        if getattr(first, key) is None:
            return None
        return np.concatenate(
            [getattr(p, key) for p in parts], axis=0 if key == "source_indices" else -1
        )

    meta = {
        key: first.metadata[key]
        for key in (
            "format",
            "run_id",
            "checkpoint_interval",
            "bias",
            "temperature",
            "centers",
            "stiffness",
            "unsampled_states",
        )
        if key in first.metadata
    }
    meta.update(
        protocol=protocol,
        stride=stride,
        segment_sources=np.array(origin),
        parts=[s.metadata for s in segments],
        attribution=record("landscapemt.reweighting.join_multistate_segments", ()),
    )
    return MultistateSamples(
        **{
            k: cat(k)
            for k in (
                "reduced_potentials",
                "state_indices",
                "source_indices",
                "evaluation_mask",
                "unsampled_reduced_potentials",
                "structure_indices",
            )
        },
        metadata=meta,
    )


@dataclass(frozen=True, eq=False)
class BlockEstimate:
    """Full estimate, delete-one-block estimates, uncertainty and overlap."""

    mean: float
    omissions: np.ndarray
    standard_error: float
    overlaps: np.ndarray
    block_ids: np.ndarray
    metadata: dict


@signal(tags=["reweighting"])
@arg_digest()
def mbar_jackknife(
    samples: MultistateSamples,
    *,
    observable,
    unsampled_state: int,
    n_blocks: int,
    min_overlap: float = 0.0,
    skip_digestion: bool = False,
) -> BlockEstimate:
    """Estimate a dimensionless mean for independent fixed umbrella windows.

    Split each regularly sampled replica into equal contiguous blocks.
    Delete the same block number from each replica and refit PyMBAR.
    Choose blocks longer than relevant correlations and inspect sensitivity
    to block count. Reject exchange, ragged remainders and unsupported fits.
    """
    if (
        not isinstance(samples, MultistateSamples)
        or observable is None
        or observable.shape != samples.state_indices.shape
        or n_blocks is None
    ):
        _invalid(
            "observable", "one dimensionless value per observation and a block count"
        )
    groups = np.empty(len(observable), dtype=int)
    for replica in np.unique(samples.source_indices[:, 0]):
        rows = np.flatnonzero(samples.source_indices[:, 0] == replica)
        rows = rows[np.argsort(samples.source_indices[rows, 1])]
        if (
            len(rows) % n_blocks
            or len(np.unique(np.diff(samples.source_indices[rows, 1]))) != 1
            or np.ptp(samples.state_indices[rows])
        ):
            _invalid(
                "samples", "fixed regularly sampled windows divisible into equal blocks"
            )
        groups[rows] = np.repeat(np.arange(n_blocks), len(rows) // n_blocks)
    return _refit(
        samples,
        observable,
        unsampled_state,
        n_blocks,
        min_overlap,
        groups,
        "mbar_jackknife",
    )


@signal(tags=["reweighting"])
@arg_digest()
def exchange_jackknife(
    samples: MultistateSamples,
    *,
    observable,
    unsampled_state: int,
    n_blocks: int,
    stride: int,
    min_overlap: float = 0.0,
    skip_digestion: bool = False,
) -> BlockEstimate:
    """Refit PyMBAR after deleting synchronized intervals of replica exchange.

    Pass post-equilibration samples with one replica per sampled state and
    one permutation at each saved iteration. Specify the iteration spacing
    explicitly, including for sparse structure checkpoints. Delete entire
    intervals across all walkers. Compare block sizes longer than the
    relevant correlations. This estimator assumes stationarity.
    """
    if (
        not isinstance(samples, MultistateSamples)
        or observable is None
        or observable.shape != samples.state_indices.shape
        or n_blocks is None
    ):
        _invalid(
            "observable", "a dimensionless observation per column and a block count"
        )
    replicas = np.unique(samples.source_indices[:, 0])
    times, order = np.unique(samples.source_indices[:, 1], return_inverse=True)
    k = len(samples.reduced_potentials)
    if (
        k < 2
        or len(replicas) != k
        or len(order) != len(times) * k
        or len(times) % n_blocks
        or not np.all(np.diff(times) == stride)
    ):
        _invalid(
            "samples",
            "a complete regular replica exchange panel divisible into equal blocks",
        )
    states = samples.state_indices[np.argsort(order)].reshape(-1, k)
    if not np.all(np.sort(states, axis=1) == np.arange(k)):
        _invalid("samples", "every sampled state exactly once per iteration")
    groups = order // (len(times) // n_blocks)
    return _refit(
        samples,
        observable,
        unsampled_state,
        n_blocks,
        min_overlap,
        groups,
        "exchange_jackknife",
        stride=stride,
        first_iteration=int(times[0]),
        replicas=replicas,
        iterations_per_block=len(times) // n_blocks,
    )


def _refit(
    samples,
    observable,
    unsampled_state,
    n_blocks,
    min_overlap,
    groups,
    operation,
    **info,
):
    if unsampled_state is None:
        _invalid("unsampled_state", "one unsampled target")
    estimates = []
    overlaps = []
    for i in range(-1, n_blocks):
        keep = groups != i
        fit = multistate_weights(
            samples.select(keep),
            unsampled_state=unsampled_state,
            min_overlap=min_overlap,
        )
        estimates.append(float(fit.weights @ observable[keep]))
        overlaps.append(fit.overlap)
    omissions = np.array(estimates[1:])
    error = np.sqrt(n_blocks - 1) * omissions.std()
    return BlockEstimate(
        estimates[0],
        omissions,
        float(error),
        np.array(overlaps),
        groups,
        dict(
            n_blocks=n_blocks,
            unsampled_state=unsampled_state,
            min_overlap=min_overlap,
            attribution=record(
                "landscapemt.reweighting." + operation,
                (f"pymbar:{fit.metadata['pymbar_version']}",),
            ),
            **info,
        ),
    )
