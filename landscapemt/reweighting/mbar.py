"""Use PyMBAR to reweight saved equilibrium windows to one target ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import digest_index_array
from .._private.smonitor import (
    ArgumentError,
    InsufficientOverlapError,
    UnitContractError,
)

if TYPE_CHECKING:
    from .multistate import MultistateSamples


@dataclass(frozen=True)
class MBARWeights:
    """Normalized weights and target potentials in input order.

    For multistate fits, samples retains the selected frame mapping and
    metadata["sampled_states"] gives the order of counts and overlap rows.
    """

    weights: np.ndarray
    sample_counts: np.ndarray
    overlap_matrix: np.ndarray
    overlap: float
    effective_sample_size: float
    metadata: dict[str, Any]
    samples: MultistateSamples | None = None
    target_reduced_potential: np.ndarray | None = None


def _reduced_array(value, name, *, evaluated=None):
    if puw.is_quantity(value) or (
        isinstance(value, (list, tuple)) and any(puw.is_quantity(x) for x in value)
    ):
        raise UnitContractError(
            extra={
                "argument": name,
                "reason": "supply dimensionless reduced potentials as numbers",
            }
        )
    try:
        array = np.asanyarray(value)
    except (TypeError, ValueError) as exc:
        raise ArgumentError(
            extra={"argument": name, "requirement": "a rectangular numeric array"}
        ) from exc
    if evaluated is not None and array.shape != evaluated.shape:
        raise ArgumentError(
            extra={
                "argument": "evaluation_mask",
                "requirement": "the same shape as reduced_potentials",
            }
        )
    if array.dtype.kind not in "iuf":
        raise ArgumentError(
            extra={"argument": name, "requirement": "numeric reduced potentials"}
        )
    values = np.ma.asarray(array, dtype=np.float64).filled(np.nan)
    valid = np.isfinite(values)
    if evaluated is not None and not evaluated.all():
        # Missing or placeholder entries cannot silently become valid energies.
        valid |= ~evaluated
        values = np.where(evaluated, values, np.nan)
    if not valid.all():
        raise ArgumentError(
            extra={"argument": name, "requirement": "finite reduced potentials"}
        )
    return values


@signal(tags=["reweighting"])
@arg_digest()
@dep_digest("pymbar")
def mbar_weights(
    reduced_potentials: Any,
    sample_counts: Any,
    target_reduced_potential: Any,
    *,
    min_overlap: float = 0.0,
    skip_digestion: bool = False,
) -> MBARWeights:
    """Fit MBAR on K sampled windows and evaluate an unsampled target.

    Supply a (K, N) matrix of dimensionless potentials evaluated at every
    configuration, one positive integer count per window and an (N,) target
    vector. Group columns by sampling window in count order. A common energy
    per configuration may be subtracted from all rows including the target.

    Reject disconnected windows or overlap at or below min_overlap.
    The effective sample size measures weight concentration only. To assess
    uncertainty, resample independent runs or blocks within each window and
    repeat the entire fit. Keep the original ordering when passing weights
    to the equilibrium estimators with weight_source="pymbar.MBAR".
    """
    import pymbar

    u = _reduced_array(reduced_potentials, "reduced_potentials")
    target = _reduced_array(target_reduced_potential, "target_reduced_potential")
    if u.ndim != 2 or len(u) < 2 or target.shape != (u.shape[1],):
        raise ArgumentError(
            extra={
                "argument": "reduced_potentials",
                "requirement": "K >= 2 rows with one column per target observation",
            }
        )
    counts = digest_index_array(sample_counts, "sample_counts", minimum=1)
    if counts.shape != (len(u),) or sum(map(int, counts)) != target.size:
        raise ArgumentError(
            extra={
                "argument": "sample_counts",
                "requirement": "one positive integer per window summing to the number of samples",
            }
        )

    fit = pymbar.MBAR(np.vstack((u, target)), np.append(counts, 0))
    diagnostics = fit.compute_overlap()
    # The eigenvalue routine may represent the real spectral gap as complex.
    gap = np.real_if_close(diagnostics["scalar"])
    if np.iscomplexobj(gap):
        raise ValueError("PyMBAR returned a non-real overlap")
    overlap = float(gap)
    threshold = max(min_overlap, np.finfo(float).eps * len(u))
    if not np.isfinite(overlap) or overlap <= threshold:
        raise InsufficientOverlapError(
            extra={"overlap": overlap, "min_overlap": threshold}
        )
    weights = fit.weights()[:, -1].copy()
    if (
        not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1.0)
    ):
        raise ValueError("PyMBAR returned invalid target weights")
    return MBARWeights(
        weights=weights,
        target_reduced_potential=target.copy(),
        sample_counts=counts,
        overlap_matrix=diagnostics["matrix"][:-1, :-1].copy(),
        overlap=overlap,
        effective_sample_size=float(1.0 / np.dot(weights, weights)),
        metadata={
            "weight_source": "pymbar.MBAR",
            "min_overlap": min_overlap,
            "pymbar_version": pymbar.__version__,
            "attribution": record(
                "landscapemt.reweighting.mbar_weights",
                (f"pymbar:{pymbar.__version__}",),
            ),
        },
    )
