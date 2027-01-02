"""Keep thermodynamic sampling assignments distinct from energy evaluations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._private.arguments import digest_index_array
from .._private.smonitor import ArgumentError
from .mbar import MBARWeights, _reduced_array, mbar_weights


def _invalid(name, requirement):
    raise ArgumentError(extra={"argument": name, "requirement": requirement})


@dataclass(frozen=True, eq=False)
class MultistateSamples:
    """Reduced potentials and source identities for one saved run or segment.

    Columns of the (K, N) reduced potential matrix are observations in the
    caller's order. Each state_indices entry identifies the row that generated
    the observation. source_indices contains N unique (replica, iteration)
    pairs. For separate windows use (window, original frame). All IDs are
    nonnegative integers. Arrays are copied and made read-only.

    An optional (K, N) evaluation_mask records which energies were computed.
    Omitting it asserts complete evaluation. Additional unsampled potentials
    have shape (L, N). Optional structure_indices map observations to rows
    of a separate structure archive within each replica.
    """

    reduced_potentials: np.ndarray
    state_indices: np.ndarray
    source_indices: np.ndarray
    evaluation_mask: np.ndarray | None = None
    unsampled_reduced_potentials: np.ndarray | None = None
    structure_indices: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        states = digest_index_array(self.state_indices, "state_indices")
        source = digest_index_array(self.source_indices, "source_indices", ndim=2)
        n = len(states)
        if source.shape != (n, 2) or len(np.unique(source, axis=0)) != n:
            _invalid(
                "source_indices", "one unique (replica, iteration) pair per observation"
            )

        mask = self.evaluation_mask
        if mask is not None:
            mask = np.asanyarray(mask)
            if (
                np.ma.is_masked(mask)
                or mask.dtype.kind not in "biu"
                or not np.all((mask == 0) | (mask == 1))
            ):
                _invalid("evaluation_mask", "boolean or binary integer entries")
            mask = np.array(mask, dtype=bool, copy=True)
        u = _reduced_array(
            self.reduced_potentials, "reduced_potentials", evaluated=mask
        )
        if u.ndim != 2 or u.shape[1] != n or states.max() >= len(u):
            _invalid(
                "reduced_potentials",
                "a (K, N) matrix covering every generating state and observation",
            )

        targets = self.unsampled_reduced_potentials
        if targets is not None:
            targets = _reduced_array(targets, "unsampled_reduced_potentials").copy()
            if targets.ndim != 2 or targets.shape[1] != n:
                _invalid("unsampled_reduced_potentials", "one column per observation")
        structures = self.structure_indices
        if structures is not None:
            structures = digest_index_array(structures, "structure_indices")
            if (
                structures.size != n
                or len(np.unique(np.column_stack((source[:, 0], structures)), axis=0))
                != n
            ):
                _invalid(
                    "structure_indices",
                    "one unique structure row per observation within each replica",
                )

        for name, array in (
            ("reduced_potentials", u.copy()),
            ("state_indices", states),
            ("source_indices", source),
            ("evaluation_mask", mask),
            ("unsampled_reduced_potentials", targets),
            ("structure_indices", structures),
        ):
            if array is not None:
                array.setflags(write=False)
                object.__setattr__(self, name, array)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    def select(self, keep: Any) -> MultistateSamples:
        """Retain observations under one boolean mask, preserving original IDs."""
        keep = np.asanyarray(keep)
        if (
            np.ma.is_masked(keep)
            or keep.dtype.kind != "b"
            or keep.shape != self.state_indices.shape
            or not keep.any()
        ):
            _invalid("keep", "a boolean vector selecting at least one observation")
        return MultistateSamples(
            self.reduced_potentials[:, keep],
            self.state_indices[keep],
            self.source_indices[keep],
            evaluation_mask=None
            if self.evaluation_mask is None
            else self.evaluation_mask[:, keep],
            unsampled_reduced_potentials=None
            if self.unsampled_reduced_potentials is None
            else self.unsampled_reduced_potentials[:, keep],
            structure_indices=None
            if self.structure_indices is None
            else self.structure_indices[keep],
            metadata=self.metadata,
        )


@signal(tags=["reweighting"])
@arg_digest()
def multistate_weights(
    samples: MultistateSamples,
    *,
    target_state: int | None = None,
    unsampled_state: int | None = None,
    target_reduced_potential: Any = None,
    min_overlap: float = 0.0,
    skip_digestion: bool = False,
) -> MBARWeights:
    """Fit PyMBAR and return weights in the original observation order.

    Choose one target by row of the main matrix, row of the separate
    unsampled matrix, or a complete vector of reduced potentials in source
    order. Counts and overlap rows follow metadata["sampled_states"].
    Select frames before fitting and repeat the fit after each block omission.
    """
    if not isinstance(samples, MultistateSamples):
        _invalid("samples", "a MultistateSamples instance")
    if (
        sum(
            x is not None
            for x in (target_state, unsampled_state, target_reduced_potential)
        )
        != 1
    ):
        _invalid(
            "target",
            "exactly one of target_state, unsampled_state or target_reduced_potential",
        )
    u, mask = samples.reduced_potentials, samples.evaluation_mask
    states, counts = np.unique(samples.state_indices, return_counts=True)
    if len(states) < 2:
        _invalid("state_indices", "observations from at least two sampled states")
    if mask is not None and not mask[states].all():
        _invalid("evaluation_mask", "every sampled-state energy for dense MBAR")
    if target_state is not None:
        if not 0 <= target_state < len(u):
            _invalid("target_state", "an existing reduced potential row")
        if mask is not None and not mask[target_state].all():
            _invalid("evaluation_mask", "every target energy for dense MBAR")
        target = u[target_state]
        identity = ("target_state", target_state)
    elif unsampled_state is not None:
        extra = samples.unsampled_reduced_potentials
        if extra is None or not 0 <= unsampled_state < len(extra):
            _invalid("unsampled_state", "an existing unsampled potential row")
        target = extra[unsampled_state]
        identity = ("unsampled_state", unsampled_state)
    else:
        target = _reduced_array(target_reduced_potential, "target_reduced_potential")
        if target.shape != samples.state_indices.shape:
            _invalid(
                "target_reduced_potential", "one value per observation in source order"
            )
        identity = ("target_reduced_potential", None)
    order = np.argsort(samples.state_indices, kind="stable")
    fit = mbar_weights(
        u[np.ix_(states, order)], counts, target[order], min_overlap=min_overlap
    )
    restored = np.empty_like(fit.weights)
    restored[order] = fit.weights
    return replace(
        fit,
        weights=restored,
        target_reduced_potential=target.copy(),
        samples=samples,
        metadata={
            **fit.metadata,
            "sampled_states": states.tolist(),
            "target": identity,
            "weight_order": "source",
        },
    )
