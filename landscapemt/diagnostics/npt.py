"""Describe changes in observables during pressure-coupled dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude


@dataclass(frozen=True, eq=False)
class NPTBlockDrift:
    """Block summaries per path and signed changes between consecutive blocks.

    Rows correspond to input paths. Means and counts have one column per
    block. Changes have one fewer column, in later-minus-earlier order.
    block_ends gives the inclusive final column of each block in the input.
    """

    block_ends: np.ndarray
    mean_temperature: Any
    mean_volume: Any
    mean_potential_energy: Any
    volume_changes: np.ndarray
    relative_volume_change: np.ndarray
    energy_change_per_atom: Any
    metadata: dict[str, Any]


@signal(tags=["diagnostics"])
@arg_digest()
def npt_block_drift(
    temperatures: Any,
    volumes: Any,
    potential_energies: Any,
    *,
    block_size: int,
    n_atoms: int,
    skip_digestion: bool = False,
) -> NPTBlockDrift:
    """Compare adjacent blocks within each uninterrupted NPT trajectory.

    Provide quantities convertible to K, nm³ and kJ/mol. Use a vector or
    a matrix (paths, observations) of the same shape for each field. Include
    the initial observation and at least two complete blocks of block_size
    subsequent observations. Keep a regular stride, common atom count and
    fixed protocol. Split at restarts, gaps or changes of ensemble.

    Column zero supplies the initial volume for the first difference.
    Block means exclude that column. volume_changes counts visible changes
    between adjacent saved volumes, including the step into each block.
    It cannot count Monte Carlo attempts or distinguish multiple moves
    between observations. Relative changes divide by the earlier mean.
    Energy changes divide by n_atoms, including solvent.

    The result reports descriptive changes. Small changes alone cannot
    certify equilibration or independence of the observations.
    """
    t = _magnitude(temperatures, "temperatures", "K")
    v = _magnitude(volumes, "volumes", "nm**3")
    e = _magnitude(potential_energies, "potential_energies", "kJ/mol")
    if t.ndim not in (1, 2) or not t.size or t.shape != v.shape or t.shape != e.shape:
        _invalid(
            "temperatures", "matching nonempty vectors or matrices for all three series"
        )
    if np.any(t <= 0):
        _invalid("temperatures", "positive absolute temperatures")
    if np.any(v <= 0):
        _invalid("volumes", "positive volumes")
    n_blocks, remainder = divmod(t.shape[-1] - 1, block_size)
    if remainder or n_blocks < 2:
        _invalid(
            "block_size",
            "an initial observation followed by at least two complete blocks",
        )

    def blocks(a):
        return a.reshape(-1, n_blocks, block_size)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mt, mv, me = (blocks(a[..., 1:]).mean(axis=-1) for a in (t, v, e))
        relative = np.diff(mv, axis=1) / mv[:, :-1]
        delta = np.diff(me, axis=1) / n_atoms
    if not all(np.isfinite(a).all() for a in (mt, mv, me, relative, delta)):
        _invalid("temperatures", "series with finite block means and changes")
    changes = blocks(v[..., 1:] != v[..., :-1]).sum(axis=-1)
    ends = np.arange(1, n_blocks + 1) * block_size
    for a in (ends, relative, changes):
        a.setflags(write=False)
    return NPTBlockDrift(
        block_ends=ends,
        mean_temperature=puw.quantity(mt, "K"),
        mean_volume=puw.quantity(mv, "nm**3"),
        mean_potential_energy=puw.quantity(me, "kJ/mol"),
        volume_changes=changes,
        relative_volume_change=relative,
        energy_change_per_atom=puw.quantity(delta, "kJ/mol"),
        metadata={
            "block_size": block_size,
            "n_atoms": n_atoms,
            "attribution": record("landscapemt.diagnostics.npt_block_drift", ()),
        },
    )


@dataclass(frozen=True, eq=False)
class NPTStabilityWindow:
    """Earliest retained boundaries and the checks that determined them.

    start_indices contains one observation index per path, or -1 for a
    path with too few consecutive final blocks. common_start is the latest
    of these boundaries, or None if any path lacks a qualifying interval.
    The temperature and volume movement checks have one column per block.
    The change checks have one column per adjacent pair.
    """

    start_indices: np.ndarray
    common_start: int | None
    temperature_ok: np.ndarray
    volume_changed: np.ndarray
    volume_change_ok: np.ndarray
    energy_change_ok: np.ndarray
    metadata: dict[str, Any]


def _positive_scalar(value, name, unit):
    magnitude = _magnitude(value, name, unit)
    if magnitude.ndim != 0 or magnitude.item() <= 0:
        _invalid(name, "a positive scalar")
    return magnitude.item()


@signal(tags=["diagnostics"])
@arg_digest()
def npt_stability_window(
    drift: NPTBlockDrift,
    *,
    target_temperature: Any,
    temperature_tolerance: Any,
    max_relative_volume_change: float,
    max_energy_change_per_atom: Any,
    min_blocks: int = 2,
    skip_digestion: bool = False,
) -> NPTStabilityWindow:
    """Find the longest final interval satisfying explicit NPT drift limits.

    Supply an npt_block_drift result. Every retained block must have at
    least one visible volume change and mean temperature within the given
    tolerance (inclusive) of the target. Specify the tolerance in kelvin.
    Between retained blocks, absolute relative volume changes (fraction)
    and absolute per-atom energy changes (convertible to kJ/mol) must lie
    strictly below their limits. Require at least min_blocks at the end
    of each path, including the last recorded block.

    Returned indices use the input columns of npt_block_drift. Keep
    the boundary as column zero when rechecking a trimmed series. A bad
    transition excludes its earlier block. The later block can start a
    qualifying interval. Check for slow cumulative drift and structural
    changes separately before using the selected states.
    """
    target = _positive_scalar(target_temperature, "target_temperature", "K")
    tolerance = _positive_scalar(temperature_tolerance, "temperature_tolerance", "K")
    interval = (
        puw.quantity(temperature_tolerance)
        if isinstance(temperature_tolerance, str)
        else temperature_tolerance
    )
    if not puw.has_unit(interval, "K"):
        _invalid("temperature_tolerance", "a temperature difference in kelvin")
    energy_limit = _positive_scalar(
        max_energy_change_per_atom, "max_energy_change_per_atom", "kJ/mol"
    )
    temperature = puw.get_value(drift.mean_temperature, to_unit="K")
    delta = puw.get_value(drift.energy_change_per_atom, to_unit="kJ/mol")
    temperature_ok = np.abs(temperature - target) <= tolerance
    moved = drift.volume_changes > 0
    volume_ok = np.abs(drift.relative_volume_change) < max_relative_volume_change
    energy_ok = np.abs(delta) < energy_limit

    # Mark the earlier block of each failed pair. Its end can serve as
    # the initial observation for the next block.
    exclude = ~(temperature_ok & moved)
    exclude[:, :-1] |= ~(volume_ok & energy_ok)
    starts = np.where(exclude, drift.block_ends, 0).max(axis=1)
    remaining = (drift.block_ends[-1] - starts) // drift.metadata["block_size"]
    starts[remaining < min_blocks] = -1
    common = None if (starts < 0).any() else int(starts.max())
    for field in (starts, temperature_ok, moved, volume_ok, energy_ok):
        field.setflags(write=False)
    return NPTStabilityWindow(
        start_indices=starts,
        common_start=common,
        temperature_ok=temperature_ok,
        volume_changed=moved,
        volume_change_ok=volume_ok,
        energy_change_ok=energy_ok,
        metadata={
            "block_size": drift.metadata["block_size"],
            "min_blocks": min_blocks,
            "n_atoms": drift.metadata["n_atoms"],
            "target_temperature": puw.quantity(target, "K"),
            "temperature_tolerance": puw.quantity(tolerance, "K"),
            "max_relative_volume_change": max_relative_volume_change,
            "max_energy_change_per_atom": puw.quantity(energy_limit, "kJ/mol"),
            "attribution": record("landscapemt.diagnostics.npt_stability_window", ()),
        },
    )
