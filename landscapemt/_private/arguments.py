"""Reusable ArgDigest value contracts for public LandscapeMT operations."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pyunitwizard as puw

from .smonitor import ArgumentError


def _invalid(argument: str, requirement: str):
    raise ArgumentError(
        code="LMT-E001",
        extra={"argument": argument, "requirement": requirement},
    )


def digest_bool(value, name: str) -> bool:
    if not isinstance(value, bool):
        _invalid(name, "a boolean")
    return value


def digest_int(value, name: str, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        _invalid(name, f"an integer >= {minimum}")
    return int(value)


def digest_integrator(value) -> str:
    if not isinstance(value, str) or not value.strip():
        _invalid("integrator", "a non-empty integrator name")
    return value.strip().lower()


def digest_potential(value):
    from ..benchlab.potentials import Potential

    if not isinstance(value, Potential):
        _invalid("potential", "an instance of landscapemt.benchlab.Potential")
    return value


def digest_uncertainty(value) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        _invalid(
            "uncertainty", "None or one of 'auto', 'trajectory', 'block', 'bootstrap'"
        )
    normalized = value.strip().lower()
    if normalized not in ("auto", "trajectory", "block", "bootstrap"):
        _invalid(
            "uncertainty", "None or one of 'auto', 'trajectory', 'block', 'bootstrap'"
        )
    return normalized


def digest_reference(value) -> str:
    if not isinstance(value, str):
        _invalid("reference", "'minimum' or 'zero'")
    normalized = value.strip().lower()
    if normalized not in ("minimum", "zero"):
        _invalid("reference", "'minimum' or 'zero'")
    return normalized


def digest_basins(value):
    if not isinstance(value, Mapping) or len(value) == 0:
        _invalid("basins", "a non-empty mapping of basin names to definitions")
    return value


def digest_weight_source(value) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        _invalid(
            "weight_source", "None or a non-empty string documenting weight provenance"
        )
    return value.strip()


def digest_selection(value) -> str:
    if not isinstance(value, str) or not value.strip():
        _invalid("selection", "a non-empty MolSysMT selection string")
    return value


def digest_npt_drift(value):
    from ..diagnostics.npt import NPTBlockDrift

    if not isinstance(value, NPTBlockDrift):
        _invalid("drift", "an NPTBlockDrift result")
    return value


def digest_relative_volume_limit(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < np.inf:
        _invalid("max_relative_volume_change", "a finite positive fraction")
    return float(value)


def digest_block_counts(value):
    if not isinstance(value, (list, tuple)) or not value:
        _invalid("block_counts", "a non-empty sequence of block counts")
    return tuple(dict.fromkeys(digest_int(n, "block_counts", 2) for n in value))


def digest_unassigned(value):
    if value is None or (isinstance(value, str) and value == "gap"):
        return value
    return digest_int(value, "unassigned")


def digest_state_ids(value):
    if not isinstance(value, Mapping) or not value:
        _invalid("state_ids", "a mapping from basin names to distinct state IDs")
    ids = {name: digest_int(state, "state_ids") for name, state in value.items()}
    if len(set(ids.values())) != len(ids) or max(ids.values()) > np.iinfo(np.int64).max:
        _invalid("state_ids", "distinct nonnegative state IDs within int64")
    return ids


def digest_binding(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        _invalid("binding", "the string returned by save_trajectory_archive")
    return value


def digest_min_overlap(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value < 1:
        _invalid("min_overlap", "a real number in [0, 1)")
    return float(value)


def digest_probability(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        _invalid(name, "a unitless probability in [0, 1]")
    return float(value)


def digest_sampling_policy(value):
    if not isinstance(value, str) or value not in (
        "inverse_count",
        "least_counts",
        "fast",
        "adaptive_bandit",
    ):
        _invalid(
            "policy", "'inverse_count', 'least_counts', 'fast' or 'adaptive_bandit'"
        )
    return value


def digest_exploration(value):
    if value is None:
        return None
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = np.inf
        if np.isfinite(number) and number >= 0:
            return number
    _invalid("exploration", "a finite nonnegative dimensionless coefficient")


def digest_score_array(value, name, ndim):
    if value is None:
        return None
    if puw.is_quantity(value) or np.ma.is_masked(value):
        _invalid(name, "complete unitless scores")
    try:
        # A heterogeneous Python list can silently turn True into 1.0.
        if isinstance(value, (tuple, list)):
            items = np.asarray(value, dtype=object)
            if any(
                isinstance(x, (bool, np.bool_)) or not isinstance(x, Real)
                for x in items.flat
            ):
                _invalid(name, "complete unitless real scores")
        data = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        _invalid(name, "a rectangular array of scores")
    if data.ndim != ndim or data.dtype.kind not in "iuf":
        _invalid(name, f"a finite {ndim}D array of real numbers")
    with np.errstate(over="ignore"):
        result = data.astype(float, copy=True)
    if not np.isfinite(result).all():
        _invalid(name, "finite scores representable as float64")
    return result


def _comparison_column(value, name):
    # Preserve mixed inputs such as [0.2, True] until each item is checked.
    if puw.is_quantity(value) or np.ma.is_masked(value):
        _invalid(name, "a complete unitless vector")
    try:
        column = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        _invalid(name, "a one-dimensional sequence")
    if column.ndim != 1 or not column.size:
        _invalid(name, "a non-empty one-dimensional sequence")
    return column


def digest_estimates(value):
    return np.array(
        [
            digest_probability(x, "estimates")
            for x in _comparison_column(value, "estimates")
        ]
    )


def digest_successes(value):
    column = _comparison_column(value, "successes")
    if any(
        not isinstance(x, (bool, np.bool_, Integral)) or x not in (0, 1) for x in column
    ):
        _invalid("successes", "one boolean or binary integer per campaign outcome")
    return column.astype(bool)


def digest_strategies(value):
    names = _comparison_column(value, "strategies")
    if any(not isinstance(x, str) or not x.strip() for x in names):
        _invalid("strategies", "non-empty strategy names")
    return np.array([x.strip() for x in names])


def digest_index_array(value, name, minimum=0, *, ndim=1):
    """Detach integer indices without converting booleans or truncating floats."""
    if puw.is_quantity(value):
        _invalid(name, "unitless integer indices")
    try:
        array = np.asarray(value)
    except (ValueError, TypeError, OverflowError):
        _invalid(name, "a rectangular array of integers")
    dimensions = (ndim,) if isinstance(ndim, int) else ndim
    if (
        array.ndim not in dimensions
        or not array.size
        or np.ma.is_masked(value)
        or array.dtype.kind not in "iu"
        or int(array.min()) < minimum
        or int(array.max()) > np.iinfo(np.int64).max
        or (
            isinstance(value, (list, tuple))
            and any(
                isinstance(x, (bool, np.bool_))
                for x in np.asarray(value, dtype=object).flat
            )
        )
    ):
        shape = " or ".join(f"{n}D" for n in dimensions)
        _invalid(
            name, f"a non-empty {shape} array of integers >= {minimum} within int64"
        )
    return array.astype(np.int64, copy=True)


def digest_source_indices(value, *, ndim=2):
    """Preserve signed trajectory keys, with nonnegative structure indices."""
    array = digest_index_array(
        value, "source_indices", np.iinfo(np.int64).min, ndim=ndim
    )
    if array.ndim == 2 and array.shape[1] != 2:
        _invalid("source_indices", "two columns for trajectory and frame")
    frames = array if array.ndim == 1 else array[:, 1]
    if np.any(frames < 0):
        _invalid("source_indices", "nonnegative structure indices")
    return array


def digest_round_assignments(value):
    """Keep raggedness between rounds while requiring aligned paths within each."""
    if isinstance(value, (tuple, list)):
        if not value:
            _invalid("round_assignments", "at least one round")
        return tuple(
            digest_index_array(block, "round_assignments", -1, ndim=2)
            for block in value
        )
    return digest_index_array(value, "round_assignments", -1, ndim=3)


def digest_file(value, name):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        _invalid(name, "a local file path")
    return Path(value).expanduser()


def digest_coordinate(value):
    if not isinstance(value, str) or value not in (
        "distance",
        "distance_difference",
        "dihedral",
    ):
        _invalid("coordinate", "'distance', 'distance_difference' or 'dihedral'")
    return value


def digest_atom_indices(atom_indices, coordinate):
    return _ordered_atoms(atom_indices, "atom_indices", coordinate)


def _ordered_atoms(value, name, coordinate):
    indices = digest_index_array(value, name)
    count = {"distance": 2, "distance_difference": 3, "dihedral": 4}[coordinate]
    if len(indices) != count or np.unique(indices).size != count:
        _invalid(name, f"{count} distinct ordered atom indices for {coordinate}")
    return tuple(map(int, indices))


ARGUMENT_DIGESTERS = {
    # Benchlab Langevin
    "potential": digest_potential,
    "initial_positions": lambda value: value,
    "initial_velocities": lambda value: value,
    "n_steps": lambda value: digest_int(value, "n_steps", minimum=0),
    "dt": lambda value: value,
    "damping": lambda value: value,
    "kT": lambda value: value,
    "temperature": lambda value: value,
    "mass": lambda value: value,
    "integrator": digest_integrator,
    "save_every": lambda value: digest_int(value, "save_every", minimum=1),
    "include_initial": lambda value: digest_bool(value, "include_initial"),
    "save_velocities": lambda value: digest_bool(value, "save_velocities"),
    "save_energies": lambda value: digest_bool(value, "save_energies"),
    "wrap_output": lambda value: digest_bool(value, "wrap_output"),
    "seed": lambda value: digest_int(value, "seed", minimum=0),
    "n_threads": lambda value: digest_int(value, "n_threads", minimum=1),
    # Static molecular restraints
    "coordinate": digest_coordinate,
    "atom_indices": digest_atom_indices,
    "coordinates": lambda value: value,
    "center": lambda value: value,
    "stiffness": lambda value: value,  # Shared with harmonic diagnostics.
    "box_lengths": lambda value: value,
    # Fixed torsional umbrella windows
    "centers": lambda value: value,
    "angles": lambda value: value,
    "umbrellas": lambda value: value,
    "window": lambda value: digest_int(value, "window"),
    "quartet": lambda value: _ordered_atoms(value, "quartet", "dihedral"),
    "periodic_box": lambda value: digest_bool(value, "periodic_box"),
    "group_names": lambda value: value,
    "state_indices": lambda value: value,
    # Equilibrium estimators
    "samples": lambda value: value,
    "bins": lambda value: value,
    "weights": lambda value: value,
    "weight_source": digest_weight_source,
    "period": lambda value: value,
    "range": lambda value: value,
    "reference": digest_reference,
    "min_count": lambda value: digest_int(value, "min_count", minimum=1),
    "uncertainty": digest_uncertainty,
    "n_blocks": lambda value: (
        None if value is None else digest_int(value, "n_blocks", minimum=2)
    ),
    "n_bootstrap": lambda value: digest_int(value, "n_bootstrap", minimum=2),
    "source_indices": lambda value: value,
    "basins": digest_basins,
    "reference_basin": lambda value: value,
    # MolSysMT descriptor helpers
    "molecular_system": lambda value: value,
    "selection": digest_selection,
    "structure_indices": lambda value: value,
    "templates": lambda value: value,
    "folded_rmsd": lambda value: value,
    "extended_rmsd": lambda value: value,
    "registry_margin": lambda value: value,
    "folded_contacts": lambda value: value,
    "shifted_contacts": lambda value: value,
    "extended_contacts": lambda value: value,
    "residue_index": lambda value: (
        None if value is None else digest_int(value, "residue_index", minimum=0)
    ),
    # Kinetics
    "archive_file": lambda value: digest_file(value, "archive_file"),
    "resolve_links": lambda value: digest_bool(value, "resolve_links"),
    "binding": digest_binding,
    "state_ids": digest_state_ids,
    "times": lambda value: value,
    "trajectories": lambda value: value,
    "endpoints": lambda value: digest_index_array(value, "endpoints"),
    "unassigned": digest_unassigned,
    # Selection of starting structures
    "n_bins": lambda value: digest_int(value, "n_bins", 2),
    "cells": lambda value: digest_index_array(value, "cells"),
    "policy": digest_sampling_policy,
    "goal_scores": lambda value: digest_score_array(value, "goal_scores", 1),
    "scaled_distances": lambda value: digest_score_array(value, "scaled_distances", 2),
    "state_probabilities": lambda value: digest_score_array(
        value, "state_probabilities", 1
    ),
    "exploration": digest_exploration,
    "n_starts": lambda value: digest_int(value, "n_starts", 1),
    "strata": lambda value: (
        None if value is None else digest_index_array(value, "strata")
    ),
    # Reweighting
    "analysis_file": lambda value: digest_file(value, "analysis_file"),
    "checkpoint_file": lambda value: (
        None if value is None else digest_file(value, "checkpoint_file")
    ),
    "target_state": lambda value: (
        None if value is None else digest_int(value, "target_state")
    ),
    "unsampled_state": lambda value: (
        None if value is None else digest_int(value, "unsampled_state")
    ),
    "reduced_potentials": lambda value: value,
    "sample_counts": lambda value: value,
    "target_reduced_potential": lambda value: value,
    "min_overlap": digest_min_overlap,
    # Diagnostics
    "simulated_times": lambda value: value,
    "wall_times": lambda value: value,
    "start_offsets": lambda value: value,
    "temperatures": lambda value: value,
    "volumes": lambda value: value,
    "potential_energies": lambda value: value,
    "block_size": lambda value: digest_int(value, "block_size", 1),
    "drift": digest_npt_drift,
    "target_temperature": lambda value: value,
    "temperature_tolerance": lambda value: value,
    "max_relative_volume_change": digest_relative_volume_limit,
    "max_energy_change_per_atom": lambda value: value,
    "min_blocks": lambda value: digest_int(value, "min_blocks", 2),
    "n_atoms": lambda value: digest_int(value, "n_atoms", 1),
    "assignments": lambda value: digest_index_array(value, "assignments", -1, ndim=2),
    "round_assignments": digest_round_assignments,
    "parent_frames": lambda value: (
        None if value is None else digest_index_array(value, "parent_frames", ndim=3)
    ),
    "segment_id": lambda value: digest_int(value, "segment_id"),
    "continuous": lambda value: digest_bool(value, "continuous"),
    "n_basins": lambda value: digest_int(value, "n_basins", 1),
    "min_dwell": lambda value: digest_int(value, "min_dwell", 1),
    "initially_visited": lambda value: (
        None if value is None else digest_index_array(value, "initially_visited")
    ),
    "estimates": digest_estimates,
    "successes": digest_successes,
    "campaign_counts": lambda value: digest_index_array(value, "campaign_counts", 2),
    "discordance": lambda value: digest_probability(value, "discordance"),
    "true_gain": lambda value: digest_probability(value, "true_gain"),
    "family_size": lambda value: digest_int(value, "family_size", 1),
    "alpha": lambda value: digest_probability(value, "alpha"),
    "strategies": digest_strategies,
    "campaign_ids": lambda value: digest_index_array(value, "campaign_ids"),
    "integration_steps": lambda value: digest_index_array(
        value, "integration_steps", 1
    ),
    "reference_probability": lambda value: digest_probability(
        value, "reference_probability"
    ),
    "tolerance": lambda value: digest_probability(value, "tolerance"),
    "min_gain": lambda value: digest_probability(value, "min_gain"),
    "result": lambda value: value,
    "native_coordinates": lambda value: value,
    "contact_cutoff": lambda value: value,
    "strand_pairs": lambda value: digest_index_array(value, "strand_pairs", ndim=2),
    "holdout": lambda value: value,
    "lag": lambda value: digest_int(value, "lag", 1),
    "multiple": lambda value: digest_int(value, "multiple", 1),
    "sliding": lambda value: digest_bool(value, "sliding"),
    "within": lambda value: (
        None if value is None else digest_index_array(value, "within")
    ),
    "ordered": lambda value: digest_bool(value, "ordered"),
    "edges": lambda value: value,
    "initial_equilibrium": lambda value: digest_bool(value, "initial_equilibrium"),
    "steps": lambda value: digest_index_array(value, "steps"),
    "pace": lambda value: digest_int(value, "pace", 1),
    "sigma": lambda value: value,
    "height": lambda value: value,
    "bias_factor": digest_exploration,
    "kernel": lambda value: value,
    "history": lambda value: value,
    "periodic": lambda value: digest_bool(value, "periodic"),
    "n_grid": lambda value: digest_int(value, "n_grid", 16),
    "segments": lambda value: value,
    "stride": lambda value: digest_int(value, "stride", 1),
    "observable": lambda value: digest_score_array(value, "observable", 1),
    "features": lambda value: digest_score_array(value, "features", 2),
    "frontier": lambda value: value,
    "feature_cells": lambda value: (
        None if value is None else digest_index_array(value, "feature_cells")
    ),
    "previous_weights": lambda value: digest_score_array(value, "previous_weights", 1),
    "max_change": lambda value: (
        None if value is None else digest_probability(value, "max_change")
    ),
    "n_candidates": lambda value: (
        None if value is None else digest_int(value, "n_candidates", 1)
    ),
    "n_neighbors": lambda value: (
        None if value is None else digest_int(value, "n_neighbors", 1)
    ),
    "arrivals": lambda value: value,
    "iteration_time": lambda value: value,
    "progress_unit": lambda value: value,
    "stationary_recycling": lambda value: digest_bool(value, "stationary_recycling"),
    "mapped": lambda value: value,
    "dimension": lambda value: digest_int(value, "dimension", 1),
    "frame_selection": lambda value: value,
    "round_id": lambda value: digest_int(value, "round_id"),
    "campaign_id": lambda value: value,
    "protocol": lambda value: value,
    "steps_per_child": lambda value: digest_int(value, "steps_per_child", 1),
    "projection": lambda value: value,
    "target_masses": lambda value: value,
    "discard": lambda value: digest_int(value, "discard"),
    "independent_runs": lambda value: digest_bool(value, "independent_runs"),
    "given": lambda value: value,
    "groups": lambda value: (
        None if value is None else digest_index_array(value, "groups")
    ),
    "min_effective_count": lambda value: digest_int(value, "min_effective_count", 1),
    "block_counts": digest_block_counts,
    "series": lambda value: value,
    "positions": lambda value: value,
    "velocities": lambda value: value,
    "max_lag": lambda value: (
        None if value is None else digest_int(value, "max_lag", minimum=0)
    ),
    "subtract_mean": lambda value: digest_bool(value, "subtract_mean"),
    "normalize": lambda value: digest_bool(value, "normalize"),
    "per_axis": lambda value: digest_bool(value, "per_axis"),
    "skip_digestion": lambda value: digest_bool(value, "skip_digestion"),
}
