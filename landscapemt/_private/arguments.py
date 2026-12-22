"""Reusable ArgDigest value contracts for public LandscapeMT operations."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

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
    "residue_index": lambda value: (
        None if value is None else digest_int(value, "residue_index", minimum=0)
    ),
    # Diagnostics
    "series": lambda value: value,
    "positions": lambda value: value,
    "velocities": lambda value: value,
    "stiffness": lambda value: value,
    "max_lag": lambda value: (
        None if value is None else digest_int(value, "max_lag", minimum=0)
    ),
    "subtract_mean": lambda value: digest_bool(value, "subtract_mean"),
    "normalize": lambda value: digest_bool(value, "normalize"),
    "per_axis": lambda value: digest_bool(value, "per_axis"),
    "skip_digestion": lambda value: digest_bool(value, "skip_digestion"),
}
