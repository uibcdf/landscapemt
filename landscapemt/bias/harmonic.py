"""Evaluate scalar harmonic biases and their Cartesian derivatives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude


@dataclass(frozen=True)
class BiasEvaluation:
    """Physical values in input frame order, with forces in input atom order.

    Values, displacements and center use nm or radians. Energy uses kJ/mol
    and forces use kJ/mol/nm. Unselected atoms have zero force.
    """

    coordinate: str
    atom_indices: tuple[int, ...]
    center: Any
    stiffness: Any
    values: Any
    displacement: Any
    energy: Any
    forces: Any
    metadata: dict[str, Any]


def _wrapped_angle(delta):
    """Signed shortest arc, in radians. Its square is unique even at π."""
    return np.arctan2(np.sin(delta), np.cos(delta))


def _dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def _require_regular(mask, reason):
    if np.any(mask):
        row = int(np.flatnonzero(mask)[0])
        _invalid("coordinates", f"{reason} (invalid frame {row})")


def _dihedral(bonds, lengths):
    # Project the two outer arms onto the plane normal to the middle bond.
    left, axis, right = -bonds[:, 0], bonds[:, 1], bonds[:, 2]
    length = lengths[:, 1:2]
    axis = axis / length
    a, b = _dot(left, axis), _dot(right, axis)
    v, w = left - a * axis, right - b * axis
    v2, w2 = _dot(v, v), _dot(w, w)
    _require_regular(
        (v2[:, 0] <= 1e-24 * lengths[:, 0] ** 2)
        | (w2[:, 0] <= 1e-24 * lengths[:, 2] ** 2),
        "noncollinear triples for a defined dihedral",
    )
    angle = np.arctan2(_dot(np.cross(axis, v), w), _dot(v, w))[:, 0]
    # The two inner atoms also tilt the projection plane.
    first = -np.cross(axis, v) / v2
    last = np.cross(axis, w) / w2
    tilt = (a * first + b * last) / length
    gradient = np.stack((first, tilt - first, -tilt - last, last), axis=1)
    return angle, gradient


def _value_and_gradient(points, box, coordinate):
    bonds = np.diff(points, axis=1)
    if box is not None:
        scaled = bonds / box
        images = np.rint(scaled)
        fractional = scaled - images
        _require_regular(
            np.any(np.abs(fractional) == 0.5, axis=(1, 2)),
            "a unique nearest image, with no component at half the box length",
        )
        bonds = bonds - box * images
    lengths = np.linalg.norm(bonds, axis=2)
    _require_regular(
        np.any(lengths == 0, axis=1), "nonzero distances between adjacent atoms"
    )
    if coordinate == "dihedral":
        return _dihedral(bonds, lengths)
    # Each term adds opposite gradients to its two ends. The shared
    # atom of the signed difference receives both contributions.
    coefficients = [1.0] if coordinate == "distance" else [1.0, -1.0]
    terms = bonds * (coefficients / lengths)[:, :, None]
    gradient = np.zeros_like(points)
    gradient[:, :-1] -= terms
    gradient[:, 1:] += terms
    return lengths @ coefficients, gradient


@signal(tags=["bias", "restraint"])
@arg_digest()
def harmonic_restraint(
    coordinates: Any,
    *,
    coordinate: Literal["distance", "distance_difference", "dihedral"],
    atom_indices: tuple[int, ...] | list[int] | np.ndarray,
    center: Any,
    stiffness: Any,
    box_lengths: Any = None,
    skip_digestion: bool = False,
) -> BiasEvaluation:
    """Evaluate V = k (s - center)^2 / 2 and its negative Cartesian gradient.

    Supply physical quantities, for example PyUnitWizard arrays, and ordered
    zero-based atom indices. Coordinates have shape (atoms, 3) or
    (frames, atoms, 3). Use two atoms for a distance, three for d12 - d23
    or four for a signed dihedral. Dihedral displacements follow the shortest
    arc, with a full turn of 2π. The antipode has no unique force.

    Use a length center and molar energy per length squared for distances.
    For torsions use degrees or radians and J/mol, kJ/mol or kcal/mol per
    degree or radian squared. Stiffness must be positive. Optional box_lengths
    gives a cubic side, three orthorhombic lengths, or (frames, 3) lengths.
    Without a box the coordinates are used directly.

    The result preserves the input frame axes. A single frame without a frame
    axis yields scalar energy and values. No simulation engine is required.
    """
    angular = coordinate == "dihedral"
    unit = "radian" if angular else "nm"
    spring_unit = f"kJ/mol/{unit}**2"
    xyz = _magnitude(coordinates, "coordinates", "nm")
    if xyz.ndim not in (2, 3) or xyz.shape[-1] != 3 or not xyz.size:
        _invalid(
            "coordinates", "shape (atoms, 3) or (frames, atoms, 3) with nonempty axes"
        )
    frames = xyz.reshape(-1, *xyz.shape[-2:])
    if max(atom_indices) >= frames.shape[1]:
        _invalid("atom_indices", "indices within the coordinate array")
    target = _magnitude(center, "center", unit, angular=angular)
    k = _magnitude(stiffness, "stiffness", spring_unit, angular=angular)
    if target.ndim or (coordinate == "distance" and target < 0):
        _invalid("center", "a scalar, nonnegative for a distance")
    if k.ndim or k <= 0:
        _invalid("stiffness", "a positive scalar")
    box = None
    if box_lengths is not None:
        box = _magnitude(box_lengths, "box_lengths", "nm")
        if box.shape not in ((), (3,), (len(frames), 3)) or np.any(box <= 0):
            _invalid(
                "box_lengths", "positive lengths with shape (), (3,) or (frames, 3)"
            )
        if box.ndim == 2:
            box = box[:, None, :]

    values, gradient = _value_and_gradient(frames[:, atom_indices], box, coordinate)
    delta = values - target
    if angular:
        delta = _wrapped_angle(delta)
        _require_regular(
            np.abs(np.abs(delta) - np.pi) <= 1e-12,
            "a dihedral away from the restraint antipode",
        )
    energy = 0.5 * k * delta**2
    forces = np.zeros_like(frames)
    forces[:, atom_indices] = -(k * delta)[:, None, None] * gradient
    if not np.all(np.isfinite(forces)) or not np.all(np.isfinite(energy)):
        _invalid("coordinates", "a finite restraint energy and Cartesian forces")
    shape = xyz.shape[:-2]
    return BiasEvaluation(
        coordinate=coordinate,
        atom_indices=tuple(atom_indices),
        center=puw.quantity(float(target), unit),
        stiffness=puw.quantity(float(k), spring_unit),
        values=puw.quantity(values.reshape(shape), unit),
        displacement=puw.quantity(delta.reshape(shape), unit),
        energy=puw.quantity(energy.reshape(shape), "kJ/mol"),
        forces=puw.quantity(forces.reshape(xyz.shape), "kJ/mol/nm"),
        metadata={
            "periodic_box": box is not None,
            "attribution": record("landscapemt.bias.harmonic_restraint", ()),
        },
    )
