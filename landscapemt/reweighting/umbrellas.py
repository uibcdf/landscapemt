"""Construct reduced potentials from saved torsions under fixed biases."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from scipy.constants import R
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude
from ..bias import PeriodicUmbrellas
from .multistate import MultistateSamples


@signal(tags=["reweighting", "umbrella"])
@arg_digest()
def periodic_umbrella_samples(
    angles: Any,
    *,
    umbrellas: PeriodicUmbrellas,
    temperature: Any,
    state_indices: Any,
    source_indices: Any,
    structure_indices: Any = None,
    skip_digestion: bool = False,
) -> MultistateSamples:
    """Evaluate a common-temperature family of fixed torsional umbrellas.

    Give one angle per observation, its generating window index and a unique
    (trajectory, original frame) source pair. Optionally supply a separate
    structure row per observation. All indices are zero-based. Interleaving,
    gaps and unequal counts are allowed. Column order matches the input.

    All states and the unrestrained target must share a physical Hamiltonian
    and temperature. The (K, N) reduced potentials are V_k(angle_i)/(RT).
    The single unsampled row is zero after subtracting the common potential.
    Use multistate_weights(samples, unsampled_state=0) after sample selection.
    For differing temperatures or Hamiltonians use full MultistateSamples.
    """
    if not isinstance(umbrellas, PeriodicUmbrellas):
        _invalid("umbrellas", "a PeriodicUmbrellas instance")
    kelvin = _magnitude(temperature, "temperature", "K")
    if kelvin.ndim or kelvin <= 0:
        _invalid(
            "temperature", "one positive absolute temperature shared by all windows"
        )
    energy = puw.get_value(umbrellas.energies(angles), to_unit="kJ/mol")
    return MultistateSamples(
        reduced_potentials=energy / ((R / 1000) * kelvin),
        state_indices=state_indices,
        source_indices=source_indices,
        structure_indices=structure_indices,
        unsampled_reduced_potentials=np.zeros((1, energy.shape[1])),
        metadata={
            "bias": "periodic_harmonic",
            "centers": umbrellas.centers,
            "stiffness": umbrellas.stiffness,
            "temperature": puw.quantity(float(kelvin), "K"),
            "unsampled_states": ["unrestrained"],
            "attribution": record(
                "landscapemt.reweighting.periodic_umbrella_samples", ()
            ),
        },
    )
