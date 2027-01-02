"""Fixed quadratic umbrella windows for a torsion with a full-turn period."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude
from .harmonic import _wrapped_angle


@dataclass(frozen=True, init=False)
class PeriodicUmbrellas:
    """One ordered set of fixed harmonic restraints on the same dihedral.

    Pass an angle vector in degrees or radians and one positive molar spring
    constant or one per center, with explicit squared angular denominators.
    Window IDs index the inputs from zero. Centers may be outside ±π.
    """

    # SMonitor can inspect an instance while the constructor validates inputs.
    _radians: tuple[float, ...] = ()
    _springs: tuple[float, ...] = ()

    @arg_digest()
    def __init__(self, centers: Any, stiffness: Any):
        angles = _magnitude(centers, "centers", "radian", angular=True)
        k = _magnitude(stiffness, "stiffness", "kJ/mol/radian**2", angular=True)
        if angles.ndim != 1 or not angles.size:
            _invalid("centers", "a nonempty vector of angles")
        if k.shape not in ((), angles.shape) or np.any(k <= 0):
            _invalid("stiffness", "one positive spring or one per center")
        object.__setattr__(self, "_radians", tuple(map(float, angles)))
        object.__setattr__(
            self, "_springs", tuple(map(float, np.broadcast_to(k, angles.shape)))
        )

    def __len__(self) -> int:
        return len(self._radians)

    @property
    def centers(self):
        """Window centers in radians, preserving the supplied turns and order."""
        return puw.quantity(np.array(self._radians), "radian")

    @property
    def stiffness(self):
        """One spring per window in kJ/mol/radian²."""
        return puw.quantity(np.array(self._springs), "kJ/mol/radian**2")

    @signal(tags=["bias", "umbrella"])
    @arg_digest()
    def energies(self, angles: Any):
        """Return a (windows, observations) array of bias energies in kJ/mol.

        Give a vector of signed dihedrals with angular units. The energy is
        defined at the antipode even though its derivative is ambiguous.
        """
        values = _magnitude(angles, "angles", "radian", angular=True)
        if values.ndim != 1 or not values.size:
            _invalid("angles", "a nonempty vector of observed dihedrals")
        delta = _wrapped_angle(values[None, :] - np.array(self._radians)[:, None])
        energy = 0.5 * np.array(self._springs)[:, None] * delta**2
        if not np.all(np.isfinite(energy)):
            _invalid("angles", "a finite bias energy in each window")
        return puw.quantity(energy, "kJ/mol")

    def _parameters(self, window):
        if not 0 <= window < len(self):
            _invalid("window", "an existing zero-based window index")
        return float(_wrapped_angle(self._radians[window])), self._springs[window]

    @signal(tags=["bias", "umbrella", "openmm"])
    @arg_digest()
    @dep_digest("openmm")
    def openmm_force(self, window: int, *, quartet, periodic_box: bool = False):
        """Create one OpenMM CustomTorsionForce for four ordered particle IDs.

        Add the force to the prepared System before creating its Context.
        Particle IDs start at zero. Spatial imaging is independent of angular
        wrapping. Per-torsion parameters stay local to this restraint.
        """
        import openmm

        center, k = self._parameters(window)
        force = openmm.CustomTorsionForce(
            "0.5*k*atan2(sin(theta-theta0),cos(theta-theta0))^2"
        )
        force.addPerTorsionParameter("theta0")
        force.addPerTorsionParameter("k")
        force.addTorsion(*quartet, [center, k])
        force.setUsesPeriodicBoundaryConditions(periodic_box)
        record(
            "landscapemt.bias.PeriodicUmbrellas.openmm_force",
            (f"openmm:{openmm.version.version}",),
        )
        return force

    @signal(tags=["bias", "umbrella", "gromacs"])
    @arg_digest()
    def gromacs_pull(self, window: int, *, group_names: tuple[str, ...]) -> str:
        """Render the complete .mdp pull block for four ordered single-atom groups.

        Supply distinct names already defined in the index file. Each group
        must identify the corresponding atom in the prepared GROMACS system.
        This method writes no files and does not invoke GROMACS.
        """
        center, k = self._parameters(window)
        if (
            not isinstance(group_names, (list, tuple))
            or len(group_names) != 4
            or not all(
                isinstance(g, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", g)
                for g in group_names
            )
            or len({g.lower() for g in group_names}) != 4
        ):
            _invalid(
                "group_names",
                "four distinct single-atom group names using letters, digits, _, . or -",
            )
        groups = "".join(
            f"pull-group{i}-name = {name}\n" for i, name in enumerate(group_names, 1)
        )
        return (
            "pull = yes\npull-ngroups = 4\npull-ncoords = 1\n"
            f"{groups}"
            "pull-coord1-type = umbrella\n"
            "pull-coord1-geometry = dihedral\n"
            "pull-coord1-groups = 1 2 2 3 3 4\n"
            "pull-coord1-start = no\npull-coord1-rate = 0\n"
            f"pull-coord1-init = {np.rad2deg(center)}\n"
            f"pull-coord1-k = {k}\n"
        )
