"""Python interface to LandscapeMT's Rust Langevin dynamics integrators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw

from .. import _rust
from .potentials import Potential

# Exact SI molar gas constant in kJ / (mol * K):
# In (nm, ps, kJ/mol, dalton) units, 1 kJ/(mol * nm * Da) == 1 nm / ps^2 identically.
_MOLAR_GAS_CONSTANT_KJ_PER_MOL_K = 8.31446261815324e-3

SUPPORTED_INTEGRATORS: tuple[str, ...] = tuple(_rust.SUPPORTED_INTEGRATORS)

_PHYSICAL_UNITS = {
    "length": "nm",
    "time": "ps",
    "velocity": "nm/ps",
    "damping": "1/ps",
    "mass": "dalton",
    "energy": "kJ/mol",
    "temperature": "K",
}


@dataclass(frozen=True)
class SimulationResult:
    """Container for Langevin simulation outputs and provenance metadata."""

    positions: Any
    times: Any
    velocities: Any | None
    potential_energy: Any | None
    kinetic_energy: Any | None
    metadata: dict[str, Any]

    @property
    def n_trajectories(self) -> int:
        arr = (
            puw.get_value(self.positions)
            if puw.is_quantity(self.positions)
            else self.positions
        )
        return int(arr.shape[0])

    @property
    def n_frames(self) -> int:
        arr = (
            puw.get_value(self.positions)
            if puw.is_quantity(self.positions)
            else self.positions
        )
        return int(arr.shape[1])

    @property
    def dim(self) -> int:
        arr = (
            puw.get_value(self.positions)
            if puw.is_quantity(self.positions)
            else self.positions
        )
        return int(arr.shape[2])


def _expand_per_axis(
    value: float | Sequence[float] | np.ndarray, dim: int, name: str
) -> list[float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return [float(arr)] * dim
    if arr.ndim == 1 and arr.size == dim:
        return [float(v) for v in arr]
    raise ValueError(
        f"{name} must be a scalar or length-{dim} sequence, got shape {arr.shape}"
    )


def _normalize_initial_array(
    value: float | Sequence[float] | np.ndarray,
    dim: int,
    name: str,
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        if dim != 1:
            raise ValueError(
                f"scalar {name} is only valid for dim == 1, got dim == {dim}"
            )
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        if arr.size == dim:
            return arr.reshape(1, dim)
        raise ValueError(
            f"1D {name} must have length {dim} (single trajectory); "
            f"for multiple trajectories pass a 2D array of shape (n_trajectories, {dim})"
        )
    if arr.ndim == 2:
        if arr.shape[1] != dim:
            raise ValueError(f"{name} shape[1] ({arr.shape[1]}) must match dim ({dim})")
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(f"{name} must have ndim <= 2, got ndim={arr.ndim}")


def _extract_physical(value: Any, target_unit: str, name: str) -> np.ndarray | float:
    if not puw.is_quantity(value):
        raise TypeError(
            f"physical unit mode requires a unit-bearing quantity for '{name}' "
            f"(expected compatible with '{target_unit}'), not a bare number"
        )
    return puw.get_value(value, to_unit=target_unit)


def integrate_langevin(
    potential: Potential,
    initial_positions: Any,
    *,
    n_steps: int,
    dt: Any,
    damping: Any,
    kT: Any = None,
    temperature: Any = None,
    mass: Any = None,
    integrator: str = "baoab",
    initial_velocities: Any = None,
    save_every: int = 1,
    include_initial: bool = True,
    save_velocities: bool = False,
    save_energies: bool = False,
    wrap_output: bool = True,
    seed: int = 0,
    n_threads: int = 1,
) -> SimulationResult:
    """Integrate one or more Langevin trajectories in Rust.

    Supports two explicit unit modes without guessing units from bare numbers:

    - **Reduced mode (fast path)**: pass plain floats/arrays for `initial_positions`,
      `dt`, `damping`, `kT`, and optional `mass` (defaults to `1.0`). Outputs are
      plain NumPy arrays and `metadata["unit_system"] == "reduced"`.
    - **Physical mode**: pass `PyUnitWizard` quantities for `initial_positions`,
      `dt`, `damping`, `mass`, and either `temperature` (e.g. `K`) or `kT`
      (e.g. `kJ/mol`). Values are explicitly converted at the Rust boundary into
      consistent MD units (`nm`, `ps`, `kJ/mol`, `dalton`), and outputs are
      returned as unit-bearing quantities.

    Parameters
    ----------
    potential : Potential
        Analytical or composite potential evaluated natively in Rust.
    initial_positions : array-like or Quantity
        Starting coordinates of shape `(dim,)` for one trajectory or
        `(n_trajectories, dim)` for multiple independent trajectories.
    n_steps : int
        Total number of integration steps.
    dt : float or Quantity
        Integration time step (`> 0`).
    damping : float, sequence of float, or Quantity
        Friction coefficient `gamma` (scalar or per-axis length `dim`).
        Use `0.0` for `velocity_verlet`, `>= 0` for inertial integrators,
        and `> 0` for overdamped integrators (`euler_maruyama`, `leimkuhler_matthews`).
    kT : float or Quantity, optional
        Thermal energy `k_B T` (or `R T` in molar energy units).
    temperature : Quantity, optional
        Thermodynamic temperature in physical mode (mutually exclusive with `kT`).
    mass : float, sequence of float, or Quantity, optional
        Particle mass (scalar or per-axis length `dim`). Defaults to `1.0` in
        reduced mode; must be explicitly provided as a quantity in physical mode.
    integrator : str, default="baoab"
        One of `SUPPORTED_INTEGRATORS`: `"baoab"`, `"aboba"`, `"obabo"`, `"gjf"`,
        `"velocity_verlet"`, `"euler_maruyama"`, or `"leimkuhler_matthews"`.
    initial_velocities : array-like or Quantity, optional
        Optional starting velocities for inertial integrators. If `None`, drawn
        from the exact Maxwell–Boltzmann distribution at `kT`.
    save_every : int, default=1
        Save a frame every `save_every` steps.
    include_initial : bool, default=True
        Whether to include the initial frame at `t = 0`.
    save_velocities : bool, default=False
        Whether to store velocities (only for inertial integrators).
    save_energies : bool, default=False
        Whether to store potential (and kinetic for inertial) energies.
    wrap_output : bool, default=True
        Wrap periodic axes into their declared `[low, high)` intervals.
    seed : int, default=0
        Master deterministic RNG seed (each trajectory receives an independent
        deterministic stream derived from `(seed, trajectory_index)`).
    n_threads : int, default=1
        Maximum number of worker threads across independent trajectories.
    """
    if not isinstance(potential, Potential):
        raise TypeError(
            "potential must be an instance of landscapemt.benchlab.Potential"
        )
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}")

    if kT is not None and temperature is not None:
        raise ValueError("specify either 'kT' or 'temperature', not both")

    dim = potential.dim

    # Detect physical-quantity mode if any argument carries a PyUnitWizard unit.
    maybe_quantities = (
        initial_positions,
        dt,
        damping,
        kT,
        temperature,
        mass,
        initial_velocities,
    )
    physical_mode = any(
        item is not None and puw.is_quantity(item) for item in maybe_quantities
    )

    if physical_mode:
        pos_raw = _extract_physical(
            initial_positions, _PHYSICAL_UNITS["length"], "initial_positions"
        )
        dt_val = float(_extract_physical(dt, _PHYSICAL_UNITS["time"], "dt"))
        damping_raw = _extract_physical(damping, _PHYSICAL_UNITS["damping"], "damping")
        if mass is None:
            raise TypeError(
                "physical unit mode requires an explicit unit-bearing 'mass'"
            )
        mass_raw = _extract_physical(mass, _PHYSICAL_UNITS["mass"], "mass")
        if temperature is not None:
            temp_k = float(
                _extract_physical(
                    temperature, _PHYSICAL_UNITS["temperature"], "temperature"
                )
            )
            kt_val = _MOLAR_GAS_CONSTANT_KJ_PER_MOL_K * temp_k
        elif kT is not None:
            kt_val = float(_extract_physical(kT, _PHYSICAL_UNITS["energy"], "kT"))
        else:
            raise ValueError("physical unit mode requires 'temperature' or 'kT'")

        vel_raw = (
            None
            if initial_velocities is None
            else _extract_physical(
                initial_velocities, _PHYSICAL_UNITS["velocity"], "initial_velocities"
            )
        )
        unit_system = "physical"
        units_meta: dict[str, str] | None = dict(_PHYSICAL_UNITS)
    else:
        if temperature is not None:
            raise TypeError(
                "'temperature' requires a unit-bearing quantity (e.g. K); "
                "in reduced units pass dimensionless 'kT'"
            )
        if kT is None:
            if integrator.strip().lower() in (
                "velocity_verlet",
                "velocity-verlet",
                "verlet",
            ):
                kt_val = 0.0
            else:
                raise ValueError("reduced unit mode requires 'kT'")
        else:
            kt_val = float(kT)
        pos_raw = initial_positions
        dt_val = float(dt)
        damping_raw = damping
        mass_raw = 1.0 if mass is None else mass
        vel_raw = initial_velocities
        unit_system = "reduced"
        units_meta = None

    pos_arr = _normalize_initial_array(pos_raw, dim, "initial_positions")
    vel_arr = (
        None
        if vel_raw is None
        else _normalize_initial_array(vel_raw, dim, "initial_velocities")
    )
    mass_vec = _expand_per_axis(mass_raw, dim, "mass")
    damping_vec = _expand_per_axis(damping_raw, dim, "damping")

    positions, velocities, u_energy, k_energy, times = _rust.integrate_langevin(
        dim,
        list(potential.periods),
        potential.to_rust_terms(),
        integrator,
        dt_val,
        kt_val,
        mass_vec,
        damping_vec,
        int(n_steps),
        int(save_every),
        bool(include_initial),
        bool(save_velocities),
        bool(save_energies),
        bool(wrap_output),
        int(seed),
        int(n_threads),
        pos_arr,
        vel_arr,
    )

    if physical_mode:
        positions = puw.quantity(positions, _PHYSICAL_UNITS["length"])
        times = puw.quantity(times, _PHYSICAL_UNITS["time"])
        if velocities is not None:
            velocities = puw.quantity(velocities, _PHYSICAL_UNITS["velocity"])
        if u_energy is not None:
            u_energy = puw.quantity(u_energy, _PHYSICAL_UNITS["energy"])
        if k_energy is not None:
            k_energy = puw.quantity(k_energy, _PHYSICAL_UNITS["energy"])

    metadata: dict[str, Any] = {
        "integrator": integrator.strip().lower(),
        "dt": dt_val,
        "kT": kt_val,
        "mass": mass_vec,
        "damping": damping_vec,
        "n_steps": int(n_steps),
        "save_every": int(save_every),
        "include_initial": bool(include_initial),
        "wrap_output": bool(wrap_output),
        "seed": int(seed),
        "n_threads": int(n_threads),
        "unit_system": unit_system,
        "units": units_meta,
        "potential": potential.to_metadata(),
    }

    return SimulationResult(
        positions=positions,
        times=times,
        velocities=velocities,
        potential_energy=u_energy,
        kinetic_energy=k_energy,
        metadata=metadata,
    )
