"""Analytical and composable potential energy surfaces backed by Rust kernels."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import integrate

from .. import _rust

Period = tuple[float, float] | None


def _normalize_periods(
    dim: int,
    periods: Sequence[Period] | None,
) -> tuple[Period, ...]:
    if periods is None:
        return (None,) * dim
    if len(periods) != dim:
        raise ValueError(
            f"periods length ({len(periods)}) must match dimension ({dim})"
        )
    out: list[Period] = []
    for axis, p in enumerate(periods):
        if p is None:
            out.append(None)
        else:
            if len(p) != 2:
                raise ValueError(f"period on axis {axis} must be (low, high) or None")
            low, high = float(p[0]), float(p[1])
            if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
                raise ValueError(
                    f"invalid periodic bounds ({low}, {high}) on axis {axis}"
                )
            out.append((low, high))
    return tuple(out)


def _as_2d_positions(
    positions: np.ndarray | Sequence[float] | float, dim: int
) -> tuple[np.ndarray, bool]:
    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim == 0:
        if dim != 1:
            raise ValueError(
                f"scalar position only valid for dim == 1, got dim == {dim}"
            )
        return arr.reshape(1, 1), True
    if arr.ndim == 1:
        if dim == 1:
            return arr.reshape(-1, 1), False
        if arr.shape[0] != dim:
            raise ValueError(
                f"1D position length ({arr.shape[0]}) must match dim ({dim})"
            )
        return arr.reshape(1, dim), True
    if arr.ndim == 2:
        if arr.shape[1] != dim:
            raise ValueError(
                f"positions shape[1] ({arr.shape[1]}) must match dim ({dim})"
            )
        return np.ascontiguousarray(arr, dtype=np.float64), False
    raise ValueError(f"positions must be 0D, 1D, or 2D, got ndim={arr.ndim}")


class Potential(ABC):
    """Base class for analytical potentials evaluated in Rust."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Spatial dimensionality of the potential."""

    @property
    def periods(self) -> tuple[Period, ...]:
        """Per-axis periodic intervals `(low, high)` or `None`."""
        return (None,) * self.dim

    @abstractmethod
    def to_rust_terms(self) -> list[dict[str, Any]]:
        """Serialize this potential into native Rust term dictionaries."""

    @abstractmethod
    def to_metadata(self) -> dict[str, Any]:
        """Return a JSON-friendly metadata description of this potential."""

    def __add__(self, other: Potential) -> CompositePotential:
        if not isinstance(other, Potential):
            return NotImplemented
        if self.dim != other.dim:
            raise ValueError(
                f"cannot combine potentials of dimensions {self.dim} and {other.dim}"
            )
        merged_periods: list[Period] = []
        for axis, (p1, p2) in enumerate(zip(self.periods, other.periods)):
            if p1 is None:
                merged_periods.append(p2)
            elif p2 is None or p1 == p2:
                merged_periods.append(p1)
            else:
                raise ValueError(
                    f"incompatible periodic bounds on axis {axis}: {p1} vs {p2}"
                )
        return CompositePotential(
            dim=self.dim,
            periods=tuple(merged_periods),
            terms=self.to_rust_terms() + other.to_rust_terms(),
            components=[self.to_metadata(), other.to_metadata()],
        )

    def energy_and_gradient(
        self,
        positions: np.ndarray | Sequence[float] | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate potential energy `U(x)` and gradient `grad U(x)` in Rust."""
        pos2d, squeezed = _as_2d_positions(positions, self.dim)
        energies, grads = _rust.evaluate_potential(
            self.dim,
            list(self.periods),
            self.to_rust_terms(),
            pos2d,
        )
        if squeezed:
            return energies[0], grads[0]
        return energies, grads

    def energy(self, positions: np.ndarray | Sequence[float] | float) -> np.ndarray:
        """Evaluate potential energy `U(x)`."""
        energies, _ = self.energy_and_gradient(positions)
        return energies

    def gradient(self, positions: np.ndarray | Sequence[float] | float) -> np.ndarray:
        """Evaluate potential gradient `grad U(x)`."""
        _, grads = self.energy_and_gradient(positions)
        return grads

    def _default_1d_domain(
        self, domain: tuple[float, float] | None
    ) -> tuple[float, float]:
        if domain is not None:
            return (float(domain[0]), float(domain[1]))
        if self.periods[0] is not None:
            return self.periods[0]
        return (-np.inf, np.inf)

    def reference_boltzmann_density(
        self,
        points: np.ndarray | Sequence[float],
        kT: float,
        *,
        domain: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Exact normalized equilibrium density `p(x) = exp(-U(x)/kT) / Z` for 1D potentials."""
        if self.dim != 1:
            raise NotImplementedError(
                "exact 1D quadrature density is only implemented for dim == 1"
            )
        if kT <= 0.0 or not math.isfinite(kT):
            raise ValueError(f"kT must be finite and > 0, got {kT}")

        low, high = self._default_1d_domain(domain)
        pts = np.asarray(points, dtype=np.float64)
        u_pts = self.energy(pts)
        u_shift = float(np.min(u_pts))

        def unnorm(x: float) -> float:
            u = float(self.energy(x))
            return math.exp(-(u - u_shift) / kT)

        z_val, _ = integrate.quad(unnorm, low, high, limit=200)
        return np.exp(-(u_pts - u_shift) / kT) / z_val

    def reference_bin_densities(
        self,
        bin_edges: np.ndarray | Sequence[float],
        kT: float,
        *,
        domain: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Exact bin-averaged equilibrium densities `int_{e_i}^{e_{i+1}} p(x) dx / dx_i`."""
        if self.dim != 1:
            raise NotImplementedError(
                "exact 1D quadrature bin densities are only implemented for dim == 1"
            )
        if kT <= 0.0 or not math.isfinite(kT):
            raise ValueError(f"kT must be finite and > 0, got {kT}")

        edges = np.asarray(bin_edges, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0.0):
            raise ValueError("bin_edges must be strictly increasing 1D coordinates")

        low, high = self._default_1d_domain(domain)
        probe_low = float(edges[0]) if math.isinf(low) else low
        probe_high = float(edges[-1]) if math.isinf(high) else high
        u_shift = float(np.min(self.energy(np.linspace(probe_low, probe_high, 512))))

        def unnorm(x: float) -> float:
            u = float(self.energy(x))
            return math.exp(-(u - u_shift) / kT)

        z_total, _ = integrate.quad(unnorm, low, high, limit=200)
        densities = np.empty(edges.size - 1, dtype=np.float64)
        for i in range(edges.size - 1):
            mass, _ = integrate.quad(
                unnorm, float(edges[i]), float(edges[i + 1]), limit=100
            )
            densities[i] = (mass / z_total) / (edges[i + 1] - edges[i])
        return densities

    def reference_free_energy(
        self,
        points: np.ndarray | Sequence[float],
        kT: float,
        *,
        reference: str = "minimum",
    ) -> np.ndarray:
        """Exact relative free-energy profile `-kT ln p(x)` (equals `U(x) - U_ref`) in 1D."""
        if self.dim != 1:
            raise NotImplementedError(
                "reference_free_energy is currently implemented for dim == 1"
            )
        if kT <= 0.0 or not math.isfinite(kT):
            raise ValueError(f"kT must be finite and > 0, got {kT}")
        u_pts = np.asarray(self.energy(points), dtype=np.float64)
        if reference == "minimum":
            return u_pts - float(np.min(u_pts))
        if reference == "zero":
            return u_pts
        raise ValueError(
            f"unknown reference '{reference}'; expected 'minimum' or 'zero'"
        )

    def reference_basin_populations(
        self,
        basins: Mapping[str, tuple[float, float] | Callable[[np.ndarray], np.ndarray]],
        kT: float,
        *,
        domain: tuple[float, float] | None = None,
    ) -> dict[str, float]:
        """Exact equilibrium basin populations via adaptive quadrature for 1D potentials."""
        if self.dim != 1:
            raise NotImplementedError(
                "exact quadrature basin populations are currently implemented for dim == 1"
            )
        if kT <= 0.0 or not math.isfinite(kT):
            raise ValueError(f"kT must be finite and > 0, got {kT}")

        low, high = self._default_1d_domain(domain)
        # Estimate a stable energy shift on a probe grid inside a finite window.
        probe_low = -5.0 if math.isinf(low) else low
        probe_high = 5.0 if math.isinf(high) else high
        u_shift = float(np.min(self.energy(np.linspace(probe_low, probe_high, 512))))

        def unnorm(x: float) -> float:
            u = float(self.energy(x))
            return math.exp(-(u - u_shift) / kT)

        z_total, _ = integrate.quad(unnorm, low, high, limit=200)
        pops: dict[str, float] = {}
        for name, spec in basins.items():
            if isinstance(spec, tuple) and len(spec) == 2:
                b_low, b_high = float(spec[0]), float(spec[1])
                mass, _ = integrate.quad(unnorm, b_low, b_high, limit=200)
            else:
                raise TypeError(
                    f"1D basin '{name}' must be specified as a (low, high) interval tuple"
                )
            pops[name] = float(mass / z_total)
        return pops

    def reference_mfpt(
        self,
        start: float,
        target: float,
        *,
        kT: float,
        damping: float,
        mass: float = 1.0,
        domain: tuple[float, float] | None = None,
    ) -> float:
        """Exact 1D overdamped mean first-passage time (Pontryagin / Smoluchowski integral).

        Computes the exact mean time for an overdamped particle with diffusivity
        `D = kT / (mass * damping)` starting at `start` to first reach `target`,
        with a reflecting boundary at `-inf` (when `start < target`) or `+inf`
        (when `start > target`), or at the supplied finite `domain` endpoint.
        """
        if self.dim != 1:
            raise NotImplementedError(
                "exact Pontryagin MFPT is only implemented for dim == 1"
            )
        if self.periods[0] is not None:
            raise NotImplementedError(
                "reference_mfpt is only implemented for non-periodic 1D potentials"
            )
        if kT <= 0.0 or not math.isfinite(kT):
            raise ValueError(f"kT must be finite and > 0, got {kT}")
        if damping <= 0.0 or not math.isfinite(damping):
            raise ValueError(f"damping must be finite and > 0, got {damping}")
        if mass <= 0.0 or not math.isfinite(mass):
            raise ValueError(f"mass must be finite and > 0, got {mass}")

        a, b = float(start), float(target)
        if a == b:
            return 0.0

        diff = kT / (mass * damping)
        low_dom, high_dom = self._default_1d_domain(domain)
        probe_lo = min(a, b) - 2.0 if math.isinf(low_dom) else low_dom
        probe_hi = max(a, b) + 2.0 if math.isinf(high_dom) else high_dom
        u_shift = float(np.min(self.energy(np.linspace(probe_lo, probe_hi, 512))))

        def boltz(z: float) -> float:
            return math.exp(-(float(self.energy(z)) - u_shift) / kT)

        if a < b:
            # Reflecting boundary at low_dom (default -inf), absorbing at b.
            def outer(y: float) -> float:
                inner, _ = integrate.quad(boltz, low_dom, y, limit=150)
                return math.exp((float(self.energy(y)) - u_shift) / kT) * inner

            integral, _ = integrate.quad(outer, a, b, limit=150)
        else:
            # Reflecting boundary at high_dom (default +inf), absorbing at b.
            def outer(y: float) -> float:
                inner, _ = integrate.quad(boltz, y, high_dom, limit=150)
                return math.exp((float(self.energy(y)) - u_shift) / kT) * inner

            integral, _ = integrate.quad(outer, b, a, limit=150)

        return float(integral / diff)


class CompositePotential(Potential):
    """Additive combination of native Rust potential terms."""

    def __init__(
        self,
        dim: int,
        periods: Sequence[Period] | None,
        terms: Sequence[dict[str, Any]],
        components: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        self._dim = int(dim)
        self._periods = _normalize_periods(self._dim, periods)
        self._terms = [dict(t) for t in terms]
        self._components = list(components) if components is not None else self._terms

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [dict(t) for t in self._terms]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "CompositePotential",
            "dim": self._dim,
            "periods": list(self._periods),
            "components": list(self._components),
        }


class FreeParticle(Potential):
    """Zero-potential free particle in `dim` dimensions (`U(x) = 0, grad U(x) = 0`).

    Provides exact analytical reference curves for inertial and overdamped
    mean-squared displacement (MSD) and velocity autocorrelation under Langevin
    dynamics.
    """

    def __init__(
        self,
        dim: int = 1,
        *,
        periods: Sequence[Period] | None = None,
    ) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"FreeParticle dim must be an integer >= 1, got {dim}")
        self._dim = int(dim)
        self._periods = _normalize_periods(self._dim, periods)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [{"kind": "zero"}]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "FreeParticle",
            "dim": self._dim,
            "periods": list(self._periods),
        }

    def reference_velocity_autocorrelation(
        self,
        times: np.ndarray | Sequence[float],
        *,
        kT: float,
        damping: float,
        mass: float = 1.0,
    ) -> np.ndarray:
        """Exact inertial velocity autocorrelation per axis: `(kT / m) * exp(-gamma * t)`."""
        t = np.asarray(times, dtype=np.float64)
        if kT < 0.0 or damping < 0.0 or mass <= 0.0:
            raise ValueError("kT >= 0, damping >= 0, and mass > 0 are required")
        return (kT / mass) * np.exp(-damping * t)

    def reference_msd(
        self,
        times: np.ndarray | Sequence[float],
        *,
        kT: float,
        damping: float,
        mass: float = 1.0,
        regime: str = "inertial",
        per_axis: bool = False,
    ) -> np.ndarray:
        """Exact analytical mean-squared displacement for Langevin diffusion.

        - `regime="inertial"`: `2 * d_eff * D * [t - (1 - exp(-gamma * t)) / gamma]`
          (ballistic `~ t^2` at short times, diffusive `~ 2 * d_eff * D * t` at long times).
        - `regime="overdamped"`: `2 * d_eff * D * t` for all `t >= 0`.
        where `D = kT / (m * gamma)` and `d_eff = 1` if `per_axis` else `self.dim`.
        """
        t = np.asarray(times, dtype=np.float64)
        if kT < 0.0 or mass <= 0.0:
            raise ValueError("kT >= 0 and mass > 0 are required")
        d_eff = 1.0 if per_axis else float(self._dim)
        reg = regime.strip().lower()
        if reg == "inertial":
            if damping == 0.0:
                return d_eff * (kT / mass) * (t * t)
            if damping < 0.0:
                raise ValueError("damping must be >= 0")
            diff = kT / (mass * damping)
            return 2.0 * d_eff * diff * (t - (1.0 - np.exp(-damping * t)) / damping)
        if reg == "overdamped":
            if damping <= 0.0:
                raise ValueError("overdamped regime requires damping > 0")
            diff = kT / (mass * damping)
            return 2.0 * d_eff * diff * t
        raise ValueError(
            f"unknown regime '{regime}'; expected 'inertial' or 'overdamped'"
        )


class Harmonic(Potential):
    """D-dimensional harmonic well or umbrella restraint `0.5 * sum_i k_i * (x_i - x0_i)^2`."""

    def __init__(
        self,
        centers: Sequence[float] | float,
        stiffness: Sequence[float] | float,
        *,
        periods: Sequence[Period] | None = None,
    ) -> None:
        c_arr = np.atleast_1d(np.asarray(centers, dtype=np.float64))
        k_arr = np.atleast_1d(np.asarray(stiffness, dtype=np.float64))
        if c_arr.ndim != 1 or k_arr.ndim != 1:
            raise ValueError("centers and stiffness must be 1D sequences or scalars")
        if c_arr.size != k_arr.size:
            if k_arr.size == 1:
                k_arr = np.full(c_arr.size, float(k_arr[0]), dtype=np.float64)
            elif c_arr.size == 1:
                c_arr = np.full(k_arr.size, float(c_arr[0]), dtype=np.float64)
            else:
                raise ValueError(
                    f"centers length ({c_arr.size}) and stiffness length ({k_arr.size}) do not match"
                )
        self.centers = tuple(float(v) for v in c_arr)
        self.stiffness = tuple(float(v) for v in k_arr)
        self._dim = len(self.centers)
        self._periods = _normalize_periods(self._dim, periods)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "harmonic",
                "centers": list(self.centers),
                "stiffness": list(self.stiffness),
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "Harmonic",
            "dim": self._dim,
            "centers": list(self.centers),
            "stiffness": list(self.stiffness),
            "periods": list(self._periods),
        }

    def reference_position_autocorrelation(
        self,
        times: np.ndarray | Sequence[float],
        *,
        kT: float,
        damping: float,
        mass: float = 1.0,
        axis: int = 0,
        regime: str = "inertial",
    ) -> np.ndarray:
        """Exact analytical position autocorrelation `C_x(t) = <(x(0)-x0)(x(t)-x0)>`."""
        if not (0 <= axis < self._dim):
            raise ValueError(f"axis must be in [0, {self._dim}), got {axis}")
        k = self.stiffness[axis]
        if k <= 0.0:
            raise ValueError(
                "reference_position_autocorrelation requires stiffness > 0"
            )
        if kT < 0.0 or mass <= 0.0:
            raise ValueError("kT >= 0 and mass > 0 are required")

        t = np.asarray(times, dtype=np.float64)
        var_eq = kT / k
        reg = regime.strip().lower()
        if reg == "overdamped":
            if damping <= 0.0:
                raise ValueError("overdamped regime requires damping > 0")
            return var_eq * np.exp(-(k / (mass * damping)) * t)

        if reg != "inertial":
            raise ValueError(
                f"unknown regime '{regime}'; expected 'inertial' or 'overdamped'"
            )
        if damping < 0.0:
            raise ValueError("damping must be >= 0")

        omega0_sq = k / mass
        half_g = 0.5 * damping
        disc = omega0_sq - half_g * half_g
        env = var_eq * np.exp(-half_g * t)
        if disc > 1e-12:
            omega_d = math.sqrt(disc)
            return env * (
                np.cos(omega_d * t) + (half_g / omega_d) * np.sin(omega_d * t)
            )
        if abs(disc) <= 1e-12:
            return env * (1.0 + half_g * t)
        eta = math.sqrt(-disc)
        return env * (np.cosh(eta * t) + (half_g / eta) * np.sinh(eta * t))


class DoubleWell1D(Potential):
    """1D double well `U(x) = barrier * (((x - center)/x0)^2 - 1)^2 + asymmetry * (x - center)/x0`."""

    def __init__(
        self,
        barrier: float = 4.0,
        x0: float = 1.0,
        asymmetry: float = 0.0,
        center: float = 0.0,
    ) -> None:
        if x0 <= 0.0 or not math.isfinite(x0):
            raise ValueError(f"x0 must be finite and > 0, got {x0}")
        self.barrier = float(barrier)
        self.x0 = float(x0)
        self.asymmetry = float(asymmetry)
        self.center = float(center)

    @property
    def dim(self) -> int:
        return 1

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "double_well_1d",
                "barrier": self.barrier,
                "x0": self.x0,
                "asymmetry": self.asymmetry,
                "center": self.center,
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "DoubleWell1D",
            "barrier": self.barrier,
            "x0": self.x0,
            "asymmetry": self.asymmetry,
            "center": self.center,
        }


class Polynomial1D(Potential):
    """1D polynomial potential `U(x) = sum_p coeffs[p] * (x - center)^p`."""

    def __init__(self, coeffs: Sequence[float], center: float = 0.0) -> None:
        self.coeffs = tuple(float(c) for c in coeffs)
        self.center = float(center)

    @property
    def dim(self) -> int:
        return 1

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "polynomial_1d",
                "coeffs": list(self.coeffs),
                "center": self.center,
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "Polynomial1D",
            "coeffs": list(self.coeffs),
            "center": self.center,
        }


class PeriodicCosine1D(Potential):
    """1D periodic torsion-like cosine series `sum_k A_k * (1 - cos(n_k * x - phi_k))`."""

    def __init__(
        self,
        amplitudes: Sequence[float],
        multiplicities: Sequence[float],
        phases: Sequence[float] | None = None,
        *,
        period: tuple[float, float] = (-math.pi, math.pi),
    ) -> None:
        self.amplitudes = tuple(float(v) for v in amplitudes)
        self.multiplicities = tuple(float(v) for v in multiplicities)
        if phases is None:
            self.phases = (0.0,) * len(self.amplitudes)
        else:
            self.phases = tuple(float(v) for v in phases)
        if not (len(self.amplitudes) == len(self.multiplicities) == len(self.phases)):
            raise ValueError(
                "amplitudes, multiplicities, and phases must have equal length"
            )
        self._periods = _normalize_periods(1, [period])

    @property
    def dim(self) -> int:
        return 1

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "periodic_cosine_1d",
                "amplitudes": list(self.amplitudes),
                "multiplicities": list(self.multiplicities),
                "phases": list(self.phases),
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "PeriodicCosine1D",
            "amplitudes": list(self.amplitudes),
            "multiplicities": list(self.multiplicities),
            "phases": list(self.phases),
            "periods": list(self._periods),
        }


class MullerBrown2D(Potential):
    """Classic 2D Müller–Brown potential with optional overall energy scaling."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)

    @property
    def dim(self) -> int:
        return 2

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [{"kind": "muller_brown_2d", "scale": self.scale}]

    def to_metadata(self) -> dict[str, Any]:
        return {"type": "MullerBrown2D", "scale": self.scale}


class HierarchicalFunnel2D(Potential):
    """2D hierarchical funnel-like potential from Prada-Gracia et al. (PLoS Comput Biol 2009).

    `V(x, y) = 0.5*(x^2 + y^2) - (a0 + a1*sin(b1*x) + a2*sin(b2*x) + a3*sin(b3*y)) * exp(-0.5*(x^2 + y^2)^2)`.

    Reference
    ---------
    Prada-Gracia D, Gómez-Gardeñes J, Echenique P, Falo F (2009)
    "Exploring the Free Energy Landscape: From Dynamics to Networks and Back",
    PLoS Comput Biol 5(6): e1000415. doi:10.1371/journal.pcbi.1000415
    """

    def __init__(
        self,
        a0: float = 4.0,
        a1: float = 1.6,
        a2: float = 0.8,
        a3: float = 1.2,
        b1: float = 6.0,
        b2: float = 15.0,
        b3: float = 6.0,
    ) -> None:
        self.a0 = float(a0)
        self.a1 = float(a1)
        self.a2 = float(a2)
        self.a3 = float(a3)
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.b3 = float(b3)

    @property
    def dim(self) -> int:
        return 2

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "hierarchical_funnel_2d",
                "a0": self.a0,
                "a1": self.a1,
                "a2": self.a2,
                "a3": self.a3,
                "b1": self.b1,
                "b2": self.b2,
                "b3": self.b3,
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "HierarchicalFunnel2D",
            "a0": self.a0,
            "a1": self.a1,
            "a2": self.a2,
            "a3": self.a3,
            "b1": self.b1,
            "b2": self.b2,
            "b3": self.b3,
        }


class DoubleWell2D(Potential):
    """2D double well with optional linear coupling and rotation angle (in radians)."""

    def __init__(
        self,
        barrier_x: float = 4.0,
        x0: float = 1.0,
        asymmetry_x: float = 0.0,
        k_y: float = 10.0,
        coupling: float = 0.0,
        rotation: float = 0.0,
    ) -> None:
        if x0 <= 0.0 or not math.isfinite(x0):
            raise ValueError(f"x0 must be finite and > 0, got {x0}")
        self.barrier_x = float(barrier_x)
        self.x0 = float(x0)
        self.asymmetry_x = float(asymmetry_x)
        self.k_y = float(k_y)
        self.coupling = float(coupling)
        self.rotation = float(rotation)

    @property
    def dim(self) -> int:
        return 2

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "double_well_2d",
                "barrier_x": self.barrier_x,
                "x0": self.x0,
                "asymmetry_x": self.asymmetry_x,
                "k_y": self.k_y,
                "coupling": self.coupling,
                "rotation": self.rotation,
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "DoubleWell2D",
            "barrier_x": self.barrier_x,
            "x0": self.x0,
            "asymmetry_x": self.asymmetry_x,
            "k_y": self.k_y,
            "coupling": self.coupling,
            "rotation": self.rotation,
        }


class GaussianMix(Potential):
    """N-dimensional sum of axis-aligned Gaussians with optional axis periodicity."""

    def __init__(
        self,
        weights: Sequence[float],
        centers: np.ndarray | Sequence[Sequence[float]],
        widths: np.ndarray | Sequence[Sequence[float]],
        *,
        periods: Sequence[Period] | None = None,
    ) -> None:
        w_arr = np.asarray(weights, dtype=np.float64)
        c_arr = np.asarray(centers, dtype=np.float64)
        s_arr = np.asarray(widths, dtype=np.float64)
        if w_arr.ndim != 1:
            raise ValueError("weights must be 1D")
        if c_arr.ndim == 1:
            c_arr = c_arr.reshape(w_arr.size, 1)
        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(w_arr.size, 1)
        if c_arr.ndim != 2 or s_arr.ndim != 2:
            raise ValueError("centers and widths must have shape (n_gaussians, dim)")
        if c_arr.shape != s_arr.shape or c_arr.shape[0] != w_arr.size:
            raise ValueError("weights, centers, and widths shapes are inconsistent")
        if np.any(s_arr <= 0.0):
            raise ValueError("widths must be strictly positive")

        self._dim = int(c_arr.shape[1])
        self._periods = _normalize_periods(self._dim, periods)
        self.weights = tuple(float(v) for v in w_arr)
        self.centers = c_arr.copy()
        self.widths = s_arr.copy()

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "gaussian_mix",
                "weights": list(self.weights),
                "centers": self.centers.ravel().tolist(),
                "widths": self.widths.ravel().tolist(),
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "GaussianMix",
            "dim": self._dim,
            "weights": list(self.weights),
            "centers": self.centers.tolist(),
            "widths": self.widths.tolist(),
            "periods": list(self._periods),
        }


class CustomPotential(Potential):
    """User-defined analytical formula compiled to Rust bytecode with reverse-mode AD.

    Supports `+`, `-`, `*`, `/`, `^` / `**`, parentheses, named coordinate variables,
    named scalar parameters, built-in constants (`pi`, `e`), and functions
    `sin`, `cos`, `tan`, `exp`, `ln`/`log`, `sqrt`, `abs`, `sinh`, `cosh`,
    `tanh`, `atan`, `sq`, `pow(a, b)`, and `min_image(dx, L)`.
    """

    def __init__(
        self,
        expression: str,
        variables: Sequence[str] = ("x",),
        parameters: Mapping[str, float] | None = None,
        *,
        periods: Sequence[Period] | None = None,
    ) -> None:
        if isinstance(variables, str):
            variables = (variables,)
        self.expression = str(expression)
        self.variables = tuple(str(v) for v in variables)
        self.parameters = (
            {str(k): float(v) for k, v in parameters.items()}
            if parameters is not None
            else {}
        )
        self._dim = len(self.variables)
        if self._dim == 0:
            raise ValueError(
                "CustomPotential requires at least one coordinate variable"
            )
        self._periods = _normalize_periods(self._dim, periods)

        # Validate syntax, identifiers, and parameter values eagerly in Rust.
        _rust.evaluate_potential(
            self._dim,
            list(self._periods),
            self.to_rust_terms(),
            np.empty((0, self._dim), dtype=np.float64),
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "custom_expression",
                "expression": self.expression,
                "variables": list(self.variables),
                "parameters": dict(self.parameters),
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "CustomPotential",
            "dim": self._dim,
            "expression": self.expression,
            "variables": list(self.variables),
            "parameters": dict(self.parameters),
            "periods": list(self._periods),
        }


def _validate_uniform_grid(
    grid: np.ndarray,
    *,
    periodic: bool,
    period: tuple[float, float] | None,
    axis_name: str,
) -> tuple[float, float, bool]:
    """Validate a 1D uniform grid and return `(low, high, drop_last_endpoint)`."""
    if grid.ndim != 1 or grid.size < 3:
        raise ValueError(f"{axis_name} must be a 1D array with at least 3 points")
    if not np.all(np.isfinite(grid)):
        raise ValueError(f"{axis_name} values must be finite")
    diffs = np.diff(grid)
    if np.any(diffs <= 0.0):
        raise ValueError(f"{axis_name} must be strictly increasing")
    h = float(diffs[0])
    if not np.allclose(diffs, h, rtol=1e-5, atol=1e-10):
        raise ValueError(f"{axis_name} must be uniformly spaced")

    if not periodic:
        if period is not None:
            raise ValueError(f"period cannot be set when {axis_name} is non-periodic")
        return float(grid[0]), float(grid[-1]), False

    if period is not None:
        low, high = float(period[0]), float(period[1])
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            raise ValueError(f"invalid period ({low}, {high}) for {axis_name}")
        if not math.isclose(float(grid[0]), low, rel_tol=1e-5, abs_tol=1e-10):
            raise ValueError(
                f"{axis_name}[0] ({grid[0]}) must match period low ({low})"
            )
        if math.isclose(float(grid[-1]), high, rel_tol=1e-5, abs_tol=1e-10):
            if grid.size < 4:
                raise ValueError(
                    f"periodic {axis_name} with duplicate endpoint needs at least 4 points"
                )
            return low, high, True
        if math.isclose(float(grid[-1]) + h, high, rel_tol=1e-5, abs_tol=1e-10):
            return low, high, False
        raise ValueError(
            f"{axis_name} endpoints ({grid[0]}, {grid[-1]}) do not match period ({low}, {high})"
        )

    # Without explicit `period`, treat grid as endpoint=False periodic nodes [low, low + N*h).
    return float(grid[0]), float(grid[0]) + grid.size * h, False


class Tabulated1D(Potential):
    """1D uniform-grid C^2 cubic spline potential evaluated natively in Rust."""

    def __init__(
        self,
        grid: Sequence[float] | np.ndarray,
        values: Sequence[float] | np.ndarray,
        *,
        periodic: bool = False,
        period: tuple[float, float] | None = None,
        out_of_bounds: str = "linear",
    ) -> None:
        g_arr = np.asarray(grid, dtype=np.float64)
        v_arr = np.asarray(values, dtype=np.float64)
        if v_arr.ndim != 1 or v_arr.size != g_arr.size:
            raise ValueError("values must be a 1D array matching grid length")

        low, high, drop_last = _validate_uniform_grid(
            g_arr, periodic=periodic, period=period, axis_name="grid"
        )
        if drop_last:
            if not math.isclose(
                float(v_arr[0]), float(v_arr[-1]), rel_tol=1e-4, abs_tol=1e-6
            ):
                raise ValueError(
                    "periodic Tabulated1D with duplicate endpoint requires values[0] == values[-1]"
                )
            v_arr = v_arr[:-1]

        self.x_min = low
        self.x_max = high
        self.values = v_arr.copy()
        self.periodic = bool(periodic)
        self.out_of_bounds = str(out_of_bounds)
        self._periods: tuple[Period, ...] = ((low, high),) if self.periodic else (None,)

        # Validate spline construction eagerly in Rust.
        _rust.evaluate_potential(
            1,
            list(self._periods),
            self.to_rust_terms(),
            np.empty((0, 1), dtype=np.float64),
        )

    @classmethod
    def from_callable(
        cls,
        fn: Callable[[np.ndarray], np.ndarray],
        bounds: tuple[float, float],
        n_points: int,
        *,
        periodic: bool = False,
        out_of_bounds: str = "linear",
    ) -> Tabulated1D:
        """Sample a Python callable on a uniform 1D grid into a Rust cubic spline."""
        low, high = float(bounds[0]), float(bounds[1])
        grid = np.linspace(low, high, int(n_points), endpoint=not periodic)
        values = np.asarray(fn(grid), dtype=np.float64)
        return cls(
            grid,
            values,
            periodic=periodic,
            period=(low, high) if periodic else None,
            out_of_bounds=out_of_bounds,
        )

    @property
    def dim(self) -> int:
        return 1

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "tabulated_1d",
                "x_min": self.x_min,
                "x_max": self.x_max,
                "values": self.values.tolist(),
                "periodic": self.periodic,
                "out_of_bounds": self.out_of_bounds,
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "Tabulated1D",
            "x_min": self.x_min,
            "x_max": self.x_max,
            "n_points": int(self.values.size),
            "periodic": self.periodic,
            "out_of_bounds": self.out_of_bounds,
            "periods": list(self._periods),
        }


class Tabulated2D(Potential):
    """2D uniform-grid C^2 bicubic spline potential evaluated natively in Rust."""

    def __init__(
        self,
        x_grid: Sequence[float] | np.ndarray,
        y_grid: Sequence[float] | np.ndarray,
        values: np.ndarray | Sequence[Sequence[float]],
        *,
        periodic: tuple[bool, bool] | bool = (False, False),
        periods: Sequence[Period] | None = None,
        out_of_bounds: str = "linear",
    ) -> None:
        gx = np.asarray(x_grid, dtype=np.float64)
        gy = np.asarray(y_grid, dtype=np.float64)
        v_arr = np.asarray(values, dtype=np.float64)
        if v_arr.ndim != 2 or v_arr.shape != (gx.size, gy.size):
            raise ValueError(
                f"values must have shape ({gx.size}, {gy.size}), got {v_arr.shape}"
            )

        if isinstance(periodic, bool):
            px, py = periodic, periodic
        elif len(periodic) == 2:
            px, py = bool(periodic[0]), bool(periodic[1])
        else:
            raise ValueError("periodic must be a bool or (periodic_x, periodic_y)")

        if periods is None:
            per_x, per_y = None, None
        elif len(periods) == 2:
            per_x, per_y = periods[0], periods[1]
        else:
            raise ValueError("periods must have length 2 for Tabulated2D")

        x_min, x_max, drop_x = _validate_uniform_grid(
            gx, periodic=px, period=per_x, axis_name="x_grid"
        )
        y_min, y_max, drop_y = _validate_uniform_grid(
            gy, periodic=py, period=per_y, axis_name="y_grid"
        )

        if drop_x:
            if not np.allclose(v_arr[0, :], v_arr[-1, :], rtol=1e-4, atol=1e-6):
                raise ValueError(
                    "periodic x_grid with duplicate endpoint requires values[0, :] == values[-1, :]"
                )
            v_arr = v_arr[:-1, :]
        if drop_y:
            if not np.allclose(v_arr[:, 0], v_arr[:, -1], rtol=1e-4, atol=1e-6):
                raise ValueError(
                    "periodic y_grid with duplicate endpoint requires values[:, 0] == values[:, -1]"
                )
            v_arr = v_arr[:, :-1]

        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.values = np.ascontiguousarray(v_arr, dtype=np.float64)
        self.periodic = (px, py)
        self.out_of_bounds = str(out_of_bounds)
        self._periods: tuple[Period, ...] = (
            (x_min, x_max) if px else None,
            (y_min, y_max) if py else None,
        )

        # Validate spline construction eagerly in Rust.
        _rust.evaluate_potential(
            2,
            list(self._periods),
            self.to_rust_terms(),
            np.empty((0, 2), dtype=np.float64),
        )

    @classmethod
    def from_callable(
        cls,
        fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        shape: tuple[int, int],
        *,
        periodic: tuple[bool, bool] | bool = (False, False),
        out_of_bounds: str = "linear",
    ) -> Tabulated2D:
        """Sample a Python callable `fn(X, Y)` on a uniform 2D grid into a Rust bicubic spline."""
        if isinstance(periodic, bool):
            px, py = periodic, periodic
        elif len(periodic) == 2:
            px, py = bool(periodic[0]), bool(periodic[1])
        else:
            raise ValueError("periodic must be a bool or (periodic_x, periodic_y)")

        nx, ny = int(shape[0]), int(shape[1])
        gx = np.linspace(float(x_bounds[0]), float(x_bounds[1]), nx, endpoint=not px)
        gy = np.linspace(float(y_bounds[0]), float(y_bounds[1]), ny, endpoint=not py)
        xx, yy = np.meshgrid(gx, gy, indexing="ij")
        values = np.asarray(fn(xx, yy), dtype=np.float64)
        periods: tuple[Period, Period] = (
            (float(x_bounds[0]), float(x_bounds[1])) if px else None,
            (float(y_bounds[0]), float(y_bounds[1])) if py else None,
        )
        return cls(
            gx,
            gy,
            values,
            periodic=(px, py),
            periods=periods,
            out_of_bounds=out_of_bounds,
        )

    @property
    def dim(self) -> int:
        return 2

    @property
    def periods(self) -> tuple[Period, ...]:
        return self._periods

    def to_rust_terms(self) -> list[dict[str, Any]]:
        nx, ny = self.values.shape
        return [
            {
                "kind": "tabulated_2d",
                "x_min": self.x_min,
                "x_max": self.x_max,
                "y_min": self.y_min,
                "y_max": self.y_max,
                "nx": int(nx),
                "ny": int(ny),
                "values": self.values.ravel().tolist(),
                "periodic_x": self.periodic[0],
                "periodic_y": self.periodic[1],
                "out_of_bounds": self.out_of_bounds,
            }
        ]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "Tabulated2D",
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "shape": list(self.values.shape),
            "periodic": list(self.periodic),
            "out_of_bounds": self.out_of_bounds,
            "periods": list(self._periods),
        }
