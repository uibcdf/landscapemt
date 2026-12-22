"""Time-series diagnostics for synthetic and molecular trajectories."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._private.smonitor import ArgumentError, UnitContractError

_MOLAR_GAS_CONSTANT_KJ_PER_MOL_K = 8.31446261815324e-3


def _normalize_traj_array(
    data: Any, *, name: str, target_unit: str | None = None
) -> tuple[np.ndarray, bool, str | None]:
    """Normalize input into a 3D float64 array `(n_traj, n_frames, dim)`."""
    if puw.is_quantity(data):
        unit = target_unit if target_unit is not None else str(puw.get_unit(data))
        arr = np.asarray(puw.get_value(data, to_unit=unit), dtype=np.float64)
        physical = True
    else:
        arr = np.asarray(data, dtype=np.float64)
        unit = None
        physical = False

    if arr.ndim == 1:
        arr3 = arr.reshape(1, -1, 1)
    elif arr.ndim == 2:
        arr3 = arr.reshape(1, arr.shape[0], arr.shape[1])
    elif arr.ndim == 3:
        arr3 = arr
    else:
        raise ArgumentError(
            code="LMT-E001",
            extra={
                "argument": name,
                "requirement": f"1D, 2D, or 3D array, got ndim={arr.ndim}",
            },
        )

    if arr3.shape[0] == 0 or arr3.shape[1] == 0 or arr3.shape[2] == 0:
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": name, "requirement": "non-empty trajectory array"},
        )
    if not np.all(np.isfinite(arr3)):
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": name, "requirement": "all entries must be finite"},
        )
    return arr3, physical, unit


def _fft_raw_autocorr_1d(x: np.ndarray, n_lags: int) -> np.ndarray:
    """Exact unnormalized sum `sum_{t=0}^{N-1-tau} x[t] * x[t + tau]` via FFT."""
    n = x.shape[0]
    m = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=m)
    ac = np.fft.irfft(fx * np.conjugate(fx), n=m)[:n_lags]
    return ac


@signal(tags=["diagnostics"])
@arg_digest()
def autocorrelation(
    series: Any,
    *,
    max_lag: int | None = None,
    subtract_mean: bool = False,
    normalize: bool = False,
    per_axis: bool = False,
    skip_digestion: bool = False,
) -> Any:
    """Compute time-origin averaged autocorrelation `C(tau) = <y(t) y(t + tau)>`.

    Uses exact `O(N log N)` FFT correlation averaged across trajectories and time
    origins. Accepts shape `(n_frames,)`, `(n_frames, dim)`, or `(n_traj, n_frames, dim)`.
    When `per_axis=False` (default), returns the mean across axes (shape `(n_lags,)`).
    When `per_axis=True`, returns shape `(n_lags, dim)`.
    """
    arr, physical, unit = _normalize_traj_array(series, name="series")
    n_traj, n_frames, dim = arr.shape

    n_lags = n_frames if max_lag is None else min(max_lag + 1, n_frames)
    if n_lags < 1:
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "max_lag", "requirement": "an integer >= 0"},
        )

    work = arr - np.mean(arr, axis=(0, 1), keepdims=True) if subtract_mean else arr
    counts = np.arange(n_frames, n_frames - n_lags, -1, dtype=np.float64)

    acc = np.zeros((n_lags, dim), dtype=np.float64)
    for tr in range(n_traj):
        for d in range(dim):
            acc[:, d] += _fft_raw_autocorr_1d(work[tr, :, d], n_lags)
    acf = acc / (n_traj * counts[:, None])

    if not per_axis:
        acf_out = np.mean(acf, axis=1)
        if normalize:
            c0 = float(acf_out[0])
            if c0 == 0.0:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={
                        "argument": "series",
                        "requirement": "non-zero variance for normalize=True",
                    },
                )
            return acf_out / c0
        if physical and unit is not None:
            return puw.quantity(acf_out, f"({unit})**2")
        return acf_out

    if normalize:
        c0 = acf[0]
        if np.any(c0 == 0.0):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "series",
                    "requirement": "non-zero variance per axis for normalize=True",
                },
            )
        return acf / c0[None, :]
    if physical and unit is not None:
        return puw.quantity(acf, f"({unit})**2")
    return acf


@signal(tags=["diagnostics"])
@arg_digest()
def mean_squared_displacement(
    positions: Any,
    *,
    max_lag: int | None = None,
    per_axis: bool = False,
    skip_digestion: bool = False,
) -> Any:
    """Compute exact `O(N log N)` time-origin averaged mean-squared displacement.

    For unwrapped coordinates `x`, computes `<||x(t + tau) - x(t)||^2>` (or per-axis
    `<(x_d(t + tau) - x_d(t))^2>` when `per_axis=True`) averaged across trajectories
    and time origins.
    """
    target_unit = None
    if puw.is_quantity(positions):
        if puw.check(positions, dimensionality={"[L]": 1}):
            target_unit = "nm"
        elif puw.check(positions, unit="radians"):
            target_unit = "radians"
    arr, physical, unit = _normalize_traj_array(
        positions, name="positions", target_unit=target_unit
    )
    n_traj, n_frames, dim = arr.shape

    n_lags = n_frames if max_lag is None else min(max_lag + 1, n_frames)
    counts = np.arange(n_frames, n_frames - n_lags, -1, dtype=np.float64)

    msd_axes = np.zeros((n_lags, dim), dtype=np.float64)
    for tr in range(n_traj):
        for d in range(dim):
            x = arr[tr, :, d]
            s2 = _fft_raw_autocorr_1d(x, n_lags)
            sq = x * x
            q = 2.0 * float(np.sum(sq))
            s1 = np.zeros(n_lags, dtype=np.float64)
            for lag in range(1, n_lags):
                q -= sq[lag - 1] + sq[n_frames - lag]
                s1[lag] = q
            diff = np.maximum(0.0, s1 - 2.0 * s2)
            diff[0] = 0.0
            msd_axes[:, d] += diff

    msd_axes /= n_traj * counts[:, None]
    out = msd_axes if per_axis else np.sum(msd_axes, axis=1)

    if physical and unit is not None:
        return puw.quantity(out, f"({unit})**2")
    return out


@signal(tags=["diagnostics"])
@arg_digest()
def kinetic_temperature(
    velocities: Any,
    mass: Any = 1.0,
    *,
    per_axis: bool = False,
    skip_digestion: bool = False,
) -> Any:
    """Compute equipartition kinetic temperature from velocity trajectories.

    - **Reduced mode** (plain arrays/floats): returns `m * <v^2>` (the effective
      thermal energy `k_B T_kin`, averaged across axes unless `per_axis=True`).
    - **Physical mode** (`PyUnitWizard` quantities): explicitly converts velocities to
      `nm/ps` and mass to `dalton` and returns temperature in `K` (`m * <v^2> / R`).
    """
    vel_is_q = puw.is_quantity(velocities)
    mass_is_q = puw.is_quantity(mass)
    if vel_is_q != mass_is_q:
        raise UnitContractError(
            code="LMT-E002",
            extra={
                "argument": "velocities/mass",
                "reason": "velocities and mass must both be physical quantities or both reduced floats",
            },
        )

    if vel_is_q:
        arr, _, _ = _normalize_traj_array(
            velocities, name="velocities", target_unit="nm/ps"
        )
        m_raw = np.asarray(puw.get_value(mass, to_unit="dalton"), dtype=np.float64)
    else:
        arr, _, _ = _normalize_traj_array(velocities, name="velocities")
        m_raw = np.asarray(mass, dtype=np.float64)

    dim = arr.shape[2]
    if m_raw.ndim == 0:
        m_vec = np.full(dim, float(m_raw), dtype=np.float64)
    elif m_raw.ndim == 1 and m_raw.size == dim:
        m_vec = m_raw
    else:
        raise ArgumentError(
            code="LMT-E001",
            extra={
                "argument": "mass",
                "requirement": f"scalar or length-{dim} sequence",
            },
        )
    if np.any(~np.isfinite(m_vec)) or np.any(m_vec <= 0.0):
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "mass", "requirement": "finite positive mass values"},
        )

    # <m_d * v_d^2> equals k_B T (reduced) or R T in kJ/mol (MD units).
    mean_mv2 = m_vec * np.mean(arr * arr, axis=(0, 1))
    val = mean_mv2 if per_axis else float(np.mean(mean_mv2))

    if vel_is_q:
        return puw.quantity(val / _MOLAR_GAS_CONSTANT_KJ_PER_MOL_K, "K")
    return val


@signal(tags=["diagnostics"])
@arg_digest()
def estimate_natural_period(
    stiffness: Any,
    mass: Any = 1.0,
    *,
    skip_digestion: bool = False,
) -> Any:
    """Compute natural harmonic oscillation period `T_0 = 2 * pi * sqrt(m / k)`.

    Useful for selecting a conservative integration step `dt << T_0` (typically
    `dt <= T_0 / 20`). Supports reduced floats or explicit `PyUnitWizard` quantities
    (`k` in `kJ/(mol*nm**2)`, `m` in `dalton` -> `T_0` in `ps`).
    """
    k_is_q = puw.is_quantity(stiffness)
    m_is_q = puw.is_quantity(mass)
    if k_is_q != m_is_q:
        raise UnitContractError(
            code="LMT-E002",
            extra={
                "argument": "stiffness/mass",
                "reason": "stiffness and mass must both be physical quantities or both reduced floats",
            },
        )
    if k_is_q:
        k_val = float(puw.get_value(stiffness, to_unit="kJ/(mol*nm**2)"))
        m_val = float(puw.get_value(mass, to_unit="dalton"))
    else:
        k_val = float(stiffness)
        m_val = float(mass)

    if not math.isfinite(k_val) or k_val <= 0.0:
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "stiffness", "requirement": "finite and > 0"},
        )
    if not math.isfinite(m_val) or m_val <= 0.0:
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "mass", "requirement": "finite and > 0"},
        )

    period = 2.0 * math.pi * math.sqrt(m_val / k_val)
    return puw.quantity(period, "ps") if k_is_q else period
