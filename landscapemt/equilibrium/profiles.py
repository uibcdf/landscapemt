"""Equilibrium 1D/2D free-energy profile and explicit-basin population estimators."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record as _record_attribution
from .._private.arguments import digest_index_array, digest_source_indices
from .._private.smonitor import ArgumentError, UnitContractError, emit_catalog

_MOLAR_GAS_CONSTANT_KJ_PER_MOL_K = 8.31446261815324e-3


@dataclass(frozen=True)
class FreeEnergyProfileResult:
    """Result of a 1D or 2D equilibrium probability-density and free-energy estimate."""

    bin_edges: Any
    bin_centers: Any
    density: np.ndarray
    free_energy: Any
    counts: np.ndarray
    weight_sum: np.ndarray
    undersampled: np.ndarray
    density_std: np.ndarray | None
    free_energy_std: Any | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BasinPopulationsResult:
    """Result of explicit-basin conformational population and free-energy estimation."""

    basin_names: tuple[str, ...]
    populations: dict[str, float]
    free_energy: dict[str, Any]
    population_std: dict[str, float] | None
    free_energy_std: dict[str, Any] | None
    counts: dict[str, int]
    assignments: np.ndarray
    unassigned_fraction: float
    source_indices: dict[str, np.ndarray]
    metadata: dict[str, Any]


def _target_coord_unit(quantity: Any) -> str:
    """Select an explicit target unit preserving angular vs length vs general dimensions."""
    if puw.check(quantity, unit="radians"):
        return "radians"
    if puw.check(quantity, dimensionality={"[L]": 1}):
        return "nm"
    return str(puw.get_unit(quantity))


def _is_sequence_of_trajectories(samples: Any) -> bool:
    return (
        isinstance(samples, (list, tuple))
        and len(samples) > 0
        and any(
            puw.is_quantity(item)
            or isinstance(item, (np.ndarray, list, tuple))
            and np.ndim(puw.get_value(item) if puw.is_quantity(item) else item) >= 1
            for item in samples
        )
        and not (
            isinstance(samples[0], (int, float, np.number))
            and not isinstance(samples[0], bool)
        )
    )


def _unwrap_samples(
    samples: Any,
) -> tuple[list[np.ndarray], int, bool, str | None, bool]:
    """Normalize samples into a list of 2D arrays `(n_frames, dim)` with unit metadata.

    Returns `(trajectories, dim, physical_mode, coord_unit, was_single_traj)`.
    """
    if puw.is_quantity(samples):
        coord_unit = _target_coord_unit(samples)
        arr = np.asarray(puw.get_value(samples, to_unit=coord_unit), dtype=np.float64)
        return _split_ndarray_samples(arr, physical_mode=True, coord_unit=coord_unit)

    if _is_sequence_of_trajectories(samples):
        has_q = [puw.is_quantity(item) for item in samples]
        if any(has_q) and not all(has_q):
            raise UnitContractError(
                code="LMT-E002",
                extra={
                    "argument": "samples",
                    "reason": "cannot mix unit-bearing and bare trajectories",
                },
            )
        physical_mode = all(has_q)
        coord_unit = _target_coord_unit(samples[0]) if physical_mode else None
        trajs: list[np.ndarray] = []
        dim: int | None = None
        for idx, item in enumerate(samples):
            raw = (
                np.asarray(puw.get_value(item, to_unit=coord_unit), dtype=np.float64)
                if physical_mode
                else np.asarray(item, dtype=np.float64)
            )
            if raw.ndim == 1:
                raw = raw.reshape(-1, 1)
            elif raw.ndim != 2:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={
                        "argument": "samples",
                        "requirement": f"each trajectory must be 1D or 2D, got ndim={raw.ndim} at index {idx}",
                    },
                )
            if dim is None:
                dim = raw.shape[1]
            elif raw.shape[1] != dim:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={
                        "argument": "samples",
                        "requirement": f"all trajectories must share dim={dim}, got {raw.shape[1]} at index {idx}",
                    },
                )
            trajs.append(raw)
        assert dim is not None
        if dim not in (1, 2):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "samples",
                    "requirement": f"1D or 2D coordinates, got dim={dim}",
                },
            )
        return trajs, dim, physical_mode, coord_unit, False

    arr = np.asarray(samples, dtype=np.float64)
    return _split_ndarray_samples(arr, physical_mode=False, coord_unit=None)


def _split_ndarray_samples(
    arr: np.ndarray, *, physical_mode: bool, coord_unit: str | None
) -> tuple[list[np.ndarray], int, bool, str | None, bool]:
    if arr.ndim == 1:
        return [arr.reshape(-1, 1)], 1, physical_mode, coord_unit, True
    if arr.ndim == 2:
        if arr.shape[1] not in (1, 2):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "samples",
                    "requirement": f"2D array must have shape (n_samples, 1) or (n_samples, 2), got {arr.shape}",
                },
            )
        return [arr], int(arr.shape[1]), physical_mode, coord_unit, True
    if arr.ndim == 3:
        if arr.shape[2] not in (1, 2):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "samples",
                    "requirement": f"3D array must have shape (n_traj, n_frames, 1|2), got {arr.shape}",
                },
            )
        trajs = [arr[i] for i in range(arr.shape[0])]
        return trajs, int(arr.shape[2]), physical_mode, coord_unit, False
    raise ArgumentError(
        code="LMT-E001",
        extra={
            "argument": "samples",
            "requirement": f"1D, 2D, or 3D array, got ndim={arr.ndim}",
        },
    )


def _resolve_thermal_energy(
    *,
    physical_mode: bool,
    kT: Any,
    temperature: Any,
) -> tuple[float, str | None]:
    if kT is not None and temperature is not None:
        raise ArgumentError(
            code="LMT-E001",
            extra={
                "argument": "kT/temperature",
                "requirement": "either 'kT' or 'temperature', not both",
            },
        )
    has_q_thermal = (kT is not None and puw.is_quantity(kT)) or (
        temperature is not None and puw.is_quantity(temperature)
    )
    if physical_mode or has_q_thermal:
        if not physical_mode:
            raise UnitContractError(
                code="LMT-E002",
                extra={
                    "argument": "samples",
                    "reason": "physical temperature/kT requires unit-bearing samples",
                },
            )
        if temperature is not None:
            if not puw.is_quantity(temperature):
                raise UnitContractError(
                    code="LMT-E002",
                    extra={
                        "argument": "temperature",
                        "reason": "temperature must be a PyUnitWizard quantity (e.g. K)",
                    },
                )
            temp_k = float(puw.get_value(temperature, to_unit="K"))
            kt_val = _MOLAR_GAS_CONSTANT_KJ_PER_MOL_K * temp_k
        elif kT is not None:
            if not puw.is_quantity(kT):
                raise UnitContractError(
                    code="LMT-E002",
                    extra={
                        "argument": "kT",
                        "reason": "physical mode requires a unit-bearing kT (e.g. kJ/mol) or temperature",
                    },
                )
            kt_val = float(puw.get_value(kT, to_unit="kJ/mol"))
        else:
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "temperature/kT",
                    "requirement": "explicit 'temperature' or 'kT' quantity in physical mode",
                },
            )
        if not math.isfinite(kt_val) or kt_val <= 0.0:
            raise ArgumentError(
                code="LMT-E001",
                extra={"argument": "kT/temperature", "requirement": "finite and > 0"},
            )
        return kt_val, "kJ/mol"

    if temperature is not None:
        raise UnitContractError(
            code="LMT-E002",
            extra={
                "argument": "temperature",
                "reason": "'temperature' requires a unit-bearing quantity; use dimensionless 'kT' in reduced mode",
            },
        )
    kt_val = 1.0 if kT is None else float(kT)
    if not math.isfinite(kt_val) or kt_val <= 0.0:
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "kT", "requirement": "finite and > 0"},
        )
    return kt_val, None


def _normalize_weights(
    weights: Any,
    trajs: list[np.ndarray],
) -> list[np.ndarray]:
    if weights is None:
        return [np.ones(t.shape[0], dtype=np.float64) for t in trajs]

    if (
        isinstance(weights, (list, tuple))
        and len(weights) == len(trajs)
        and len(trajs) > 1
    ):
        if any(isinstance(w, (np.ndarray, list, tuple)) for w in weights):
            out = [np.asarray(w, dtype=np.float64).ravel() for w in weights]
            for idx, (w, t) in enumerate(zip(out, trajs, strict=True)):
                if w.shape[0] != t.shape[0]:
                    raise ArgumentError(
                        code="LMT-E001",
                        extra={
                            "argument": "weights",
                            "requirement": f"trajectory {idx} weight length ({w.shape[0]}) must match frames ({t.shape[0]})",
                        },
                    )
            _validate_weight_arrays(out)
            return out

    arr = np.asarray(weights, dtype=np.float64)
    if (
        arr.ndim == 2
        and len(trajs) == arr.shape[0]
        and all(t.shape[0] == arr.shape[1] for t in trajs)
    ):
        out = [arr[i] for i in range(arr.shape[0])]
        _validate_weight_arrays(out)
        return out

    flat = arr.ravel()
    total_frames = sum(t.shape[0] for t in trajs)
    if flat.size != total_frames:
        raise ArgumentError(
            code="LMT-E001",
            extra={
                "argument": "weights",
                "requirement": f"length matching total samples ({total_frames}), got {flat.size}",
            },
        )
    out = []
    offset = 0
    for t in trajs:
        n = t.shape[0]
        out.append(flat[offset : offset + n])
        offset += n
    _validate_weight_arrays(out)
    return out


def _validate_weight_arrays(weight_list: list[np.ndarray]) -> None:
    total = 0.0
    for w in weight_list:
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "weights",
                    "requirement": "finite non-negative weights",
                },
            )
        total += float(np.sum(w))
    if total <= 0.0:
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "weights", "requirement": "positive total weight"},
        )


def _extract_pair(
    item: Any, *, physical_mode: bool, coord_unit: str | None, name: str
) -> tuple[float, float]:
    if puw.is_quantity(item):
        if not physical_mode or coord_unit is None:
            raise UnitContractError(
                code="LMT-E002",
                extra={
                    "argument": name,
                    "reason": f"unit-bearing '{name}' requires unit-bearing samples",
                },
            )
        vals = np.asarray(puw.get_value(item, to_unit=coord_unit), dtype=np.float64)
        if vals.shape != (2,):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": name,
                    "requirement": "a 2-element (low, high) interval",
                },
            )
        return float(vals[0]), float(vals[1])

    if physical_mode:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and all(puw.is_quantity(v) for v in item)
        ):
            assert coord_unit is not None
            return (
                float(puw.get_value(item[0], to_unit=coord_unit)),
                float(puw.get_value(item[1], to_unit=coord_unit)),
            )
        raise UnitContractError(
            code="LMT-E002",
            extra={
                "argument": name,
                "reason": f"physical mode requires unit-bearing '{name}' compatible with '{coord_unit}'",
            },
        )

    vals = np.asarray(item, dtype=np.float64)
    if vals.shape != (2,):
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": name, "requirement": "a 2-element (low, high) interval"},
        )
    return float(vals[0]), float(vals[1])


def _normalize_period_arg(
    period: Any, *, dim: int, physical_mode: bool, coord_unit: str | None
) -> tuple[tuple[float, float] | None, ...]:
    if period is None:
        return (None,) * dim
    if dim == 1:
        if isinstance(period, (list, tuple)) and len(period) == 1:
            inner = period[0]
            if inner is None:
                return (None,)
            low, high = _extract_pair(
                inner, physical_mode=physical_mode, coord_unit=coord_unit, name="period"
            )
        else:
            low, high = _extract_pair(
                period,
                physical_mode=physical_mode,
                coord_unit=coord_unit,
                name="period",
            )
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "period",
                    "requirement": "finite bounds with low < high",
                },
            )
        return ((low, high),)

    # dim == 2
    if not isinstance(period, (list, tuple)) or len(period) != 2:
        raise ArgumentError(
            code="LMT-E001",
            extra={
                "argument": "period",
                "requirement": "a length-2 sequence of (low, high) or None for 2D coordinates",
            },
        )
    out: list[tuple[float, float] | None] = []
    for axis, item in enumerate(period):
        if item is None:
            out.append(None)
        else:
            low, high = _extract_pair(
                item,
                physical_mode=physical_mode,
                coord_unit=coord_unit,
                name=f"period[{axis}]",
            )
            if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={
                        "argument": "period",
                        "requirement": "finite bounds with low < high",
                    },
                )
            out.append((low, high))
    return tuple(out)


def _wrap_trajectories(
    trajs: list[np.ndarray], periods: tuple[tuple[float, float] | None, ...]
) -> list[np.ndarray]:
    wrapped: list[np.ndarray] = []
    for t in trajs:
        arr = t.copy()
        for axis, per in enumerate(periods):
            if per is not None:
                low, high = per
                length = high - low
                arr[:, axis] = low + np.mod(arr[:, axis] - low, length)
                arr[arr[:, axis] >= high, axis] = low
        wrapped.append(arr)
    return wrapped


def _build_source_index_table(
    trajs: list[np.ndarray],
    source_indices: Any,
    was_single_traj: bool,
) -> np.ndarray:
    """Return an integer array of shape `(total_samples, 2)` with `(traj_idx, structure_idx)`."""
    if source_indices is None:
        parts = [
            np.column_stack(
                [
                    np.full(t.shape[0], tr_i, dtype=np.int64),
                    np.arange(t.shape[0], dtype=np.int64),
                ]
            )
            for tr_i, t in enumerate(trajs)
        ]
        return np.vstack(parts)

    if was_single_traj:
        idx = digest_source_indices(source_indices, ndim=(1, 2))
        if idx.ndim == 1:
            if idx.shape[0] != trajs[0].shape[0]:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={
                        "argument": "source_indices",
                        "requirement": f"length {trajs[0].shape[0]}, got {idx.shape[0]}",
                    },
                )
            return np.column_stack([np.zeros(idx.shape[0], dtype=np.int64), idx])
        if idx.ndim == 2 and idx.shape == (trajs[0].shape[0], 2):
            return idx
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "source_indices", "requirement": "shape (N,) or (N, 2)"},
        )

    if isinstance(source_indices, (list, tuple)) and len(source_indices) == len(trajs):
        parts = []
        for tr_i, (s_idx, t) in enumerate(zip(source_indices, trajs, strict=True)):
            arr = digest_index_array(s_idx, "source_indices")
            if arr.shape[0] != t.shape[0]:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={
                        "argument": "source_indices",
                        "requirement": f"trajectory {tr_i} index length must match frames ({t.shape[0]})",
                    },
                )
            parts.append(
                np.column_stack([np.full(t.shape[0], tr_i, dtype=np.int64), arr])
            )
        return np.vstack(parts)

    arr = digest_source_indices(source_indices)
    total = sum(t.shape[0] for t in trajs)
    if arr.shape == (total, 2):
        return arr
    raise ArgumentError(
        code="LMT-E001",
        extra={
            "argument": "source_indices",
            "requirement": f"list per trajectory or array of shape ({total}, 2)",
        },
    )


def _compute_histogram(
    coords: np.ndarray,
    weights: np.ndarray,
    edges: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(counts, weight_sum, density)` on fixed bin edges."""
    dim = len(edges)
    if dim == 1:
        counts, _ = np.histogram(coords[:, 0], bins=edges[0])
        w_sum, _ = np.histogram(coords[:, 0], bins=edges[0], weights=weights)
        widths = np.diff(edges[0])
        total_w = float(np.sum(w_sum))
        density = w_sum / (total_w * widths) if total_w > 0.0 else np.zeros_like(w_sum)
        return (
            counts.astype(np.int64),
            w_sum.astype(np.float64),
            density.astype(np.float64),
        )

    counts, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=[edges[0], edges[1]])
    w_sum, _, _ = np.histogram2d(
        coords[:, 0], coords[:, 1], bins=[edges[0], edges[1]], weights=weights
    )
    areas = np.outer(np.diff(edges[0]), np.diff(edges[1]))
    total_w = float(np.sum(w_sum))
    density = w_sum / (total_w * areas) if total_w > 0.0 else np.zeros_like(w_sum)
    return counts.astype(np.int64), w_sum.astype(np.float64), density.astype(np.float64)


def _density_to_free_energy(
    density: np.ndarray,
    undersampled: np.ndarray,
    kT: float,
    reference: str,
    ref_index: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, tuple[int, ...] | None]:
    fe = np.full(density.shape, np.nan, dtype=np.float64)
    valid = (~undersampled) & (density > 0.0)
    if not np.any(valid):
        return fe, None

    if reference == "zero":
        fe[valid] = -kT * np.log(density[valid])
        return fe, None

    if ref_index is None:
        masked = np.where(valid, density, -np.inf)
        ref_index = tuple(
            int(i) for i in np.unravel_index(int(np.argmax(masked)), density.shape)
        )

    p_ref = float(density[ref_index])
    if p_ref <= 0.0 or not math.isfinite(p_ref):
        return fe, ref_index

    fe[valid] = -kT * np.log(density[valid] / p_ref)
    return fe, ref_index


def _split_into_blocks(
    trajs: list[np.ndarray],
    weight_list: list[np.ndarray],
    n_blocks: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    block_coords: list[np.ndarray] = []
    block_weights: list[np.ndarray] = []
    for t, w in zip(trajs, weight_list, strict=True):
        if t.shape[0] < n_blocks:
            block_coords.append(t)
            block_weights.append(w)
        else:
            c_splits = np.array_split(t, n_blocks, axis=0)
            w_splits = np.array_split(w, n_blocks, axis=0)
            for cs, ws in zip(c_splits, w_splits, strict=True):
                if cs.shape[0] > 0:
                    block_coords.append(cs)
                    block_weights.append(ws)
    return block_coords, block_weights


def _report_uncertainty(operation, method, n_resamples, n_invalid):
    if method is not None and (n_resamples < 2 or n_invalid):
        emit_catalog(
            "LMT-W011",
            source=f"landscapemt.equilibrium.{operation}",
            method=method,
            n_resamples=n_resamples,
            n_invalid=n_invalid,
        )


@signal(tags=["equilibrium"])
@arg_digest()
def free_energy_profile(
    samples: Any,
    *,
    bins: int | Sequence[int] | np.ndarray = 50,
    kT: Any = None,
    temperature: Any = None,
    weights: Any = None,
    weight_source: str | None = None,
    period: Any = None,
    range: Any = None,
    reference: str = "minimum",
    min_count: int = 1,
    uncertainty: str | None = "auto",
    n_blocks: int | None = None,
    n_bootstrap: int = 100,
    seed: int = 0,
    source_indices: Any = None,
    skip_digestion: bool = False,
) -> FreeEnergyProfileResult:
    """Estimate a 1D or 2D equilibrium probability density and relative free-energy profile.

    Computes `Delta F(xi) = -k_B T ln[p(xi) / p(xi_ref)]` (or `-R T ln[...]` in molar
    physical units) on declared collective variables, flagging undersampled bins explicitly
    via SMonitor (`LMT-W010`) and estimating uncertainty via trajectory, block-jackknife,
    or bootstrap resampling. If any resample has zero in-range weight, both
    standard errors are unavailable (None). See metadata["n_invalid_resamples"].
    Use integer source_indices, one frame vector per trajectory or one
    (trajectory, frame) table in input order. Frame indices are nonnegative.
    """
    trajs, dim, physical_mode, coord_unit, was_single_traj = _unwrap_samples(samples)
    if not trajs or any(t.shape[0] == 0 for t in trajs):
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "samples", "requirement": "at least one sample"},
        )
    for t in trajs:
        if not np.all(np.isfinite(t)):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "samples",
                    "requirement": "all coordinates must be finite",
                },
            )

    kt_val, energy_unit = _resolve_thermal_energy(
        physical_mode=physical_mode, kT=kT, temperature=temperature
    )
    weight_list = _normalize_weights(weights, trajs)
    periods = _normalize_period_arg(
        period, dim=dim, physical_mode=physical_mode, coord_unit=coord_unit
    )
    trajs_wrapped = _wrap_trajectories(trajs, periods)
    src_table = _build_source_index_table(
        trajs_wrapped, source_indices, was_single_traj
    )

    all_coords = np.vstack(trajs_wrapped)
    all_weights = np.concatenate(weight_list)
    total_w = float(np.sum(all_weights))
    n_eff = float((total_w * total_w) / np.sum(all_weights * all_weights))

    # Build bin edges per axis.
    edges = _resolve_bin_edges(
        all_coords,
        bins=bins,
        hist_range=range,
        periods=periods,
        physical_mode=physical_mode,
        coord_unit=coord_unit,
    )

    counts, weight_sum, density = _compute_histogram(all_coords, all_weights, edges)
    undersampled = (counts < min_count) | (weight_sum <= 0.0)
    n_undersampled = int(np.sum(undersampled))
    if n_undersampled > 0:
        emit_catalog(
            "LMT-W010",
            source="landscapemt.equilibrium.free_energy_profile",
            n_undersampled=n_undersampled,
            n_total=int(undersampled.size),
            min_count=int(min_count),
        )

    fe, ref_bin = _density_to_free_energy(density, undersampled, kt_val, reference)

    # Resolve uncertainty method.
    method = uncertainty
    if method == "auto":
        method = "trajectory" if len(trajs_wrapped) >= 2 else "block"

    density_std: np.ndarray | None = None
    fe_std: np.ndarray | None = None
    n_resamples = 0
    n_invalid = 0

    if method == "trajectory":
        if len(trajs_wrapped) < 2:
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "uncertainty",
                    "requirement": "at least 2 trajectories for 'trajectory' uncertainty",
                },
            )
        density_std, fe_std, n_resamples, n_invalid = _jackknife_profile(
            trajs_wrapped, weight_list, edges, undersampled, kt_val, reference, ref_bin
        )
    elif method == "block":
        nb = 5 if n_blocks is None else n_blocks
        b_coords, b_weights = _split_into_blocks(trajs_wrapped, weight_list, nb)
        if len(b_coords) >= 2:
            density_std, fe_std, n_resamples, n_invalid = _jackknife_profile(
                b_coords, b_weights, edges, undersampled, kt_val, reference, ref_bin
            )
    elif method == "bootstrap":
        density_std, fe_std, n_resamples, n_invalid = _bootstrap_profile(
            all_coords,
            all_weights,
            edges,
            undersampled,
            kt_val,
            reference,
            ref_bin,
            n_bootstrap,
            seed,
        )

    _report_uncertainty("free_energy_profile", method, n_resamples, n_invalid)
    centers_tuple = tuple(0.5 * (e[:-1] + e[1:]) for e in edges)
    if physical_mode:
        assert coord_unit is not None and energy_unit is not None
        out_edges: Any = (
            puw.quantity(edges[0], coord_unit)
            if dim == 1
            else (
                puw.quantity(edges[0], coord_unit),
                puw.quantity(edges[1], coord_unit),
            )
        )
        out_centers: Any = (
            puw.quantity(centers_tuple[0], coord_unit)
            if dim == 1
            else (
                puw.quantity(centers_tuple[0], coord_unit),
                puw.quantity(centers_tuple[1], coord_unit),
            )
        )
        out_fe: Any = puw.quantity(fe, energy_unit)
        out_fe_std: Any = None if fe_std is None else puw.quantity(fe_std, energy_unit)
        unit_system = "physical"
        units_meta: dict[str, str] | None = {
            "coordinate": coord_unit,
            "energy": energy_unit,
        }
    else:
        out_edges = edges[0] if dim == 1 else edges
        out_centers = centers_tuple[0] if dim == 1 else centers_tuple
        out_fe = fe
        out_fe_std = fe_std
        unit_system = "reduced"
        units_meta = None

    attribution_payload = _record_attribution(
        "landscapemt.equilibrium.free_energy_profile", ("shirts_ferguson_2020",)
    )

    metadata: dict[str, Any] = {
        "dim": dim,
        "unit_system": unit_system,
        "units": units_meta,
        "kT": kt_val,
        "reference": reference,
        "reference_bin": ref_bin,
        "min_count": int(min_count),
        "n_trajectories": len(trajs_wrapped),
        "n_samples": int(all_coords.shape[0]),
        "effective_sample_size": n_eff,
        "weighted": weights is not None,
        "weight_source": weight_source if weights is not None else "unweighted",
        "uncertainty_method": method,
        "n_resamples": n_resamples,
        "n_invalid_resamples": n_invalid,
        "period": list(periods),
        "source_indices": src_table,
        "trajectory_lengths": tuple(len(t) for t in trajs),
        "attribution": attribution_payload,
    }

    return FreeEnergyProfileResult(
        bin_edges=out_edges,
        bin_centers=out_centers,
        density=density,
        free_energy=out_fe,
        counts=counts,
        weight_sum=weight_sum,
        undersampled=undersampled,
        density_std=density_std,
        free_energy_std=out_fe_std,
        metadata=metadata,
    )


def _resolve_bin_edges(
    all_coords: np.ndarray,
    *,
    bins: Any,
    hist_range: Any,
    periods: tuple[tuple[float, float] | None, ...],
    physical_mode: bool,
    coord_unit: str | None,
) -> tuple[np.ndarray, ...]:
    dim = all_coords.shape[1]

    # Parse optional explicit range per axis.
    ranges: list[tuple[float, float] | None] = [None] * dim
    if hist_range is not None:
        if dim == 1:
            ranges[0] = _extract_pair(
                hist_range,
                physical_mode=physical_mode,
                coord_unit=coord_unit,
                name="range",
            )
        else:
            if not isinstance(hist_range, (list, tuple)) or len(hist_range) != 2:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={
                        "argument": "range",
                        "requirement": "a length-2 sequence of (low, high) for 2D",
                    },
                )
            for axis in range(2):
                if hist_range[axis] is not None:
                    ranges[axis] = _extract_pair(
                        hist_range[axis],
                        physical_mode=physical_mode,
                        coord_unit=coord_unit,
                        name=f"range[{axis}]",
                    )

    # Default range: periodic interval if periodic, else data min/max.
    for axis in range(dim):
        if ranges[axis] is None:
            if periods[axis] is not None:
                ranges[axis] = periods[axis]
            else:
                lo = float(np.min(all_coords[:, axis]))
                hi = float(np.max(all_coords[:, axis]))
                if lo == hi:
                    lo -= 0.5
                    hi += 0.5
                ranges[axis] = (lo, hi)

    def _edges_for_axis(spec: Any, r: tuple[float, float], axis: int) -> np.ndarray:
        if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
            n = int(spec)
            if n < 1:
                raise ArgumentError(
                    code="LMT-E001",
                    extra={"argument": "bins", "requirement": "integer >= 1"},
                )
            return np.linspace(r[0], r[1], n + 1, dtype=np.float64)
        if puw.is_quantity(spec):
            if not physical_mode or coord_unit is None:
                raise UnitContractError(
                    code="LMT-E002",
                    extra={
                        "argument": "bins",
                        "reason": "unit-bearing bin edges require unit-bearing samples",
                    },
                )
            e = np.asarray(puw.get_value(spec, to_unit=coord_unit), dtype=np.float64)
        else:
            if physical_mode:
                raise UnitContractError(
                    code="LMT-E002",
                    extra={
                        "argument": "bins",
                        "reason": "physical mode requires an integer bin count or unit-bearing bin edges",
                    },
                )
            e = np.asarray(spec, dtype=np.float64)
        if e.ndim != 1 or e.size < 2 or not np.all(np.diff(e) > 0.0):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": f"bins[{axis}]",
                    "requirement": "strictly increasing 1D bin edges",
                },
            )
        return e

    if dim == 1:
        assert ranges[0] is not None
        return (_edges_for_axis(bins, ranges[0], 0),)

    if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
        assert ranges[0] is not None and ranges[1] is not None
        return (
            _edges_for_axis(int(bins), ranges[0], 0),
            _edges_for_axis(int(bins), ranges[1], 1),
        )
    if isinstance(bins, (list, tuple)) and len(bins) == 2:
        assert ranges[0] is not None and ranges[1] is not None
        return (
            _edges_for_axis(bins[0], ranges[0], 0),
            _edges_for_axis(bins[1], ranges[1], 1),
        )
    raise ArgumentError(
        code="LMT-E001",
        extra={
            "argument": "bins",
            "requirement": "an int or length-2 sequence for 2D profiles",
        },
    )


def _jackknife_profile(
    chunks_c: list[np.ndarray],
    chunks_w: list[np.ndarray],
    edges: tuple[np.ndarray, ...],
    undersampled: np.ndarray,
    kT: float,
    reference: str,
    ref_bin: tuple[int, ...] | None,
) -> tuple[np.ndarray | None, np.ndarray | None, int, int]:
    """Leave-one-out jackknife standard error across independent trajectories or time blocks."""
    n_chunks = len(chunks_c)
    chunk_wsums = []
    for c, w in zip(chunks_c, chunks_w, strict=True):
        _, ws, _ = _compute_histogram(c, w, edges)
        chunk_wsums.append(ws)
    total_ws = np.sum(chunk_wsums, axis=0)
    n_invalid = sum(not np.any(total_ws > ws) for ws in chunk_wsums)
    if n_invalid:
        return None, None, n_chunks, n_invalid
    cell_vols = (
        np.diff(edges[0])
        if len(edges) == 1
        else np.outer(np.diff(edges[0]), np.diff(edges[1]))
    )

    dens_samples = np.empty((n_chunks, *total_ws.shape), dtype=np.float64)
    fe_samples = np.full((n_chunks, *total_ws.shape), np.nan, dtype=np.float64)
    for k in range(n_chunks):
        loo_ws = total_ws - chunk_wsums[k]
        tot = float(np.sum(loo_ws))
        dens_k = loo_ws / (tot * cell_vols)
        dens_samples[k] = dens_k
        fe_k, _ = _density_to_free_energy(dens_k, undersampled, kT, reference, ref_bin)
        fe_samples[k] = fe_k

    scale = math.sqrt((n_chunks - 1.0) / n_chunks)
    dens_mean = np.mean(dens_samples, axis=0)
    dens_std = scale * np.sqrt(np.sum((dens_samples - dens_mean) ** 2, axis=0))

    fe_std = np.full(total_ws.shape, np.nan, dtype=np.float64)
    valid_fe = np.all(np.isfinite(fe_samples), axis=0)
    if np.any(valid_fe):
        fe_mean = np.mean(fe_samples[:, valid_fe], axis=0)
        fe_std[valid_fe] = scale * np.sqrt(
            np.sum((fe_samples[:, valid_fe] - fe_mean) ** 2, axis=0)
        )
    return dens_std, fe_std, n_chunks, 0


def _bootstrap_profile(
    coords: np.ndarray,
    weights: np.ndarray,
    edges: tuple[np.ndarray, ...],
    undersampled: np.ndarray,
    kT: float,
    reference: str,
    ref_bin: tuple[int, ...] | None,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray | None, np.ndarray | None, int, int]:
    rng = np.random.default_rng(seed)
    n = coords.shape[0]
    shape = (
        (edges[0].size - 1,)
        if len(edges) == 1
        else (edges[0].size - 1, edges[1].size - 1)
    )
    dens_samples = np.empty((n_bootstrap, *shape), dtype=np.float64)
    fe_samples = np.full((n_bootstrap, *shape), np.nan, dtype=np.float64)
    n_invalid = 0
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        _, mass, dens_b = _compute_histogram(coords[idx], weights[idx], edges)
        if not np.any(mass > 0):
            n_invalid += 1
            continue
        dens_samples[b] = dens_b
        fe_b, _ = _density_to_free_energy(dens_b, undersampled, kT, reference, ref_bin)
        fe_samples[b] = fe_b

    if n_invalid:
        return None, None, n_bootstrap, n_invalid
    dens_std = np.std(dens_samples, axis=0, ddof=1)
    fe_std = np.full(shape, np.nan, dtype=np.float64)
    valid_fe = np.all(np.isfinite(fe_samples), axis=0)
    if np.any(valid_fe):
        fe_std[valid_fe] = np.std(fe_samples[:, valid_fe], axis=0, ddof=1)
    return dens_std, fe_std, n_bootstrap, 0


def _interval_mask_1d(
    values: np.ndarray, low: float, high: float, period: tuple[float, float] | None
) -> np.ndarray:
    if period is not None and low > high:
        # Periodic wrap-around interval: [low, p_high) U [p_low, high)
        return (values >= low) | (values < high)
    return (values >= low) & (values < high)


def _evaluate_basin_mask(
    coords: np.ndarray,
    spec: Any,
    *,
    name: str,
    dim: int,
    periods: tuple[tuple[float, float] | None, ...],
    physical_mode: bool,
    coord_unit: str | None,
) -> np.ndarray:
    if callable(spec):
        inp = (
            puw.quantity(coords, coord_unit) if physical_mode and coord_unit else coords
        )
        mask = np.asarray(spec(inp), dtype=bool).ravel()
        if mask.shape[0] != coords.shape[0]:
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": f"basins[{name!r}]",
                    "requirement": f"callable returning boolean mask of length {coords.shape[0]}",
                },
            )
        return mask

    if dim == 1:
        low, high = _extract_pair(
            spec,
            physical_mode=physical_mode,
            coord_unit=coord_unit,
            name=f"basins[{name!r}]",
        )
        return _interval_mask_1d(coords[:, 0], low, high, periods[0])

    # dim == 2: tuple of two (low, high) intervals
    if not isinstance(spec, (list, tuple)) or len(spec) != 2:
        raise ArgumentError(
            code="LMT-E001",
            extra={
                "argument": f"basins[{name!r}]",
                "requirement": "a callable or ((x_low, x_high), (y_low, y_high)) box for 2D",
            },
        )
    x_lo, x_hi = _extract_pair(
        spec[0],
        physical_mode=physical_mode,
        coord_unit=coord_unit,
        name=f"basins[{name!r}][0]",
    )
    y_lo, y_hi = _extract_pair(
        spec[1],
        physical_mode=physical_mode,
        coord_unit=coord_unit,
        name=f"basins[{name!r}][1]",
    )
    return _interval_mask_1d(coords[:, 0], x_lo, x_hi, periods[0]) & _interval_mask_1d(
        coords[:, 1], y_lo, y_hi, periods[1]
    )


@signal(tags=["equilibrium"])
@arg_digest()
def basin_populations(
    samples: Any,
    basins: Mapping[str, Any],
    *,
    kT: Any = None,
    temperature: Any = None,
    weights: Any = None,
    weight_source: str | None = None,
    period: Any = None,
    reference_basin: str | None = None,
    uncertainty: str | None = "auto",
    n_blocks: int | None = None,
    n_bootstrap: int = 100,
    seed: int = 0,
    source_indices: Any = None,
    skip_digestion: bool = False,
) -> BasinPopulationsResult:
    """Estimate equilibrium populations and relative free energies of explicitly defined basins.

    Preserves per-sample assignments (-1 outside all basins), weights and
    source indices including unassigned frames. If a resample has no weight,
    both standard errors are None. The point estimates remain available.

    Supply integer source_indices as a frame vector for a single
    run, one vector per run, or an (N, 2) array of (trajectory, frame) pairs.
    Frame indices are nonnegative. Trajectory IDs may be signed integers.
    The full table and segment lengths are in metadata["source_indices"] and
    metadata["trajectory_lengths"]. The result's source_indices groups only
    assigned observations by basin.
    """
    trajs, dim, physical_mode, coord_unit, was_single_traj = _unwrap_samples(samples)
    if not trajs or any(t.shape[0] == 0 for t in trajs):
        raise ArgumentError(
            code="LMT-E001",
            extra={"argument": "samples", "requirement": "at least one sample"},
        )
    for t in trajs:
        if not np.all(np.isfinite(t)):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "samples",
                    "requirement": "all coordinates must be finite",
                },
            )

    kt_val, energy_unit = _resolve_thermal_energy(
        physical_mode=physical_mode, kT=kT, temperature=temperature
    )
    weight_list = _normalize_weights(weights, trajs)
    periods = _normalize_period_arg(
        period, dim=dim, physical_mode=physical_mode, coord_unit=coord_unit
    )
    trajs_wrapped = _wrap_trajectories(trajs, periods)
    src_table = _build_source_index_table(
        trajs_wrapped, source_indices, was_single_traj
    )

    basin_names = tuple(str(k) for k in basins.keys())
    if reference_basin is not None and reference_basin not in basin_names:
        raise ArgumentError(
            code="LMT-E001",
            extra={
                "argument": "reference_basin",
                "requirement": f"one of {basin_names}, got {reference_basin!r}",
            },
        )

    all_coords = np.vstack(trajs_wrapped)
    all_weights = np.concatenate(weight_list)
    total_w = float(np.sum(all_weights))
    n_eff = float((total_w * total_w) / np.sum(all_weights * all_weights))

    n_samples = all_coords.shape[0]
    assignments = np.full(n_samples, -1, dtype=np.int64)
    for b_idx, b_name in enumerate(basin_names):
        mask = _evaluate_basin_mask(
            all_coords,
            basins[b_name],
            name=b_name,
            dim=dim,
            periods=periods,
            physical_mode=physical_mode,
            coord_unit=coord_unit,
        )
        if np.any((assignments != -1) & mask):
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "basins",
                    "requirement": f"mutually exclusive basins (overlap detected with '{b_name}')",
                },
            )
        assignments[mask] = b_idx

    counts: dict[str, int] = {}
    populations: dict[str, float] = {}
    basin_sources: dict[str, np.ndarray] = {}
    for b_idx, b_name in enumerate(basin_names):
        sel = assignments == b_idx
        counts[b_name] = int(np.sum(sel))
        populations[b_name] = float(np.sum(all_weights[sel]) / total_w)
        basin_sources[b_name] = src_table[sel]

    unassigned_fraction = float(np.sum(all_weights[assignments == -1]) / total_w)

    # Choose reference basin (most populated if omitted).
    ref_name = (
        reference_basin
        if reference_basin is not None
        else max(basin_names, key=lambda k: populations[k])
    )
    p_ref = populations[ref_name]
    fe_raw: dict[str, float] = {}
    for b_name in basin_names:
        p = populations[b_name]
        fe_raw[b_name] = (
            float(-kt_val * math.log(p / p_ref))
            if (p > 0.0 and p_ref > 0.0)
            else float("nan")
        )

    # Uncertainty estimation.
    method = uncertainty
    if method == "auto":
        method = "trajectory" if len(trajs_wrapped) >= 2 else "block"

    pop_std: dict[str, float] | None = None
    fe_std_raw: dict[str, float] | None = None
    n_resamples = 0
    n_invalid = 0

    if method in ("trajectory", "block"):
        # Partition assignments & weights into chunks.
        chunk_assigns: list[np.ndarray] = []
        chunk_weights: list[np.ndarray] = []
        offset = 0
        for t, w in zip(trajs_wrapped, weight_list, strict=True):
            n_t = t.shape[0]
            a_t = assignments[offset : offset + n_t]
            offset += n_t
            if method == "trajectory":
                chunk_assigns.append(a_t)
                chunk_weights.append(w)
            else:
                nb = 5 if n_blocks is None else n_blocks
                if n_t < nb:
                    chunk_assigns.append(a_t)
                    chunk_weights.append(w)
                else:
                    for a_blk, w_blk in zip(
                        np.array_split(a_t, nb), np.array_split(w, nb), strict=True
                    ):
                        if a_blk.size > 0:
                            chunk_assigns.append(a_blk)
                            chunk_weights.append(w_blk)

        if method == "trajectory" and len(chunk_assigns) < 2:
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "uncertainty",
                    "requirement": "at least 2 trajectories for 'trajectory' uncertainty",
                },
            )
        if len(chunk_assigns) >= 2:
            pop_std, fe_std_raw, n_resamples, n_invalid = _jackknife_basins(
                chunk_assigns, chunk_weights, basin_names, ref_name, kt_val
            )
    elif method == "bootstrap":
        pop_std, fe_std_raw, n_resamples, n_invalid = _bootstrap_basins(
            assignments, all_weights, basin_names, ref_name, kt_val, n_bootstrap, seed
        )

    _report_uncertainty("basin_populations", method, n_resamples, n_invalid)
    if physical_mode:
        assert energy_unit is not None
        out_fe: dict[str, Any] = {
            k: puw.quantity(v, energy_unit) for k, v in fe_raw.items()
        }
        out_fe_std: dict[str, Any] | None = (
            None
            if fe_std_raw is None
            else {k: puw.quantity(v, energy_unit) for k, v in fe_std_raw.items()}
        )
        unit_system = "physical"
        units_meta: dict[str, str] | None = {
            "coordinate": coord_unit or "",
            "energy": energy_unit,
        }
    else:
        out_fe = fe_raw
        out_fe_std = fe_std_raw
        unit_system = "reduced"
        units_meta = None

    attribution_payload = _record_attribution(
        "landscapemt.equilibrium.basin_populations", ("shirts_ferguson_2020",)
    )

    metadata: dict[str, Any] = {
        "dim": dim,
        "unit_system": unit_system,
        "units": units_meta,
        "kT": kt_val,
        "reference_basin": ref_name,
        "n_trajectories": len(trajs_wrapped),
        "n_samples": int(n_samples),
        "effective_sample_size": n_eff,
        "weighted": weights is not None,
        "weight_source": weight_source if weights is not None else "unweighted",
        "uncertainty_method": method,
        "n_resamples": n_resamples,
        "n_invalid_resamples": n_invalid,
        "source_indices": src_table,
        "sample_weights": all_weights,
        "trajectory_lengths": tuple(len(t) for t in trajs),
        "period": list(periods),
        "attribution": attribution_payload,
    }

    return BasinPopulationsResult(
        basin_names=basin_names,
        populations=populations,
        free_energy=out_fe,
        population_std=pop_std,
        free_energy_std=out_fe_std,
        counts=counts,
        assignments=assignments,
        unassigned_fraction=unassigned_fraction,
        source_indices=basin_sources,
        metadata=metadata,
    )


def _jackknife_basins(
    chunk_assigns: list[np.ndarray],
    chunk_weights: list[np.ndarray],
    basin_names: tuple[str, ...],
    ref_name: str,
    kT: float,
) -> tuple[dict[str, float] | None, dict[str, float] | None, int, int]:
    n_chunks = len(chunk_assigns)
    n_basins = len(basin_names)
    ref_idx = basin_names.index(ref_name)

    chunk_w = np.zeros((n_chunks, n_basins), dtype=np.float64)
    chunk_tot = np.zeros(n_chunks, dtype=np.float64)
    for k, (a, w) in enumerate(zip(chunk_assigns, chunk_weights, strict=True)):
        chunk_tot[k] = float(np.sum(w))
        for b in range(n_basins):
            chunk_w[k, b] = float(np.sum(w[a == b]))

    tot_all = float(np.sum(chunk_tot))
    tot_b = np.sum(chunk_w, axis=0)
    n_invalid = int(np.count_nonzero(chunk_tot >= tot_all))
    if n_invalid:
        return None, None, n_chunks, n_invalid

    p_loo = np.zeros((n_chunks, n_basins), dtype=np.float64)
    fe_loo = np.full((n_chunks, n_basins), np.nan, dtype=np.float64)
    for k in range(n_chunks):
        denom = tot_all - chunk_tot[k]
        p_k = (tot_b - chunk_w[k]) / denom
        p_loo[k] = p_k
        if p_k[ref_idx] > 0.0:
            pos = p_k > 0.0
            fe_loo[k, pos] = -kT * np.log(p_k[pos] / p_k[ref_idx])

    scale = math.sqrt((n_chunks - 1.0) / n_chunks)
    p_mean = np.mean(p_loo, axis=0)
    p_std_arr = scale * np.sqrt(np.sum((p_loo - p_mean) ** 2, axis=0))

    pop_std = {name: float(p_std_arr[i]) for i, name in enumerate(basin_names)}
    fe_std: dict[str, float] = {}
    for i, name in enumerate(basin_names):
        col = fe_loo[:, i]
        if np.all(np.isfinite(col)):
            fe_std[name] = float(scale * np.sqrt(np.sum((col - np.mean(col)) ** 2)))
        else:
            fe_std[name] = float("nan")
    return pop_std, fe_std, n_chunks, 0


def _bootstrap_basins(
    assignments: np.ndarray,
    weights: np.ndarray,
    basin_names: tuple[str, ...],
    ref_name: str,
    kT: float,
    n_bootstrap: int,
    seed: int,
) -> tuple[dict[str, float] | None, dict[str, float] | None, int, int]:
    rng = np.random.default_rng(seed)
    n = assignments.size
    n_basins = len(basin_names)
    ref_idx = basin_names.index(ref_name)

    p_boot = np.zeros((n_bootstrap, n_basins), dtype=np.float64)
    fe_boot = np.full((n_bootstrap, n_basins), np.nan, dtype=np.float64)
    n_invalid = 0
    for r in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        a_r = assignments[idx]
        w_r = weights[idx]
        tot = float(np.sum(w_r))
        if tot <= 0.0:
            n_invalid += 1
            continue
        for b in range(n_basins):
            p_boot[r, b] = float(np.sum(w_r[a_r == b]) / tot)
        if p_boot[r, ref_idx] > 0.0:
            pos = p_boot[r] > 0.0
            fe_boot[r, pos] = -kT * np.log(p_boot[r, pos] / p_boot[r, ref_idx])

    if n_invalid:
        return None, None, n_bootstrap, n_invalid
    pop_std = {
        name: float(np.std(p_boot[:, i], ddof=1)) for i, name in enumerate(basin_names)
    }
    fe_std = {
        name: (
            float(np.std(fe_boot[:, i], ddof=1))
            if np.all(np.isfinite(fe_boot[:, i]))
            else float("nan")
        )
        for i, name in enumerate(basin_names)
    }
    return pop_std, fe_std, n_bootstrap, 0
