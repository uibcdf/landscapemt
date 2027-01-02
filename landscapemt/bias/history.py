"""Physical work and single-walker bias histories on a length or torsion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from scipy.constants import R
from scipy.special import logsumexp
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude

ENERGY = "kJ/mol"


def _positive(q, name, unit):
    a = _magnitude(q, name, unit)
    if a.ndim or a <= 0:
        _invalid(name, "a strictly positive scalar")
    return float(a)


@dataclass(frozen=True, eq=False)
class PullingWork:
    """Left-endpoint protocol work on the system for each complete pull."""

    positions: Any
    centers: Any
    stiffness: Any
    increments: Any
    cumulative: Any
    metadata: dict


@signal(tags=["bias"])
@arg_digest()
def pulling_work(
    positions, *, centers, stiffness, skip_digestion: bool = False
) -> PullingWork:
    """Move the harmonic center at fixed x, then propagate to the next x.

    Supply a length array (pulls, steps + 1) and the center at every
    protocol index. The first cumulative work is zero. The last measured
    position follows the final propagation. Save every parameter update.
    """
    x = _magnitude(positions, "positions", "nm")
    c = _magnitude(centers, "centers", "nm")
    k = _positive(stiffness, "stiffness", "kJ/mol/nm**2")
    if x.ndim != 2 or not len(x) or c.shape != (x.shape[1],) or c.size < 2:
        _invalid("positions", "one complete trajectory per row and one shared schedule")
    increments = k * np.diff(c) * (0.5 * (c[1:] + c[:-1]) - x[:, :-1])
    work = np.column_stack((np.zeros(len(x)), np.cumsum(increments, axis=1)))
    return PullingWork(
        puw.quantity(x.copy(), "nm"),
        puw.quantity(c.copy(), "nm"),
        puw.quantity(k, "kJ/mol/nm**2"),
        puw.quantity(increments, ENERGY),
        puw.quantity(work, ENERGY),
        dict(
            update="before propagation",
            attribution=record("landscapemt.bias.pulling_work", ()),
        ),
    )


@dataclass(frozen=True, eq=False)
class PullingProfile:
    """Hummer–Szabo bin masses with percentile intervals across whole pulls."""

    edges: Any
    probabilities: np.ndarray
    mass_interval: np.ndarray
    free_energy: Any
    weight_ess: np.ndarray
    metadata: dict


@signal(tags=["bias"])
@arg_digest()
def pulling_profile(
    result: PullingWork,
    *,
    edges,
    temperature,
    initial_equilibrium: bool,
    n_bootstrap: int = 200,
    seed: int = 0,
    skip_digestion: bool = False,
) -> PullingProfile:
    """Reconstruct an unbiased profile from independent nonequilibrium pulls.

    Assert that starts are equilibrium samples of the initial restrained
    system. Use equal-width length bins spanning all observations and
    evaluate each harmonic bias at the bin center. Check bin refinement,
    work-weight concentration and sensitivity to whole-pull resampling.
    Empty bins have infinite free energy. Intervals concern bin mass.
    """
    if not isinstance(result, PullingWork) or not initial_equilibrium:
        _invalid("result", "pulling_work from independent equilibrated starts")
    kT = R / 1000 * _positive(temperature, "temperature", "K")
    grid = _magnitude(edges, "edges", "nm")
    x = _magnitude(result.positions, "positions", "nm")
    if (
        len(x) < 2
        or grid.ndim != 1
        or grid.size < 3
        or grid[0] > x.min()
        or grid[-1] < x.max()
        or not np.all(np.diff(grid) > 0)
        or not np.allclose(np.diff(grid), grid[1] - grid[0], atol=0)
    ):
        _invalid("edges", "equal-width bins spanning at least two complete pulls")
    c = _magnitude(result.centers, "centers", "nm")
    k = _positive(result.stiffness, "stiffness", "kJ/mol/nm**2")
    check = pulling_work(
        result.positions, centers=result.centers, stiffness=result.stiffness
    )
    w = _magnitude(result.cumulative, "cumulative", ENERGY)
    if not np.array_equal(w, _magnitude(check.cumulative, "cumulative", ENERGY)):
        _invalid("result", "work aligned to the original schedule")
    logw = -w / kT
    z = (grid[1:] + grid[:-1]) / 2
    V = 0.5 * k * (z[:, None] - c) ** 2 / kT
    ids = np.minimum(np.searchsorted(grid, x, side="right") - 1, len(z) - 1)

    def estimate(rows):
        lw = logw[rows]
        norm = logsumexp(lw, axis=0)
        hist = np.bincount(
            ids[rows].ravel(), weights=np.exp(lw - norm).ravel(), minlength=len(z)
        )
        with np.errstate(divide="ignore"):
            lp = np.log(hist) - logsumexp(-V - norm, axis=1)
        return lp - logsumexp(lp)

    rng = np.random.default_rng(seed)
    full = estimate(np.arange(len(x)))
    samples = np.stack(
        [
            np.exp(estimate(rng.integers(len(x), size=len(x))))
            for _ in range(n_bootstrap)
        ]
    )
    return PullingProfile(
        puw.quantity(grid.copy(), "nm"),
        np.exp(full),
        np.quantile(samples, [0.025, 0.975], axis=0),
        puw.quantity(kT * (full.max() - full), ENERGY),
        np.exp(2 * logsumexp(logw, axis=0) - logsumexp(2 * logw, axis=0)),
        dict(
            seed=seed,
            n_bootstrap=n_bootstrap,
            temperature=puw.quantity(kT * 1000 / R, "K"),
            attribution=record("landscapemt.bias.pulling_profile", ("hummer_szabo",)),
        ),
    )


@dataclass(frozen=True, eq=False)
class HillHistory:
    """Per-step bias before and after deposition, and actual applied hills."""

    steps: np.ndarray
    positions: Any
    before: Any
    after: Any
    forces: Any
    deposit_steps: np.ndarray
    heights: Any
    metadata: dict


@signal(tags=["bias"])
@arg_digest()
def well_tempered_history(
    positions,
    *,
    steps,
    pace: int,
    sigma,
    height,
    temperature,
    bias_factor: float,
    kernel: str = "gaussian",
    periodic: bool = False,
    history: HillHistory | None = None,
    skip_digestion: bool = False,
) -> HillHistory:
    """Replay an initially empty one-dimensional bias in time order.

    Supply a length at each consecutive integer step starting at zero.
    For periodic=True, supply angular observations in a full turn with
    the initial observation and every deposition present. Other observations
    may be sparse. Use the nearest image for each angular displacement.
    Deposit at pace, 2*pace, ... after evaluating the current energy and
    generalized force. For continuation include the saved boundary once
    and provide history. Recompute the entire prefix for validation.
    Use 'plumed_stretched' for PLUMED's ungridded finite kernel. The heights
    describe applied energy before any provider-specific output scaling.
    """
    axis = "rad" if periodic else "nm"
    force_unit = ENERGY + "/" + axis
    x = _magnitude(positions, "positions", axis, angular=periodic)
    width = _magnitude(sigma, "sigma", axis, angular=periodic)
    if width.ndim or width <= 0:
        _invalid("sigma", "one positive width")
    s = float(width)
    h = _positive(height, "height", ENERGY)
    temp = _positive(temperature, "temperature", "K")
    if (
        bias_factor is None
        or bias_factor <= 1
        or kernel not in ("gaussian", "plumed_stretched")
    ):
        _invalid("bias_factor", "a finite factor above one and a supported kernel")
    if x.shape != steps.shape or not len(x) or np.any(np.diff(steps) <= 0):
        _invalid("steps", "one observation per increasing step")
    params = dict(pace=pace, bias_factor=bias_factor, kernel=kernel, periodic=periodic)
    for k, v, unit in (
        ("temperature", temp, "K"),
        ("height", h, ENERGY),
        ("sigma", s, axis),
    ):
        params[k] = puw.quantity(v, unit)
    if history is not None:
        if not isinstance(history, HillHistory) or any(
            history.metadata.get(k) != v for k, v in params.items()
        ):
            _invalid("history", "the same hill schedule and kernel")
        prev = _magnitude(history.positions, "positions", axis, angular=periodic)
        boundary = prev[-1] - x[0]
        if periodic:
            boundary = (boundary + np.pi) % (2 * np.pi) - np.pi
        if steps[0] != history.steps[-1] or abs(boundary) > 1e-12:
            _invalid("history", "one common last step and coordinate")
        steps = np.concatenate((history.steps, steps[1:]))
        x = np.concatenate((prev, x[1:]))
    if (
        steps[0] != 0
        or np.any(np.diff(steps) <= 0)
        or (not periodic and np.any(np.diff(steps) != 1))
    ):
        _invalid("steps", "a complete history starting at zero")
    at = np.flatnonzero((steps > 0) & (steps % pace == 0))
    if len(at) != int(steps[-1]) // pace:
        _invalid("steps", "every scheduled deposition including across restarts")
    heights = np.zeros(len(at))
    before, after, forces = np.zeros((3, len(x)))
    cutoff = np.exp(-6.25)
    for i, q in enumerate(x):
        n = int(np.searchsorted(at, i))
        delta = q - x[at[:n]]
        if periodic:
            delta = (delta + np.pi) % (2 * np.pi) - np.pi
        u = 0.5 * (delta / s) ** 2
        terms = heights[:n] * np.exp(-u)
        if kernel == "plumed_stretched":
            terms = np.where(u < 6.25, terms / (1 - cutoff), 0)
            before[i] = np.sum(
                np.where(u < 6.25, terms - heights[:n] * cutoff / (1 - cutoff), 0)
            )
        else:
            before[i] = terms.sum()
        forces[i] = terms @ delta / s**2
        after[i] = before[i]
        if i and steps[i] % pace == 0:
            heights[n] = h * np.exp(
                -before[i] / ((R / 1000) * temp * (bias_factor - 1))
            )
            after[i] += heights[n]
    if history is not None:
        n = len(history.steps)
        if (
            not np.array_equal(history.deposit_steps, steps[at[at < n]])
            or not np.array_equal(
                _magnitude(history.heights, "height", ENERGY), heights[at < n]
            )
            or not np.array_equal(
                _magnitude(history.before, "before", ENERGY), before[:n]
            )
            or not np.array_equal(_magnitude(history.after, "after", ENERGY), after[:n])
            or not np.array_equal(
                _magnitude(history.forces, "forces", force_unit), forces[:n]
            )
        ):
            _invalid("history", "a complete reproducible prefix")
    params["attribution"] = record(
        "landscapemt.bias.well_tempered_history", ("well_tempered",)
    )
    return HillHistory(
        steps.copy(),
        puw.quantity(x.copy(), axis),
        puw.quantity(before, ENERGY),
        puw.quantity(after, ENERGY),
        puw.quantity(forces, force_unit),
        steps[at],
        puw.quantity(heights, ENERGY),
        params,
    )


@dataclass(frozen=True, eq=False)
class TorsionWeights:
    """Pre-deposition normalization c(t) and unnormalized log weights."""

    steps: np.ndarray
    offset: Any
    offset_after: Any
    log_weights: np.ndarray
    metadata: dict


@signal(tags=["bias"])
@arg_digest()
def torsion_log_weights(
    history: HillHistory, *, n_grid: int = 2048, skip_digestion: bool = False
) -> TorsionWeights:
    """Evaluate β(V-c) at the saved steps of a periodic well-tempered run.

    Integrate exp(βγV/(γ-1)) and exp(βV/(γ-1)) on a uniform full turn.
    Their log ratio is βc. Use the bias before each update, including at
    deposition steps. Check grid convergence and quasi-stationarity before
    using the weights. Select the intended time grid before normalization.
    """
    if not isinstance(history, HillHistory) or not history.metadata.get("periodic"):
        _invalid("history", "a periodic well-tempered history")
    p = history.metadata
    # Validate the recorded bias against its deposition stream.
    full = well_tempered_history(
        history.positions[-1:],
        steps=history.steps[-1:],
        history=history,
        **{
            key: p[key]
            for key in (
                "pace",
                "bias_factor",
                "kernel",
                "periodic",
                "sigma",
                "height",
                "temperature",
            )
        },
    )
    gamma = p["bias_factor"]
    kt = R * 0.001 * _positive(p["temperature"], "temperature", "K")
    sigma = _positive(p["sigma"], "sigma", "rad")
    if 2 * np.pi / n_grid > sigma / 2:
        _invalid("n_grid", "at least two intervals per hill width")
    grid = np.linspace(-np.pi, np.pi, n_grid, endpoint=False)
    surface = np.zeros_like(grid)
    centers = _magnitude(full.positions, "positions", "rad", angular=True)[
        np.searchsorted(full.steps, full.deposit_steps)
    ]
    shifts = [0.0]
    for q, h in zip(centers, _magnitude(full.heights, "height", ENERGY), strict=True):
        delta = (grid - q + np.pi) % (2 * np.pi) - np.pi
        hill = np.exp(-0.5 * (delta / sigma) ** 2)
        if p["kernel"] == "plumed_stretched":
            cutoff = np.exp(-6.25)
            hill = np.maximum(0.0, hill - cutoff) / (1 - cutoff)
        surface += h * hill
        b = surface / (kt * (gamma - 1))
        shifts.append(kt * (logsumexp(gamma * b) - logsumexp(b)))
    offset = np.array(shifts)[
        np.searchsorted(full.deposit_steps, full.steps, side="left")
    ]
    after = np.array(shifts)[
        np.searchsorted(full.deposit_steps, full.steps, side="right")
    ]
    logw = (_magnitude(full.before, "before", ENERGY) - offset) / kt
    return TorsionWeights(
        full.steps,
        puw.quantity(offset, ENERGY),
        puw.quantity(after, ENERGY),
        logw,
        dict(
            n_grid=n_grid,
            phase="before",
            temperature=p["temperature"],
            bias_factor=gamma,
            attribution=record(
                "landscapemt.bias.torsion_log_weights",
                ("well_tempered", "tiwary_parrinello_2015"),
            ),
        ),
    )
