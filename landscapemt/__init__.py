"""LandscapeMT: Mapping the conformational free-energy landscape of molecular systems."""

# Ruff E402 is intentional: configure SMonitor before importing package modules.
# ruff: noqa: E402

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("landscapemt")
except PackageNotFoundError:  # pragma: no cover - source fallback before install
    try:
        from ._version import __version__
    except ImportError:
        __version__ = "0.1.0+unknown"

# 1. SMonitor provider setup (preserves any existing application policy).
from smonitor.integrations import ensure_configured as _ensure_smonitor_configured

from ._private.smonitor import (
    PACKAGE_ROOT as _SMONITOR_PACKAGE_ROOT,
)
from ._private.smonitor import (
    ArgumentError as ArgumentError,
)
from ._private.smonitor import (
    InsufficientOverlapError as InsufficientOverlapError,
)
from ._private.smonitor import (
    LandscapeMTError as LandscapeMTError,
)
from ._private.smonitor import (
    LandscapeMTWarning as LandscapeMTWarning,
)
from ._private.smonitor import (
    LibraryNotFoundError as LibraryNotFoundError,
)
from ._private.smonitor import (
    NumericalDivergenceError as NumericalDivergenceError,
)
from ._private.smonitor import (
    UnitContractError as UnitContractError,
)

_ensure_smonitor_configured(_SMONITOR_PACKAGE_ROOT)

# 2. PyUnitWizard baseline (applied only when no session policy is active).
# 3. DepDigest introspection and optional Ackredit attribution context.
from depdigest import get_info as _depdigest_get_info

from . import _pyunitwizard as _pyunitwizard  # noqa: F401
from ._ackredit import attribution as attribution


def dependency_info(format: str = "table"):
    """Return LandscapeMT's runtime dependency availability summary via DepDigest."""
    return _depdigest_get_info("landscapemt", format=format)


# 4. Scientific subpackages.
from . import (
    benchlab,
    bias,
    diagnostics,
    equilibrium,
    kinetics,
    rare_events,
    reweighting,
    sampling,
)

__all__ = [
    "ArgumentError",
    "InsufficientOverlapError",
    "LandscapeMTError",
    "LandscapeMTWarning",
    "LibraryNotFoundError",
    "NumericalDivergenceError",
    "UnitContractError",
    "__version__",
    "attribution",
    "benchlab",
    "bias",
    "dependency_info",
    "diagnostics",
    "equilibrium",
    "kinetics",
    "rare_events",
    "reweighting",
    "sampling",
]
