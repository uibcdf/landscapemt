"""SMonitor catalog helpers, exceptions, and warnings for LandscapeMT."""

from __future__ import annotations

from pathlib import Path

from smonitor.integrations.diagnostic import CatalogException, CatalogWarning

from .catalog import CODES, SIGNALS
from .meta import META

PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent


def emit_catalog(code: str, *, source: str, **extra):
    """Emit an owned diagnostic through SMonitor's catalog boundary."""
    from smonitor.integrations import emit_from_catalog

    if code not in CODES:
        raise KeyError(code)
    return emit_from_catalog(
        {
            "code": code,
            "level": "ERROR" if "-E" in code else "WARNING",
            "source": source,
        },
        package_root=PACKAGE_ROOT,
        meta=META,
        extra=extra,
    )


class LandscapeMTError(CatalogException):
    """Base catalog-backed error for LandscapeMT."""


class LandscapeMTWarning(CatalogWarning):
    """Base catalog-backed warning for LandscapeMT."""


class ArgumentError(LandscapeMTError, ValueError):
    """Error in a public LandscapeMT function argument."""

    def __init__(self, message=None, *, code="LMT-E001", **kwargs):
        super().__init__(message, code=code, **kwargs)


class UnitContractError(LandscapeMTError, TypeError):
    """Error when physical and bare/reduced unit boundaries are mixed improperly."""

    def __init__(self, message=None, *, code="LMT-E002", **kwargs):
        super().__init__(message, code=code, **kwargs)


class NumericalDivergenceError(LandscapeMTError, ValueError):
    """Error when a numerical integrator or solver produces non-finite states."""

    def __init__(self, message=None, *, code="LMT-E010", **kwargs):
        super().__init__(message, code=code, **kwargs)


class InsufficientOverlapError(LandscapeMTError, ValueError):
    """The sampled ensembles lack sufficient overlap for reweighting."""

    def __init__(self, message=None, *, code="LMT-E030", **kwargs):
        super().__init__(message, code=code, **kwargs)


class LibraryNotFoundError(LandscapeMTError, ImportError):
    """Error raised by DepDigest when an optional dependency is unavailable."""

    def __init__(
        self,
        message=None,
        *,
        code="LMT-E020",
        library=None,
        caller=None,
        extra=None,
        **kwargs,
    ):
        details = dict(extra or {})
        if library is not None:
            details.update(library=library, caller=caller)
        super().__init__(message, code=code, extra=details, **kwargs)


__all__ = [
    "ArgumentError",
    "CODES",
    "InsufficientOverlapError",
    "LandscapeMTError",
    "LandscapeMTWarning",
    "LibraryNotFoundError",
    "META",
    "NumericalDivergenceError",
    "PACKAGE_ROOT",
    "SIGNALS",
    "UnitContractError",
    "emit_catalog",
]
