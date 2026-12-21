"""LandscapeMT: Mapping the conformational free-energy landscape of molecular systems."""

from . import _pyunitwizard as _pyunitwizard  # noqa: F401
from . import benchlab

try:
    from ._version import __version__
except ImportError:  # pragma: no cover - editable fallback before build
    __version__ = "0.1.0+unknown"

__all__ = ["__version__", "benchlab"]
