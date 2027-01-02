"""Convert physical inputs to finite real arrays in an explicit target unit."""

import numpy as np
import pyunitwizard as puw

from .arguments import _invalid
from .smonitor import ArgumentError, UnitContractError


def _magnitude(value, name, unit, *, angular=False):
    # Some unit systems treat radians as dimensionless. Conversion alone
    # cannot distinguish an angle from a probability or k from an energy.
    try:
        if isinstance(value, str):
            value = puw.quantity(value)
        if not puw.is_quantity(value):
            raise TypeError
        if angular:
            angles = ("radian", "degree")
            allowed = (
                angles
                if name != "stiffness"
                else (
                    f"{energy}/{angle}**2"
                    for energy in ("kJ/mol", "kcal/mol", "J/mol")
                    for angle in angles
                )
            )
            if not any(puw.has_unit(value, u) for u in allowed):
                raise TypeError
        raw = puw.get_value(value)
        if np.ma.is_masked(raw) or np.asarray(raw).dtype.kind not in "fiu":
            _invalid(name, "unmasked real numbers")
        result = np.asarray(puw.get_value(value, to_unit=unit), dtype=np.float64)
    except ArgumentError:
        raise
    except (TypeError, ValueError, ArithmeticError, AttributeError, SyntaxError) as exc:
        raise UnitContractError(
            extra={
                "argument": name,
                "reason": f"expected a physical quantity in units compatible with {unit}",
            }
        ) from exc
    if not np.all(np.isfinite(result)):
        _invalid(name, "finite values")
    return result
