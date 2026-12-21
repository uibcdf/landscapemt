"""Declare the shared MolSysSuite unit baseline without replacing an active policy."""

import pyunitwizard as puw

STANDARD_UNITS = [
    "nm",
    "ps",
    "K",
    "mole",
    "dalton",
    "e",
    "kJ/mol",
    "kJ/(mol*nm)",
    "kJ/(mol*nm**2)",
    "radians",
]

if not puw.configure.has_active_policy():
    if "pint" not in puw.configure.report()["loaded_libraries"]:
        puw.configure.set_pint_registry_cache(True)
    puw.configure.set_default_form("pint")
    puw.configure.set_default_parser("pint")
    puw.configure.set_standard_units(STANDARD_UNITS, provenance="landscapemt")

# Named fast-tracks do not alter active session policy.
puw.register_fast_track("nanometers", puw.unit("nm"))
puw.register_fast_track("picoseconds", puw.unit("ps"))
puw.register_fast_track("radians", puw.unit("radians"))
puw.register_fast_track("kj_per_mol", puw.unit("kJ/mol"))
