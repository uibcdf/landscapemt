"""Optional scientific attribution with offline method bibliography.

Follows the MolSysSuite Ackredit client policy:
- Bibliographic declarations stay offline in host constants.
- Ackredit is imported lazily only when attribution is explicitly enabled.
- Contributes to the active application session via `capture`/`scope`/`register_item`/`track_item`.
- Preserves completed scientific results on provider absence or failure (emitting `LMT-W020`).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from importlib import import_module
from typing import Any

from depdigest import is_installed

from ._private.smonitor import emit_catalog

_ENABLED: ContextVar[bool] = ContextVar("landscapemt_attribution", default=False)

_EXECUTED_SOFTWARE: dict[str, tuple[str, str]] = {
    "metabasis": ("Metabasis", "https://git.uibcdf.org/MolI/metabasis"),
    "h5py": ("h5py", "https://www.h5py.org"),
    "molsysmt": ("MolSysMT", "https://github.com/uibcdf/molsysmt"),
    "scipy": ("SciPy", "https://scipy.org"),
    "openmm": ("OpenMM", "https://openmm.org"),
    "pymbar": ("PyMBAR", "https://github.com/choderalab/pymbar"),
    "netCDF4": ("netCDF4", "https://github.com/Unidata/netcdf4-python"),
}

# Verified bibliographic entries stored offline in LandscapeMT.
_REFERENCES: dict[str, dict[str, Any]] = {
    "tiwary_parrinello_2015": {
        "type": "article",
        "id": "doi:10.1021/jp504920s",
        "doi": "10.1021/jp504920s",
        "title": "A Time-Independent Free Energy Estimator for Metadynamics",
        "year": 2015,
        "authors": ["Tiwary, Pratyush", "Parrinello, Michele"],
    },
    "hummer_szabo": {
        "type": "article",
        "id": "doi:10.1073/pnas.071034098",
        "doi": "10.1073/pnas.071034098",
        "title": "Free energy reconstruction from nonequilibrium single-molecule pulling experiments",
        "year": 2001,
    },
    "well_tempered": {
        "type": "article",
        "id": "doi:10.1103/PhysRevLett.100.020603",
        "doi": "10.1103/PhysRevLett.100.020603",
        "title": "Well-Tempered Metadynamics: A Smoothly Converging and Tunable Free-Energy Method",
        "year": 2008,
    },
    "rovers_2025": {
        "type": "article",
        "id": "doi:10.1021/acs.jctc.5c00462",
        "doi": "10.1021/acs.jctc.5c00462",
        "title": "k-Nearest Neighbor Adaptive Sampling, a Simple Tool to Efficiently Explore Conformational Space",
        "year": 2025,
    },
    "shamsi_2018": {
        "type": "article",
        "id": "doi:10.1021/acs.jpcb.8b06521",
        "doi": "10.1021/acs.jpcb.8b06521",
        "title": "REinforcement Learning Based Adaptive SamPling: REAPing Rewards by Exploring Protein Conformational Landscapes",
        "year": 2018,
    },
    "perez_2020": {
        "id": "doi:10.1021/acs.jctc.0c00205",
        "type": "article",
        "title": "AdaptiveBandit: A Multi-armed Bandit Framework for Adaptive Sampling in Molecular Simulations",
        "doi": "10.1021/acs.jctc.0c00205",
        "authors": [
            "Pérez, Adrià",
            "Herrera-Nieto, Pablo",
            "Doerr, Stefan",
            "De Fabritiis, Gianni",
        ],
        "year": 2020,
    },
    "zimmerman_bowman_2015": {
        "id": "doi:10.1021/acs.jctc.5b00737",
        "type": "article",
        "title": "FAST Conformational Searches by Balancing Exploration/Exploitation Trade-Offs",
        "doi": "10.1021/acs.jctc.5b00737",
        "authors": ["Zimmerman, Maxwell I.", "Bowman, Gregory R."],
        "year": 2015,
    },
    "zimmerman_2018": {
        "id": "doi:10.1021/acs.jctc.8b00500",
        "type": "article",
        "title": "Choice of Adaptive Sampling Strategy Impacts State Discovery, Transition Probabilities, and the Apparent Mechanism of Conformational Changes",
        "doi": "10.1021/acs.jctc.8b00500",
        "authors": [
            "Zimmerman, Maxwell I.",
            "Porter, Justin R.",
            "Sun, Xianqiang",
            "Silva, Roseane R.",
            "Bowman, Gregory R.",
        ],
        "year": 2018,
    },
    "leimkuhler_matthews_2013": {
        "id": "doi:10.1063/1.4802990",
        "type": "article",
        "title": "Robust and efficient configurational molecular sampling via Langevin dynamics",
        "doi": "10.1063/1.4802990",
        "authors": ["Leimkuhler, Benedict", "Matthews, Charles"],
        "year": 2013,
    },
    "bussi_parrinello_2007": {
        "id": "doi:10.1103/PhysRevE.75.056707",
        "type": "article",
        "title": "Accurate sampling using Langevin dynamics",
        "doi": "10.1103/PhysRevE.75.056707",
        "authors": ["Bussi, Giovanni", "Parrinello, Michele"],
        "year": 2007,
    },
    "gjf_2013": {
        "id": "doi:10.1080/00268976.2012.760055",
        "type": "article",
        "title": "A simple and effective Verlet-type algorithm for simulating Langevin dynamics",
        "doi": "10.1080/00268976.2012.760055",
        "authors": ["Grønbech-Jensen, Niels", "Farago, Oded"],
        "year": 2013,
    },
    "velocity_verlet_1982": {
        "id": "doi:10.1063/1.442716",
        "type": "article",
        "title": "A computer simulation method for the calculation of equilibrium constants for the formation of physical clusters of molecules: Application to small water clusters",
        "doi": "10.1063/1.442716",
        "authors": [
            "Swope, William C.",
            "Andersen, Hans C.",
            "Berens, Peter H.",
            "Wilson, Kent R.",
        ],
        "year": 1982,
    },
    "muller_brown_1979": {
        "id": "doi:10.1007/BF00547608",
        "type": "article",
        "title": "Location of saddle points and minimum energy paths by a constrained simplex optimization procedure",
        "doi": "10.1007/BF00547608",
        "authors": ["Müller, Klaus", "Brown, Leo D."],
        "year": 1979,
    },
    "shirts_ferguson_2020": {
        "id": "doi:10.1021/acs.jctc.0c00077",
        "type": "article",
        "title": "Statistically Optimal Continuous Free Energy Surfaces from Biased Simulations and Multistate Reweighting",
        "doi": "10.1021/acs.jctc.0c00077",
        "authors": ["Shirts, Michael R.", "Ferguson, Andrew L."],
        "year": 2020,
    },
}


@contextmanager
def attribution():
    """Enable optional Ackredit recording for completed operations in the active session."""
    token = _ENABLED.set(True)
    try:
        yield
    finally:
        _ENABLED.reset(token)


def _build_entry(key: str) -> dict[str, Any]:
    software, sep, version = key.partition(":")
    if sep and software in _EXECUTED_SOFTWARE:
        title, url = _EXECUTED_SOFTWARE[software]
        item: dict[str, Any] = {
            "id": f"software:{software}:{version}",
            "type": "software",
            "title": title,
            "url": url,
            "version": version,
        }
        if software == "molsysmt":
            item["doi"] = "10.5281/zenodo.1298752"
            item["authors"] = ["Prada-Gracia, Diego", "Moreno-Vargas, Liliana M."]
        return item
    return deepcopy(_REFERENCES[key])


def _usage_role_and_context(
    key: str, item: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    software, sep, _ = key.partition(":")
    if sep and software in _EXECUTED_SOFTWARE:
        return "executed_software", {"software": software, "version": item["version"]}
    return "scientific_criterion", {}


def record(operation: str, methods: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """Return detached offline bibliography and optionally capture real Ackredit usage."""
    from . import __version__

    unique_methods = tuple(dict.fromkeys(methods))
    entries = [_build_entry(m) for m in unique_methods]
    payload: dict[str, Any] = {
        "operation": operation,
        "producer": "LandscapeMT",
        "version": __version__,
        "references": entries,
    }
    if _ENABLED.get():
        try:
            if is_installed("ackredit"):
                provider = import_module("ackredit")
                with provider.capture(
                    operation,
                    context={"producer": "LandscapeMT", "version": __version__},
                ) as run:
                    with provider.scope(operation):
                        for method, item in zip(unique_methods, entries, strict=True):
                            provider.register_item(**item)
                            role, ctx = _usage_role_and_context(method, item)
                            provider.track_item(item["id"], roles=[role], context=ctx)
                payload["ackredit"] = run.attribution.to_dict()
        except Exception as exc:
            emit_catalog(
                "LMT-W020",
                source="landscapemt.attribution",
                exception_type=type(exc).__name__,
            )
    return payload
