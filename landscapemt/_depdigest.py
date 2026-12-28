"""DepDigest configuration for LandscapeMT."""

from ._private.smonitor import LibraryNotFoundError

LIBRARIES = {
    "numpy": {"type": "hard", "pypi": "numpy", "conda": "numpy"},
    "scipy": {"type": "hard", "pypi": "scipy", "conda": "scipy"},
    "pyunitwizard": {
        "type": "hard",
        "pypi": None,
        "conda": "pyunitwizard",
        "channel": "uibcdf",
    },
    "argdigest": {
        "type": "hard",
        "pypi": None,
        "conda": "argdigest",
        "channel": "uibcdf",
    },
    "smonitor": {
        "type": "hard",
        "pypi": None,
        "conda": "smonitor",
        "channel": "uibcdf",
    },
    "depdigest": {
        "type": "hard",
        "pypi": None,
        "conda": "depdigest",
        "channel": "uibcdf",
    },
    "ackredit": {
        "type": "soft",
        "pypi": None,
        "conda": "ackredit",
        "channel": "uibcdf",
    },
    "molsysmt": {
        "type": "soft",
        "pypi": None,
        "conda": "molsysmt",
        "channel": "uibcdf",
    },
    "openmm": {
        "type": "soft",
        "pypi": "openmm",
        "conda": "openmm",
        "channel": "conda-forge",
    },
    "pymbar": {
        "type": "soft",
        "pypi": "pymbar",
        "conda": "pymbar",
        "channel": "conda-forge",
    },
}

MAPPING = {
    "MolecularSystem": "molsysmt",
    "Trajectory": "molsysmt",
}

SHOW_ALL_CAPABILITIES = True
EXCEPTION_CLASS = LibraryNotFoundError
