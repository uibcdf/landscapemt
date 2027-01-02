"""DepDigest configuration for LandscapeMT."""

from ._private.smonitor import LibraryNotFoundError

DOC_URL = "https://git.uibcdf.org/MolI/landscapemt/src/branch/main/README.md"

LIBRARIES = {
    "numpy": {"type": "hard", "pypi": "numpy", "conda": "numpy"},
    "scipy": {"type": "hard", "pypi": "scipy", "conda": "scipy"},
    "pyunitwizard": {
        "type": "hard",
        "pypi": None,
        "conda": "pyunitwizard",
        "conda_channel": "uibcdf",
    },
    "argdigest": {
        "type": "hard",
        "pypi": None,
        "conda": "argdigest",
        "conda_channel": "uibcdf",
    },
    "smonitor": {
        "type": "hard",
        "pypi": None,
        "conda": "smonitor",
        "conda_channel": "uibcdf",
    },
    "depdigest": {
        "type": "hard",
        "pypi": None,
        "conda": "depdigest",
        "conda_channel": "uibcdf",
    },
    "ackredit": {
        "type": "soft",
        "pypi": None,
        "conda": "ackredit",
        "conda_channel": "uibcdf",
    },
    "molsysmt": {
        "type": "soft",
        "pypi": None,
        "conda": "molsysmt",
        "conda_channel": "uibcdf",
    },
    # Development integration via a separately installed source build.
    "metabasis": {"type": "soft", "pypi": None, "conda": None},
    "h5py": {"type": "soft", "pypi": "h5py", "conda": "h5py", "channel": "conda-forge"},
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
    "netCDF4": {
        "type": "soft",
        "pypi": "netCDF4",
        "conda": "netcdf4",
        "channel": "conda-forge",
    },
}

MAPPING = {
    "MolecularSystem": "molsysmt",
    "Trajectory": "molsysmt",
}

SHOW_ALL_CAPABILITIES = True
EXCEPTION_CLASS = LibraryNotFoundError
