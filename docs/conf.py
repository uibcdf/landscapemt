"""Sphinx configuration for LandscapeMT documentation."""

from __future__ import annotations

import landscapemt

project = "LandscapeMT"
author = "UIBCDF Lab"
copyright = "2026, UIBCDF Lab"
release = landscapemt.__version__

extensions = [
    "myst_nb",
    "sphinx.ext.mathjax",
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
]

# Render reviewed notebook outputs statically without re-running engines on build.
nb_execution_mode = "off"

source_suffix = {
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

root_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

html_theme = "pydata_sphinx_theme"
html_title = "LandscapeMT"
html_theme_options = {
    "github_url": "https://github.com/uibcdf/landscapemt",
    "show_toc_level": 2,
    "navigation_with_keys": False,
}
