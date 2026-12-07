# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))

# -- Project information -----------------------------------------------------
import os

import mo_gymnasium


project = "MO-Gymnasium"
copyright = "2023"
author = "Farama Foundation"

# The full version, including alpha/beta/rc tags
release = mo_gymnasium.__version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.githubpages",
    "myst_parser",
    "sphinx_github_changelog",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# Napoleon settings
napoleon_use_ivar = True
napoleon_use_admonition_for_references = True
# See https://github.com/sphinx-doc/sphinx/issues/9119
napoleon_custom_sections = [("Returns", "params_style")]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "celshast"
html_title = "MO-Gymnasium Documentation"
html_baseurl = "https://mo-gymnasium.farama.org"
html_copy_source = False
html_favicon = "_static/img/favicon.svg"
html_theme_options = {
    "light_logo": "img/MO-Gymnasium.svg",
    "dark_logo": "img/MO-Gymnasium-white.svg",
    "description": "MO-Gymnasium is a standardized API and a suite of environments for multi-objective reinforcement learning (MORL)",
    "image": "img/MO-Gymnasium-github.png",
    "versioning": True,
    "source_repository": "https://github.com/Farama-Foundation/MO-Gymnasium/",
    "source_branch": "main",
    "source_directory": "docs/",
}

html_static_path = ["_static"]
html_css_files = []

# -- Generate Changelog -------------------------------------------------

sphinx_github_changelog_token = os.environ.get("SPHINX_GITHUB_CHANGELOG_TOKEN")


# -- Link check (`python docs/_scripts/linkcheck.py`) ---------------------------

linkcheck_timeout = 30
linkcheck_retries = 2
# GitHub renders line and heading anchors with JavaScript, so they can't be checked
linkcheck_anchors_ignore_for_url = [r"https://github\.com/"]
# These sites block automated requests (403 or dropped connections), though the pages exist
linkcheck_ignore = [
    r"https://dl\.acm\.org/",
    r"https://iwaponline\.com/",
    r"https://www\.researchgate\.net/",
    r"https://www\.sciencedirect\.com/",
]
