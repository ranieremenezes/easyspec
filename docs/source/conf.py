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
import datetime
import os
import sys
# Document the easyspec code of this repository (src/ folder, two levels above docs/source), and NOT an easyspec version installed
# with pip (e.g. the one on PyPI), which may be older than the code on GitHub:
sys.path.insert(0, os.path.abspath('../../src'))
os.environ.setdefault('EASYSPEC_NO_BANNER', '1')   # no CBPF banner in the build log when Sphinx imports easyspec


# -- Project information -----------------------------------------------------

project = 'easyspec'
copyright = f'2025–{datetime.date.today().year}, Raniere de Menezes'
author = 'Raniere de Menezes'

# The full version, from the git tags (setuptools_scm, as in the package itself): e.g. 1.3.0.6.dev3+gabc1234 for the code three
# commits after the tag v1.3.0.5. The documentation describes the code of this repository, which may be newer than the last release.
# Without the git history and tags (e.g. a shallow clone, see .readthedocs.yaml), setuptools_scm gives a meaningless 0.1.devN.
try:
    from setuptools_scm import get_version
    release = get_version(root='../..', relative_to=__file__)
    if release.startswith('0.1.dev'):
        raise ValueError('no version tag found')
except Exception:
    release = 'development version (GitHub main)'
version = release.split('+')[0]


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.duration',
    'sphinx.ext.doctest',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode'
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# Packages that are not needed to read the docstrings are "mocked" (replaced by dummy modules), so that the build does not
# fail if they cannot be installed on Read the Docs. Add here any new heavy dependency imported by easyspec:
autodoc_mock_imports = ['ccdproc', 'emcee', 'corner', 'dust_extinction', 'photutils']

autodoc_member_order = 'bysource'  # functions listed in the same order as in the code
autodoc_default_options = {'members': True, 'undoc-members': True, 'show-inheritance': True}

# Links to the documentation of other packages (e.g. numpy.ndarray or astropy.table.Table in the docstrings)
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'astropy': ('https://docs.astropy.org/en/stable/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
    'photutils': ('https://photutils.readthedocs.io/en/stable/', None),
}

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'alabaster'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []