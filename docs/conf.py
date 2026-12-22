"""Sphinx configuration for the clocksmith documentation."""

from importlib import metadata

project = "clocksmith"
author = "Nikolai Tennant and the Singh Lab, Brown University"
copyright = f"2026, {author}"
release = metadata.version("clocksmith")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinxarg.ext",
]
exclude_patterns = ["_build"]

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "anndata": ("https://anndata.readthedocs.io/en/stable", None),
}

html_theme = "furo"
html_title = "Clocksmith documentation"
html_baseurl = "https://nikolaitennant.com/clocksmith/"
# Keep generated pages compact. The manual links to the source repository.
html_copy_source = False
html_show_sourcelink = False
html_logo = "_static/clocksmith-wordmark.svg"
html_favicon = "_static/clocksmith-icon.svg"
html_static_path = ["_static"]
html_css_files = ["manual.css"]
html_theme_options = {
    "sidebar_hide_name": True,
    "navigation_with_keys": True,
    "light_css_variables": {
        "color-brand-primary": "#1f2a44",
        "color-brand-content": "#2b5c8a",
    },
    "dark_css_variables": {
        "color-brand-primary": "#8fb1d6",
        "color-brand-content": "#91c6f2",
    },
}
