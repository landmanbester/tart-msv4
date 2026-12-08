"""Sphinx configuration: every page is generated.

The home page comes from ``README.md``, the command reference from the Typer app's help strings, the
Python reference from docstrings, and the glossary from ``GLOSSARY.md``. This file writes those pages,
and the index and API pages that arrange them, from the settings below; nothing under ``docs/`` is
written by hand.
"""

import importlib
import os
import sys
from importlib.metadata import version as package_version
from pathlib import Path

from sphinx.application import Sphinx

# --- Project settings: fill these in --------------------------------------------------------------
PROJECT = "tart-msv4"  # distribution name, as in pyproject.toml
AUTHOR = "Landman Bester"
REPO = "https://github.com/landmanbester/tart-msv4"  # README links to repo files are rewritten to point here
# The modules the Python API page documents, each recursively. Name subpackages rather than a package
# that holds files which do not import (code templates), and leave out generated code (hip-cargo's cli/).
API = ["tart_msv4"]
# The Typer app, as "module:attribute", and the command users type. CLI = None for a library without
# a command line; command_page.py (and Typer) are then not needed.
CLI: str | None = None
COMMAND = ""
ENV_PREFIX = ""  # e.g. "MYTOOL_": tabulate "MYTOOL_X: text" docstring paragraphs as environment variables
# Heavy or platform-only imports autodoc should fake (GPU stacks, compiled extensions). Keep the
# matching --no-install-package flags in .readthedocs.yaml and the CI docs step in sync with this.
MOCK_IMPORTS: list[str] = []
# Link the types in signatures to their own docs: add the libraries the API's signatures mention.
INTERSPHINX = {
    "python": "https://docs.python.org/3",
    "numpy": "https://numpy.org/doc/stable",
    "xarray": "https://docs.xarray.dev/en/stable",
}
# Hand-written pages (a tutorial, a how-to), as paths under docs/ without the suffix. Only when the user
# asks for one: the docs are otherwise a generated reference.
EXTRA_PAGES: list[str] = []
# -------------------------------------------------------------------------------------------------

DOCS = Path(__file__).parent
ROOT = DOCS.parent
sys.path.insert(0, str(DOCS))
import glossary_page  # noqa: E402  (lives next to this file)
import readme_page  # noqa: E402


def _write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` only when it changed, so a live-reload server does not rebuild forever."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _api_page(modules: list[str]) -> str:
    entries = "".join(f"   {module}\n" for module in modules)
    directive = ".. autosummary::\n   :toctree: _generated\n   :recursive:\n\n"
    return f"# Python API\n\n```{{eval-rst}}\n{directive}{entries}```\n"


def _index_page(pages: list[str]) -> str:
    entries = "".join(f"{page}\n" for page in pages)
    return f"```{{include}} readme.md\n```\n\n```{{toctree}}\n:hidden:\n:caption: Reference\n\n{entries}```\n"


_write(DOCS / "readme.md", readme_page.render(ROOT / "README.md", REPO))
pages = [*EXTRA_PAGES]
if CLI:
    import command_page

    _module, _, _attribute = CLI.partition(":")
    _app = getattr(importlib.import_module(_module), _attribute)
    _write(DOCS / "reference" / "command.md", command_page.render(_app, COMMAND, ENV_PREFIX))
    pages.append("reference/command")
_write(DOCS / "reference" / "api.md", _api_page(API))
pages.append("reference/api")
if (ROOT / "GLOSSARY.md").exists():
    _write(DOCS / "glossary.md", glossary_page.render(ROOT / "GLOSSARY.md"))
    pages.append("glossary")
_write(DOCS / "index.md", _index_page(pages))

project = PROJECT
author = AUTHOR
release = package_version(PROJECT)
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_llms_txt",
    "field_tables",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
# The docs are a quick read for people: only the pages written above build. Agent records under docs/
# (ADRs, design notes, plans, wikis, whatever the folder is called) stay out without being named.
# readme.md is not listed: index.md includes it.
include_patterns = ["index.md", "reference/**", *(f"{page}.*" for page in pages)]
exclude_patterns = ["_build"]
templates_path = ["_templates"]

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True, "ignore-module-all": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Show defaults as written (``xp=np``), not as their repr (which can leak a path on the build machine).
autodoc_preserve_defaults = True
autodoc_mock_imports = MOCK_IMPORTS
napoleon_google_docstring = True
napoleon_numpy_docstring = False
# A class's "Attributes:" section becomes one Variables table (field_tables.py) instead of an entry per
# attribute, which would duplicate the entries autodoc writes for NamedTuple fields.
napoleon_use_ivar = True

intersphinx_mapping = {name: (url, None) for name, url in INTERSPHINX.items()}

html_theme = "furo"
html_title = f"{PROJECT} {release}"
html_show_sphinx = False
html_static_path = ["_static"]
html_css_files = ["tables.css"]
# Furo shows API names in red; dark green and purple are calmer.
html_theme_options = {
    "light_css_variables": {"color-api-pre-name": "#2e6b3a", "color-api-name": "#6a3d9a"},
    "dark_css_variables": {"color-api-pre-name": "#8fcf9b", "color-api-name": "#c9a7ef"},
}
# Read the Docs sets the canonical URL, so llms.txt links resolve to the published version.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")


def _skip_field_aliases(app: Sphinx, what: str, name: str, obj: object, skip: bool, options: object) -> bool | None:
    """Leave out NamedTuple fields' "Alias for field number N" entries: the Attributes table covers them."""
    return True if (getattr(obj, "__doc__", None) or "").startswith("Alias for field number") else None


def setup(app: Sphinx) -> None:
    app.connect("autodoc-skip-member", _skip_field_aliases)
