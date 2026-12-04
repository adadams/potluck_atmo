# Sphinx configuration for the potluck JAX pipeline's reference pages.
# Build with: python -m sphinx -b html docs/sphinx docs/sphinx/_build
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

project = "potluck"
author = "Arthur Adams"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx_autodoc_typehints",
]

# The docstrings are copied from notes/function_notes.md, which marks code with single
# backticks (Markdown); rendering those as literals keeps the text verbatim.
default_role = "literal"

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "member-order": "bysource",
}

# Shapes and types come from the annotations, so every argument and return is listed
# with its type even when the docstring does not describe it.
always_document_param_types = True
typehints_document_rtype = True
typehints_defaults = "comma"

html_theme = "alabaster"
