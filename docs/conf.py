"""Конфигурация Sphinx для документации проекта cv-pipeline."""
import os
import sys

# Корень проекта — чтобы Sphinx мог импортировать пакеты src.*
sys.path.insert(0, os.path.abspath(".."))

project = "cv-pipeline"
author = "cv-pipeline"
copyright = "2026, cv-pipeline"

version = "0.1.0"
release = version

extensions = [
    "sphinx.ext.autodoc",          # автодокументирование по docstrings
    "sphinx.ext.autosummary",      # сводные таблицы
    "sphinx.ext.napoleon",         # поддержка Google/NumPy docstrings
    "sphinx.ext.viewcode",         # ссылки "view source"
    "sphinx.ext.intersphinx",      # ссылки на доки Python/зависимостей
]

# Napoleon: стиль docstrings — Google
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_use_ivar = True

# Autodoc: подключаем docstrings членов классов и аннотации
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autoclass_content = "class"

# Autosummary
autosummary_generate = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = "cv-pipeline documentation"

language = "ru"