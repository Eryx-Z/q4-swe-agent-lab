#!/usr/bin/env python3
"""Permissive SPDX license normalization and Python 3.10+ 4-quadrant ecosystem taxonomy."""
from __future__ import annotations

import re
from typing import Any, Sequence

from q4_swe_lab.data.leakage_guard import normalize_repo_name

QUADRANT_TARGET_WEIGHTS: dict[str, float] = {
    "web_typing": 0.35,
    "async_http": 0.25,
    "cli_render": 0.20,
    "ast_devtools": 0.20,
}

PERMISSIVE_LICENSE_WHITELIST: frozenset[str] = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "PSF-2.0",
    }
)

_PERMISSIVE_ALIAS_MAP: dict[str, str] = {
    "mit": "MIT",
    "mit license": "MIT",
    "mit-0": "MIT",
    "the mit license": "MIT",
    "the mit license (mit)": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache software license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd 2-clause": "BSD-2-Clause",
    'bsd 2-clause "simplified" license': "BSD-2-Clause",
    "bsd 2-clause simplified license": "BSD-2-Clause",
    "bsd-2-clause-freebsd": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    'bsd 3-clause "new" or "revised" license': "BSD-3-Clause",
    "bsd 3-clause new or revised license": "BSD-3-Clause",
    "bsd-3-clause-clear": "BSD-3-Clause",
    "isc": "ISC",
    "isc license": "ISC",
    "psf-2.0": "PSF-2.0",
    "python-2.0": "PSF-2.0",
    "psf": "PSF-2.0",
    "python software foundation license": "PSF-2.0",
    "python software foundation license 2.0": "PSF-2.0",
}

_COPYLEFT_REJECT_RE = re.compile(
    r"\b(?:a?gpl|lgpl|gnu\s+(?:affero\s+|lesser\s+)?general\s+public|sspl|mpl|epl|eupl|cc-by-nc|proprietary)\b",
    re.IGNORECASE,
)

_SCIENTIFIC_REPO_TOKENS: frozenset[str] = frozenset(
    {
        "scipy", "numpy", "astropy", "matplotlib", "sklearn", "scikit-learn",
        "pandas", "sympy", "xarray", "dask", "numba", "biopython", "obspy",
        "pyvista", "sunpy", "statsmodels", "geopandas", "rasterio", "shapely",
        "cartopy", "pymc", "arviz", "h5py", "zarr", "iris", "pvlib", "metpy",
        "mdanalysis", "rdkit", "ase",
    }
)
_WEB_TYPING_TOKENS: frozenset[str] = frozenset(
    {
        "pydantic", "starlette", "litestar", "sanic", "falcon", "flask", "werkzeug",
        "django", "marshmallow", "attrs", "cattrs", "msgspec", "strawberry", "graphene",
        "spectree", "connexion", "apispec", "openapi", "wtforms", "cerberus", "typeguard",
        "beartype", "dacite", "mashumaro", "sqlalchemy", "alembic", "peewee", "tortoise",
        "sqlmodel", "drf", "rest_framework", "pyramid", "bottle", "quart", "chalice",
    }
)
_ASYNC_HTTP_TOKENS: frozenset[str] = frozenset(
    {
        "aiohttp", "anyio", "trio", "urllib3", "yarl", "multidict", "websockets",
        "wsproto", "httpcore", "h11", "h2", "hypercorn", "uvicorn", "gunicorn",
        "tenacity", "stamina", "backoff", "boto3", "botocore", "aiobotocore",
        "aiofiles", "aiomysql", "aiopg", "asyncpg", "motor", "redis", "celery",
        "kombu", "dramatiq", "httpretty", "responses", "respx", "vcrpy", "grpc",
    }
)
_CLI_RENDER_TOKENS: frozenset[str] = frozenset(
    {
        "click", "typer", "textual", "prompt_toolkit", "pygments", "jinja", "jinja2",
        "mako", "markdown", "mistune", "markdown_it", "docutils", "sphinx", "mkdocs",
        "tabulate", "tqdm", "colorama", "termcolor", "blessed", "urwid", "asciimatics",
        "loguru", "structlog", "prettytable", "humanize", "arrow", "pendulum", "fire",
        "cement", "cliff", "argcomplete",
    }
)
_AST_DEVTOOLS_TOKENS: frozenset[str] = frozenset(
    {
        "pytest", "mypy", "pyright", "pylint", "flake8", "black", "isort", "ruff",
        "libcst", "parso", "jedi", "astroid", "rope", "bandit", "coverage", "tox",
        "nox", "pip", "packaging", "poetry", "pdm", "hatch", "setuptools", "wheel",
        "build", "virtualenv", "pipenv", "pre_commit", "pre-commit", "yamllint",
        "sqlfluff", "hypothesis", "faker", "factory_boy", "freezegun", "pluggy",
    }
)


def normalize_license(raw: Any) -> str | None:
    """Normalize a raw license string into one of the 6 permissive SPDX IDs, or None."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or _COPYLEFT_REJECT_RE.search(s):
        return None
    low = re.sub(r"\s+", " ", s.lower()).strip()
    if low in {"other", "noassertion", "unknown", "none", "unlicensed", "custom"}:
        return None
    if low in _PERMISSIVE_ALIAS_MAP:
        return _PERMISSIVE_ALIAS_MAP[low]
    for spdx in PERMISSIVE_LICENSE_WHITELIST:
        if low == spdx.lower():
            return spdx
    return None


def is_permissive_license(raw: Any) -> tuple[bool, str]:
    """Return (allowed, normalized_or_reason). Strictly rejects copyleft/unknown licenses."""
    if raw is None or not str(raw).strip():
        return False, "rejected:missing_or_empty"
    s = str(raw).strip()
    if _COPYLEFT_REJECT_RE.search(s):
        return False, f"rejected:copyleft({s})"
    norm = normalize_license(s)
    if norm in PERMISSIVE_LICENSE_WHITELIST:
        return True, norm
    return False, f"rejected:non_whitelisted({s})"


def classify_ecosystem_quadrant(
    repo: str,
    problem_statement: str = "",
    patch_files: Sequence[str] = (),
) -> str:
    """Classify a Python repository/task into one of 4 modern quadrants or 'scientific'."""
    norm_full, short_name = normalize_repo_name(repo)
    repo_toks = set(re.split(r"[/._-]+", f"{norm_full}/{short_name}".lower()))
    repo_low = norm_full.lower()

    if (repo_toks & _SCIENTIFIC_REPO_TOKENS) or any(
        sc in repo_low for sc in ("astro", "scipy", "numpy", "scikit", "geo", "bio", "chem", "quantum")
    ):
        return "scientific"
    if repo_toks & _WEB_TYPING_TOKENS:
        return "web_typing"
    if repo_toks & _ASYNC_HTTP_TOKENS:
        return "async_http"
    if repo_toks & _CLI_RENDER_TOKENS:
        return "cli_render"
    if repo_toks & _AST_DEVTOOLS_TOKENS:
        return "ast_devtools"

    blob = f"{norm_full} {' '.join(patch_files)} {problem_statement[:600]}".lower()
    if any(kw in blob for kw in ("ndarray", "dataframe", "xarray", "matplotlib", "scipy", "crs", "shapely")):
        return "scientific"
    if any(kw in blob for kw in ("pydantic", "basemodel", "openapi", "swagger", "jsonschema", "asgi", "wsgi", "typevar", "typeddict", "dataclass", "serializer", "graphql")):
        return "web_typing"
    if any(kw in blob for kw in ("async def", "asyncio", "anyio", "trio", "websocket", "http", "urllib", "socket", "grpc", "retry")):
        return "async_http"
    if any(kw in blob for kw in ("argparse", "click", "terminal", "ansi", "console", "markdown", "template", "logging", "cli")):
        return "cli_render"
    return "ast_devtools"
