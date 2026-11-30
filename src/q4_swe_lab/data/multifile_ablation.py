#!/usr/bin/env python3
"""Unified-Diff Per-File Splitting & Single-File Gold Ablation Engine.

Determines whether a multi-file software engineering bug fix is a *true coupled*
multi-file problem rather than a trivially decomposable patch:
  1. Splits a unified `git diff` cleanly into independently `git apply`-able
     single-file patches (`split_unified_diff_by_file`).
  2. Filters heavy native-build dependencies (`is_heavy_dependency_spec`) for
     reproducible lightweight Python sandboxes.
  3. Runs a 3-stage verification protocol using an injectable `PatchEvaluator`
     callback:
       (a) `empty_resolved == False` (tests reproduce the bug at base commit)
       (b) `full_gold_resolved == True` (full gold patch passes FAIL_TO_PASS + PASS_TO_PASS)
       (c) Single-file gold ablation: applies each modified `.py` file's hunk in
           isolation. Marks `true_coupled_multifile = True` strictly when EVERY
           single-file subset cleanly applies (`patch_apply_ok`), completes without
           infrastructure error or timeout, and FAILS `FAIL_TO_PASS`.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from q4_swe_lab.data.leakage_guard import extract_patch_files

HEAVY_NATIVE_PACKAGES: frozenset[str] = frozenset(
    {
        "scipy",
        "numpy",
        "pandas",
        "matplotlib",
        "scikit-learn",
        "sklearn",
        "astropy",
        "numba",
        "pyarrow",
        "tensorflow",
        "pytorch",
        "torch",
        "pillow",
        "cryptography",
        "lxml",
        "grpcio",
        "gdal",
        "rasterio",
        "cartopy",
        "qiskit",
        "pymc",
        "rdkit",
        "openmm",
        "opencv",
        "cupy",
        "dask",
        "vaex",
        "polars",
        "pydantic-core",
        "uvloop",
        "cython",
        "shapely",
        "geopandas",
        "biopython",
        "obspy",
        "sunpy",
        "pyvista",
        "vtk",
        "h5py",
        "netcdf4",
        "spacy",
        "tokenizers",
    }
)

_DIFF_GIT_HEADER_RE = re.compile(r'^diff --git (?:"?a/([^"\n]+)"?) (?:"?b/([^"\n]+)"?)\s*$')


@dataclass(frozen=True)
class PatchEvalOutcome:
    """Outcome of applying a candidate patch and running targeted verification tests."""

    resolved: bool
    patch_apply_ok: bool = True
    infra_error: bool = False
    timed_out: bool = False
    exit_code: int = 0
    note: str = ""


@dataclass(frozen=True)
class MultiFileAblationReport:
    """Structured result of empty, full-gold, and per-file gold ablation checks."""

    instance_id: str
    modified_py_files: tuple[str, ...]
    empty_resolved: bool
    full_gold_resolved: bool
    calibrated: bool
    true_coupled_multifile: bool
    per_file_outcomes: dict[str, PatchEvalOutcome] = field(default_factory=dict)
    rejection_reason: str | None = None


PatchEvaluator = Callable[[str, str], PatchEvalOutcome]


def split_unified_diff_by_file(patch_text: str) -> dict[str, str]:
    """Split a unified git diff into `{rel_filepath: single_file_diff}` blocks.

    Every emitted value is an independently `git apply`-able unified diff for that single file,
    preserving exact hunk lines, mode headers, and trailing newline semantics.
    """
    if not (patch_text or "").strip():
        return {}

    blocks: list[tuple[str, list[str]]] = []
    cur_path: str | None = None
    cur_lines: list[str] = []

    for ln in patch_text.splitlines(keepends=True):
        if ln.startswith("diff --git "):
            if cur_path is not None and cur_lines:
                blocks.append((cur_path, cur_lines))
            cur_lines = [ln]
            m = _DIFF_GIT_HEADER_RE.match(ln.rstrip("\r\n"))
            if m:
                a_p, b_p = m.group(1), m.group(2)
                cur_path = b_p if b_p != "/dev/null" else a_p
            else:
                parts = ln.strip().split()
                raw_b = parts[-1] if len(parts) >= 4 else ""
                cur_path = raw_b[2:] if raw_b.startswith("b/") else raw_b
            if cur_path:
                cur_path = cur_path.lstrip("./")
        else:
            if cur_lines:
                if ln.startswith("+++ b/"):
                    cand = ln[len("+++ b/") :].strip().strip('"').lstrip("./")
                    if cand:
                        cur_path = cand
                elif ln.startswith("--- a/") and (not cur_path or cur_path == "/dev/null"):
                    cand = ln[len("--- a/") :].strip().strip('"').lstrip("./")
                    if cand:
                        cur_path = cand
                cur_lines.append(ln)

    if cur_path is not None and cur_lines:
        blocks.append((cur_path, cur_lines))

    by_file: dict[str, str] = {}
    for fp, lines in blocks:
        body = "".join(lines)
        if not body.endswith("\n"):
            body += "\n"
        if fp in by_file:
            by_file[fp] += body
        else:
            by_file[fp] = body
    return by_file


def parse_test_list(raw: Any) -> list[str]:
    """Parse `FAIL_TO_PASS` or `PASS_TO_PASS` from list or JSON-encoded string."""
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass
        return [ln.strip() for ln in s.splitlines() if ln.strip()]
    return []


def is_heavy_dependency_spec(install_config: Mapping[str, Any] | str | None) -> bool:
    """Return True if an install specification pulls heavy compiled native packages."""
    if install_config is None:
        return False
    blob = (
        json.dumps(install_config, sort_keys=True)
        if isinstance(install_config, Mapping)
        else str(install_config)
    ).lower()
    for pkg in HEAVY_NATIVE_PACKAGES:
        if re.search(rf"(?<![a-z0-9_-]){re.escape(pkg)}(?![a-z0-9_-])", blob):
            return True
    return False


def verify_coupled_multifile_task(
    instance_id: str,
    gold_patch: str,
    evaluator: PatchEvaluator,
) -> MultiFileAblationReport:
    """Run empty -> full-gold -> fail-closed single-file ablation protocol.

    `evaluator(patch_text, stage_name)` executes the patch inside an isolated test
    sandbox and returns a `PatchEvalOutcome`.
    """
    by_file = split_unified_diff_by_file(gold_patch)
    py_files = tuple(
        sorted(p for p in (by_file.keys() or extract_patch_files(gold_patch)) if p.endswith(".py"))
    )

    empty_out = evaluator("", "empty")
    if empty_out.infra_error or empty_out.timed_out:
        return MultiFileAblationReport(
            instance_id=instance_id,
            modified_py_files=py_files,
            empty_resolved=empty_out.resolved,
            full_gold_resolved=False,
            calibrated=False,
            true_coupled_multifile=False,
            rejection_reason="empty_stage_infra_or_timeout",
        )
    if empty_out.resolved:
        return MultiFileAblationReport(
            instance_id=instance_id,
            modified_py_files=py_files,
            empty_resolved=True,
            full_gold_resolved=False,
            calibrated=False,
            true_coupled_multifile=False,
            rejection_reason="empty_patch_already_passes",
        )

    gold_out = evaluator(gold_patch, "full_gold")
    if not gold_out.patch_apply_ok or gold_out.infra_error or gold_out.timed_out or not gold_out.resolved:
        return MultiFileAblationReport(
            instance_id=instance_id,
            modified_py_files=py_files,
            empty_resolved=False,
            full_gold_resolved=gold_out.resolved,
            calibrated=False,
            true_coupled_multifile=False,
            rejection_reason="full_gold_failed_or_infra_error",
        )

    if len(py_files) < 2:
        return MultiFileAblationReport(
            instance_id=instance_id,
            modified_py_files=py_files,
            empty_resolved=False,
            full_gold_resolved=True,
            calibrated=True,
            true_coupled_multifile=False,
            rejection_reason=None,
        )

    per_file: dict[str, PatchEvalOutcome] = {}
    all_clean_fail = True
    rejection: str | None = None
    for fp in py_files:
        single_diff = by_file.get(fp, "")
        if not single_diff.strip():
            all_clean_fail = False
            rejection = f"missing_single_file_diff:{fp}"
            continue
        out = evaluator(single_diff, f"ablate:{fp}")
        per_file[fp] = out
        # Fail-closed: any apply failure, infra error, timeout, or single-file pass disqualifies coupling
        if not out.patch_apply_ok or out.infra_error or out.timed_out:
            all_clean_fail = False
            rejection = rejection or f"ablation_invalid:{fp}"
        elif out.resolved:
            all_clean_fail = False
            rejection = rejection or f"single_file_sufficient:{fp}"

    return MultiFileAblationReport(
        instance_id=instance_id,
        modified_py_files=py_files,
        empty_resolved=False,
        full_gold_resolved=True,
        calibrated=True,
        true_coupled_multifile=all_clean_fail,
        per_file_outcomes=per_file,
        rejection_reason=rejection,
    )
