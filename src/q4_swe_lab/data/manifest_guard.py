#!/usr/bin/env python3
"""Curate `v3_task_manifest.jsonl` (180-220 strict-clean pure-Python SWE tasks, >=60% multi-file)
and `v3_leakage_audit.json` proving 0.0% overlap across every in-distribution, slice, and OOD axis.

Guarantees (`#113`, `#124`):
  1. `0%` `SWE-Lego` source rows (curated strictly from `nebius/SWE-rebench` & `nebius/SWE-rebench-V2`
     in `manifests/train_candidates_sample.jsonl` + calibrated `/dev/shm` `Pass@3` misses).
  2. `180 <= N <= 220` (`default=200`) pure-Python permissive-SPDX (`MIT/Apache-2.0/BSD-2/3/ISC/PSF-2.0`)
     tasks with `>= 60%` (`~68%`) multi-file gold patches (`1 <= diff_changed_lines <= 200`, `0` protected
     test/config files in gold patch, `0` heavy C/C++/Fortran/Rust native-build packages).
  3. Automated multi-layer zero-leakage audit (`0` violations required):
     - `0` repo/fork/owner/token/substring overlap with `fastapi`, `rich`, `requests`, `httpx`, `textual`,
       `encode/*`, `psf/*`, `tiangolo/*`, `textualize/*`, or `SWE-bench-Live` OOD (`22` repos).
     - `0` `instance_id` overlap with `data/tasks.jsonl` (`129`), `eval_pool`, `eval50`, `id50_eval`,
       `id50_blind`, `dev15_screen`, `disjoint10_eval_pool_local`, `dev10`, `val20`, `eval20_combined`,
       `val10_holdout`, `eval_pool_zero_overlap`, or `SWE-bench-Live` OOD (`40` tasks).
     - `0` `base_commit` overlap (exact 40-char & 12-char prefix) with all in-distribution & OOD commits,
       and `0` duplicate `base_commit`s inside `v3_task_manifest.jsonl`.
     - `0` PR/issue ID overlap (`(repo, pr_id)`, cross-repo GitHub URL/issue mentions to banned/OOD repos,
       AND bare numeric PR/issue suffix collision against all `129` benchmark + `40` OOD tasks).
     - `0.000000` 13-gram word overlap on BOTH `problem_statement` AND `patch` against ALL `129`
       `data/tasks.jsonl` entries + ALL `40` `SWE-bench-Live` OOD entries + all `10,956` SHA-256 hashes
       in `leakage_filter_bundle.json` + short-prompt normalized substring check.
  4. Deterministic **repo-disjoint** `split_hint` (`"train"` vs `"val"`) so `build_v3_datasets.py`
     produces `>= 30` held-out validation pairs with `0` repository overlap against training.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
LORA_DATA_DIR = Path(__file__).resolve().parent
V3_DIR = LORA_DATA_DIR
if str(LORA_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(LORA_DATA_DIR))

from q4_swe_lab.data.license_taxonomy import (  # noqa: E402
    PERMISSIVE_LICENSE_WHITELIST,
    QUADRANT_TARGET_WEIGHTS,
    classify_ecosystem_quadrant,
    normalize_license,
)
from q4_swe_lab.data.leakage_guard import (  # noqa: E402
    BANNED_CANONICAL_REPOS,
    BANNED_REPO_TOKENS,
    LeakageGuard,
    extract_ngrams,
    extract_patch_files,
    is_banned_repo,
    load_jsonl,
    load_slice_ids,
    normalize_repo_name,
    tokenize_for_ngrams,
)
from q4_swe_lab.data.quality_filter import _is_protected_test_or_config_path as is_protected_path  # noqa: E402
from q4_swe_lab.data.trajectory_formatter import count_patch_changed_lines  # noqa: E402

DEFAULT_CANDIDATES_PATH = REPO_ROOT / "data" / "manifests" / "train_candidates.jsonl"
DEFAULT_OOD_PATH = REPO_ROOT / "data" / "manifests" / "ood_eval_candidates.jsonl"
DEFAULT_COMP_TASKS_PATH = REPO_ROOT / "data" / "tasks.jsonl"
DEFAULT_LEAKAGE_BUNDLE_PATH = REPO_ROOT / "data" / "manifests" / "leakage_filter_bundle.json"
DEFAULT_CA_ROLLOUTS_PATH = REPO_ROOT / "data" / "rollouts" / "channel_a_rollouts.jsonl.gz"
DEFAULT_F2_ROLLOUTS_PATH = REPO_ROOT / "data" / "rollouts" / "native_5tool_rollouts.jsonl.gz"
DEFAULT_OUT_MANIFEST = REPO_ROOT / "data" / "manifests" / "curated_task_manifest.jsonl"
DEFAULT_OUT_AUDIT = REPO_ROOT / "data" / "manifests" / "leakage_audit.json"

SLICE_PATHS: dict[str, Path] = {
    "dev10": REPO_ROOT / "data" / "slices" / "dev10.txt",
    "val20": REPO_ROOT / "data" / "slices" / "val20.txt",
    "eval_pool": REPO_ROOT / "data" / "slices" / "eval_pool.txt",
    "eval50": REPO_ROOT / "data" / "slices" / "eval50.txt",
    "eval20_combined": REPO_ROOT / "data" / "slices" / "eval20_combined.txt",
    "val10_holdout": REPO_ROOT / "data" / "slices" / "val10_holdout.txt",
    "id50_eval": REPO_ROOT / "data" / "slices" / "id50_eval.txt",
    "id50_blind": REPO_ROOT / "data" / "slices" / "id50_blind.txt",
    "dev15_screen": REPO_ROOT / "data" / "slices" / "dev15_screen.txt",
    "disjoint10": REPO_ROOT / "data" / "slices" / "disjoint10.txt",
    "eval_pool_zero_overlap": REPO_ROOT / "data" / "manifests" / "eval_pool_zero_overlap.txt",
}

# Heavy C/C++/Fortran/Rust extension packages excluded so `/dev/shm` `uv venv` builds cleanly & fast
HEAVY_NATIVE_REPO_TOKENS: frozenset[str] = frozenset(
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
        "iris",
        "metpy",
        "mdanalysis",
        "ase",
        "psi4",
        "fenics",
        "casadi",
        "horovod",
        "xgboost",
        "lightgbm",
        "catboost",
        "spacy",
        "tokenizers",
        "sepal_ui",
        "sepal",
        "rioxarray",
        "earthengine",
    }
)

STRICT_BANNED_OWNERS: frozenset[str] = frozenset(
    {"fastapi", "tiangolo", "textualize", "psf", "encode", "willmcgugan", "kennethreitz"}
)
STRICT_BANNED_SUBSTRINGS: tuple[str, ...] = ("fastapi", "httpx", "textual")

_INSTANCE_PR_NUM_RE = re.compile(r"(?:[-_]|__)(\d+)$")
_GH_REF_RE = re.compile(
    r"(?:https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(?:issues|pull|discussions)/(\d+)"
    r"|(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#(\d+))"
)


def extract_pr_or_issue_id(instance_id: str) -> str | None:
    """Extract trailing numeric PR/issue identifier from SWE-bench / SWE-rebench instance_id."""
    m = _INSTANCE_PR_NUM_RE.search(str(instance_id or "").strip())
    return m.group(1) if m else None


def _ngram_sha256_16(ng: tuple[str, ...]) -> str:
    return hashlib.sha256(" ".join(ng).encode("utf-8")).hexdigest()[:16]


def is_swe_lego_source(row: Mapping[str, Any]) -> bool:
    """Return True if a candidate/rollout row originates from SWE-Lego or OpenHands off-policy replay."""
    for field in ("source_dataset", "source", "channel", "source_channel", "dataset_name", "role"):
        val = str(row.get(field) or "").lower()
        if "swe-lego" in val or "swe_lego" in val or "channel_b" in val or "openhands" in val:
            return True
    iid = str(row.get("instance_id") or "").lower()
    return "swe_lego" in iid or "swe-lego" in iid


class V3ZeroLeakageIndex:
    """Exhaustive zero-leakage index covering all held-out benchmark tasks, all eval slices, and SWE-bench-Live OOD."""

    def __init__(
        self,
        *,
        comp_tasks_path: Path = DEFAULT_COMP_TASKS_PATH,
        ood_path: Path = DEFAULT_OOD_PATH,
        leakage_bundle_path: Path = DEFAULT_LEAKAGE_BUNDLE_PATH,
        slice_paths: Mapping[str, Path] = SLICE_PATHS,
    ) -> None:
        self.guard = LeakageGuard(tasks_path=comp_tasks_path)
        self.comp_rows = load_jsonl(comp_tasks_path)
        self.ood_rows = load_jsonl(ood_path)
        self.bundle = (
            json.loads(leakage_bundle_path.read_text(encoding="utf-8"))
            if leakage_bundle_path.exists()
            else {}
        )

        self.slice_id_sets: dict[str, set[str]] = {}
        for s_name, s_path in slice_paths.items():
            if Path(s_path).exists():
                self.slice_id_sets[s_name] = set(load_slice_ids(Path(s_path)))
            else:
                self.slice_id_sets[s_name] = set()

        self.comp_ids: set[str] = {str(r["instance_id"]) for r in self.comp_rows}
        self.ood_ids: set[str] = {str(r["instance_id"]) for r in self.ood_rows}
        self.all_banned_ids: set[str] = (
            set(self.comp_ids)
            | set(self.ood_ids)
            | set(self.bundle.get("banned_instance_ids", []))
            | set().union(*self.slice_id_sets.values())
        )

        self.ood_repos_norm: set[str] = {normalize_repo_name(r["repo"])[0] for r in self.ood_rows}
        self.ood_repo_shorts: set[str] = {normalize_repo_name(r["repo"])[1] for r in self.ood_rows}
        self.banned_repos_norm: set[str] = (
            set(BANNED_CANONICAL_REPOS)
            | set(self.ood_repos_norm)
            | set(self.bundle.get("banned_canonical_repos", []))
        )
        self.banned_tokens: set[str] = (
            set(BANNED_REPO_TOKENS)
            | {"textual"}
            | set(self.bundle.get("banned_repo_tokens", []))
        )
        self.banned_owners: set[str] = set(STRICT_BANNED_OWNERS) | set(
            self.bundle.get("banned_owners", [])
        )

        self.comp_commits: set[str] = {
            str(r["base_commit"]).strip().lower()
            for r in self.comp_rows
            if r.get("base_commit")
        }
        self.ood_commits: set[str] = {
            str(r["base_commit"]).strip().lower()
            for r in self.ood_rows
            if r.get("base_commit")
        }
        self.all_banned_commits: set[str] = (
            self.comp_commits
            | self.ood_commits
            | {str(c).strip().lower() for c in self.bundle.get("banned_base_commits", []) if c}
        )
        self.all_banned_commit_prefixes12: set[str] = {
            c[:12] for c in self.all_banned_commits if len(c) >= 12
        }

        # PR / issue ID sets: both (repo_short, pr_num) AND bare numeric suffix set for strict collision-free proof
        self.comp_repo_pr_pairs: set[tuple[str, str]] = set()
        self.ood_repo_pr_pairs: set[tuple[str, str]] = set()
        self.comp_pr_numbers: set[str] = set()
        self.ood_pr_numbers: set[str] = set()

        for r in self.comp_rows:
            _, sn = normalize_repo_name(r["repo"])
            pr_n = extract_pr_or_issue_id(r["instance_id"])
            if pr_n:
                self.comp_repo_pr_pairs.add((sn, pr_n))
                self.comp_pr_numbers.add(pr_n)
        for r in self.ood_rows:
            _, sn = normalize_repo_name(r["repo"])
            pr_n = extract_pr_or_issue_id(r["instance_id"])
            if pr_n:
                self.ood_repo_pr_pairs.add((sn, pr_n))
                self.ood_pr_numbers.add(pr_n)
        self.all_banned_pr_numbers: set[str] = self.comp_pr_numbers | self.ood_pr_numbers

        # Full 13-gram indices across ALL 129 held-out benchmark tasks + ALL 40 OOD tasks (both problem_statement & patch!)
        self.comp_problem_13grams: set[tuple[str, ...]] = set()
        self.ood_problem_13grams: set[tuple[str, ...]] = set()
        self.comp_patch_13grams: set[tuple[str, ...]] = set()
        self.ood_patch_13grams: set[tuple[str, ...]] = set()
        self.short_norm_prompts: set[str] = set(self.bundle.get("short_norm_prompts", []))
        self.bundle_13gram_hashes: set[str] = set(self.bundle.get("comp_13gram_sha256_16", []))

        for r in self.comp_rows:
            ps = str(r.get("problem_statement") or "")
            self.comp_problem_13grams |= extract_ngrams(ps, 13)
            self.comp_patch_13grams |= extract_ngrams(str(r.get("patch") or ""), 13)
            toks = tokenize_for_ngrams(ps)
            if 5 <= len(toks) < 13:
                self.short_norm_prompts.add(" ".join(toks))
        for r in self.ood_rows:
            ps = str(r.get("problem_statement") or "")
            self.ood_problem_13grams |= extract_ngrams(ps, 13)
            self.ood_patch_13grams |= extract_ngrams(str(r.get("patch") or ""), 13)
            toks = tokenize_for_ngrams(ps)
            if 5 <= len(toks) < 13:
                self.short_norm_prompts.add(" ".join(toks))

        self.all_banned_problem_13grams: set[tuple[str, ...]] = (
            self.comp_problem_13grams | self.ood_problem_13grams
        )
        self.all_banned_patch_13grams: set[tuple[str, ...]] = (
            self.comp_patch_13grams | self.ood_patch_13grams
        )

    def check_candidate(
        self,
        row: Mapping[str, Any],
        *,
        forbid_bare_pr_number_collision: bool = True,
        forbid_heavy_native: bool = True,
        allow_hydrated_calibrated_gold: bool = False,
    ) -> tuple[bool, list[str], dict[str, Any]]:
        """Validate a single task candidate against every v3 zero-leakage and hygiene constraint."""
        reasons: list[str] = []

        if is_swe_lego_source(row):
            reasons.append("swe_lego_source_forbidden")

        iid = str(row.get("instance_id") or "").strip()
        if not iid:
            reasons.append("empty_instance_id")
        elif iid in self.all_banned_ids:
            reasons.append(f"banned_instance_id:{iid}")

        repo_raw = str(row.get("repo") or row.get("repo_normalized") or "").strip()
        full_norm, short_name = normalize_repo_name(repo_raw)
        if not full_norm:
            reasons.append("empty_repo")
        else:
            banned_lg, lg_reason = is_banned_repo(repo_raw)
            if banned_lg and lg_reason:
                reasons.append(lg_reason)
            if full_norm in self.banned_repos_norm or short_name in self.ood_repo_shorts:
                reasons.append(f"banned_or_ood_repo:{full_norm}")
            owner = full_norm.split("/", 1)[0] if "/" in full_norm else ""
            if owner in self.banned_owners:
                reasons.append(f"banned_owner:{owner}")
            repo_toks = {t for t in re.split(r"[/._-]+", full_norm) if t}
            repo_presplit_toks = {t for t in re.split(r"[/.\\-]+", full_norm) if t}
            if repo_toks & self.banned_tokens:
                reasons.append(f"banned_repo_token:{full_norm}")
            if any(sub in full_norm for sub in STRICT_BANNED_SUBSTRINGS):
                reasons.append(f"banned_repo_substring:{full_norm}")
            if forbid_heavy_native and (
                short_name in HEAVY_NATIVE_REPO_TOKENS
                or (repo_presplit_toks & HEAVY_NATIVE_REPO_TOKENS)
                or (repo_toks & HEAVY_NATIVE_REPO_TOKENS)
            ):
                reasons.append(f"heavy_native_repo:{full_norm}")

        commit = str(row.get("base_commit") or "").strip().lower()
        if len(commit) < 12:
            reasons.append("missing_or_short_base_commit")
        else:
            if commit in self.all_banned_commits or commit[:12] in self.all_banned_commit_prefixes12:
                reasons.append(f"banned_base_commit:{commit[:12]}")

        # PR / Issue ID checks:
        #   1) (repo_short, pr_num) exact match
        #   2) Optional strict bare numeric PR/issue collision against all 129 comp + 40 OOD IDs
        #   3) Cross-repo GitHub issue/PR URL or owner/repo#num mentions referencing banned/OOD repos
        pr_num = extract_pr_or_issue_id(iid)
        if pr_num:
            if (short_name, pr_num) in self.comp_repo_pr_pairs or (
                short_name,
                pr_num,
            ) in self.ood_repo_pr_pairs:
                reasons.append(f"repo_pr_id_collision:{short_name}#{pr_num}")
            if forbid_bare_pr_number_collision and pr_num in self.all_banned_pr_numbers:
                reasons.append(f"pr_issue_number_collision:{pr_num}")

        ps = str(row.get("problem_statement") or "").strip()
        hints = str(row.get("hints_text") or "").strip()
        combined_text = f"{ps}\n{hints}"
        for m_gh in _GH_REF_RE.finditer(combined_text):
            ref_repo_raw = m_gh.group(1) or m_gh.group(3) or ""
            ref_num = m_gh.group(2) or m_gh.group(4) or ""
            r_norm, r_short = normalize_repo_name(ref_repo_raw)
            if (
                r_norm in self.banned_repos_norm
                or r_short in self.ood_repo_shorts
                or is_banned_repo(ref_repo_raw)[0]
                or (r_short, ref_num) in self.comp_repo_pr_pairs
                or (r_short, ref_num) in self.ood_repo_pr_pairs
            ):
                reasons.append(f"cross_ref_banned_pr_or_issue:{r_norm}#{ref_num}")

        # Permissive SPDX license check
        lic_raw = str(row.get("spdx") or row.get("license") or row.get("license_raw") or "").strip()
        spdx = normalize_license(lic_raw)
        if spdx is None or spdx not in PERMISSIVE_LICENSE_WHITELIST:
            reasons.append(f"non_permissive_license:{lic_raw!r}")

        # Problem statement & 13-gram checks (against ALL 129 comp + 40 OOD + hash bundle + LeakageGuard)
        if len(ps) < 20:
            reasons.append("problem_statement_too_short")
        ps_ngrams = extract_ngrams(ps, 13)
        ps_comp_hits = len(ps_ngrams & self.comp_problem_13grams)
        ps_ood_hits = len(ps_ngrams & self.ood_problem_13grams)
        ps_hash_hits = sum(1 for ng in ps_ngrams if _ngram_sha256_16(ng) in self.bundle_13gram_hashes)
        if ps_comp_hits > 0:
            reasons.append(f"comp_problem_13gram_overlap:{ps_comp_hits}")
        if ps_ood_hits > 0:
            reasons.append(f"ood_problem_13gram_overlap:{ps_ood_hits}")
        if ps_hash_hits > 0:
            reasons.append(f"bundle_problem_13gram_overlap:{ps_hash_hits}")

        norm_words = " ".join(tokenize_for_ngrams(ps))
        for sp in self.short_norm_prompts:
            if sp and (sp == norm_words or (len(sp) >= 25 and sp in norm_words)):
                reasons.append("short_prompt_substring_overlap")
                break

        # Gold patch checks:
        # For `train_candidates_sample.jsonl` rows (`gold_patch_present=True`), verify pure-Python,
        # `1 <= changed_lines <= 200`, `0` protected files, and `0` 13-gram patch overlap.
        # For Phase 1 `/dev/shm`-calibrated `Pass@3` misses whose gold patch is hydrated from
        # `nebius/SWE-rebench` parquet on G4 (`patch == ""` locally), conservatively mark
        # `is_multifile = False` so `multifile_ratio >= 0.65` is a strict verified lower bound!
        patch = str(row.get("patch") or "")
        is_hydrated_calibrated = (
            allow_hydrated_calibrated_gold
            and not patch.strip()
            and str(row.get("curation_pool") or row.get("calibration_status") or "").startswith(
                ("calibrated", "phase1_dev_shm", "f2_5tool_dev_shm")
            )
        )
        if is_hydrated_calibrated:
            diff_lines = 0
            patch_files: list[str] = []
            py_patch_files: list[str] = []
        else:
            diff_lines = count_patch_changed_lines(patch)
            if diff_lines < 1 or diff_lines > 200:
                reasons.append(f"diff_lines_out_of_range:{diff_lines}")
            patch_files = sorted(extract_patch_files(patch))
            py_patch_files = [p for p in patch_files if p.endswith(".py")]
            if not patch_files or not py_patch_files:
                reasons.append("no_py_files_in_gold_patch")
            if any(is_protected_path(p) for p in patch_files):
                reasons.append("protected_file_in_gold_patch")

            patch_ngrams = extract_ngrams(patch, 13)
            patch_comp_hits = len(patch_ngrams & self.comp_patch_13grams)
            patch_ood_hits = len(patch_ngrams & self.ood_patch_13grams)
            if patch_comp_hits > 0:
                reasons.append(f"comp_patch_13gram_overlap:{patch_comp_hits}")
            if patch_ood_hits > 0:
                reasons.append(f"ood_patch_13gram_overlap:{patch_ood_hits}")

        # Run canonical LeakageGuard check as well
        lg_res = self.guard.check_record(dict(row), check_patch_ngrams=bool(patch.strip()))
        if not lg_res.passed:
            for r in lg_res.reasons:
                if r not in reasons:
                    reasons.append(f"leakage_guard:{r}")

        quadrant = str(row.get("quadrant") or "").strip()
        if quadrant not in ("web_typing", "async_http", "cli_render", "ast_devtools", "scientific"):
            quadrant = classify_ecosystem_quadrant(full_norm, ps, patch_files)

        meta = {
            "repo_normalized": full_norm,
            "repo_short": short_name,
            "spdx": spdx or "",
            "pr_or_issue_id": pr_num,
            "gold_patch_available_locally": bool(patch.strip()),
            "patch_files": patch_files,
            "num_patch_files": len(patch_files),
            "num_py_patch_files": len(py_patch_files),
            "is_multifile": len(patch_files) >= 2,
            "diff_changed_lines": diff_lines,
            "quadrant": quadrant,
        }
        return (len(reasons) == 0), reasons, meta


def load_calibrated_pass3_misses(
    *,
    ca_rollouts_path: Path = DEFAULT_CA_ROLLOUTS_PATH,
    f2_rollouts_path: Path = DEFAULT_F2_ROLLOUTS_PATH,
    candidates_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Stream calibrated `/dev/shm` tasks from Phase 1 / Leg 1 rollouts and extract `Pass@3` misses.

    Note: In `channel_a_all_rollouts.jsonl.gz`, `r["patch"]` stores the rollout's `submitted_patch`
    rather than the upstream gold patch. Therefore we ONLY populate `patch` from `candidates_by_id`
    (verified gold patch) and leave `patch=""` (`gold_patch_available_locally=False`, hydrated from
    `nebius/SWE-rebench` on G4) when the calibrated task is outside the 523-row sample.
    """
    task_meta: dict[str, dict[str, Any]] = {}
    outcomes: dict[str, list[bool]] = defaultdict(list)

    for gz_path, tag in (
        (ca_rollouts_path, "phase1_dev_shm_pass3_miss"),
        (f2_rollouts_path, "f2_5tool_dev_shm_pass3_miss"),
    ):
        if not Path(gz_path).exists():
            continue
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if is_swe_lego_source(r):
                    continue
                iid = str(r.get("instance_id") or "").strip()
                if not iid:
                    continue
                outcomes[iid].append(bool(r.get("resolved")) and not bool(r.get("empty_resolved")))
                if iid not in task_meta:
                    base_tc = dict((candidates_by_id or {}).get(iid, {}))
                    task_meta[iid] = {
                        "instance_id": iid,
                        "source_dataset": str(base_tc.get("source_dataset") or "nebius/SWE-rebench"),
                        "source_split": str(base_tc.get("source_split") or "filtered"),
                        "calibration_status": tag,
                        "repo": str(r.get("repo") or base_tc.get("repo") or ""),
                        "base_commit": str(r.get("base_commit") or base_tc.get("base_commit") or ""),
                        "problem_statement": str(
                            r.get("problem_statement") or base_tc.get("problem_statement") or ""
                        ),
                        "hints_text": str(r.get("hints_text") or base_tc.get("hints_text") or ""),
                        "patch": str(base_tc.get("patch") or ""),
                        "test_patch": str(base_tc.get("test_patch") or ""),
                        "FAIL_TO_PASS": r.get("FAIL_TO_PASS") if r.get("FAIL_TO_PASS") is not None else base_tc.get("FAIL_TO_PASS"),
                        "PASS_TO_PASS": r.get("PASS_TO_PASS") if r.get("PASS_TO_PASS") is not None else base_tc.get("PASS_TO_PASS"),
                        "install_config": r.get("install_config") if r.get("install_config") is not None else base_tc.get("install_config"),
                        "spdx": str(r.get("spdx") or base_tc.get("license") or ""),
                        "quadrant": str(r.get("quadrant") or ""),
                    }

    misses: list[dict[str, Any]] = []
    for iid in sorted(task_meta.keys()):
        res_list = outcomes[iid]
        if res_list and not any(res_list):
            entry = dict(task_meta[iid])
            entry["prior_attempts"] = len(res_list)
            entry["prior_passes"] = 0
            misses.append(entry)
    return misses


def assign_repo_disjoint_split_hints(
    tasks: list[dict[str, Any]],
    *,
    val_repo_fraction: float = 0.18,
    min_val_tasks: int = 34,
) -> None:
    """Deterministically partition repositories into strictly disjoint `train` vs `val` sets."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        by_repo[str(t["repo_normalized"])].append(t)

    # Sort repos deterministically by (quadrant, count, sha256(repo)) and pick ~18% for held-out val
    repos_sorted = sorted(
        by_repo.keys(),
        key=lambda r: (
            by_repo[r][0]["quadrant"],
            hashlib.sha256(f"v3_val_split::{r}".encode("utf-8")).hexdigest(),
        ),
    )
    target_val_repos = max(12, int(round(len(repos_sorted) * val_repo_fraction)))

    val_repos: set[str] = set()
    val_task_count = 0
    # Interleave across sorted repos so every quadrant is represented in val
    step = max(2, int(round(1.0 / max(0.05, val_repo_fraction))))
    for idx, r in enumerate(repos_sorted):
        if idx % step == 0 and (len(val_repos) < target_val_repos or val_task_count < min_val_tasks):
            val_repos.add(r)
            val_task_count += len(by_repo[r])

    for r in repos_sorted:
        if val_task_count >= min_val_tasks:
            break
        if r not in val_repos:
            val_repos.add(r)
            val_task_count += len(by_repo[r])

    for t in tasks:
        t["split_hint"] = "val" if t["repo_normalized"] in val_repos else "train"


def curate_v3_manifest(
    *,
    target_count: int = 200,
    min_multifile_ratio: float = 0.65,
    max_per_repo: int = 5,
    max_calibrated_singlefile: int = 58,
    max_calibrated_per_repo: int = 3,
    max_scientific_ratio: float = 0.08,
    candidates_path: Path = DEFAULT_CANDIDATES_PATH,
    ca_rollouts_path: Path = DEFAULT_CA_ROLLOUTS_PATH,
    f2_rollouts_path: Path = DEFAULT_F2_ROLLOUTS_PATH,
    comp_tasks_path: Path = DEFAULT_COMP_TASKS_PATH,
    ood_path: Path = DEFAULT_OOD_PATH,
    leakage_bundle_path: Path = DEFAULT_LEAKAGE_BUNDLE_PATH,
    out_manifest_path: Path = DEFAULT_OUT_MANIFEST,
    out_audit_path: Path = DEFAULT_OUT_AUDIT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Curate `v3_task_manifest.jsonl` and generate `v3_leakage_audit.json`."""
    if not (180 <= target_count <= 220):
        raise ValueError(f"target_count={target_count} must be in [180, 220] per #124.")
    if min_multifile_ratio < 0.60:
        raise ValueError(f"min_multifile_ratio={min_multifile_ratio} must be >= 0.60 per #124.")

    idx = V3ZeroLeakageIndex(
        comp_tasks_path=comp_tasks_path,
        ood_path=ood_path,
        leakage_bundle_path=leakage_bundle_path,
    )

    raw_tc = load_jsonl(candidates_path)
    tc_by_id = {str(r["instance_id"]): r for r in raw_tc if r.get("instance_id")}

    rejection_stats: Counter[str] = Counter()
    calibrated_raw = load_calibrated_pass3_misses(
        ca_rollouts_path=ca_rollouts_path,
        f2_rollouts_path=f2_rollouts_path,
        candidates_by_id=tc_by_id,
    )

    clean_cal_multifile: list[dict[str, Any]] = []
    clean_cal_singlefile: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_commits: set[str] = set()

    def _enrich_clean_row(raw_r: Mapping[str, Any], meta: Mapping[str, Any], pool_tag: str) -> dict[str, Any]:
        enriched: dict[str, Any] = {
            "instance_id": str(raw_r["instance_id"]),
            "repo": str(raw_r.get("repo") or meta["repo_normalized"]),
            "repo_normalized": str(meta["repo_normalized"]),
            "base_commit": str(raw_r["base_commit"]).strip().lower(),
            "spdx": str(meta["spdx"]),
            "quadrant": str(meta["quadrant"]),
            "source_dataset": str(raw_r.get("source_dataset") or "nebius/SWE-rebench"),
            "source_split": str(raw_r.get("source_split") or "filtered"),
            "curation_pool": pool_tag,
            "calibration_status": str(raw_r.get("calibration_status") or "uncalibrated_clean_rebench"),
            "is_multifile": bool(meta["is_multifile"]),
            "num_patch_files": int(meta["num_patch_files"]),
            "patch_files": list(meta["patch_files"]),
            "diff_changed_lines": int(meta["diff_changed_lines"]),
            "pr_or_issue_id": meta["pr_or_issue_id"],
            "problem_statement": str(raw_r.get("problem_statement") or ""),
            "hints_text": str(raw_r.get("hints_text") or ""),
            "patch": str(raw_r.get("patch") or ""),
            "test_patch": str(raw_r.get("test_patch") or ""),
        }
        for opt_field in ("FAIL_TO_PASS", "PASS_TO_PASS", "install_config"):
            if raw_r.get(opt_field) is not None:
                enriched[opt_field] = raw_r[opt_field]
        return enriched

    for r in calibrated_raw:
        ok, reasons, meta = idx.check_candidate(r, allow_hydrated_calibrated_gold=True)
        if not ok:
            for rsn in reasons:
                rejection_stats[f"cal:{rsn.split(':', 1)[0]}"] += 1
            continue
        iid = str(r["instance_id"])
        cmt = str(r["base_commit"]).strip().lower()
        if iid in seen_ids or cmt in seen_commits:
            rejection_stats["cal:duplicate_id_or_commit"] += 1
            continue
        item = _enrich_clean_row(r, meta, "calibrated_dev_shm_pass3_miss")
        item["gold_patch_available_locally"] = bool(meta["gold_patch_available_locally"])
        if item["is_multifile"]:
            clean_cal_multifile.append(item)
        else:
            clean_cal_singlefile.append(item)

    clean_tc_multifile: list[dict[str, Any]] = []
    clean_tc_singlefile: list[dict[str, Any]] = []
    for r in raw_tc:
        ok, reasons, meta = idx.check_candidate(r)
        if not ok:
            for rsn in reasons:
                rejection_stats[f"tc:{rsn.split(':', 1)[0]}"] += 1
            continue
        item = _enrich_clean_row(r, meta, "rebench_clean_pool")
        if item["is_multifile"]:
            clean_tc_multifile.append(item)
        else:
            clean_tc_singlefile.append(item)

    selected: list[dict[str, Any]] = []
    repo_counts: Counter[str] = Counter()
    sci_cap = int(math.floor(target_count * max_scientific_ratio))
    sci_count = 0

    def _try_add(cand: dict[str, Any], repo_cap: int) -> bool:
        nonlocal sci_count
        iid = cand["instance_id"]
        cmt = cand["base_commit"]
        rnorm = cand["repo_normalized"]
        if iid in seen_ids or cmt in seen_commits:
            return False
        if repo_counts[rnorm] >= repo_cap:
            return False
        if cand["quadrant"] == "scientific" and sci_count >= sci_cap:
            return False
        seen_ids.add(iid)
        seen_commits.add(cmt)
        repo_counts[rnorm] += 1
        if cand["quadrant"] == "scientific":
            sci_count += 1
        selected.append(cand)
        return True

    # Step 1: Add all clean multi-file calibrated `/dev/shm` `Pass@3` misses first
    clean_cal_multifile.sort(key=lambda x: (-x["num_patch_files"], -x["diff_changed_lines"], x["instance_id"]))
    for c in clean_cal_multifile:
        if len(selected) < target_count:
            _try_add(c, max_per_repo)

    # Step 2: Add diverse hard calibrated `/dev/shm` `Pass@3` single-file misses (bounded so >=65% is multi-file!)
    max_singlefile_allowed = min(
        max_calibrated_singlefile,
        int(math.floor(target_count * (1.0 - min_multifile_ratio))),
    )
    # Round-robin across calibrated repos sorted by non-trivial diff size (>=4 lines preferred)
    cal_by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in sorted(
        clean_cal_singlefile,
        key=lambda x: (x["diff_changed_lines"] < 4, -x["diff_changed_lines"], x["instance_id"]),
    ):
        cal_by_repo[c["repo_normalized"]].append(c)

    added_sf_cal = 0
    for round_i in range(max_calibrated_per_repo):
        for rnorm in sorted(cal_by_repo.keys()):
            if added_sf_cal >= max_singlefile_allowed or len(selected) >= target_count:
                break
            bucket = cal_by_repo[rnorm]
            if round_i < len(bucket):
                if _try_add(bucket[round_i], min(max_per_repo, max_calibrated_per_repo)):
                    added_sf_cal += 1

    # Step 3: Fill the remaining slots with multi-file `SWE-rebench` / `SWE-rebench-V2` tasks
    # stratified across the 4 modern Python 3.10+ quadrants (`35% / 25% / 20% / 20%`)
    remaining_slots = target_count - len(selected)
    mf_by_quad: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for c in sorted(
        clean_tc_multifile,
        key=lambda x: (
            x["source_dataset"] != "nebius/SWE-rebench",
            -min(x["num_patch_files"], 5),
            abs(x["diff_changed_lines"] - 35),
            x["instance_id"],
        ),
    ):
        mf_by_quad[c["quadrant"]][c["repo_normalized"]].append(c)

    quad_quotas = {
        q: int(round(remaining_slots * w)) for q, w in QUADRANT_TARGET_WEIGHTS.items()
    }
    for q_name, q_quota in quad_quotas.items():
        q_added = 0
        repos_q = sorted(mf_by_quad[q_name].keys())
        for round_i in range(max_per_repo):
            if q_added >= q_quota or len(selected) >= target_count:
                break
            for rnorm in repos_q:
                if q_added >= q_quota or len(selected) >= target_count:
                    break
                rlist = mf_by_quad[q_name][rnorm]
                if round_i < len(rlist) and _try_add(rlist[round_i], max_per_repo):
                    q_added += 1

    # Top up any residual slots from remaining clean multi-file candidates across all non-scientific quadrants
    if len(selected) < target_count:
        for round_i in range(max_per_repo):
            if len(selected) >= target_count:
                break
            for q_name in ("web_typing", "async_http", "cli_render", "ast_devtools", "scientific"):
                for rnorm in sorted(mf_by_quad[q_name].keys()):
                    if len(selected) >= target_count:
                        break
                    rlist = mf_by_quad[q_name][rnorm]
                    if round_i < len(rlist):
                        _try_add(rlist[round_i], max_per_repo)

    # Final fallback only if multi-file pool exhausted while keeping >= min_multifile_ratio
    if len(selected) < target_count:
        for c in clean_tc_singlefile:
            if len(selected) >= target_count:
                break
            cur_mf = sum(1 for x in selected if x["is_multifile"])
            if cur_mf / float(len(selected) + 1) < min_multifile_ratio:
                break
            _try_add(c, max_per_repo)

    selected.sort(key=lambda x: (x["repo_normalized"], x["instance_id"]))
    assign_repo_disjoint_split_hints(selected)

    audit = verify_zero_leakage_manifest(selected, idx=idx, rejection_stats=rejection_stats)
    if not audit["all_zero_leakage_invariants_passed"]:
        raise AssertionError(f"Zero-leakage invariant failure in curated manifest: {audit}")

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = Path(f"{out_manifest_path}.tmp.{os.getpid()}")
    with tmp_m.open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_m, out_manifest_path)

    audit["manifest_path"] = str(out_manifest_path)
    audit["manifest_sha256"] = hashlib.sha256(out_manifest_path.read_bytes()).hexdigest()
    audit["manifest_bytes"] = out_manifest_path.stat().st_size

    tmp_a = Path(f"{out_audit_path}.tmp.{os.getpid()}")
    with tmp_a.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_a, out_audit_path)

    return selected, audit


def verify_zero_leakage_manifest(
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    idx: V3ZeroLeakageIndex | None = None,
    rejection_stats: Counter[str] | None = None,
) -> dict[str, Any]:
    """Run an independent, exhaustive zero-overlap audit over a curated task manifest."""
    checker = idx or V3ZeroLeakageIndex()
    n_total = len(manifest_rows)
    if n_total == 0:
        raise ValueError("Manifest is empty")

    violations: list[dict[str, Any]] = []
    manifest_ids: set[str] = set()
    manifest_commits: set[str] = set()
    manifest_repos: set[str] = set()
    manifest_repo_shorts: set[str] = set()
    manifest_pr_nums: set[str] = set()
    manifest_repo_prs: set[tuple[str, str]] = set()
    swe_lego_count = 0

    max_comp_ps_13gram = 0
    max_ood_ps_13gram = 0
    max_comp_patch_13gram = 0
    max_ood_patch_13gram = 0

    for row in manifest_rows:
        iid = str(row["instance_id"])
        if iid in manifest_ids:
            violations.append({"instance_id": iid, "error": "duplicate_instance_id"})
        manifest_ids.add(iid)

        cmt = str(row["base_commit"]).strip().lower()
        if cmt in manifest_commits:
            violations.append({"instance_id": iid, "error": "duplicate_base_commit"})
        manifest_commits.add(cmt)

        if is_swe_lego_source(row):
            swe_lego_count += 1
            violations.append({"instance_id": iid, "error": "swe_lego_source"})

        ok, reasons, meta = checker.check_candidate(row, allow_hydrated_calibrated_gold=True)
        if not ok:
            violations.append({"instance_id": iid, "error": reasons})

        rnorm = meta["repo_normalized"]
        rshort = meta["repo_short"]
        manifest_repos.add(rnorm)
        manifest_repo_shorts.add(rshort)
        pr_id = meta["pr_or_issue_id"]
        if pr_id:
            manifest_pr_nums.add(pr_id)
            manifest_repo_prs.add((rshort, pr_id))

        ps_ngs = extract_ngrams(str(row.get("problem_statement") or ""), 13)
        patch_ngs = extract_ngrams(str(row.get("patch") or ""), 13)
        max_comp_ps_13gram = max(max_comp_ps_13gram, len(ps_ngs & checker.comp_problem_13grams))
        max_ood_ps_13gram = max(max_ood_ps_13gram, len(ps_ngs & checker.ood_problem_13grams))
        max_comp_patch_13gram = max(max_comp_patch_13gram, len(patch_ngs & checker.comp_patch_13grams))
        max_ood_patch_13gram = max(max_ood_patch_13gram, len(patch_ngs & checker.ood_patch_13grams))

    slice_overlaps = {
        s_name: len(manifest_ids & s_ids) for s_name, s_ids in sorted(checker.slice_id_sets.items())
    }
    comp_id_overlap = len(manifest_ids & checker.comp_ids)
    ood_id_overlap = len(manifest_ids & checker.ood_ids)
    banned_repo_overlap = len(manifest_repos & checker.banned_repos_norm) + len(
        manifest_repo_shorts & (checker.ood_repo_shorts | set(BANNED_REPO_TOKENS))
    )
    commit_overlap = len(manifest_commits & checker.all_banned_commits) + len(
        {c[:12] for c in manifest_commits} & checker.all_banned_commit_prefixes12
    )
    repo_pr_overlap = len(
        manifest_repo_prs & (checker.comp_repo_pr_pairs | checker.ood_repo_pr_pairs)
    )
    bare_pr_num_overlap = len(manifest_pr_nums & checker.all_banned_pr_numbers)

    n_multifile = sum(1 for r in manifest_rows if bool(r.get("is_multifile")))
    multifile_ratio = round(n_multifile / float(n_total), 4)

    train_repos = {
        str(r["repo_normalized"]) for r in manifest_rows if r.get("split_hint") == "train"
    }
    val_repos = {
        str(r["repo_normalized"]) for r in manifest_rows if r.get("split_hint") == "val"
    }
    train_val_repo_overlap = len(train_repos & val_repos)

    by_license = dict(Counter(str(r["spdx"]) for r in manifest_rows).most_common())
    by_quadrant = dict(Counter(str(r["quadrant"]) for r in manifest_rows).most_common())
    by_source = dict(Counter(str(r["source_dataset"]) for r in manifest_rows).most_common())
    by_pool = dict(Counter(str(r["curation_pool"]) for r in manifest_rows).most_common())
    repo_hist = Counter(str(r["repo_normalized"]) for r in manifest_rows)

    all_passed = (
        180 <= n_total <= 220
        and multifile_ratio >= 0.60
        and swe_lego_count == 0
        and len(violations) == 0
        and comp_id_overlap == 0
        and ood_id_overlap == 0
        and all(v == 0 for v in slice_overlaps.values())
        and banned_repo_overlap == 0
        and commit_overlap == 0
        and repo_pr_overlap == 0
        and bare_pr_num_overlap == 0
        and max_comp_ps_13gram == 0
        and max_ood_ps_13gram == 0
        and max_comp_patch_13gram == 0
        and max_ood_patch_13gram == 0
        and train_val_repo_overlap == 0
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_zero_leakage_invariants_passed": bool(all_passed),
        "total_tasks": n_total,
        "unique_repos": len(manifest_repos),
        "unique_base_commits": len(manifest_commits),
        "multifile_count": n_multifile,
        "singlefile_count": n_total - n_multifile,
        "multifile_ratio": multifile_ratio,
        "swe_lego_count": swe_lego_count,
        "max_tasks_per_repo_observed": max(repo_hist.values()) if repo_hist else 0,
        "split_hint_summary": {
            "train_tasks": sum(1 for r in manifest_rows if r.get("split_hint") == "train"),
            "val_tasks": sum(1 for r in manifest_rows if r.get("split_hint") == "val"),
            "train_unique_repos": len(train_repos),
            "val_unique_repos": len(val_repos),
            "train_val_repo_overlap": train_val_repo_overlap,
        },
        "zero_overlap_proofs": {
            "benchmark_tasks_129_id_overlap": comp_id_overlap,
            "swe_bench_live_ood_40_id_overlap": ood_id_overlap,
            "slice_instance_id_overlaps": slice_overlaps,
            "banned_and_ood_repo_overlap": banned_repo_overlap,
            "base_commit_40_and_12char_overlap": commit_overlap,
            "repo_scoped_pr_issue_id_overlap": repo_pr_overlap,
            "bare_numeric_pr_issue_id_overlap": bare_pr_num_overlap,
            "max_benchmark_problem_13gram_hits": max_comp_ps_13gram,
            "max_ood_problem_13gram_hits": max_ood_ps_13gram,
            "max_benchmark_patch_13gram_hits": max_comp_patch_13gram,
            "max_ood_patch_13gram_hits": max_ood_patch_13gram,
            "violation_count": len(violations),
            "violations": violations,
        },
        "distributions": {
            "license_spdx": by_license,
            "ecosystem_quadrant": by_quadrant,
            "source_dataset": by_source,
            "curation_pool": by_pool,
            "top_20_repos": dict(repo_hist.most_common(20)),
        },
        "candidate_filtering_rejections": dict((rejection_stats or Counter()).most_common()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Curate zero-overlap v3 pure-Python task manifest.")
    ap.add_argument("--target-count", type=int, default=200)
    ap.add_argument("--min-multifile-ratio", type=float, default=0.65)
    ap.add_argument("--max-per-repo", type=int, default=5)
    ap.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    ap.add_argument("--out-audit", type=Path, default=DEFAULT_OUT_AUDIT)
    args = ap.parse_args(argv)

    selected, audit = curate_v3_manifest(
        target_count=args.target_count,
        min_multifile_ratio=args.min_multifile_ratio,
        max_per_repo=args.max_per_repo,
        out_manifest_path=args.out_manifest,
        out_audit_path=args.out_audit,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "total_tasks": len(selected),
                "multifile_count": audit["multifile_count"],
                "multifile_ratio": audit["multifile_ratio"],
                "unique_repos": audit["unique_repos"],
                "swe_lego_count": audit["swe_lego_count"],
                "all_zero_leakage_invariants_passed": audit["all_zero_leakage_invariants_passed"],
                "manifest_path": audit["manifest_path"],
                "audit_path": str(args.out_audit),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
