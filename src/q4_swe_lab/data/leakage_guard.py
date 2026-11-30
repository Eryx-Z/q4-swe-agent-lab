#!/usr/bin/env python3
"""Zero-leakage guard and EvalPool overlap auditor for Gemma 4 LoRA data pipeline.

Enforces:
  1. Tier-0 hard ban: dev10 (10) + val20 (20) + any tasks.jsonl entry sharing
     base_commit with dev10|val20 (auto-detects rich_3894 <-> val20:rich_3882).
  2. Held-out benchmark repo & fork ban: fastapi/fastapi, Textualize/rich, psf/requests,
     encode/httpx and forks/mirrors/swesmith slugs.
  3. base_commit collision check against all held-out benchmark tasks.jsonl commits.
  4. 13-gram problem_statement (and optional patch) overlap check (0.00% allowed),
     plus normalized exact/substring guard for short (<13-word) holdout prompts.
  5. Generates manifests/eval_pool_zero_overlap.txt and manifests/leakage_audit.json.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(__file__).resolve().parent
DEFAULT_TASKS_PATH = REPO_ROOT / "data" / "tasks.jsonl"
DEFAULT_DEV10_PATH = (
    REPO_ROOT / "data" / "slices" / "dev10.txt"
)
DEFAULT_VAL20_PATH = (
    REPO_ROOT / "data" / "slices" / "val20.txt"
)
DEFAULT_MANIFESTS_DIR = DATA_DIR / "manifests"

BANNED_CANONICAL_REPOS: frozenset[str] = frozenset(
    {
        "fastapi/fastapi",
        "tiangolo/fastapi",
        "textualize/rich",
        "willmcgugan/rich",
        "psf/requests",
        "kennethreitz/requests",
        "encode/httpx",
    }
)
BANNED_REPO_TOKENS: frozenset[str] = frozenset({"fastapi", "rich", "requests", "httpx"})
BANNED_SUBSTRING_REPOS: tuple[str, ...] = ("fastapi", "httpx")
WORD_RE = re.compile(r"[a-z0-9_]+")
TOKEN_SPLIT_RE = re.compile(r"[/._-]+")
DIFF_GIT_RE = re.compile(r'^diff --git (?:"?a/(.*?)"?) (?:"?b/(.*?)"?)$')


def load_slice_ids(path: Path) -> list[str]:
    """Load non-empty, non-comment task IDs from a slice file."""
    ids: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    return ids


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL records from path."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _unquote_git_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    if s.startswith("a/") or s.startswith("b/"):
        s = s[2:]
    return s.strip()


def extract_patch_files(patch: str) -> set[str]:
    """Extract all touched relative file paths from a unified git diff."""
    files: set[str] = set()
    if not patch:
        return files
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            m = DIFF_GIT_RE.match(line)
            if m:
                for grp in (m.group(1), m.group(2)):
                    p = _unquote_git_path(grp)
                    if p and p != "/dev/null":
                        files.add(p)
        elif line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw != "/dev/null":
                p = _unquote_git_path(raw)
                if p and p != "/dev/null":
                    files.add(p)
        elif line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw != "/dev/null":
                p = _unquote_git_path(raw)
                if p and p != "/dev/null":
                    files.add(p)
    files.discard("/dev/null")
    files.discard("dev/null")
    return files


def normalize_repo_name(repo: str) -> tuple[str, str]:
    """Normalize repo strings (GitHub URLs, .git, swesmith slugs, owner__repo).

    Returns:
        (normalized_full, repo_shortname) both lowercased.
    """
    raw = (repo or "").strip().lower()
    raw = re.sub(r"^https?://(?:www\.)?github\.com/", "", raw)
    raw = re.sub(r"^git@github\.com:", "", raw)
    raw = raw.removesuffix(".git").strip("/")

    # Handle SWE-smith format: "swesmith/owner__repo.1fd52536" or "owner__repo.hash"
    if raw.startswith("swesmith/"):
        inner = raw[len("swesmith/") :]
        inner = re.sub(r"\.[0-9a-f]{6,40}$", "", inner)
        if "__" in inner:
            owner, name = inner.split("__", 1)
            return f"{owner}/{name}", name
        return inner, inner

    if "/" not in raw and "__" in raw:
        owner, name = raw.split("__", 1)
        name = re.sub(r"\.[0-9a-f]{6,40}$", "", name)
        return f"{owner}/{name}", name

    if "/" in raw:
        parts = [p for p in raw.split("/") if p]
        owner = parts[-2] if len(parts) >= 2 else ""
        name = parts[-1]
        return f"{owner}/{name}" if owner else name, name

    return raw, raw


def is_banned_repo(repo: str) -> tuple[bool, str | None]:
    """Check whether a repository belongs to or forks any banned held-out benchmark repo."""
    if not repo or not repo.strip():
        return False, None
    full_norm, short_name = normalize_repo_name(repo)
    if full_norm in BANNED_CANONICAL_REPOS:
        return True, f"banned_canonical_repo:{full_norm}"
    if short_name in BANNED_REPO_TOKENS:
        return True, f"banned_repo_shortname:{short_name}"

    # Token-boundary check catches forks/mirrors/extensions like python-requests,
    # fastapi-fork, rich-mirror, httpx-client, etc., while sparing 'enrichment'/'ostrich'.
    short_tokens = {tok for tok in TOKEN_SPLIT_RE.split(short_name) if tok}
    hit_tokens = sorted(short_tokens & BANNED_REPO_TOKENS)
    if hit_tokens:
        return True, f"banned_repo_token:{hit_tokens[0]}({full_norm})"

    for sub in BANNED_SUBSTRING_REPOS:
        if sub in full_norm:
            return True, f"banned_repo_substring:{sub}({full_norm})"

    # Catch owner/name where owner is textualize / tiangolo / encode / psf with banned repo
    owner = full_norm.split("/", 1)[0] if "/" in full_norm else ""
    if owner in {"fastapi", "textualize", "psf"} and short_name in BANNED_REPO_TOKENS:
        return True, f"banned_owner_repo:{full_norm}"

    return False, None


def tokenize_for_ngrams(text: str) -> list[str]:
    """Lowercase alphanumeric/identifier tokenization for 13-gram checks."""
    return WORD_RE.findall((text or "").lower())


def extract_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Return the set of contiguous word n-grams from text."""
    tokens = tokenize_for_ngrams(text)
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass
class LeakageCheckResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    ngram_overlap_rate: float = 0.0
    matched_tier0_ids: list[str] = field(default_factory=list)
    normalized_repo: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "ngram_overlap_rate": self.ngram_overlap_rate,
            "matched_tier0_ids": self.matched_tier0_ids,
            "normalized_repo": self.normalized_repo,
        }


class LeakageGuard:
    """Enforces Tier-0 ban, repo/fork ban, base_commit ban, and 13-gram overlap=0%."""

    def __init__(
        self,
        tasks_path: Path = DEFAULT_TASKS_PATH,
        dev10_path: Path = DEFAULT_DEV10_PATH,
        val20_path: Path = DEFAULT_VAL20_PATH,
        ngram_n: int = 13,
    ) -> None:
        self.tasks_path = Path(tasks_path)
        self.dev10_path = Path(dev10_path)
        self.val20_path = Path(val20_path)
        self.ngram_n = ngram_n

        self.tasks: list[dict[str, Any]] = load_jsonl(self.tasks_path)
        self.tasks_by_id: dict[str, dict[str, Any]] = {
            t["instance_id"]: t for t in self.tasks
        }
        self.dev10_ids: list[str] = load_slice_ids(self.dev10_path)
        self.val20_ids: list[str] = load_slice_ids(self.val20_path)
        self.holdout_ids: set[str] = set(self.dev10_ids) | set(self.val20_ids)

        missing = self.holdout_ids - set(self.tasks_by_id)
        if missing:
            raise ValueError(f"Holdout IDs missing from {self.tasks_path}: {sorted(missing)}")

        self.holdout_commits: set[str] = {
            str(self.tasks_by_id[i]["base_commit"]).strip().lower()
            for i in self.holdout_ids
            if self.tasks_by_id[i].get("base_commit")
        }
        self.all_benchmark_commits: set[str] = {
            str(t["base_commit"]).strip().lower()
            for t in self.tasks
            if t.get("base_commit")
        }

        # Automatically detect any non-holdout tasks.jsonl entry sharing a base_commit
        # with dev10|val20 (e.g. rich_3894 sharing commit with val20:rich_3882).
        self.eval_pool_commit_collisions: list[str] = sorted(
            t["instance_id"]
            for t in self.tasks
            if t["instance_id"] not in self.holdout_ids
            and str(t.get("base_commit", "")).strip().lower() in self.holdout_commits
        )
        self.tier0_ids: set[str] = self.holdout_ids | set(self.eval_pool_commit_collisions)

        # Build gold-patch file index for dev10|val20
        self.holdout_patch_files: set[str] = set()
        for tid in self.holdout_ids:
            self.holdout_patch_files |= extract_patch_files(
                self.tasks_by_id[tid].get("patch", "")
            )

        # Build 13-gram index over Tier-0 problem_statements (and short normalized forms)
        self.tier0_problem_ngrams: dict[tuple[str, ...], set[str]] = {}
        self.tier0_short_normalized: dict[str, set[str]] = {}
        self.tier0_patch_ngrams: dict[tuple[str, ...], set[str]] = {}
        for tid in sorted(self.tier0_ids):
            task = self.tasks_by_id[tid]
            ps = task.get("problem_statement", "") or ""
            toks = tokenize_for_ngrams(ps)
            if len(toks) >= self.ngram_n:
                for ng in extract_ngrams(ps, self.ngram_n):
                    self.tier0_problem_ngrams.setdefault(ng, set()).add(tid)
            elif len(toks) >= 5:
                norm_short = " ".join(toks)
                self.tier0_short_normalized.setdefault(norm_short, set()).add(tid)

            patch_text = task.get("patch", "") or ""
            for ng in extract_ngrams(patch_text, self.ngram_n):
                self.tier0_patch_ngrams.setdefault(ng, set()).add(tid)

    def check_problem_ngram_overlap(
        self, problem_statement: str
    ) -> tuple[float, list[str]]:
        """Compute 13-gram overlap rate against Tier-0 problem statements."""
        ps = problem_statement or ""
        toks = tokenize_for_ngrams(ps)
        matched_ids: set[str] = set()

        if len(toks) >= self.ngram_n:
            ngs = extract_ngrams(ps, self.ngram_n)
            overlap_count = 0
            for ng in ngs:
                hits = self.tier0_problem_ngrams.get(ng)
                if hits:
                    overlap_count += 1
                    matched_ids |= hits
            rate = overlap_count / len(ngs) if ngs else 0.0
            if rate > 0.0:
                return rate, sorted(matched_ids)

        # Short-statement guard (<13 tokens or exact normalized containment of short Tier-0 titles)
        norm_ps = " ".join(toks)
        if norm_ps:
            for short_ref, ids in self.tier0_short_normalized.items():
                if short_ref == norm_ps or (
                    len(short_ref) >= 30 and short_ref in norm_ps
                ):
                    matched_ids |= ids
            if matched_ids:
                return 1.0, sorted(matched_ids)

        return 0.0, []

    def check_patch_ngram_overlap(self, patch: str) -> tuple[float, list[str]]:
        """Compute 13-gram overlap rate against Tier-0 gold patches."""
        ngs = extract_ngrams(patch or "", self.ngram_n)
        if not ngs:
            return 0.0, []
        matched_ids: set[str] = set()
        hits_count = 0
        for ng in ngs:
            hits = self.tier0_patch_ngrams.get(ng)
            if hits:
                hits_count += 1
                matched_ids |= hits
        return (hits_count / len(ngs)), sorted(matched_ids)

    def check_record(
        self,
        record: dict[str, Any],
        *,
        allow_benchmark_repo: bool = False,
        check_patch_ngrams: bool = False,
    ) -> LeakageCheckResult:
        """Validate a single candidate task record against all leakage rules."""
        reasons: list[str] = []
        matched_tier0: set[str] = set()

        instance_id = str(record.get("instance_id") or "").strip()
        repo = str(record.get("repo") or record.get("repo_name") or "").strip()
        base_commit = str(
            record.get("base_commit") or record.get("commit_hash") or ""
        ).strip().lower()
        problem_statement = str(record.get("problem_statement") or "")
        norm_repo, _ = normalize_repo_name(repo)

        # 1. Tier-0 instance_id hard ban
        if instance_id in self.tier0_ids:
            reasons.append(f"tier0_banned_instance_id:{instance_id}")
            matched_tier0.add(instance_id)

        # 2. Held-out benchmark repo / fork ban
        if not allow_benchmark_repo:
            banned, repo_reason = is_banned_repo(repo)
            if banned and repo_reason:
                reasons.append(repo_reason)

        # 3. base_commit collision check (Tier-0 + all tasks.jsonl commits)
        if base_commit:
            if base_commit in self.holdout_commits:
                reasons.append(f"tier0_base_commit_collision:{base_commit[:12]}")
            elif base_commit in self.all_benchmark_commits:
                reasons.append(f"benchmark_base_commit_collision:{base_commit[:12]}")

        # 4. 13-gram problem_statement overlap check (0.00% allowed)
        ngram_rate, ngram_hits = self.check_problem_ngram_overlap(problem_statement)
        if ngram_rate > 0.0:
            reasons.append(
                f"problem_statement_{self.ngram_n}gram_overlap:{ngram_rate:.6f}"
            )
            matched_tier0.update(ngram_hits)

        # Optional: gold patch 13-gram overlap check
        if check_patch_ngrams and record.get("patch"):
            p_rate, p_hits = self.check_patch_ngram_overlap(str(record["patch"]))
            if p_rate > 0.0:
                reasons.append(f"patch_{self.ngram_n}gram_overlap:{p_rate:.6f}")
                matched_tier0.update(p_hits)

        return LeakageCheckResult(
            passed=(len(reasons) == 0),
            reasons=reasons,
            ngram_overlap_rate=round(ngram_rate, 6),
            matched_tier0_ids=sorted(matched_tier0),
            normalized_repo=norm_repo,
        )

    def filter_records(
        self,
        records: Iterable[dict[str, Any]],
        *,
        check_patch_ngrams: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Filter an iterable of candidate records, returning (clean_records, report)."""
        clean: list[dict[str, Any]] = []
        reason_counts: Counter[str] = Counter()
        total = 0
        max_ngram_overlap_clean = 0.0

        for rec in records:
            total += 1
            res = self.check_record(rec, check_patch_ngrams=check_patch_ngrams)
            if res.passed:
                clean.append(rec)
                if res.ngram_overlap_rate > max_ngram_overlap_clean:
                    max_ngram_overlap_clean = res.ngram_overlap_rate
            else:
                for r in res.reasons:
                    reason_counts[r.split(":", 1)[0]] += 1

        report = {
            "total_checked": total,
            "passed": len(clean),
            "rejected": total - len(clean),
            "rejection_reasons": dict(reason_counts.most_common()),
            "max_clean_13gram_overlap": max_ngram_overlap_clean,
        }
        return clean, report

    def compute_eval_pool_audit(self) -> dict[str, Any]:
        """Compute exact EvalPool zero-overlap subset and full benchmark leakage audit."""
        eval_pool_tasks = [
            t for t in self.tasks if t["instance_id"] not in self.holdout_ids
        ]

        commit_overlap_ids: list[str] = []
        file_overlap_ids: list[str] = []
        both_overlap_ids: list[str] = []
        zero_overlap_ids: list[str] = []
        zero_overlap_by_repo: Counter[str] = Counter()
        eval_pool_by_repo: Counter[str] = Counter()

        commit_pairs: list[dict[str, str]] = []
        holdout_by_commit: dict[str, list[str]] = {}
        for hid in sorted(self.holdout_ids):
            c = str(self.tasks_by_id[hid]["base_commit"]).strip().lower()
            holdout_by_commit.setdefault(c, []).append(hid)

        for t in sorted(eval_pool_tasks, key=lambda x: x["instance_id"]):
            tid = t["instance_id"]
            repo = t["repo"]
            eval_pool_by_repo[repo] += 1
            commit = str(t.get("base_commit", "")).strip().lower()
            pfiles = extract_patch_files(t.get("patch", ""))

            has_commit_ov = commit in self.holdout_commits
            overlap_files = sorted(pfiles & self.holdout_patch_files)
            has_file_ov = bool(overlap_files)

            if has_commit_ov:
                commit_overlap_ids.append(tid)
                commit_pairs.append(
                    {
                        "eval_pool_id": tid,
                        "holdout_ids": ",".join(holdout_by_commit.get(commit, [])),
                        "repo": repo,
                        "base_commit": commit,
                    }
                )
            if has_file_ov:
                file_overlap_ids.append(tid)
            if has_commit_ov and has_file_ov:
                both_overlap_ids.append(tid)
            if not has_commit_ov and not has_file_ov:
                zero_overlap_ids.append(tid)
                zero_overlap_by_repo[repo] += 1

        # Also check internal EvalPool duplicate commits (informational)
        rem_commit_map: dict[str, list[str]] = {}
        for t in eval_pool_tasks:
            c = str(t.get("base_commit", "")).strip().lower()
            rem_commit_map.setdefault(c, []).append(t["instance_id"])
        internal_dup_commits = {
            c: sorted(ids) for c, ids in rem_commit_map.items() if len(ids) > 1
        }

        return {
            "tasks_path": str(self.tasks_path),
            "total_benchmark_tasks": len(self.tasks),
            "dev10_count": len(self.dev10_ids),
            "val20_count": len(self.val20_ids),
            "holdout_union_count": len(self.holdout_ids),
            "dev10_val20_disjoint": len(set(self.dev10_ids) & set(self.val20_ids)) == 0,
            "holdout_unique_gold_patch_files": sorted(self.holdout_patch_files),
            "holdout_unique_gold_patch_file_count": len(self.holdout_patch_files),
            "tier0_commit_collisions_in_eval_pool": commit_pairs,
            "tier0_hard_ban_count": len(self.tier0_ids),
            "tier0_hard_ban_ids": sorted(self.tier0_ids),
            "banned_canonical_repos": sorted(BANNED_CANONICAL_REPOS),
            "banned_repo_tokens": sorted(BANNED_REPO_TOKENS),
            "eval_pool_total": len(eval_pool_tasks),
            "eval_pool_by_repo": dict(sorted(eval_pool_by_repo.items())),
            "eval_pool_file_overlap_count": len(file_overlap_ids),
            "eval_pool_commit_overlap_count": len(commit_overlap_ids),
            "eval_pool_both_overlap_count": len(both_overlap_ids),
            "eval_pool_zero_overlap_count": len(zero_overlap_ids),
            "eval_pool_zero_overlap_by_repo": dict(sorted(zero_overlap_by_repo.items())),
            "eval_pool_zero_overlap_ids": zero_overlap_ids,
            "eval_pool_internal_duplicate_commits": internal_dup_commits,
            "ngram_n": self.ngram_n,
            "allowed_13gram_overlap_rate": 0.0,
        }

    def write_manifests(
        self, manifests_dir: Path = DEFAULT_MANIFESTS_DIR
    ) -> dict[str, Any]:
        """Write manifests/eval_pool_zero_overlap.txt and manifests/leakage_audit.json."""
        manifests_dir = Path(manifests_dir)
        manifests_dir.mkdir(parents=True, exist_ok=True)
        audit = self.compute_eval_pool_audit()

        eval_pool_txt = manifests_dir / "eval_pool_zero_overlap.txt"
        header = [
            "# EvalPool Zero-Overlap Subset (Tier-1 Extended Local Holdout Only; 0% Train Recommended)",
            f"# Exact subset of the {audit['eval_pool_total']} non-dev10/val20 tasks in data/tasks.jsonl",
            "# having ZERO gold-patch source-file overlap and ZERO base_commit overlap with dev10|val20.",
            f"# Count: {audit['eval_pool_zero_overlap_count']} (excludes {audit['eval_pool_file_overlap_count']} file-overlap + {audit['eval_pool_commit_overlap_count']} commit-overlap: rich_3894).",
        ]
        eval_pool_txt.write_text(
            "\n".join(header + audit["eval_pool_zero_overlap_ids"]) + "\n",
            encoding="utf-8",
        )

        audit_json = manifests_dir / "leakage_audit.json"
        audit_json.write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return audit


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zero-leakage guard & EvalPool zero-overlap manifest generator."
    )
    parser.add_argument("--tasks-path", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--dev10-path", type=Path, default=DEFAULT_DEV10_PATH)
    parser.add_argument("--val20-path", type=Path, default=DEFAULT_VAL20_PATH)
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    parser.add_argument(
        "--write-manifests",
        action="store_true",
        help="Write eval_pool_zero_overlap.txt and leakage_audit.json.",
    )
    parser.add_argument(
        "--audit-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL manifest to audit for zero leakage.",
    )
    args = parser.parse_args()

    guard = LeakageGuard(
        tasks_path=args.tasks_path,
        dev10_path=args.dev10_path,
        val20_path=args.val20_path,
    )
    if args.write_manifests or args.audit_jsonl is None:
        audit = guard.write_manifests(args.manifests_dir)
        print(
            json.dumps(
                {
                    "tier0_hard_ban_count": audit["tier0_hard_ban_count"],
                    "eval_pool_total": audit["eval_pool_total"],
                    "eval_pool_file_overlap_count": audit["eval_pool_file_overlap_count"],
                    "eval_pool_commit_overlap_count": audit["eval_pool_commit_overlap_count"],
                    "eval_pool_zero_overlap_count": audit["eval_pool_zero_overlap_count"],
                    "eval_pool_zero_overlap_by_repo": audit["eval_pool_zero_overlap_by_repo"],
                },
                indent=2,
            )
        )

    if args.audit_jsonl is not None:
        rows = load_jsonl(args.audit_jsonl)
        _, report = guard.filter_records(rows)
        print(json.dumps({"file": str(args.audit_jsonl), **report}, indent=2))
        if report["rejected"] > 0:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
