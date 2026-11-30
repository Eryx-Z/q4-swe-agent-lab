#!/usr/bin/env python3
"""Counterfactual Terse-Prompt Augmentation Tool (`50..120` chars PR-title style).

Compresses verbose external SWE problem statements into ultra-terse PR-title prompts
(`50 <= len(prompt) <= 120` chars) matching the `~18.6%-22%` terse-issue slice of the
held-out evaluation benchmark:
  - 50% of augmented prompts include a simulated offline-unreachable GitHub Issue URL
    (`https://github.com/<owner>/<repo>/issues/<num>`) to inoculate the agent against
    attempting curl/network fetches inside the air-gapped sandbox.
  - Strict anti-clairvoyance validator (`validate_terse_prompt_no_leakage`): guarantees
    ZERO unseen private `.py` paths/filenames (especially gold `patch_files`), ZERO
    `/blob/` or `/pull/` source links, ZERO diff hunk markers, and ZERO Tier-0 13-gram overlap!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from q4_swe_lab.data.leakage_guard import LeakageGuard, extract_patch_files, load_jsonl, normalize_repo_name

MIN_TERSE_CHARS = 50
MAX_TERSE_CHARS = 120
DEFAULT_AUGMENT_RATIO = 0.22
DEFAULT_ISSUE_URL_RATIO = 0.50

_MARKDOWN_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_IMAGE_OR_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"https?://\S+")
_PY_PATH_OR_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?:/workspace/|\./)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.py(?:#L\d+(?:-L?\d+)?)?\b"
)
_SOURCE_BLOB_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/(?:blob|tree|commit|pull|compare)/\S+",
    re.IGNORECASE,
)
_SIMULATED_ISSUE_URL_RE = re.compile(
    r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/issues/\d+$"
)
_LEADING_TAG_RE = re.compile(r"^\s*(?:\[[A-Za-z0-9_ -]+\]\s*|(?:bug|feat|fix|issue)\s*:\s*)+", re.IGNORECASE)
_INSTANCE_NUM_RE = re.compile(r"(\d+)$")
_ORACLE_WORDS_RE = re.compile(
    r"\b(?:gold\s+patch|oracle|hint\s+says|diff\s+--git)\b",
    re.IGNORECASE,
)


@dataclass
class TersePromptValidation:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    char_len: int = 0
    has_issue_url: bool = False


def _extract_issue_number(instance_id: str) -> int:
    m = _INSTANCE_NUM_RE.search(instance_id or "")
    if m:
        return max(1, int(m.group(1)))
    digest = hashlib.sha256((instance_id or "task").encode("utf-8")).hexdigest()
    return (int(digest[:6], 16) % 9000) + 100


def build_simulated_offline_issue_url(repo: str, instance_id: str) -> str:
    """Build a realistic offline-unreachable GitHub Issue URL (`https://github.com/org/repo/issues/N`)."""
    norm_repo, short_name = normalize_repo_name(repo or "org/pkg")
    if "/" in norm_repo:
        owner, rname = norm_repo.split("/", 1)
    else:
        owner, rname = "org", (short_name or "pkg")
    # Bound slug lengths so `title + (url)` comfortably fits inside 120 chars
    owner_clean = re.sub(r"[^a-z0-9_.-]", "", owner)[:14] or "org"
    rname_clean = re.sub(r"[^a-z0-9_.-]", "", rname)[:16] or "repo"
    num = _extract_issue_number(instance_id)
    return f"https://github.com/{owner_clean}/{rname_clean}/issues/{num}"


def _clean_candidate_title_text(raw_problem: str, patch_files: Sequence[str]) -> str:
    """Extract and sanitize a concise behavioral headline without leaking `.py` paths."""
    text = (raw_problem or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _MARKDOWN_CODE_BLOCK_RE.sub(" ", text)
    text = _MD_IMAGE_OR_LINK_RE.sub(r"\1", text)
    text = _RAW_URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)

    # Strip explicit .py file paths & patch_files mentions
    text = _PY_PATH_OR_FILE_RE.sub(" ", text)
    for pf in patch_files:
        if pf:
            text = text.replace(pf, " ")
            bname = Path(pf).name
            if bname.endswith(".py"):
                text = text.replace(bname, " ")

    lines = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip().lstrip("#*-•> ").strip()
        ln = _LEADING_TAG_RE.sub("", ln).strip()
        if len(ln) >= 8 and not ln.lower().startswith(("traceback", "file ", "steps to", "to reproduce", "expected", "actual", "version")):
            lines.append(ln)

    headline = lines[0] if lines else " ".join(text.split())
    if len(headline) < 42 and len(lines) >= 2:
        headline = f"{headline.rstrip('.?!:;')} - {lines[1]}"

    # Collapse whitespace & backticks/quotes noise
    headline = headline.replace("`", "")
    headline = re.sub(r"\s+", " ", headline).strip(" -:;,.?!")
    if headline:
        headline = headline[0].upper() + headline[1:]
    return headline


def _fit_length_window(
    core_title: str,
    *,
    min_len: int,
    max_len: int,
    repo_short: str,
    suffix_url: str | None = None,
) -> str:
    """Deterministically fit `core_title` (+ optional `(url)`) strictly inside `[min_len, max_len]`."""
    url_part = f" ({suffix_url})" if suffix_url else ""
    avail_max = max_len - len(url_part)
    avail_min = max(12, min_len - len(url_part))
    if avail_max < 12:
        raise ValueError(f"URL suffix too long ({len(url_part)} chars) for max_len={max_len}")

    title = re.sub(r"\s+", " ", (core_title or "").strip()).rstrip(" .,;:-")
    if not title:
        title = f"Fix unexpected edge-case regression in {repo_short or 'library'} behavior"

    # Pad cleanly if shorter than avail_min
    pad_phrases = [
        f" in {repo_short}" if repo_short and repo_short.lower() not in title.lower() else " in edge-case input",
        " during validation and runtime execution",
        " when handling optional parameters",
    ]
    for pad in pad_phrases:
        if len(title) >= avail_min:
            break
        candidate = (title + pad).strip()
        if len(candidate) <= avail_max:
            title = candidate

    while len(title) < avail_min:
        extra = " in edge cases"
        title = (title + extra)[:avail_max].rstrip()
        if len(title) >= avail_min:
            break
        title = title + "x" * (avail_min - len(title))

    # Truncate cleanly at word boundary if longer than avail_max
    if len(title) > avail_max:
        cut = title[:avail_max].rstrip()
        if " " in cut and len(cut.rsplit(" ", 1)[0]) >= avail_min:
            cut = cut.rsplit(" ", 1)[0].rstrip(" ,;:-")
        title = cut

    final = f"{title}{url_part}"
    # Final exact guard
    if len(final) < min_len:
        pad_needed = min_len - len(final)
        filler = " on edge cases"
        ins = (filler * ((pad_needed // len(filler)) + 2))[:pad_needed]
        final = f"{title}{ins}{url_part}"
    if len(final) > max_len:
        over = len(final) - max_len
        title = title[: max(1, len(title) - over)].rstrip()
        if len(title) + len(url_part) < min_len:
            title = title.ljust(min_len - len(url_part), "s")
        final = f"{title}{url_part}"
    return final


def validate_terse_prompt_no_leakage(
    terse_prompt: str,
    *,
    patch_files: Sequence[str] = (),
    allowed_visible_paths: Sequence[str] = (),
    guard: LeakageGuard | None = None,
    min_chars: int = MIN_TERSE_CHARS,
    max_chars: int = MAX_TERSE_CHARS,
) -> TersePromptValidation:
    """Verify a rewritten terse prompt is within `[50, 120]` chars and leaks ZERO unseen `.py` paths."""
    reasons: list[str] = []
    s = (terse_prompt or "").strip()
    clen = len(s)
    if clen < min_chars or clen > max_chars:
        reasons.append(f"length_out_of_bounds:{clen}_not_in_[{min_chars},{max_chars}]")

    if _ORACLE_WORDS_RE.search(s):
        reasons.append("explicit_oracle_or_diff_marker")
    if "@@" in s or "+++" in s or "--- " in s:
        reasons.append("diff_hunk_syntax_leaked")
    if _SOURCE_BLOB_URL_RE.search(s):
        reasons.append("github_source_blob_or_pr_url_leaked")

    # Validate any URLs present: ONLY simulated offline issue URLs are permitted
    urls = [u.rstrip(").,;]") for u in _RAW_URL_RE.findall(s)]
    has_issue_url = False
    for u in urls:
        if _SIMULATED_ISSUE_URL_RE.match(u):
            has_issue_url = True
        else:
            reasons.append(f"disallowed_url:{u[:60]}")

    allowed_norm = {
        p.removeprefix("/workspace/").removeprefix("./").strip("/")
        for p in allowed_visible_paths
        if p
    }
    allowed_names = {Path(p).name for p in allowed_norm}

    # Check for any .py path or filename not in allowed_visible_paths
    for m in _PY_PATH_OR_FILE_RE.finditer(s):
        hit = m.group(0).split("#", 1)[0].removeprefix("/workspace/").removeprefix("./").strip("/")
        if hit not in allowed_norm and Path(hit).name not in allowed_names:
            reasons.append(f"unseen_py_path_leaked:{hit}")

    # Explicit check against gold patch_files (paths & non-generic basenames)
    s_low = s.lower()
    for pf in patch_files:
        pf_norm = pf.removeprefix("/workspace/").removeprefix("./").strip("/")
        if not pf_norm or pf_norm in allowed_norm:
            continue
        if pf_norm.lower() in s_low:
            reasons.append(f"gold_patch_filepath_leaked:{pf_norm}")
        bname = Path(pf_norm).name
        if bname.endswith(".py") and bname not in {"__init__.py", "setup.py", "conftest.py"}:
            if bname.lower() in s_low and bname not in allowed_names:
                reasons.append(f"gold_patch_filename_leaked:{bname}")

    if guard is not None:
        ng_rate, _ = guard.check_problem_ngram_overlap(s)
        if ng_rate > 0.0:
            reasons.append(f"tier0_ngram_overlap:{ng_rate:.6f}")

    return TersePromptValidation(
        ok=(len(reasons) == 0),
        reasons=reasons,
        char_len=clen,
        has_issue_url=has_issue_url,
    )


def rewrite_to_terse_prompt(
    record: dict[str, Any],
    *,
    attach_issue_url: bool | None = None,
    allowed_visible_paths: Sequence[str] = (),
    llm_rewriter_fn: Callable[[str], str] | None = None,
    guard: LeakageGuard | None = None,
) -> dict[str, Any]:
    """Compress a verbose external task record into a validated `50..120` char terse prompt."""
    iid = str(record.get("instance_id") or "ext__task-1")
    repo = str(record.get("repo") or record.get("repo_normalized") or "org/pkg")
    _, repo_short = normalize_repo_name(repo)
    orig_ps = str(record.get("problem_statement") or "")
    patch = str(record.get("patch") or "")
    patch_files = list(record.get("patch_files") or sorted(extract_patch_files(patch)))

    if attach_issue_url is None:
        digest = hashlib.sha256(iid.encode("utf-8")).digest()
        attach_issue_url = (digest[0] % 2) == 0

    raw_title = llm_rewriter_fn(orig_ps) if llm_rewriter_fn is not None else orig_ps
    cleaned_title = _clean_candidate_title_text(raw_title, patch_files)
    issue_url = build_simulated_offline_issue_url(repo, iid) if attach_issue_url else None

    terse_ps = _fit_length_window(
        cleaned_title,
        min_len=MIN_TERSE_CHARS,
        max_len=MAX_TERSE_CHARS,
        repo_short=repo_short,
        suffix_url=issue_url,
    )

    val = validate_terse_prompt_no_leakage(
        terse_ps,
        patch_files=patch_files,
        allowed_visible_paths=allowed_visible_paths,
        guard=guard,
    )
    if not val.ok:
        # Safe deterministic fallback headline guaranteed free of paths & source links
        fallback_core = f"Fix regression and edge-case handling in {repo_short or 'module'} workflow"
        terse_ps = _fit_length_window(
            fallback_core,
            min_len=MIN_TERSE_CHARS,
            max_len=MAX_TERSE_CHARS,
            repo_short=repo_short,
            suffix_url=issue_url,
        )
        val = validate_terse_prompt_no_leakage(
            terse_ps,
            patch_files=patch_files,
            allowed_visible_paths=allowed_visible_paths,
            guard=guard,
        )
        if not val.ok:
            raise ValueError(f"Failed to construct leak-free terse prompt for {iid}: {val.reasons}")

    out = dict(record)
    out["original_problem_statement"] = orig_ps
    out["problem_statement"] = terse_ps
    out["problem_chars"] = len(terse_ps)
    out["is_short_prompt"] = True
    out["is_counterfactual_terse"] = True
    out["has_simulated_issue_url"] = bool(attach_issue_url)
    return out


def augment_manifest_terse_prompts(
    records: Sequence[dict[str, Any]],
    *,
    target_short_ratio: float = DEFAULT_AUGMENT_RATIO,
    issue_url_ratio: float = DEFAULT_ISSUE_URL_RATIO,
    seed: int = 42,
    guard: LeakageGuard | None = None,
    llm_rewriter_fn: Callable[[str], str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Augment a manifest so at least `target_short_ratio` (~22%) of tasks have terse prompts,
    with exact `issue_url_ratio` (50%) of rewritten prompts carrying simulated offline Issue URLs.
    """
    leak_guard = guard or LeakageGuard()
    total = len(records)
    if total == 0:
        return [], {"total": 0, "augmented_count": 0}

    already_short = [
        idx
        for idx, r in enumerate(records)
        if MIN_TERSE_CHARS <= len(str(r.get("problem_statement") or "")) <= MAX_TERSE_CHARS
    ]
    verbose_indices = [
        idx
        for idx, r in enumerate(records)
        if len(str(r.get("problem_statement") or "")) > MAX_TERSE_CHARS
    ]

    target_total_short = max(len(already_short), round(total * target_short_ratio))
    need_rewrite = min(len(verbose_indices), max(0, target_total_short - len(already_short)))

    rng = random.Random(seed)
    chosen_indices = sorted(rng.sample(verbose_indices, need_rewrite)) if need_rewrite > 0 else []
    n_with_url = round(len(chosen_indices) * issue_url_ratio)
    url_flags = [True] * n_with_url + [False] * (len(chosen_indices) - n_with_url)
    rng.shuffle(url_flags)
    flag_by_idx = dict(zip(chosen_indices, url_flags))

    augmented_out: list[dict[str, Any]] = []
    rewritten_with_url = 0
    for idx, rec in enumerate(records):
        if idx in flag_by_idx:
            with_url = flag_by_idx[idx]
            rewritten = rewrite_to_terse_prompt(
                rec,
                attach_issue_url=with_url,
                guard=leak_guard,
                llm_rewriter_fn=llm_rewriter_fn,
            )
            if rewritten["has_simulated_issue_url"]:
                rewritten_with_url += 1
            augmented_out.append(rewritten)
        else:
            augmented_out.append(dict(rec))

    final_short = sum(
        1 for r in augmented_out if len(str(r.get("problem_statement") or "")) < 150
    )
    summary = {
        "total": total,
        "already_short_count": len(already_short),
        "augmented_count": len(chosen_indices),
        "augmented_with_issue_url_count": rewritten_with_url,
        "augmented_issue_url_ratio": round(
            rewritten_with_url / len(chosen_indices), 4
        )
        if chosen_indices
        else 0.0,
        "final_short_prompt_count": final_short,
        "final_short_prompt_ratio": round(final_short / total, 4),
    }
    return augmented_out, summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Counterfactual terse-prompt augmenter (50-120 chars + 50% offline Issue URLs)."
    )
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--ratio", type=float, default=DEFAULT_AUGMENT_RATIO)
    parser.add_argument("--issue-url-ratio", type=float, default=DEFAULT_ISSUE_URL_RATIO)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    guard = LeakageGuard()
    out_rows, summary = augment_manifest_terse_prompts(
        rows,
        target_short_ratio=args.ratio,
        issue_url_ratio=args.issue_url_ratio,
        seed=args.seed,
        guard=guard,
    )
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps({"output": str(args.output_jsonl), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
