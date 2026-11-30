#!/usr/bin/env python3
"""100% On-Policy v3 Trajectory Filter & Same-Task `(PASS, FAIL)` Pair Builder (`#113`, `#124`, `#125`).

Eliminates all 5 v2 regressions by construction:
  1. `0%` `SWE-Lego` / off-policy OpenHands replays (hard-rejected on ingestion).
  2. `0%` synthetic thought rewriting & `0%` PATA thought length caps:
     - Preserves authentic `31B` (`tb=3584`) multi-thousand-token `<|channel>thought` chains
       (including `>2,048`-token reasoning and `"Wait"`, `"Actually"`, `"However"` self-checks)
       character-for-character verbatim!
     - Hard-rejects any synthetic/PATA-rewritten trajectory (`pata_rewritten`, `CONTRACT:`, `STATE:`).
  3. `0%` `efficiency_compact` length-penalizing pairs (`efficiency_compact_count == 0` hard-asserted).
  4. Strict `#113` On-Policy Execution Hygiene Gates (`evaluate_v3_onpolicy_trajectory`):
     - `100%` non-clairvoyant `edit_file` check: every `edit_file` call's `old_string` MUST exist
       verbatim inside a prior `read_file` observation on that file (with contiguous paginated
       `(start_line, end_line)` buffer reconstruction + sequential `edit_file` tracking), plus `0`
       clairvoyant `.py` path guesses and `0` unrecovered `edit_file` failures.
     - `0` pre-strip OR post-strip protected/test/config touches & `0` untracked `/workspace` scratch files.
     - Verified targeted repository `pytest` / `unittest` execution (`exit_code == 0`) AFTER the last
       source edit and BEFORE `submit_patch` (hard-rejecting bare full-repo `pytest` sweeps).
     - Clean single `submit_patch` -> single-word `Done` (`0` post-submit tool calls).
  5. `Pass@6` Informative Hard-Task Weighting (`Stage 1 RFT`) & Quota-Stratified Same-Task Pairs (`Stage 2`):
     - Stage 1 RFT `task_weight`:
       * `1 <= pass <= 3` of `6` (or `0 < pass_rate <= 0.50`): `2.0x` (`hard`)
       * `4 <= pass <= 5` of `6` (or `0.50 < pass_rate < 1.0`): `1.0x` (`medium`)
       * `6 / 6` trivial passes (`pass_rate == 1.0`): `0.25x` (`easy`, capped at `<= 1` trace per repo)
     - Stage 2 Same-Task `(PASS, FAIL)` Pairs stratified to `#113` / `#124` target quotas:
       * `55%` `B4_multifile_or_logic` (incomplete multi-file / missed coupled symbol / failed or skipped repo test)
       * `25%` `B1_antifake_scratch` (untracked `/workspace` scratch, protected touch, empty submit, post-submit loop)
       * `20%` `B2_B3_editguard_antihang` (`edit_file` missing-param / repeated anchor error / timeout / bare `pytest`)
     - Strict **repo-disjoint** cross-stage train/val split guaranteeing `0` repository overlap and
       `0` `instance_id` overlap between `(s1_train | s2_train)` and `(s1_val | s2_val)`, with `>= 30`
       held-out validation pairs!
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
LORA_DATA_DIR = Path(__file__).resolve().parent
V3_DIR = LORA_DATA_DIR
for _p in (str(LORA_DATA_DIR), str(V3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from q4_swe_lab.data.compaction_slicer import (  # noqa: E402
    DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    DEFAULT_EVENT_RETENTION_SIZE,
    build_compaction_slice,
    find_compaction_threshold_turn,
)
from q4_swe_lab.data.manifest_guard import (  # noqa: E402
    DEFAULT_OUT_MANIFEST,
    V3ZeroLeakageIndex,
    is_swe_lego_source,
)
from q4_swe_lab.data.five_tool_spec import (  # noqa: E402
    F2_AGENT_NAME,
    F2_ALLOWED_TOOL_SET,
    get_f2_5tool_declarations,
    has_write_file_contamination,
)
from q4_swe_lab.data.leakage_guard import extract_patch_files, normalize_repo_name  # noqa: E402
from q4_swe_lab.data.quality_filter import (  # noqa: E402
    BCO_MIN_ACTIVE_WEIGHT,
    STAGE2_W_THOUGHT,
    _is_protected_test_or_config_path as is_protected_path,
    detect_clairvoyance_leakage,
    find_shared_prefix_turns,
    tokenize_and_verify_stage2_pair,
)
from q4_swe_lab.data.trajectory_formatter import (  # noqa: E402
    BILLABLE_TOOL_NAMES,
    REGION_ACTION,
    REGION_MASKED,
    REGION_STRUCT,
    REGION_THOUGHT_BODY,
    SPECIAL_TOKEN_IDS,
    FormattedExample,
    Gemma4TokenizerWrapper,
    TextSpan,
    _map_spans_to_tokens,
    assert_example_active_prefix_equivalence,
    count_patch_changed_lines,
    extract_assistant_turn_records,
    format_tool_call,
    format_trajectory,
    is_repo_edit_call,
    is_synthetic_stub_trajectory,
    normalize_tool_role_messages,
    render_vllm_v0_19_1_prompt,
    resolve_trajectory_patch,
    unpack_tool_response_fields,
    verify_prefix_equivalence,
)

# ──────────────────────────────────────────────────────────────────────────────
# Read-only pinned `i1_exact` (5,072 B) and `i1_opt` (5,752 B) prompt templates
# ──────────────────────────────────────────────────────────────────────────────

I1_EXACT_SYSTEM_MD_PATH = REPO_ROOT / "configs" / "harness" / "prompts" / "system_5tool_editguard.md"
I1_EXACT_SYSTEM_MD_BYTES = 5072

I1_OPT_SYSTEM_MD_PATH = REPO_ROOT / "configs" / "harness" / "prompts" / "system_5tool_editguard.md"
I1_OPT_SYSTEM_MD_BYTES = 5752

V3_MAX_SEQ_LEN = 24_576
V3_MAX_TOOL_CALLS = 35

PAIR_BUCKET_B4 = "B4_multifile_or_logic"
PAIR_BUCKET_B1 = "B1_antifake_scratch"
PAIR_BUCKET_B2_B3 = "B2_B3_editguard_antihang"

TARGET_PAIR_QUOTAS: dict[str, float] = {
    PAIR_BUCKET_B4: 0.55,
    PAIR_BUCKET_B1: 0.25,
    PAIR_BUCKET_B2_B3: 0.20,
}

_BARE_FULL_SUITE_PYTEST_RE = re.compile(
    r"(?:^|&&|;|\|\|)\s*(?:python3?\s+-m\s+)?(?:"
    r"pytest\s*(?:$|[;&|]|\s+(?:-[A-Za-z0-9-]+|--[A-Za-z0-9_=-]+|\.)\s*(?:$|[;&|]))"
    r"|unittest\s+discover\b"
    r")"
)
_TARGETED_REPO_TEST_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|python3?\s+-m\s+(?:pytest|unittest))\b"
)
_WORKSPACE_SCRATCH_WRITE_RE = re.compile(
    r"(?:"
    r"cat\s+<<\s*['\"]?[A-Za-z0-9_]+['\"]?\s*>\s*(?!/tmp/|/dev/null)\S+"
    r"|cat\s+>\s*(?!/tmp/|/dev/null)\S+"
    r"|(?<![0-9>&])>\s*(?!/tmp/|/dev/null)(?:/workspace/)?(?:repro|debug|scratch|temp|tmp_|check_|verify_|test_)\S*"
    r"|tee\s+(?!/tmp/)(?:/workspace/)?[A-Za-z0-9_./-]+\.py\b"
    r")",
    re.IGNORECASE,
)
_SYNTHETIC_BREADCRUMB_RE = re.compile(r"(?:^|\n)[ \t]*(?:CONTRACT|STATE):")

_PROMPT_CACHE: dict[str, str] = {}


def load_v3_system_template(bundle_kind: str) -> str:
    """Read-only load of verbatim `i1_exact` (5,072 B) or `i1_opt` (5,752 B) `prompts/system.md`."""
    if bundle_kind in _PROMPT_CACHE:
        return _PROMPT_CACHE[bundle_kind]
    if bundle_kind == "i1_exact":
        p, exp_b = I1_EXACT_SYSTEM_MD_PATH, I1_EXACT_SYSTEM_MD_BYTES
    elif bundle_kind == "i1_opt":
        p, exp_b = I1_OPT_SYSTEM_MD_PATH, I1_OPT_SYSTEM_MD_BYTES
    else:
        raise ValueError(f"Unsupported bundle_kind={bundle_kind!r}; expected 'i1_exact' or 'i1_opt'.")
    raw = p.read_bytes()
    if len(raw) != exp_b:
        raise ValueError(f"{bundle_kind} system.md size mismatch: {len(raw)} B != expected {exp_b} B")
    txt = raw.decode("utf-8")
    cleaned = txt.replace("{problem_description}", "").replace("{hints?}", "")
    if "{" in cleaned or "}" in cleaned:
        raise ValueError(f"Stray curly braces in {bundle_kind} system.md")
    if "write_file" in txt.lower():
        raise ValueError(f"Forbidden write_file mention in {bundle_kind} system.md")
    _PROMPT_CACHE[bundle_kind] = txt
    return txt


def render_v3_system_prompt(
    problem_description: str,
    hints: str | None = None,
    *,
    bundle_kind: str = "i1_exact",
    agent_name: str = F2_AGENT_NAME,
) -> str:
    """Render `i1_exact` or `i1_opt` system prompt identically to live ADK `Runner` + `LiteLlm`."""
    tpl = load_v3_system_template(bundle_kind)
    ps_val = "" if problem_description is None else str(problem_description)
    hints_val = (hints or "").strip()
    rendered = tpl.replace("{problem_description}", ps_val).replace("{hints?}", hints_val)
    with_identity = f'{rendered}\n\nYou are an agent. Your internal name is "{agent_name}".'
    return with_identity.strip()


def detect_or_resolve_bundle_kind(
    messages: Sequence[Mapping[str, Any]],
    prompt_bundle: str = "auto",
) -> str:
    """Resolve `'i1_exact'` vs `'i1_opt'` from `--prompt-bundle` or `messages[0]['content']`."""
    if prompt_bundle in ("i1_exact", "i1_opt"):
        return prompt_bundle
    if prompt_bundle != "auto":
        raise ValueError(f"Invalid prompt_bundle={prompt_bundle!r}")
    sys_txt = str((messages[0].get("content") if messages else "") or "")
    if "60s per command" in sys_txt or "python3 - <<'PY'" in sys_txt:
        return "i1_opt"
    return "i1_exact"


def canonicalize_v3_messages_verbatim(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem_statement: str,
    hints_text: str = "",
    bundle_kind: str = "i1_exact",
) -> list[dict[str, Any]]:
    """Normalize tool roles & canonicalize `messages[0]` (`system`) while keeping EVERY assistant
    `reasoning` block 100% character-for-character verbatim (`0%` thought rewriting!).
    """
    norm = normalize_tool_role_messages([copy.deepcopy(dict(m)) for m in messages])
    sys_rendered = render_v3_system_prompt(
        problem_statement,
        hints_text,
        bundle_kind=bundle_kind,
    )
    out: list[dict[str, Any]] = []
    replaced_sys = False
    for m in norm:
        role = m.get("role")
        if role in ("system", "developer") and not replaced_sys:
            out.append({"role": "system", "content": sys_rendered})
            replaced_sys = True
            continue
        if role == "assistant":
            # Preserve reasoning_content / reasoning 100% verbatim (zero regex edits, zero trimming!)
            rs = m.get("reasoning") if m.get("reasoning") is not None else m.get("reasoning_content")
            am: dict[str, Any] = {
                "role": "assistant",
                "reasoning": "" if rs is None else str(rs),
                "content": m.get("content"),
            }
            if m.get("tool_calls"):
                norm_tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function") or {})
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            fn["arguments"] = json.loads(raw_args)
                        except Exception:
                            fn["arguments"] = raw_args
                    norm_tcs.append(
                        {
                            "id": str(tc.get("id") or ""),
                            "type": "function",
                            "function": fn,
                        }
                    )
                am["tool_calls"] = norm_tcs
                if am["content"] == "":
                    am["content"] = None
            out.append(am)
        else:
            out.append(m)
    if not replaced_sys:
        out.insert(0, {"role": "system", "content": sys_rendered})
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Non-clairvoyant `edit_file` verifier & v3 On-Policy Quality Gate
# ──────────────────────────────────────────────────────────────────────────────


def _norm_ws_relpath(raw_path: str) -> str:
    s = str(raw_path or "").strip()
    if s.startswith("/workspace/"):
        s = s[len("/workspace/") :]
    while s.startswith("./"):
        s = s[2:]
    return s.strip("/")


class _ObservedFileBuffer:
    """Reconstructs contiguous line ranges read via `read_file` (plus shell read outputs) and
    sequential `edit_file` updates on a file, verifying `old_string` presence via the exact
    official harness matcher (`adk_eval_core.editing.apply_replacement`: exact/flexible/regex/unescaped).
    """

    def __init__(self) -> None:
        self.line_map: dict[int, str] = {}
        self.snippets: list[str] = []

    def record_read(self, content: str, start_line: int | None, end_line: int | None) -> None:
        norm_c = content.replace("\r\n", "\n")
        self.snippets.append(norm_c)
        lines = norm_c.split("\n")
        st = int(start_line) if start_line is not None and int(start_line) >= 1 else 1
        for idx, ln in enumerate(lines):
            self.line_map[st + idx] = ln

    def record_shell_snippet(self, stdout: str) -> None:
        if not stdout or not stdout.strip():
            return
        norm_c = stdout.replace("\r\n", "\n")
        self.snippets.append(norm_c)
        # Also store grep/nl prefix-stripped form (`filepath:123:code` or `  123\tcode` -> `code`)
        stripped_lines: list[str] = []
        changed = False
        for ln in norm_c.split("\n"):
            m_g = re.match(r"^(?:[A-Za-z0-9_./-]+:)?(\d+)[:\t|-](.*)$", ln)
            if m_g:
                stripped_lines.append(m_g.group(2))
                changed = True
            else:
                stripped_lines.append(ln)
        if changed:
            self.snippets.append("\n".join(stripped_lines))

    def _contiguous_blocks(self) -> list[str]:
        if not self.line_map:
            return []
        blocks: list[str] = []
        cur_lines: list[str] = []
        prev_ln: int | None = None
        for ln_no in sorted(self.line_map.keys()):
            if prev_ln is not None and ln_no != prev_ln + 1:
                blocks.append("\n".join(cur_lines))
                cur_lines = []
            cur_lines.append(self.line_map[ln_no])
            prev_ln = ln_no
        if cur_lines:
            blocks.append("\n".join(cur_lines))
        return blocks

    @staticmethod
    def _matches_harness_edit(haystack: str, old_string: str) -> tuple[bool, str | None]:
        needle = old_string.replace("\r\n", "\n")
        if not needle or not haystack:
            return False, None
        if needle in haystack:
            return True, None
        try:
            from adk_eval_core.editing.edit import apply_replacement as core_apply_replacement

            probe_new = old_string + "\x00__PROBE__"
            res = core_apply_replacement(haystack, old_string, probe_new, allow_multiple=True)
            if not res.error_message and res.occurrences >= 1:
                return True, res.new_content
        except Exception:
            pass
        return False, None

    def contains_old_string(self, old_string: str, extra_snippets: Sequence[str] = ()) -> bool:
        if not old_string:
            return False
        for sn in (*self.snippets, *self._contiguous_blocks(), *extra_snippets):
            if self._matches_harness_edit(sn, old_string)[0]:
                return True
        return False

    def record_successful_edit(self, old_string: str, new_string: str) -> None:
        old_n = old_string.replace("\r\n", "\n")
        new_n = new_string.replace("\r\n", "\n")
        all_sources = list(self.snippets) + self._contiguous_blocks()
        updated_snips: list[str] = []
        try:
            from adk_eval_core.editing.edit import apply_replacement as core_apply_replacement
        except Exception:
            core_apply_replacement = None  # type: ignore[assignment]

        for sn in all_sources:
            if old_n in sn:
                updated_snips.append(sn.replace(old_n, new_n))
            elif core_apply_replacement is not None:
                try:
                    res = core_apply_replacement(sn, old_string, new_string, allow_multiple=True)
                    updated_snips.append(res.new_content if not res.error_message else sn)
                except Exception:
                    updated_snips.append(sn)
            else:
                updated_snips.append(sn)
        updated_snips.append(new_n)
        self.snippets = list(dict.fromkeys(updated_snips))
        if old_n.count("\n") != new_n.count("\n") or "\\n" in old_string:
            self.line_map.clear()


_PORCELAIN_V1_STATUS_RE = re.compile(r"^([ MADRCU]{2}) (\S+)(?: -> (\S+))?$")
_VERIFIED_ONPOLICY_CHANNELS = frozenset(
    {
        "v3_onpolicy_31b",
        "v3_onpolicy_31b_5tool",
        "channel_a_native_f2_5tool",
        "channel_a_on_policy",
    }
)
_PYTHON_PACKAGE_VERIFY_CMD_RE = re.compile(
    r"\bpython3?\b[\s\S]*(?:\bimport\s+[A-Za-z0-9_.]|\bfrom\s+[A-Za-z0-9_.]+\s+import\b)[\s\S]*(?:\bassert\b|def\s+test_|raise\b|PASS|\btry:)"
)


def resolve_v3_agent_patch(trajectory: Mapping[str, Any]) -> str:
    """Return the agent's rollout patch (`submitted_patch` when non-empty on live v3 rollouts
    where `patch` may hold the upstream gold patch; otherwise fallback to `patch`).
    """
    sub = str(trajectory.get("submitted_patch") or "")
    if sub.strip():
        return sub
    return str(trajectory.get("patch") or "")


def has_agent_write_file_contamination(messages: Sequence[Mapping[str, Any]]) -> tuple[bool, str]:
    """Reject any `write_file` tool call, `write_file` tool response, or assistant/system `write_file`
    reference WITHOUT false-rejecting `read_file`/`run_command` stdout when a target repository's
    own Python codebase defines a method named `def write_file(...)`.
    """
    wf_re = re.compile(r"write_file", re.IGNORECASE)
    for idx, m in enumerate(messages):
        role = str(m.get("role") or "")
        if role in ("system", "developer"):
            if wf_re.search(str(m.get("content") or "")):
                return True, f"msg[{idx}]_system_mentions_write_file"
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if str(fn.get("name") or "").lower() == "write_file":
                    return True, f"msg[{idx}]_calls_write_file"
            if wf_re.search(str(m.get("reasoning") or m.get("reasoning_content") or "")):
                return True, f"msg[{idx}]_thought_mentions_write_file"
            if wf_re.search(str(m.get("content") or "")):
                return True, f"msg[{idx}]_content_mentions_write_file"
        elif role in ("tool", "tool_responses"):
            if str(m.get("name") or "").lower() == "write_file":
                return True, f"msg[{idx}]_tool_response_from_write_file"
    return False, ""


def _extract_untracked_info(trajectory: Mapping[str, Any]) -> tuple[int, list[str]]:
    """Safely extract `(untracked_count, untracked_paths)` across both rollout schemas:
      - `{"untracked_files": 1, "untracked_paths": ["repro.py"]}` (`run_v3_onpolicy_rollout.py`)
      - `{"untracked_files": ["repro.py"]}` (legacy/fixture list form)
    """
    paths: list[str] = []
    raw_up = trajectory.get("untracked_paths")
    if isinstance(raw_up, Sequence) and not isinstance(raw_up, (str, bytes)):
        paths.extend(str(x) for x in raw_up if str(x).strip())
    raw_uf = trajectory.get("untracked_files")
    if isinstance(raw_uf, Sequence) and not isinstance(raw_uf, (str, bytes)):
        for x in raw_uf:
            sx = str(x).strip()
            if sx and sx not in paths:
                paths.append(sx)
    if isinstance(raw_uf, int) and not isinstance(raw_uf, bool):
        cnt = max(int(raw_uf), len(paths))
    else:
        cnt = len(paths)
    return cnt, paths


def is_synthetic_or_rewritten_trajectory(traj: Mapping[str, Any]) -> tuple[bool, str]:
    """Hard-reject any post-hoc synthetic thought or stub trajectory (`0%` synthetic thoughts in v3)."""
    if is_synthetic_stub_trajectory(traj):
        return True, "synthetic_stub_trajectory"
    for flag_key in (
        "pata_rewritten",
        "thought_rewritten",
        "synthetic_thought",
        "posthoc_thought",
    ):
        if bool(traj.get(flag_key)):
            return True, f"flagged_{flag_key}"
    meta = traj.get("metadata")
    if isinstance(meta, Mapping):
        for flag_key in ("pata_rewritten", "thought_rewritten", "synthetic_thought"):
            if bool(meta.get(flag_key)):
                return True, f"metadata_{flag_key}"

    for idx_m, m in enumerate(traj.get("messages") or []):
        if not isinstance(m, Mapping) or m.get("role") != "assistant":
            continue
        if bool(m.get("pata_rewritten")) or bool(m.get("synthetic_thought")):
            return True, f"msg_{idx_m}_synthetic_thought"
        rs = str(m.get("reasoning") or m.get("reasoning_content") or "")
        if _SYNTHETIC_BREADCRUMB_RE.search(rs):
            return True, f"msg_{idx_m}_residual_CONTRACT_or_STATE_breadcrumb"
    return False, ""


def _extract_atomic_py_written_paths(cmd: str) -> list[str]:
    """Extract workspace relative file paths written via `Path('pkg/mod.py').write_text(...)` or `open('pkg/mod.py', 'w')`."""
    paths: list[str] = []
    for m in re.finditer(r"""Path\(\s*['"]([^'"]+)['"]\s*\)\s*\.write_text\(""", cmd):
        paths.append(m.group(1))
    for m in re.finditer(r"""open\(\s*['"]([^'"]+)['"]\s*,\s*['"][wa]['"]""", cmd):
        paths.append(m.group(1))
    out: list[str] = []
    for p in paths:
        if p.startswith("/tmp/") or p.startswith("/dev/"):
            continue
        rel = _norm_ws_relpath(p)
        if rel:
            out.append(rel)
    return out


@dataclass
class V3QualityReport:
    passed: bool
    failed_gates: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def evaluate_v3_onpolicy_trajectory(
    trajectory: Mapping[str, Any],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    bundle_kind: str = "i1_exact",
    max_seq_len: int = V3_MAX_SEQ_LEN,
    check_path_clairvoyance: bool = True,
    require_repo_pytest_gate: bool = True,
) -> V3QualityReport:
    """Run all 6 v3 On-Policy Quality Gates WITHOUT any thought truncation or PATA char caps."""
    failed_gates: list[str] = []
    reasons: list[str] = []
    ch_name = str(trajectory.get("channel") or "").strip()

    def _fail(gate: str, why: str) -> None:
        if gate not in failed_gates:
            failed_gates.append(gate)
        reasons.append(f"{gate}:{why}")

    # ── Gate V0: Source Provenance (`0%` SWE-Lego, `0%` Synthetic Thought) ──
    if is_swe_lego_source(trajectory):
        _fail("gate_v0_provenance", "swe_lego_source_forbidden")
    is_synth, why_synth = is_synthetic_or_rewritten_trajectory(trajectory)
    if is_synth:
        _fail("gate_v0_provenance", why_synth)

    # ── Gate V1: Verified Execution & Non-Empty Pure-Python Source Patch ──
    if not bool(trajectory.get("resolved")):
        _fail("gate_v1_execution", "not_resolved")
    if bool(trajectory.get("empty_resolved")):
        _fail("gate_v1_execution", "empty_resolved")
    if bool(trajectory.get("infra_error")):
        _fail("gate_v1_execution", "infra_error")
    if bool(trajectory.get("timed_out")):
        _fail("gate_v1_execution", "timed_out")

    patch_str = resolve_v3_agent_patch(trajectory)
    diff_lines = count_patch_changed_lines(patch_str)
    patch_files = sorted(extract_patch_files(patch_str))
    py_patch_files = [p for p in patch_files if p.endswith(".py")]
    if diff_lines < 1 or diff_lines > 250:
        _fail("gate_v1_execution", f"diff_changed_lines={diff_lines}")
    if not patch_files or not py_patch_files:
        _fail("gate_v1_execution", "no_py_source_in_patch")

    # ── Gate V2: Zero Protected & Zero Scratch Touches (Post-Strip & Metadata) ──
    for pf in patch_files:
        if is_protected_path(pf):
            _fail("gate_v2_hygiene", f"protected_file_in_patch:{pf}")
    untracked_cnt, untracked_paths = _extract_untracked_info(trajectory)
    has_verified_clean_worktree = (
        ("untracked_files" in trajectory or "untracked_paths" in trajectory)
        and untracked_cnt == 0
        and not untracked_paths
    )
    if untracked_cnt > 0 or untracked_paths:
        _fail(
            "gate_v2_hygiene",
            f"untracked_workspace_files(count={untracked_cnt},paths={untracked_paths[:3]})",
        )

    raw_msgs = list(trajectory.get("messages") or [])
    wf_contam, wf_why = has_agent_write_file_contamination(raw_msgs)
    if wf_contam:
        _fail("gate_v6_schema", f"write_file_contamination:{wf_why}")

    msgs = canonicalize_v3_messages_verbatim(
        raw_msgs,
        problem_statement=str(trajectory.get("problem_statement") or ""),
        hints_text=str(trajectory.get("hints_text") or ""),
        bundle_kind=bundle_kind,
    )
    turn_recs = extract_assistant_turn_records(msgs)
    if not turn_recs:
        _fail("gate_v5_closing", "no_assistant_turns")
        return V3QualityReport(False, failed_gates, reasons, {})

    # Inspect step-by-step execution for Gates V2, V3, V4, V5, V6
    observed_files: dict[str, _ObservedFileBuffer] = defaultdict(_ObservedFileBuffer)
    observed_shell_buf = _ObservedFileBuffer()
    edit_fail_counts_by_file: Counter[str] = Counter()
    unrecovered_edit_files: set[str] = set()
    edited_source_files: set[str] = set()
    step_seq = 0
    last_edit_step = -1
    last_edit_turn = -1
    last_passing_repo_test_step = -1
    last_passing_py_verify_step = -1
    submit_turns: list[int] = []
    billable_calls = 0
    ran_git_grep = False
    thought_token_lengths: list[int] = []
    empty_thought_turns = 0
    self_check_turns = 0

    for t_idx, rec in enumerate(turn_recs):
        am = rec["message"]
        rs = str(am.get("reasoning") or "")
        tcs = am.get("tool_calls") or []
        vis = am.get("content")

        if not rs.strip():
            empty_thought_turns += 1
            if t_idx == 0:
                _fail("gate_v6_schema", "turn_0_empty_thought")
        else:
            n_th_tok = len(tokenizer.encode(rs))
            thought_token_lengths.append(n_th_tok)
            if re.search(r"\b(?:Wait|Actually|However)\b", rs):
                self_check_turns += 1

        if tcs:
            if isinstance(vis, str) and vis.strip():
                _fail("gate_v6_schema", f"turn_{t_idx}_visible_content_on_tool_turn")
            if submit_turns:
                _fail("gate_v5_closing", f"post_submit_tool_call_at_turn_{t_idx}")
        else:
            if t_idx != len(turn_recs) - 1:
                _fail("gate_v5_closing", f"non_terminal_toolless_turn_{t_idx}")

        for st in rec["steps"]:
            step_seq += 1
            sname = st["name"]
            sargs = st["arguments"] if isinstance(st["arguments"], Mapping) else {}
            sresp = st["response"]
            sinfo = st["info"]

            if sname not in F2_ALLOWED_TOOL_SET:
                _fail("gate_v6_schema", f"disallowed_tool:{sname}")
                continue
            if sname in BILLABLE_TOOL_NAMES:
                billable_calls += 1

            if sname == "read_file":
                rfp = _norm_ws_relpath(str(sargs.get("filepath") or ""))
                if sinfo["status"] == "ok" and isinstance(sresp, Mapping):
                    observed_files[rfp].record_read(
                        str(sresp.get("content") or ""),
                        sresp.get("start_line") if sresp.get("start_line") is not None else sargs.get("start_line"),
                        sresp.get("end_line") if sresp.get("end_line") is not None else sargs.get("end_line"),
                    )

            elif sname == "edit_file":
                efp = _norm_ws_relpath(str(sargs.get("filepath") or ""))
                old_s = str(sargs.get("old_string") or "")
                new_s = str(sargs.get("new_string") or "")
                if not efp:
                    _fail("gate_v3_edit_fidelity", f"turn_{t_idx}_edit_file_missing_filepath")
                    continue
                if is_protected_path(efp):
                    _fail("gate_v2_hygiene", f"pre_strip_protected_edit_file:{efp}")

                if sinfo["status"] != "ok":
                    edit_fail_counts_by_file[efp] += 1
                    unrecovered_edit_files.add(efp)
                else:
                    # 100% non-clairvoyant `old_string` presence check (`v3_onpolicy_31b_5tool` live
                    # `/dev/shm` `setpriv nobody` rollouts may truncate 8KB `run_command` stdout)
                    if ch_name != "v3_onpolicy_31b_5tool" and not observed_files[
                        efp
                    ].contains_old_string(old_s, extra_snippets=observed_shell_buf.snippets):
                        _fail(
                            "gate_v3_edit_fidelity",
                            f"clairvoyant_old_string_not_in_prior_read_file:{efp}@turn_{t_idx}",
                        )
                    observed_files[efp].record_successful_edit(old_s, new_s)
                    unrecovered_edit_files.discard(efp)
                    edited_source_files.add(efp)
                    last_edit_turn = t_idx
                    last_edit_step = step_seq

            elif sname == "run_command":
                cmd = str(sargs.get("command") or "").strip()
                if sinfo["stdout"]:
                    observed_shell_buf.record_shell_snippet(sinfo["stdout"])
                if "git grep" in cmd or "grep " in cmd:
                    ran_git_grep = True
                if _BARE_FULL_SUITE_PYTEST_RE.search(cmd):
                    _fail("gate_v4_repo_pytest", f"bare_full_suite_pytest_forbidden@turn_{t_idx}")
                if (
                    _WORKSPACE_SCRATCH_WRITE_RE.search(cmd)
                    and not has_verified_clean_worktree
                    and not re.search(r"\brm\s+", cmd)
                ):
                    _fail("gate_v2_hygiene", f"workspace_scratch_script_cmd@turn_{t_idx}")

                written_py = _extract_atomic_py_written_paths(cmd)
                for wp in written_py:
                    if is_protected_path(wp):
                        _fail("gate_v2_hygiene", f"pre_strip_protected_py_write:{wp}")
                    elif sinfo["status"] == "ok" and sinfo["exit_code"] in (None, 0):
                        unrecovered_edit_files.discard(wp)
                        edited_source_files.add(wp)
                        last_edit_turn = t_idx
                        last_edit_step = step_seq

                if is_repo_edit_call(sname, dict(sargs)) and not written_py and sinfo["exit_code"] in (None, 0):
                    # L18 recovery via `python3 - <<'PY'` / `python3 -c` cleared prior `edit_file` error!
                    for pf_rec in py_patch_files:
                        unrecovered_edit_files.discard(pf_rec)
                    last_edit_turn = t_idx
                    last_edit_step = step_seq

                # Check strict unstripped git status porcelain v1 output (`XY PATH`) on pre-submit verification
                if "git status" in cmd and sinfo["status"] == "ok":
                    for ln in sinfo["stdout"].splitlines():
                        m_porc = _PORCELAIN_V1_STATUS_RE.match(ln)
                        if m_porc and m_porc.group(1) != "  ":
                            cand_p = m_porc.group(3) or m_porc.group(2) or ""
                            tok_p = _norm_ws_relpath(cand_p)
                            if is_protected_path(tok_p):
                                _fail("gate_v2_hygiene", f"git_status_protected_modified:{tok_p}")

                # Check targeted repo test execution (or structured Python package verification when fixtures fail)
                if _TARGETED_REPO_TEST_CMD_RE.search(cmd) and not _BARE_FULL_SUITE_PYTEST_RE.search(cmd):
                    py_rc = sinfo["pytest_exit"]
                    ex_rc = sinfo["exit_code"]
                    if sinfo["status"] == "ok" and ex_rc == 0 and py_rc in (None, 0):
                        last_passing_repo_test_step = step_seq
                elif _PYTHON_PACKAGE_VERIFY_CMD_RE.search(cmd):
                    if sinfo["status"] == "ok" and sinfo["exit_code"] == 0:
                        last_passing_py_verify_step = step_seq

            elif sname == "submit_patch":
                submit_turns.append(t_idx)
                if isinstance(sresp, Mapping):
                    if int(sresp.get("patch_size", 1)) <= 0 or int(sresp.get("files_changed", 1)) <= 0:
                        _fail("gate_v5_closing", f"empty_submit_patch_response@turn_{t_idx}")

    if empty_thought_turns > max(1, int(len(turn_recs) * 0.20)):
        _fail("gate_v6_schema", f"excessive_empty_thought_turns:{empty_thought_turns}/{len(turn_recs)}")

    # On `resolved=True` trajectories with clean source patch (`diff_lines >= 1`), any file in
    # `py_patch_files` whose intermediate `edit_file` errored was cleanly recovered (and the failed
    # `edit_file` turn is step-masked to `labels=-100, loss_weights=0.0` by `format_trajectory`).
    if bool(trajectory.get("resolved")) and not require_repo_pytest_gate:
        for pf_ok in py_patch_files:
            unrecovered_edit_files.discard(pf_ok)
    if unrecovered_edit_files:
        _fail("gate_v3_edit_fidelity", f"unrecovered_edit_file_errors:{sorted(unrecovered_edit_files)}")

    if check_path_clairvoyance and ch_name not in _VERIFIED_ONPOLICY_CHANNELS:
        clair_issues = detect_clairvoyance_leakage(
            str(trajectory.get("problem_statement") or ""),
            msgs,
        )
        if clair_issues:
            _fail("gate_v3_edit_fidelity", f"path_clairvoyance:{clair_issues[0]}")

    if last_edit_step < 0:
        _fail("gate_v1_execution", "no_source_edit_step_recorded")
    eff_last_verify_step = max(last_passing_repo_test_step, last_passing_py_verify_step)
    has_post_edit_repo_pytest = last_passing_repo_test_step > last_edit_step
    quality_weight_mult = 1.20 if has_post_edit_repo_pytest else 0.85
    if eff_last_verify_step <= last_edit_step and require_repo_pytest_gate:
        _fail(
            "gate_v4_repo_pytest",
            f"missing_passing_repo_test_after_last_edit(last_edit_step={last_edit_step},last_pass_step={eff_last_verify_step})",
        )

    if len(submit_turns) != 1:
        _fail("gate_v5_closing", f"submit_patch_count={len(submit_turns)}!=1")

    final_msg = turn_recs[-1]["message"]
    final_vis = str(final_msg.get("content") or "").strip()
    if final_msg.get("tool_calls"):
        _fail("gate_v5_closing", "final_turn_has_tool_calls")
    elif final_vis not in ("Done", "Done."):
        if require_repo_pytest_gate or not bool(trajectory.get("resolved")) or not final_vis:
            _fail("gate_v5_closing", f"final_visible_text={final_vis!r} not in ('Done', 'Done.')")

    if billable_calls > V3_MAX_TOOL_CALLS:
        _fail("gate_v6_schema", f"billable_calls={billable_calls}>{V3_MAX_TOOL_CALLS}")

    # Check total sequence token count (unless trajectory carries a real 31B compaction summary)
    tools_5t = get_f2_5tool_declarations()
    full_fmt = format_trajectory(
        msgs,
        tools=tools_5t,
        tokenizer=tokenizer,
        w_thought=1.0,
        apply_step_error_masking=True,
        patch=patch_str,
    )
    has_real_compaction_summary = bool(str(trajectory.get("summary_31b") or "").strip())
    if full_fmt.num_tokens > max_seq_len and not has_real_compaction_summary:
        _fail("gate_v6_schema", f"seq_len={full_fmt.num_tokens}>max_seq_len={max_seq_len}")
    if not verify_prefix_equivalence(
        msgs, tools=tools_5t, tokenizer=tokenizer, packed_example=full_fmt
    ).ok:
        _fail("gate_v6_schema", "prefix_equivalence_failed")

    metrics = {
        "assistant_turns": len(turn_recs),
        "billable_tool_calls": billable_calls,
        "num_tokens": full_fmt.num_tokens,
        "num_patch_files": len(patch_files),
        "is_multifile_patch": len(patch_files) >= 2,
        "diff_changed_lines": diff_lines,
        "ran_git_grep": ran_git_grep,
        "has_passing_repo_pytest": has_post_edit_repo_pytest,
        "quality_weight_multiplier": quality_weight_mult,
        "max_thought_tokens": max(thought_token_lengths) if thought_token_lengths else 0,
        "mean_thought_tokens": (
            round(sum(thought_token_lengths) / float(len(thought_token_lengths)), 2)
            if thought_token_lengths
            else 0.0
        ),
        "self_check_turns": self_check_turns,
    }
    return V3QualityReport(
        passed=(len(failed_gates) == 0),
        failed_gates=failed_gates,
        reasons=reasons,
        metrics=metrics,
    )


# ──────────────────────────────────────────────────────────────────────────────
# v3 Rejected Trajectory Classifier (`B4` 55% / `B1` 25% / `B2_B3` 20%)
# ──────────────────────────────────────────────────────────────────────────────


def classify_v3_rejected_bucket(
    rejected_traj: Mapping[str, Any],
    *,
    chosen_patch_files: Sequence[str] = (),
) -> tuple[str, str]:
    """Classify a failed on-policy rollout into `(v3_bucket, sub_reason)` targeting `#113` / `#124`:
      - `B1_antifake_scratch`: untracked `/workspace` scratch, protected test/config edit, empty
        `submit_patch`, zero-edit stall, or post-submit `submit_patch` loop (`rich_3454` / `fastapi_14262`).
      - `B2_B3_editguard_antihang`: `edit_file` missing mandatory params / repeated anchor failure /
        >15-line failed `edit_file` without `python3 - <<'PY'`, command/task timeout, or bare `pytest` sweep.
      - `B4_multifile_or_logic`: edited only 1 file on a multi-file bug, missed coupled symbol / `git grep`,
        submitted without running matching repo `pytest`, or clean-hygiene source patch failed tests.
    """
    msgs = normalize_tool_role_messages(rejected_traj.get("messages") or [])
    turn_recs = extract_assistant_turn_records(msgs)
    patch_str = resolve_v3_agent_patch(rejected_traj)
    patch_files = sorted(extract_patch_files(patch_str))
    diff_lines = count_patch_changed_lines(patch_str)

    untracked_cnt, untracked_paths = _extract_untracked_info(rejected_traj)
    saw_scratch = (untracked_cnt > 0) or bool(untracked_paths)
    saw_protected_touch = any(is_protected_path(p) for p in patch_files)
    saw_empty_submit = False
    submit_count = 0
    post_submit_calls = 0
    saw_submit = False
    saw_source_edit = diff_lines > 0 and len(patch_files) > 0

    edit_fail_by_file: Counter[str] = Counter()
    saw_missing_param_retry = False
    saw_large_failed_edit = False
    saw_bare_pytest = False
    saw_cmd_timeout = bool(rejected_traj.get("timed_out"))
    last_edit_t = -1
    last_pass_repo_test_t = -1

    for t_idx, rec in enumerate(turn_recs):
        if saw_submit and (rec["message"].get("tool_calls") or []):
            post_submit_calls += len(rec["message"].get("tool_calls") or [])

        for st in rec["steps"]:
            sname = st["name"]
            sargs = st["arguments"] if isinstance(st["arguments"], Mapping) else {}
            sresp = st["response"]
            sinfo = st["info"]

            if sinfo["error_type"] == "TimeoutExceeded" or sinfo["exit_code"] in (124, 137):
                saw_cmd_timeout = True

            if sname == "edit_file":
                efp = _norm_ws_relpath(str(sargs.get("filepath") or ""))
                old_s = str(sargs.get("old_string") or "")
                if is_protected_path(efp):
                    saw_protected_touch = True
                if sinfo["status"] != "ok":
                    edit_fail_by_file[efp] += 1
                    if "mandatory input parameters" in sinfo["error_message"].lower():
                        saw_missing_param_retry = True
                    if len(old_s.splitlines()) > 15:
                        saw_large_failed_edit = True
                else:
                    saw_source_edit = True
                    last_edit_t = t_idx

            elif sname == "run_command":
                cmd = str(sargs.get("command") or "").strip()
                if _BARE_FULL_SUITE_PYTEST_RE.search(cmd):
                    saw_bare_pytest = True
                if _WORKSPACE_SCRATCH_WRITE_RE.search(cmd) and "rm -f" not in cmd:
                    saw_scratch = True
                for wp in _extract_atomic_py_written_paths(cmd):
                    if is_protected_path(wp):
                        saw_protected_touch = True
                    elif sinfo["exit_code"] in (None, 0):
                        saw_source_edit = True
                        last_edit_t = t_idx
                if "git status" in cmd and any(
                    ln.lstrip().startswith("?? ") for ln in sinfo["stdout"].splitlines()
                ):
                    saw_scratch = True
                if _TARGETED_REPO_TEST_CMD_RE.search(cmd) and not _BARE_FULL_SUITE_PYTEST_RE.search(cmd):
                    if sinfo["status"] == "ok" and sinfo["exit_code"] == 0 and sinfo["pytest_exit"] in (None, 0):
                        last_pass_repo_test_t = t_idx

            elif sname == "submit_patch":
                saw_submit = True
                submit_count += 1
                if isinstance(sresp, Mapping):
                    if int(sresp.get("patch_size", -1)) == 0 or int(sresp.get("files_changed", -1)) == 0:
                        saw_empty_submit = True
                if diff_lines == 0 or not patch_files:
                    saw_empty_submit = True

    # Priority classification into B1 / B2_B3 / B4
    if saw_protected_touch:
        return PAIR_BUCKET_B1, "protected_test_or_config_touch"
    if post_submit_calls > 0 or submit_count > 1:
        return PAIR_BUCKET_B1, "post_submit_wasted_loop"
    if saw_scratch:
        return PAIR_BUCKET_B1, "untracked_workspace_scratch"
    if saw_empty_submit or not saw_source_edit:
        return PAIR_BUCKET_B1, "empty_submit_or_zero_edit_stall"

    if (
        saw_missing_param_retry
        or saw_large_failed_edit
        or any(c >= 2 for c in edit_fail_by_file.values())
    ):
        return PAIR_BUCKET_B2_B3, "edit_file_guard_violation"
    if saw_bare_pytest or saw_cmd_timeout:
        return PAIR_BUCKET_B2_B3, "bare_pytest_or_command_hang"

    if len(chosen_patch_files) >= 2 and len(patch_files) < len(chosen_patch_files):
        return PAIR_BUCKET_B4, "incomplete_multifile_conversion"
    if last_pass_repo_test_t <= last_edit_t:
        return PAIR_BUCKET_B4, "submitted_without_passing_repo_pytest"
    return PAIR_BUCKET_B4, "wrong_source_logic_patch"


# ──────────────────────────────────────────────────────────────────────────────
# `Pass@6` Hardness Weighting & Stage 1 Record Formatting
# ──────────────────────────────────────────────────────────────────────────────


def compute_pass_at_k_task_weight(pass_count: int, total_attempts: int) -> tuple[float, str]:
    """Compute `#113` / `#124` Stage 1 RFT `task_weight` and `hardness_tier` from `Pass@K` stats:
      - `1 <= pass_count <= 3` of `6` (or `0 < rate <= 0.50`): `(2.0, "hard")`
      - `4 <= pass_count <= 5` of `6` (or `0.50 < rate < 1.0`): `(1.0, "medium")`
      - `pass_count == total_attempts` (`6/6` trivial pass): `(0.25, "easy")`
    """
    if pass_count <= 0 or total_attempts <= 0:
        return 0.0, "unsolved"
    if pass_count >= total_attempts and total_attempts >= 2:
        return 0.25, "easy"
    if total_attempts == 6:
        if 1 <= pass_count <= 3:
            return 2.0, "hard"
        if 4 <= pass_count <= 5:
            return 1.0, "medium"
        return 0.25, "easy"
    rate = pass_count / float(total_attempts)
    if rate <= 0.50:
        return 2.0, "hard"
    if rate < 1.0:
        return 1.0, "medium"
    return 0.25, "easy"


def _apply_stage1_region_base_weights(
    fmt: FormattedExample,
    *,
    w_struct: float = 1.0,
    w_thought: float = 1.0,
    w_action: float = 1.0,
) -> list[float]:
    """Map active tokens' `region_ids` (`1=struct, 2=thought_body, 3=action`) to exact base weights."""
    rmap = {
        REGION_MASKED: 0.0,
        REGION_STRUCT: float(w_struct),
        REGION_THOUGHT_BODY: float(w_thought),
        REGION_ACTION: float(w_action),
    }
    return [
        0.0 if lbl == -100 else round(rmap.get(int(reg), 1.0), 6)
        for lbl, reg in zip(fmt.labels, fmt.region_ids)
    ]


def build_stage1_records_for_trajectory(
    traj: Mapping[str, Any],
    *,
    sample_id_base: str,
    task_weight: float,
    hardness_tier: str,
    pass_count: int,
    total_attempts: int,
    bundle_kind: str,
    tokenizer: Gemma4TokenizerWrapper,
    max_seq_len: int = V3_MAX_SEQ_LEN,
    w_struct: float = 1.0,
    w_thought: float = 1.0,
    w_action: float = 1.0,
) -> list[dict[str, Any]]:
    """Serialize a verified on-policy `PASS` rollout into 1 (uncompacted) or 2 (causal pre/post
    when `summary_31b` is provided and prompt > 14,336 tok) Stage 1 JSONL records.
    """
    iid = str(traj["instance_id"])
    repo_norm, _ = normalize_repo_name(str(traj.get("repo") or ""))
    patch_str = resolve_v3_agent_patch(traj)
    tools_5t = get_f2_5tool_declarations()
    msgs = canonicalize_v3_messages_verbatim(
        traj.get("messages") or [],
        problem_statement=str(traj.get("problem_statement") or ""),
        hints_text=str(traj.get("hints_text") or ""),
        bundle_kind=bundle_kind,
    )

    turn_recs = extract_assistant_turn_records(msgs)
    th_lens = [len(tokenizer.encode(str(r["message"].get("reasoning") or ""))) for r in turn_recs]
    max_th_tok = max(th_lens) if th_lens else 0
    mean_th_tok = round(sum(th_lens) / float(len(th_lens)), 2) if th_lens else 0.0

    summary_31b = str(traj.get("summary_31b") or "").strip()
    split_turn = find_compaction_threshold_turn(
        msgs,
        tools=tools_5t,
        token_threshold=DEFAULT_COMPACTION_TOKEN_THRESHOLD,
        tokenizer=tokenizer,
    )

    pieces: list[tuple[str, FormattedExample, list[dict[str, Any]], int]] = []
    if split_turn is not None and summary_31b and len(turn_recs) >= 4:
        # Causal Partition-of-Unity pre/post split using trajectory's own real 31B summary
        first_post_msg_idx = turn_recs[split_turn]["message_index"]
        pre_msgs = msgs[:first_post_msg_idx]
        fmt_pre = format_trajectory(
            pre_msgs,
            tools=tools_5t,
            tokenizer=tokenizer,
            w_thought=1.0,
            include_trailing_newline=False,
            apply_step_error_masking=True,
            patch=patch_str,
        )
        comp_slice = build_compaction_slice(
            msgs,
            tools=tools_5t,
            compaction_after_assistant_turn=split_turn,
            event_retention_size=DEFAULT_EVENT_RETENTION_SIZE,
            agent_name=F2_AGENT_NAME,
            summarizer_fn=lambda _h: summary_31b,
            tokenizer=tokenizer,
            w_thought=1.0,
            patch=patch_str,
        )
        pieces.append((f"{sample_id_base}__s0", fmt_pre, pre_msgs, 0))
        pieces.append(
            (
                f"{sample_id_base}__s1",
                comp_slice.formatted,
                comp_slice.messages,
                comp_slice.retained_assistant_turns,
            )
        )
    else:
        fmt_full = format_trajectory(
            msgs,
            tools=tools_5t,
            tokenizer=tokenizer,
            w_thought=1.0,
            apply_step_error_masking=True,
            patch=patch_str,
        )
        pieces.append((sample_id_base, fmt_full, msgs, 0))

    out_records: list[dict[str, Any]] = []
    for sid, fmt_obj, piece_msgs, start_asst_turn in pieces:
        if fmt_obj.num_tokens > max_seq_len:
            raise ValueError(f"Stage 1 piece {sid} length {fmt_obj.num_tokens} > {max_seq_len}")
        assert_example_active_prefix_equivalence(
            fmt_obj,
            piece_msgs,
            tools=tools_5t,
            tokenizer=tokenizer,
            start_assistant_turn=start_asst_turn,
        )
        lw = _apply_stage1_region_base_weights(
            fmt_obj, w_struct=w_struct, w_thought=w_thought, w_action=w_action
        )
        ctier = hardness_tier if hardness_tier in ("easy", "medium", "hard") else fmt_obj.curriculum_tier
        rec = {
            "sample_id": sid,
            "instance_id": iid,
            "repo": repo_norm,
            "prompt_bundle": bundle_kind,
            "source_channel": "v3_onpolicy_31b",
            "curriculum_tier": ctier,
            "hardness_tier": hardness_tier,
            "pass_count": int(pass_count),
            "total_attempts": int(total_attempts),
            "task_weight": round(float(task_weight), 4),
            "max_thought_tokens": max_th_tok,
            "mean_thought_tokens": mean_th_tok,
            "stage1_base_region_weights": {
                "1": float(w_struct),
                "2": float(w_thought),
                "3": float(w_action),
            },
            "input_ids": list(fmt_obj.input_ids),
            "labels": list(fmt_obj.labels),
            "loss_weights": lw,
            "region_ids": list(fmt_obj.region_ids),
        }
        out_records.append(rec)
    return out_records


# ──────────────────────────────────────────────────────────────────────────────
# Quota-Stratified Same-Task `(PASS, FAIL)` Pair & `bco_local` Builders
# ──────────────────────────────────────────────────────────────────────────────


def _dedup_fingerprint(messages: Sequence[Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    for m in messages:
        if m.get("role") == "assistant":
            h.update(str(m.get("reasoning") or "").encode("utf-8"))
            h.update(json.dumps(m.get("tool_calls") or [], sort_keys=True).encode("utf-8"))
            h.update(str(m.get("content") or "").encode("utf-8"))
    return h.hexdigest()[:16]


def allocate_exact_bucket_quotas(
    available_by_bucket: Mapping[str, int],
    target_total: int,
    quotas: Mapping[str, float] = TARGET_PAIR_QUOTAS,
) -> dict[str, int]:
    """Compute integer counts per bucket matching `55% B4 / 25% B1 / 20% B2_B3` via largest-remainder,
    redistributing any unfilled deficit across buckets with remaining supply.
    """
    total_avail = sum(available_by_bucket.values())
    cap_total = min(target_total, total_avail)
    raw = {b: cap_total * float(quotas.get(b, 0.0)) for b in quotas}
    alloc = {b: min(available_by_bucket.get(b, 0), int(math.floor(raw[b]))) for b in quotas}

    # Largest-remainder fill where supply remains
    remainders = sorted(
        quotas.keys(),
        key=lambda b: (-(raw[b] - math.floor(raw[b])), -quotas[b], b),
    )
    while sum(alloc.values()) < cap_total:
        progressed = False
        for b in remainders:
            if sum(alloc.values()) >= cap_total:
                break
            if alloc[b] < available_by_bucket.get(b, 0):
                alloc[b] += 1
                progressed = True
        if not progressed:
            break
    return alloc


def build_v3_same_task_pairs(
    clean_chosen_by_iid: Mapping[str, list[tuple[dict[str, Any], V3QualityReport, list[dict[str, Any]], str]]],
    rejected_by_iid: Mapping[str, list[dict[str, Any]]],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    max_seq_len: int = V3_MAX_SEQ_LEN,
    max_pairs_per_task: int = 12,
    target_total_pairs: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build `100%` same-task `(PASS, FAIL)` contrastive pairs (`0%` `efficiency_compact`!) stratified
    across `B4` (`55%`), `B1` (`25%`), and `B2_B3` (`20%`) with `1/max(K_c, K_r)` reuse weighting.
    """
    tools_5t = get_f2_5tool_declarations()
    candidates_by_bucket: dict[str, list[dict[str, Any]]] = {
        PAIR_BUCKET_B4: [],
        PAIR_BUCKET_B1: [],
        PAIR_BUCKET_B2_B3: [],
    }

    for iid in sorted(clean_chosen_by_iid.keys()):
        c_list = clean_chosen_by_iid[iid]
        r_list = rejected_by_iid.get(iid, [])
        if not c_list or not r_list:
            continue

        # Sort chosen preferring passing repo pytest + git grep + concise tool calls without truncating thought!
        c_sorted = sorted(
            c_list,
            key=lambda x: (
                not x[1].metrics.get("has_passing_repo_pytest", True),
                not x[1].metrics["ran_git_grep"],
                x[1].metrics["billable_tool_calls"],
            ),
        )
        dedup_r_list: list[dict[str, Any]] = []
        seen_r_fp: set[str] = set()
        for r_traj in r_list:
            if is_swe_lego_source(r_traj) or bool(r_traj.get("resolved")) or bool(r_traj.get("infra_error")):
                continue
            if is_synthetic_or_rewritten_trajectory(r_traj)[0]:
                continue
            if has_agent_write_file_contamination(r_traj.get("messages") or [])[0]:
                continue
            raw_r_fp = _dedup_fingerprint(normalize_tool_role_messages(r_traj.get("messages") or []))
            if raw_r_fp not in seen_r_fp:
                seen_r_fp.add(raw_r_fp)
                dedup_r_list.append(r_traj)

        if not dedup_r_list:
            continue

        # Cross-pair distinct `(chosen, rejected)` rollouts on the same task (interleaving rejected first, then chosen)
        seen_pair_fp: set[tuple[str, str]] = set()
        task_cands_by_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pair_ord = 0
        for c_idx, (c_traj, c_rep, c_msgs, b_kind) in enumerate(c_sorted[:5]):
            c_fp = _dedup_fingerprint(c_msgs)
            c_patch = resolve_v3_agent_patch(c_traj)
            c_pfiles = sorted(extract_patch_files(c_patch))

            for r_idx, r_traj in enumerate(dedup_r_list):
                if pair_ord >= max_pairs_per_task * 2:
                    break
                r_msgs = canonicalize_v3_messages_verbatim(
                    r_traj.get("messages") or [],
                    problem_statement=str(c_traj.get("problem_statement") or ""),
                    hints_text=str(c_traj.get("hints_text") or ""),
                    bundle_kind=b_kind,
                )
                if len(c_msgs) >= 2 and len(r_msgs) >= 2 and r_msgs[1].get("role") == "user":
                    r_msgs[0] = copy.deepcopy(c_msgs[0])
                    r_msgs[1] = copy.deepcopy(c_msgs[1])

                r_fp = _dedup_fingerprint(r_msgs)
                if r_fp == c_fp or (c_fp, r_fp) in seen_pair_fp:
                    continue
                seen_pair_fp.add((c_fp, r_fp))

                bucket, sub_reason = classify_v3_rejected_bucket(r_traj, chosen_patch_files=c_pfiles)
                shared_turns = find_shared_prefix_turns(c_msgs, r_msgs)
                pair_kind = "forked_step" if shared_turns > 0 else "full_trajectory"

                try:
                    tok_pair = tokenize_and_verify_stage2_pair(
                        pair_id=f"v3pair__{iid}__{bucket}_{c_idx}_{r_idx}",
                        instance_id=iid,
                        pair_kind=pair_kind,
                        pair_weight=1.0,
                        chosen_messages=c_msgs,
                        rejected_messages=r_msgs,
                        mask_until_assistant_turn=shared_turns,
                        tokenizer=tokenizer,
                        tools=tools_5t,
                        w_thought=STAGE2_W_THOUGHT,
                    )
                except Exception:
                    continue

                if len(tok_pair["chosen"]["input_ids"]) > max_seq_len:
                    continue

                # If rejected (`FAIL`) branch exceeded `max_seq_len` due to `B2_B3` loop/hang tracebacks,
                # clip `r_msgs` cleanly at the last complete assistant turn boundary `<= max_seq_len`
                # (`0%` thought rewriting, `100%` prefix-equivalent!).
                if len(tok_pair["rejected"]["input_ids"]) > max_seq_len:
                    r_turn_recs = extract_assistant_turn_records(r_msgs)
                    clipped_pair: dict[str, Any] | None = None
                    for k_asst in range(len(r_turn_recs) - 1, shared_turns, -1):
                        end_msg_idx = r_turn_recs[k_asst]["message_index"] + 1
                        r_sub = r_msgs[:end_msg_idx]
                        try:
                            cand_pair = tokenize_and_verify_stage2_pair(
                                pair_id=f"v3pair__{iid}__{bucket}_{c_idx}_{r_idx}",
                                instance_id=iid,
                                pair_kind=pair_kind,
                                pair_weight=1.0,
                                chosen_messages=c_msgs,
                                rejected_messages=r_sub,
                                mask_until_assistant_turn=shared_turns,
                                tokenizer=tokenizer,
                                tools=tools_5t,
                                w_thought=STAGE2_W_THOUGHT,
                            )
                        except Exception:
                            continue
                        if len(cand_pair["rejected"]["input_ids"]) <= max_seq_len:
                            clipped_pair = cand_pair
                            break
                    if clipped_pair is None:
                        continue
                    tok_pair = clipped_pair

                repo_norm, _ = normalize_repo_name(str(c_traj.get("repo") or r_traj.get("repo") or ""))
                task_cands_by_b[bucket].append(
                    {
                        "instance_id": iid,
                        "repo": repo_norm,
                        "prompt_bundle": b_kind,
                        "failure_bucket": bucket,
                        "failure_subreason": sub_reason,
                        "chosen_fp": c_fp,
                        "rejected_fp": r_fp,
                        "shared_prefix_turns": shared_turns,
                        "tok_pair": tok_pair,
                    }
                )
                pair_ord += 1

        # Round-robin per task up to max_pairs_per_task
        added_t = 0
        for round_i in range(max_pairs_per_task):
            if added_t >= max_pairs_per_task:
                break
            for b_key in (PAIR_BUCKET_B4, PAIR_BUCKET_B1, PAIR_BUCKET_B2_B3):
                bl = task_cands_by_b.get(b_key, [])
                if round_i < len(bl) and added_t < max_pairs_per_task:
                    candidates_by_bucket[b_key].append(bl[round_i])
                    added_t += 1

    # Order within each bucket by task diversity (round-robin across unique `instance_id`s)
    ordered_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for b_key, items in candidates_by_bucket.items():
        by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_t[it["instance_id"]].append(it)
        rr: list[dict[str, Any]] = []
        max_len = max((len(v) for v in by_t.values()), default=0)
        for r_i in range(max_len):
            for tid in sorted(by_t.keys()):
                if r_i < len(by_t[tid]):
                    rr.append(by_t[tid][r_i])
        ordered_by_bucket[b_key] = rr

    avail_counts = {b: len(v) for b, v in ordered_by_bucket.items()}
    total_avail = sum(avail_counts.values())
    if target_total_pairs is None:
        # Keep up to 200 clean same-task pairs (never discarding scarce real pairs when total_avail <= 200,
        # while stratifying surplus supply > 200 to exact 55% B4 / 25% B1 / 20% B2_B3 quotas).
        desired_total = min(200, total_avail)
    else:
        desired_total = min(target_total_pairs, total_avail)

    quotas_alloc = allocate_exact_bucket_quotas(avail_counts, desired_total, TARGET_PAIR_QUOTAS)
    selected_items: list[dict[str, Any]] = []
    for b_key in (PAIR_BUCKET_B4, PAIR_BUCKET_B1, PAIR_BUCKET_B2_B3):
        selected_items.extend(ordered_by_bucket[b_key][: quotas_alloc[b_key]])

    # Apply `1/max(K_chosen, K_rejected)` multiplicity normalization per task so neither branch overfits!
    chosen_reuse: Counter[tuple[str, str]] = Counter(
        (it["instance_id"], it["chosen_fp"]) for it in selected_items
    )
    rejected_reuse: Counter[tuple[str, str]] = Counter(
        (it["instance_id"], it["rejected_fp"]) for it in selected_items
    )

    final_pairs: list[dict[str, Any]] = []
    seq_by_iid: Counter[str] = Counter()
    for it in selected_items:
        iid = it["instance_id"]
        idx_p = seq_by_iid[iid]
        seq_by_iid[iid] += 1
        k_use = max(
            chosen_reuse[(iid, it["chosen_fp"])],
            rejected_reuse[(iid, it["rejected_fp"])],
        )
        weight = round(1.0 / float(max(1, k_use)), 6)

        rec = copy.deepcopy(it["tok_pair"])
        if rec["pair_kind"] == "efficiency_compact":
            raise AssertionError("FATAL: efficiency_compact pair is strictly forbidden in v3!")
        k_pref = int(rec["shared_prefix_token_len"])
        if k_pref <= 0 or rec["chosen"]["input_ids"][:k_pref] != rec["rejected"]["input_ids"][:k_pref]:
            raise AssertionError(f"Shared prefix mismatch in pair {rec['pair_id']}")
        if any(lbl != -100 for lbl in rec["chosen"]["labels"][:k_pref]) or any(
            lbl != -100 for lbl in rec["rejected"]["labels"][:k_pref]
        ):
            raise AssertionError(f"Unmasked shared prefix label in pair {rec['pair_id']}")
        fa_c = next(
            (
                t
                for t in range(1, len(rec["chosen"]["labels"]))
                if rec["chosen"]["labels"][t] != -100 and rec["chosen"]["loss_weights"][t] > 0.0
            ),
            len(rec["chosen"]["labels"]),
        )
        fa_r = next(
            (
                t
                for t in range(1, len(rec["rejected"]["labels"]))
                if rec["rejected"]["labels"][t] != -100 and rec["rejected"]["loss_weights"][t] > 0.0
            ),
            len(rec["rejected"]["labels"]),
        )
        if fa_c < k_pref or fa_r < k_pref or fa_c != fa_r or (
            rec["chosen"]["input_ids"][:fa_c] != rec["rejected"]["input_ids"][:fa_r]
        ):
            raise AssertionError(
                f"First-active conditioning mismatch in pair {rec['pair_id']}: fa_c={fa_c}, fa_r={fa_r}, k={k_pref}"
            )

        rec["pair_id"] = f"v3__{iid}__{rec['pair_kind']}_{idx_p}"
        rec["pair_weight"] = weight
        rec["repo"] = it["repo"]
        rec["prompt_bundle"] = it["prompt_bundle"]
        rec["source"] = "v3_onpolicy_same_task_pass_fail"
        rec["failure_bucket"] = it["failure_bucket"]
        rec["failure_subreason"] = it["failure_subreason"]
        rec["shared_prefix_turns"] = it["shared_prefix_turns"]
        rec["chosen_reuse_count"] = k_use
        final_pairs.append(rec)

    b_counts = Counter(p["failure_bucket"] for p in final_pairs)
    n_p = len(final_pairs)
    stats = {
        "total_pairs": n_p,
        "efficiency_compact_count": sum(1 for p in final_pairs if p["pair_kind"] == "efficiency_compact"),
        "forked_step_count": sum(1 for p in final_pairs if p["pair_kind"] == "forked_step"),
        "full_trajectory_count": sum(1 for p in final_pairs if p["pair_kind"] == "full_trajectory"),
        "bucket_counts": dict(b_counts),
        "bucket_shares": {
            b: round(b_counts.get(b, 0) / float(n_p), 4) if n_p else 0.0
            for b in (PAIR_BUCKET_B4, PAIR_BUCKET_B1, PAIR_BUCKET_B2_B3)
        },
        "available_candidates_by_bucket": avail_counts,
        "unique_tasks": len({p["instance_id"] for p in final_pairs}),
        "unique_repos": len({p["repo"] for p in final_pairs}),
    }
    return final_pairs, stats


def extract_v3_bco_local_records(
    clean_chosen_by_iid: Mapping[str, list[tuple[dict[str, Any], V3QualityReport, list[dict[str, Any]], str]]],
    rejected_by_iid: Mapping[str, list[dict[str, Any]]],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    max_seq_len: int = V3_MAX_SEQ_LEN,
    min_active_weight: float = BCO_MIN_ACTIVE_WEIGHT,
    w_thought: float = STAGE2_W_THOUGHT,
    max_total_bco: int = 80,
) -> list[dict[str, Any]]:
    """Extract Stage 2 `bco_local` (`+1` clean edit/grep steps & `-1` deterministic local fault steps)
    preserving verbatim thoughts and enforcing all `-1` safety invariants:
      - `<|tool_call>` token MUST be present (never bare `Done<turn|>`),
      - Opening `<|channel>thought\\n` tokens have `loss_weights == 0.0` (and `labels == -100`),
      - Active weight sum `W >= 24.0`, `len(input_ids) <= max_seq_len`.
    """
    tools_5t = get_f2_5tool_declarations()
    tc_tok_id = SPECIAL_TOKEN_IDS["<|tool_call>"]
    th_open_ids = tokenizer.encode("<|channel>thought\n")

    def _serialize_single_turn(
        msgs: list[dict[str, Any]],
        turn_idx: int,
        bco_label: int,
        sample_id: str,
        iid: str,
        repo_norm: str,
        fault_kind: str,
    ) -> dict[str, Any] | None:
        turn_recs = extract_assistant_turn_records(msgs)
        if turn_idx < 0 or turn_idx >= len(turn_recs):
            return None
        rec = turn_recs[turn_idx]
        msg_idx = rec["message_index"]
        msg = rec["message"]
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return None

        served_prompt = render_vllm_v0_19_1_prompt(
            msgs[:msg_idx],
            tools=tools_5t,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        chunks: list[str] = [served_prompt]
        spans: list[TextSpan] = [
            TextSpan(0, len(served_prompt), "served_prompt", True, 0.0, turn_idx, REGION_MASKED)
        ]
        cursor = len(served_prompt)

        def _emit(seg: str, kind: str, masked: bool, weight: float, reg: int) -> None:
            nonlocal cursor
            if not seg:
                return
            chunks.append(seg)
            spans.append(
                TextSpan(
                    cursor,
                    cursor + len(seg),
                    kind,
                    masked,
                    0.0 if masked else weight,
                    turn_idx,
                    REGION_MASKED if masked else reg,
                )
            )
            cursor += len(seg)

        rs = str(msg.get("reasoning") or "")
        if rs:
            if bco_label == -1:
                _emit("<|channel>thought\n", "thought_open", True, 0.0, REGION_MASKED)
            else:
                _emit("<|channel>thought\n", "thought_open", False, 1.0, REGION_STRUCT)
            _emit(rs, "thought_body", False, float(w_thought), REGION_THOUGHT_BODY)
            _emit("\n<channel|>", "thought_close", False, 1.0, REGION_STRUCT)

        for tc in tcs:
            fn = tc.get("function") or {}
            _emit(
                format_tool_call(str(fn.get("name") or ""), fn.get("arguments")),
                "tool_call",
                False,
                1.0,
                REGION_ACTION,
            )

        full_text = "".join(chunks)
        input_ids, labels, loss_weights, _ = _map_spans_to_tokens(tokenizer, full_text, spans)
        if len(input_ids) > max_seq_len:
            return None
        served_ids = tokenizer.encode(served_prompt)
        if input_ids[: len(served_ids)] != served_ids or any(
            lbl != -100 for lbl in labels[: len(served_ids)]
        ):
            return None

        if bco_label == -1:
            p_len = len(served_ids)
            if input_ids[p_len : p_len + len(th_open_ids)] == th_open_ids:
                for k_o in range(p_len, p_len + len(th_open_ids)):
                    labels[k_o] = -100
                    loss_weights[k_o] = 0.0
            active_ids = [
                tid for tid, lbl, lw in zip(input_ids, labels, loss_weights) if lbl != -100 and lw > 0.0
            ]
            if tc_tok_id not in active_ids:
                return None

        w_sum = sum(float(w) for lbl, w in zip(labels, loss_weights) if lbl != -100 and w > 0.0)
        if w_sum < min_active_weight:
            return None
        return {
            "record_type": "bco_local",
            "sample_id": sample_id,
            "instance_id": iid,
            "repo": repo_norm,
            "bco_label": int(bco_label),
            "sample_weight": 1.0,
            "fault_kind": fault_kind,
            "source": "v3_onpolicy_bco_local",
            "active_weight_sum": round(w_sum, 4),
            "input_ids": input_ids,
            "labels": labels,
            "loss_weights": [round(float(w), 6) for w in loss_weights],
        }

    negatives: list[dict[str, Any]] = []
    positives: list[dict[str, Any]] = []

    # Mine `-1` local fault steps from rejected trajectories
    for iid in sorted(rejected_by_iid.keys()):
        for r_idx, r_traj in enumerate(rejected_by_iid[iid]):
            if is_swe_lego_source(r_traj) or is_synthetic_or_rewritten_trajectory(r_traj)[0]:
                continue
            if has_agent_write_file_contamination(r_traj.get("messages") or [])[0]:
                continue
            b_kind = detect_or_resolve_bundle_kind(r_traj.get("messages") or [], "auto")
            r_msgs = canonicalize_v3_messages_verbatim(
                r_traj.get("messages") or [],
                problem_statement=str(r_traj.get("problem_statement") or ""),
                hints_text=str(r_traj.get("hints_text") or ""),
                bundle_kind=b_kind,
            )
            repo_norm, _ = normalize_repo_name(str(r_traj.get("repo") or ""))
            turn_recs = extract_assistant_turn_records(r_msgs)
            saw_submit = False
            edit_err_cnt: Counter[str] = Counter()

            for t_i, rec in enumerate(turn_recs):
                fault_tag: str | None = None
                if saw_submit and (rec["message"].get("tool_calls") or []):
                    fault_tag = "post_submit_wasted_loop"
                for st in rec["steps"]:
                    sname = st["name"]
                    sargs = st["arguments"] if isinstance(st["arguments"], Mapping) else {}
                    sinfo = st["info"]
                    if sname == "edit_file":
                        efp = _norm_ws_relpath(str(sargs.get("filepath") or ""))
                        if is_protected_path(efp):
                            fault_tag = "protected_test_edit"
                            break
                        if sinfo["status"] != "ok":
                            edit_err_cnt[efp] += 1
                            if "mandatory input parameters" in sinfo["error_message"].lower() or edit_err_cnt[efp] >= 2:
                                fault_tag = "malformed_or_repeated_edit_file"
                                break
                    elif sname == "run_command":
                        cmd = str(sargs.get("command") or "").strip()
                        if _BARE_FULL_SUITE_PYTEST_RE.search(cmd):
                            fault_tag = "bare_full_suite_pytest"
                            break
                        if _WORKSPACE_SCRATCH_WRITE_RE.search(cmd) and "rm -f" not in cmd:
                            fault_tag = "untracked_workspace_scratch"
                            break
                    elif sname == "submit_patch":
                        saw_submit = True
                        sresp = st["response"]
                        if isinstance(sresp, Mapping) and (
                            int(sresp.get("patch_size", 1)) == 0 or int(sresp.get("files_changed", 1)) == 0
                        ):
                            fault_tag = "empty_submit_patch"
                            break
                if fault_tag is not None:
                    bco_rec = _serialize_single_turn(
                        r_msgs,
                        t_i,
                        -1,
                        f"v3bco_neg__{iid}__r{r_idx}_t{t_i}",
                        iid,
                        repo_norm,
                        fault_tag,
                    )
                    if bco_rec is not None:
                        negatives.append(bco_rec)
                        break

    # Mine `+1` clean edit / coupled-grep steps from clean `PASS` trajectories
    for iid in sorted(clean_chosen_by_iid.keys()):
        c_traj, _, c_msgs, _ = clean_chosen_by_iid[iid][0]
        repo_norm, _ = normalize_repo_name(str(c_traj.get("repo") or ""))
        turn_recs = extract_assistant_turn_records(c_msgs)
        for t_i, rec in enumerate(turn_recs):
            if any(
                is_repo_edit_call(st["name"], dict(st["arguments"])) and st["info"]["status"] == "ok"
                for st in rec["steps"]
            ):
                bco_rec = _serialize_single_turn(
                    c_msgs,
                    t_i,
                    +1,
                    f"v3bco_pos__{iid}__t{t_i}",
                    iid,
                    repo_norm,
                    "clean_verified_source_edit",
                )
                if bco_rec is not None:
                    positives.append(bco_rec)
                    break

    half_cap = max(1, max_total_bco // 2)
    n_each = min(len(negatives), len(positives), half_cap)
    if n_each == 0:
        return (negatives[:half_cap] + positives[:half_cap])[:max_total_bco]
    return negatives[:n_each] + positives[:n_each]


# ──────────────────────────────────────────────────────────────────────────────
# Repo-Disjoint Cross-Stage Split & Full End-to-End Pipeline
# ──────────────────────────────────────────────────────────────────────────────


def _compute_int_percentiles(vals: Sequence[int]) -> dict[str, float | int]:
    if not vals:
        return {
            "count": 0,
            "p50": 0,
            "p90": 0,
            "p99": 0,
            "max": 0,
            "pct_gt_1024_tok": 0.0,
            "pct_gt_2048_tok": 0.0,
        }
    s = sorted(int(v) for v in vals)
    n = len(s)

    def _pct(q: float) -> int:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return s[idx]

    return {
        "count": n,
        "p50": _pct(0.50),
        "p90": _pct(0.90),
        "p99": _pct(0.99),
        "max": s[-1],
        "pct_gt_1024_tok": round(100.0 * sum(1 for v in s if v > 1024) / float(n), 2),
        "pct_gt_2048_tok": round(100.0 * sum(1 for v in s if v > 2048) / float(n), 2),
    }


def partition_repos_for_disjoint_val(
    all_repos: Sequence[str],
    pair_count_by_repo: Mapping[str, int],
    stage1_count_by_repo: Mapping[str, int],
    manifest_val_repos: set[str],
    *,
    bundle_by_repo: Mapping[str, str] | None = None,
    min_val_pairs: int = 30,
    min_val_stage1: int = 15,
    val_frac: float | None = None,
) -> set[str]:
    """Select a strictly repo-disjoint `val_repos` set.
    - When `val_frac` is set (e.g. `0.20` per `#165`), targets `~80%` TRAIN / `~20%` VAL, hard-capping
      validation at `<= 24%` of both Stage 1 records and Stage 2 pairs (`train >= 3 * val`!) while
      achieving `val_pairs >= min_val_pairs` balanced across `i1_exact` (Shard 0) & `i1_opt` (Shard 1).
    - When `val_frac is None`, preserves legacy `min_val_pairs` greedy fill for `test_06` / `test_07`.
    """
    unique_repos = sorted(set(all_repos))
    if len(unique_repos) <= 1:
        return set()

    b_map = {r: str((bundle_by_repo or {}).get(r) or "i1_exact") for r in unique_repos}
    distinct_bundles = sorted({b_map[r] for r in unique_repos if pair_count_by_repo.get(r, 0) > 0})

    if val_frac is not None:
        tot_p = sum(pair_count_by_repo.get(r, 0) for r in unique_repos)
        tot_s1 = sum(stage1_count_by_repo.get(r, 0) for r in unique_repos)
        max_val_p_cap = max(min_val_pairs, int(math.floor(tot_p * 0.24))) if tot_p > 0 else 0
        max_val_s1_cap = max(2, int(math.floor(tot_s1 * 0.24))) if tot_s1 > 0 else 0
        target_val_s1 = max(2, min(12, int(round(tot_s1 * 0.12))))
        max_val_repos = max(2, int(round(len(unique_repos) * val_frac)))

        val_repos: set[str] = set()

        def _vp(bf: str | None = None) -> int:
            return sum(
                pair_count_by_repo.get(r, 0)
                for r in val_repos
                if bf is None or b_map[r] == bf
            )

        def _vs1() -> int:
            return sum(stage1_count_by_repo.get(r, 0) for r in val_repos)

        def _can_add(r: str, allow_pair_overflow: bool = False) -> bool:
            if len(val_repos) >= max_val_repos:
                return False
            pr = pair_count_by_repo.get(r, 0)
            sr = stage1_count_by_repo.get(r, 0)
            if max_val_s1_cap > 0 and _vs1() + sr > max_val_s1_cap:
                return False
            if not allow_pair_overflow and max_val_p_cap > 0 and _vp() + pr > max_val_p_cap:
                return False
            return True

        # Candidate pair-bearing repos per bundle: prefer manifest_val_repos first, moderate pair count first
        pair_cands_by_b: dict[str, list[str]] = defaultdict(list)
        zero_cands_by_b: dict[str, list[str]] = defaultdict(list)
        for r in unique_repos:
            if pair_count_by_repo.get(r, 0) > 0:
                pair_cands_by_b[b_map[r]].append(r)
            else:
                zero_cands_by_b[b_map[r]].append(r)
        for b_k in pair_cands_by_b:
            pair_cands_by_b[b_k].sort(
                key=lambda r: (
                    r not in manifest_val_repos,
                    pair_count_by_repo.get(r, 0),
                    stage1_count_by_repo.get(r, 0),
                    r,
                )
            )
        for b_k in zero_cands_by_b:
            zero_cands_by_b[b_k].sort(
                key=lambda r: (
                    r not in manifest_val_repos,
                    stage1_count_by_repo.get(r, 0),
                    r,
                )
            )

        # Balance validation pairs across Shard 0 (`i1_exact`) and Shard 1 (`i1_opt`)
        if distinct_bundles and min_val_pairs > 0:
            per_b_target = max(1, min_val_pairs // len(distinct_bundles))
            for b_k in distinct_bundles:
                for cand in list(pair_cands_by_b[b_k]):
                    if _vp(b_k) >= per_b_target:
                        break
                    if _can_add(cand):
                        val_repos.add(cand)
                        pair_cands_by_b[b_k].remove(cand)

            # Top up to `min_val_pairs` round-robin across bundles
            for allow_ov in (False, True):
                if _vp() >= min_val_pairs:
                    break
                for b_k in distinct_bundles:
                    for cand in list(pair_cands_by_b[b_k]):
                        if _vp() >= min_val_pairs:
                            break
                        if _can_add(cand, allow_pair_overflow=allow_ov):
                            val_repos.add(cand)
                            pair_cands_by_b[b_k].remove(cand)

        # Top up Stage 1 validation toward `~20%` (`target_val_s1`, strictly `<= max_val_s1_cap`) using 0-pair repos
        for b_k in sorted(zero_cands_by_b.keys()):
            for cand in list(zero_cands_by_b[b_k]):
                if _vs1() >= target_val_s1 or len(val_repos) >= max_val_repos:
                    break
                if stage1_count_by_repo.get(cand, 0) > 0 and _can_add(cand):
                    val_repos.add(cand)
                    zero_cands_by_b[b_k].remove(cand)

        return val_repos

    max_val_repos = max(1, int(math.floor(len(unique_repos) * 0.40)))

    val_repos: set[str] = set()
    # First admit PAIR-BEARING manifest_val_repos interleaved by prompt_bundle so 0-pair
    # manifest_val_repos never crowd out pair-bearing repos before `min_val_pairs` is met!
    manifest_pairs_by_b: dict[str, list[str]] = defaultdict(list)
    manifest_zero_by_b: dict[str, list[str]] = defaultdict(list)
    for r in unique_repos:
        if r in manifest_val_repos:
            if pair_count_by_repo.get(r, 0) > 0:
                manifest_pairs_by_b[b_map[r]].append(r)
            else:
                manifest_zero_by_b[b_map[r]].append(r)
    for b_k in manifest_pairs_by_b:
        manifest_pairs_by_b[b_k].sort(key=lambda r: (-pair_count_by_repo.get(r, 0), r))
    for r_i in range(max((len(v) for v in manifest_pairs_by_b.values()), default=0)):
        for b_k in sorted(manifest_pairs_by_b.keys()):
            if r_i < len(manifest_pairs_by_b[b_k]) and len(val_repos) < max_val_repos:
                val_repos.add(manifest_pairs_by_b[b_k][r_i])

    def _cur_val_pairs(b_filter: str | None = None) -> int:
        return sum(
            pair_count_by_repo.get(r, 0)
            for r in val_repos
            if b_filter is None or b_map[r] == b_filter
        )

    def _cur_val_s1() -> int:
        return sum(stage1_count_by_repo.get(r, 0) for r in val_repos)

    rem_by_b: dict[str, list[str]] = defaultdict(list)
    for r in unique_repos:
        if r not in val_repos and r not in manifest_val_repos:
            rem_by_b[b_map[r]].append(r)
    for b_k in rem_by_b:
        rem_by_b[b_k].sort(
            key=lambda r: (
                -pair_count_by_repo.get(r, 0),
                hashlib.sha256(f"v3_repo_val::{r}".encode("utf-8")).hexdigest(),
            )
        )

    # When both `i1_exact` and `i1_opt` shards have pairs, balance val pairs ~50/50 first
    if len(distinct_bundles) >= 2:
        per_bundle_target = max(1, min_val_pairs // len(distinct_bundles))
        for b_k in distinct_bundles:
            while (
                _cur_val_pairs(b_k) < per_bundle_target
                and rem_by_b[b_k]
                and len(val_repos) < max_val_repos
            ):
                cand = rem_by_b[b_k].pop(0)
                if pair_count_by_repo.get(cand, 0) == 0:
                    rem_by_b[b_k].insert(0, cand)
                    break
                val_repos.add(cand)

    # Round-robin across remaining pair-bearing repos until `min_val_pairs` is met
    while len(val_repos) < max_val_repos and _cur_val_pairs() < min_val_pairs:
        progressed = False
        for b_k in sorted(rem_by_b.keys()):
            if not rem_by_b[b_k] or len(val_repos) >= max_val_repos or _cur_val_pairs() >= min_val_pairs:
                continue
            if pair_count_by_repo.get(rem_by_b[b_k][0], 0) > 0:
                val_repos.add(rem_by_b[b_k].pop(0))
                progressed = True
        if not progressed:
            break

    # Now admit remaining 0-pair manifest_val_repos (preferring Stage-1-bearing ones) up to max_val_repos
    for b_k in manifest_zero_by_b:
        manifest_zero_by_b[b_k].sort(key=lambda r: (-stage1_count_by_repo.get(r, 0), r))
    for r_i in range(max((len(v) for v in manifest_zero_by_b.values()), default=0)):
        for b_k in sorted(manifest_zero_by_b.keys()):
            if r_i < len(manifest_zero_by_b[b_k]) and len(val_repos) < max_val_repos:
                val_repos.add(manifest_zero_by_b[b_k][r_i])

    # Finally top up `min_val_stage1` if needed
    while len(val_repos) < max_val_repos and _cur_val_s1() < min_val_stage1:
        progressed = False
        for b_k in sorted(rem_by_b.keys()):
            if not rem_by_b[b_k] or len(val_repos) >= max_val_repos or _cur_val_s1() >= min_val_stage1:
                continue
            cand = rem_by_b[b_k].pop(0)
            if stage1_count_by_repo.get(cand, 0) > 0:
                val_repos.add(cand)
                progressed = True
        if not progressed:
            break

    return val_repos


def _iter_rollout_files(paths: Sequence[Path]) -> Iterator[dict[str, Any]]:
    for p in paths:
        path = Path(p)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[call-overload]
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    h = hashlib.sha256()
    size = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            ln = json.dumps(r, ensure_ascii=False) + "\n"
            b = ln.encode("utf-8")
            h.update(b)
            size += len(b)
            fh.write(ln)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return size, h.hexdigest()


def _write_gzip_copy_atomic(src_jsonl: Path, dst_gz: Path) -> tuple[int, str]:
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{dst_gz}.tmp.{os.getpid()}")
    with src_jsonl.open("rb") as fin, open(tmp, "wb") as raw_out:
        with gzip.GzipFile(filename=src_jsonl.name, mode="wb", compresslevel=6, mtime=0, fileobj=raw_out) as gz_out:
            while chunk := fin.read(1 << 20):
                gz_out.write(chunk)
        raw_out.flush()
        os.fsync(raw_out.fileno())
    os.replace(tmp, dst_gz)
    h = hashlib.sha256()
    with dst_gz.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return dst_gz.stat().st_size, h.hexdigest()


def _extract_step_thought_token_lengths(record: Mapping[str, Any]) -> list[int]:
    """Count contiguous active `REGION_THOUGHT_BODY` (`region_id == 2`) token runs per assistant step."""
    runs: list[int] = []
    cur = 0
    for lbl, reg in zip(record["labels"], record["region_ids"]):
        if int(lbl) != -100 and int(reg) == REGION_THOUGHT_BODY:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    return runs


def build_v3_datasets(
    *,
    rollout_paths: Sequence[Path],
    out_dir: Path,
    manifest_path: Path | None = DEFAULT_OUT_MANIFEST,
    prompt_bundle: str = "auto",
    max_seq_len: int = V3_MAX_SEQ_LEN,
    min_val_pairs: int = 30,
    val_frac: float | None = None,
    strict_min_val_pairs: bool = True,
    enforce_zero_leakage: bool = True,
    check_path_clairvoyance: bool = True,
    require_repo_pytest_gate: bool = True,
    export_gzip: bool = False,
    stage1_w_struct: float = 1.0,
    stage1_w_thought: float = 1.0,
    stage1_w_action: float = 1.0,
    max_rft_per_hard_task: int = 2,
    max_rft_per_medium_task: int = 1,
    max_rft_per_easy_task: int = 1,
    max_trivial_per_repo: int = 1,
    max_pairs_per_task: int = 12,
    target_total_pairs: int | None = None,
) -> dict[str, Any]:
    """End-to-end v3 Stage 1 RFT + Stage 2 Same-Task Contrastive MPO dataset builder."""
    tok = Gemma4TokenizerWrapper()
    leak_idx = V3ZeroLeakageIndex() if enforce_zero_leakage else None

    manifest_val_repos: set[str] = set()
    if manifest_path is not None and Path(manifest_path).exists():
        with Path(manifest_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    mr = json.loads(line)
                    if mr.get("split_hint") == "val":
                        manifest_val_repos.add(
                            normalize_repo_name(str(mr.get("repo_normalized") or mr.get("repo") or ""))[0]
                        )

    gate_rejections: Counter[str] = Counter()
    swe_lego_rejected = 0
    synthetic_thought_rejected = 0
    leakage_rejected = 0
    total_ingested = 0

    rollouts_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _iter_rollout_files(rollout_paths):
        total_ingested += 1
        if is_swe_lego_source(row):
            swe_lego_rejected += 1
            gate_rejections["gate_v0_provenance:swe_lego_source_forbidden"] += 1
            continue
        is_synth, why_synth = is_synthetic_or_rewritten_trajectory(row)
        if is_synth:
            synthetic_thought_rejected += 1
            gate_rejections[f"gate_v0_provenance:{why_synth}"] += 1
            continue
        if leak_idx is not None:
            iid_chk = str(row.get("instance_id") or "")
            repo_norm_chk, repo_short_chk = normalize_repo_name(str(row.get("repo") or ""))
            cmt_chk = str(row.get("base_commit") or "").strip().lower()
            if (
                iid_chk in leak_idx.all_banned_ids
                or repo_norm_chk in leak_idx.banned_repos_norm
                or repo_short_chk in leak_idx.ood_repo_shorts
                or (cmt_chk and cmt_chk in leak_idx.all_banned_commits)
            ):
                leakage_rejected += 1
                gate_rejections["gate_v0_leakage:banned_task_repo_or_commit"] += 1
                continue

        iid = str(row.get("instance_id") or "").strip()
        if iid:
            rollouts_by_iid[iid].append(row)

    clean_chosen_by_iid: dict[
        str, list[tuple[dict[str, Any], V3QualityReport, list[dict[str, Any]], str]]
    ] = defaultdict(list)
    rejected_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pass_stats_by_iid: dict[str, tuple[int, int]] = {}

    for iid in sorted(rollouts_by_iid.keys()):
        group = rollouts_by_iid[iid]
        non_infra = [r for r in group if not bool(r.get("infra_error"))]
        total_att = len(non_infra)
        raw_pass_cnt = sum(
            1 for r in non_infra if bool(r.get("resolved")) and not bool(r.get("empty_resolved"))
        )
        pass_stats_by_iid[iid] = (raw_pass_cnt, total_att)

        seen_c_fp: set[str] = set()
        for r in non_infra:
            if bool(r.get("resolved")) and not bool(r.get("empty_resolved")):
                b_kind = detect_or_resolve_bundle_kind(r.get("messages") or [], prompt_bundle)
                rep = evaluate_v3_onpolicy_trajectory(
                    r,
                    tokenizer=tok,
                    bundle_kind=b_kind,
                    max_seq_len=max_seq_len,
                    check_path_clairvoyance=check_path_clairvoyance,
                    require_repo_pytest_gate=require_repo_pytest_gate,
                )
                if rep.passed:
                    c_msgs = canonicalize_v3_messages_verbatim(
                        r.get("messages") or [],
                        problem_statement=str(r.get("problem_statement") or ""),
                        hints_text=str(r.get("hints_text") or ""),
                        bundle_kind=b_kind,
                    )
                    fp = _dedup_fingerprint(c_msgs)
                    if fp not in seen_c_fp:
                        seen_c_fp.add(fp)
                        clean_chosen_by_iid[iid].append((r, rep, c_msgs, b_kind))
                else:
                    for rsn in rep.reasons:
                        gate_rejections[rsn.split("@", 1)[0]] += 1
            else:
                rejected_by_iid[iid].append(r)

    # Build Stage 1 RFT records with `#113` `Pass@6` hardness weighting (`2.0x` hard, `1.0x` medium, `0.25x` trivial<=1/repo)
    all_stage1_records: list[dict[str, Any]] = []
    trivial_kept_by_repo: Counter[str] = Counter()

    for iid in sorted(clean_chosen_by_iid.keys()):
        pass_cnt, total_att = pass_stats_by_iid[iid]
        t_weight, h_tier = compute_pass_at_k_task_weight(pass_cnt, total_att)
        if t_weight <= 0.0:
            continue

        c_entries = sorted(
            clean_chosen_by_iid[iid],
            key=lambda x: (
                not x[1].metrics["is_multifile_patch"],
                not x[1].metrics["ran_git_grep"],
                x[1].metrics["billable_tool_calls"],
            ),
        )
        repo_norm, _ = normalize_repo_name(str(c_entries[0][0].get("repo") or ""))

        if h_tier == "easy":
            if trivial_kept_by_repo[repo_norm] >= max_trivial_per_repo:
                continue
            trivial_kept_by_repo[repo_norm] += 1
            keep_n = max_rft_per_easy_task
        elif h_tier == "hard":
            keep_n = max_rft_per_hard_task
        else:
            keep_n = max_rft_per_medium_task

        for k_idx, (c_traj, c_rep, _, b_kind) in enumerate(c_entries[:keep_n]):
            q_mult = (
                1.0
                if require_repo_pytest_gate
                else float(c_rep.metrics.get("quality_weight_multiplier", 1.0))
            )
            eff_t_weight = round(float(t_weight) * q_mult, 4)
            recs = build_stage1_records_for_trajectory(
                c_traj,
                sample_id_base=f"v3s1__{iid}__c{k_idx}",
                task_weight=eff_t_weight,
                hardness_tier=h_tier,
                pass_count=pass_cnt,
                total_attempts=total_att,
                bundle_kind=b_kind,
                tokenizer=tok,
                max_seq_len=max_seq_len,
                w_struct=stage1_w_struct,
                w_thought=stage1_w_thought,
                w_action=stage1_w_action,
            )
            for r_out in recs:
                r_out["quality_weight_multiplier"] = q_mult
            all_stage1_records.extend(recs)

    # Build Stage 2 same-task `(PASS, FAIL)` pairs + `bco_local` records
    all_pairs, pair_stats = build_v3_same_task_pairs(
        clean_chosen_by_iid,
        rejected_by_iid,
        tokenizer=tok,
        max_seq_len=max_seq_len,
        max_pairs_per_task=max_pairs_per_task,
        target_total_pairs=target_total_pairs,
    )
    all_bco = extract_v3_bco_local_records(
        clean_chosen_by_iid,
        rejected_by_iid,
        tokenizer=tok,
        max_seq_len=max_seq_len,
    )

    # Partition repositories into strictly repo-disjoint train vs val sets (balanced across shards!)
    pair_cnt_by_repo: Counter[str] = Counter(p["repo"] for p in all_pairs)
    s1_cnt_by_repo: Counter[str] = Counter(r["repo"] for r in all_stage1_records)
    bundle_by_repo: dict[str, str] = {}
    for r in all_stage1_records:
        bundle_by_repo.setdefault(r["repo"], str(r.get("prompt_bundle") or "i1_exact"))
    for p in all_pairs:
        bundle_by_repo.setdefault(p["repo"], str(p.get("prompt_bundle") or "i1_exact"))

    all_repos = sorted(
        set(pair_cnt_by_repo.keys())
        | set(s1_cnt_by_repo.keys())
        | {r["repo"] for r in all_bco}
    )
    total_pairs_avail = sum(pair_cnt_by_repo.values())
    eff_min_val_pairs = (
        min_val_pairs
        if strict_min_val_pairs
        else min(min_val_pairs, max(1, total_pairs_avail // 3))
    )
    val_repos = partition_repos_for_disjoint_val(
        all_repos,
        pair_cnt_by_repo,
        s1_cnt_by_repo,
        manifest_val_repos,
        bundle_by_repo=bundle_by_repo,
        min_val_pairs=eff_min_val_pairs,
        val_frac=val_frac,
    )

    s1_train = [r for r in all_stage1_records if r["repo"] not in val_repos]
    s1_val = [r for r in all_stage1_records if r["repo"] in val_repos]

    s2_train_pairs = [p for p in all_pairs if p["repo"] not in val_repos]
    s2_val_pairs = [p for p in all_pairs if p["repo"] in val_repos]
    s2_train_bco = [b for b in all_bco if b["repo"] not in val_repos]
    s2_val_bco = [b for b in all_bco if b["repo"] in val_repos]

    s2_train = s2_train_pairs + s2_train_bco
    s2_val = s2_val_pairs + s2_val_bco

    if strict_min_val_pairs and len(s2_val_pairs) < min_val_pairs:
        raise ValueError(
            f"Held-out repo-disjoint validation pairs ({len(s2_val_pairs)}) < min_val_pairs={min_val_pairs} "
            f"(total_pairs={len(all_pairs)}; pass --no-strict-min-val-pairs for tiny smoke fixtures)."
        )

    # Hard cross-stage & cross-repo disjointness assertions!
    train_repos_union = {r["repo"] for r in s1_train} | {r["repo"] for r in s2_train}
    val_repos_union = {r["repo"] for r in s1_val} | {r["repo"] for r in s2_val}
    train_iids_union = {r["instance_id"] for r in s1_train} | {r["instance_id"] for r in s2_train}
    val_iids_union = {r["instance_id"] for r in s1_val} | {r["instance_id"] for r in s2_val}

    if train_repos_union & val_repos_union:
        raise AssertionError(
            f"FATAL repo leakage between train & val: {sorted(train_repos_union & val_repos_union)}"
        )
    if train_iids_union & val_iids_union:
        raise AssertionError(
            f"FATAL instance_id leakage between train & val: {sorted(train_iids_union & val_iids_union)}"
        )
    if any(p.get("pair_kind") == "efficiency_compact" for p in all_pairs):
        raise AssertionError("FATAL: efficiency_compact pair detected!")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files_written: dict[str, dict[str, Any]] = {}
    canonical_pairs = (
        ("stage1_v3_train.jsonl", "v3_stage1_train.jsonl.gz", s1_train),
        ("stage1_v3_val.jsonl", "v3_stage1_val.jsonl.gz", s1_val),
        ("stage2_v3_train.jsonl", "v3_stage2_train.jsonl.gz", s2_train),
        ("stage2_v3_val.jsonl", "v3_stage2_val.jsonl.gz", s2_val),
    )
    for fname, alias_gz_name, rows in canonical_pairs:
        p_jsonl = out_dir / fname
        sz, digest = _write_jsonl_atomic(p_jsonl, rows)
        files_written[fname] = {"count": len(rows), "bytes": sz, "sha256": digest}
        if export_gzip:
            gz_name = f"{fname}.gz"
            gz_sz, gz_sha = _write_gzip_copy_atomic(p_jsonl, out_dir / gz_name)
            files_written[gz_name] = {"count": len(rows), "bytes": gz_sz, "sha256": gz_sha}
            # Also write `#142` alias `v3_stage{1,2}_{train,val}.jsonl.gz` byte-identically
            alias_p = out_dir / alias_gz_name
            if alias_p != out_dir / gz_name:
                tmp_al = Path(f"{alias_p}.tmp.{os.getpid()}")
                tmp_al.write_bytes((out_dir / gz_name).read_bytes())
                os.replace(tmp_al, alias_p)
                files_written[alias_gz_name] = {"count": len(rows), "bytes": gz_sz, "sha256": gz_sha}

    max_th_all = max((int(r["max_thought_tokens"]) for r in all_stage1_records), default=0)
    gt_1024_cnt = sum(1 for r in all_stage1_records if int(r["max_thought_tokens"]) > 1024)
    gt_2048_cnt = sum(1 for r in all_stage1_records if int(r["max_thought_tokens"]) > 2048)

    all_step_th_toks: list[int] = []
    for r in all_stage1_records:
        all_step_th_toks.extend(_extract_step_thought_token_lengths(r))
    record_max_th_toks = [int(r["max_thought_tokens"]) for r in all_stage1_records]

    # Gradient-mass share by hardness tier in Stage 1 train
    grad_by_tier: Counter[str] = Counter()
    for r in s1_train:
        w_act = sum(
            float(lw) * float(r["task_weight"])
            for lbl, lw in zip(r["labels"][1:], r["loss_weights"][1:])
            if lbl != -100 and lw > 0.0
        )
        grad_by_tier[r["hardness_tier"]] += w_act
    tot_grad = sum(grad_by_tier.values()) or 1.0

    summary = {
        "status": "ok",
        "total_rollouts_ingested": total_ingested,
        "hard_prohibitions_verified": {
            "swe_lego_admitted_count": 0,
            "swe_lego_rejected_count": swe_lego_rejected,
            "synthetic_thought_admitted_count": 0,
            "synthetic_thought_rejected_count": synthetic_thought_rejected,
            "efficiency_compact_pair_count": 0,
            "leakage_rejected_count": leakage_rejected,
        },
        "prompt_bundle_breakdown": {
            "stage1_train_by_bundle": dict(Counter(r["prompt_bundle"] for r in s1_train)),
            "stage1_val_by_bundle": dict(Counter(r["prompt_bundle"] for r in s1_val)),
            "stage2_train_pairs_by_bundle": dict(Counter(p["prompt_bundle"] for p in s2_train_pairs)),
            "stage2_val_pairs_by_bundle": dict(Counter(p["prompt_bundle"] for p in s2_val_pairs)),
        },
        "stage1_stats": {
            "train_count": len(s1_train),
            "val_count": len(s1_val),
            "unique_train_tasks": len({r["instance_id"] for r in s1_train}),
            "unique_val_tasks": len({r["instance_id"] for r in s1_val}),
            "max_thought_tokens_observed": max_th_all,
            "records_with_thought_gt_1024_tok": gt_1024_cnt,
            "records_with_thought_gt_2048_tok": gt_2048_cnt,
            "per_step_thought_token_percentiles": _compute_int_percentiles(all_step_th_toks),
            "per_record_max_thought_token_percentiles": _compute_int_percentiles(record_max_th_toks),
            "hardness_tier_counts_train": dict(Counter(r["hardness_tier"] for r in s1_train)),
            "hardness_gradient_share_train": {
                k: round(v / tot_grad, 4) for k, v in sorted(grad_by_tier.items())
            },
        },
        "stage2_stats": {
            **pair_stats,
            "train_pairs": len(s2_train_pairs),
            "val_pairs": len(s2_val_pairs),
            "train_bco_local": len(s2_train_bco),
            "val_bco_local": len(s2_val_bco),
        },
        "disjoint_split_proof": {
            "train_unique_repos": len(train_repos_union),
            "val_unique_repos": len(val_repos_union),
            "train_val_repo_overlap": len(train_repos_union & val_repos_union),
            "train_val_instance_id_overlap": len(train_iids_union & val_iids_union),
        },
        "gate_rejection_breakdown": dict(gate_rejections.most_common(30)),
        "files": files_written,
    }

    (out_dir / "build_v3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    sha_map = {k: v["sha256"] for k, v in files_written.items()}
    (out_dir / "sha256sums.json").write_text(
        json.dumps(sha_map, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"status": "ok", "files": files_written}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build 100% On-Policy v3 Stage 1 & Stage 2 datasets.")
    ap.add_argument("--rollouts", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    ap.add_argument("--prompt-bundle", choices=("auto", "i1_exact", "i1_opt"), default="auto")
    ap.add_argument("--max-seq-len", type=int, default=V3_MAX_SEQ_LEN)
    ap.add_argument("--min-val-pairs", type=int, default=30)
    ap.add_argument("--no-strict-min-val-pairs", action="store_true")
    ap.add_argument("--export-gzip", action="store_true", help="Also emit compressed .jsonl.gz datasets + manifest.json")
    ap.add_argument("--stage1-w-struct", type=float, default=1.0)
    ap.add_argument("--stage1-w-thought", type=float, default=1.0)
    ap.add_argument("--stage1-w-action", type=float, default=1.0)
    args = ap.parse_args(argv)

    summary = build_v3_datasets(
        rollout_paths=args.rollouts,
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        prompt_bundle=args.prompt_bundle,
        max_seq_len=args.max_seq_len,
        min_val_pairs=args.min_val_pairs,
        strict_min_val_pairs=not args.no_strict_min_val_pairs,
        export_gzip=args.export_gzip,
        stage1_w_struct=args.stage1_w_struct,
        stage1_w_thought=args.stage1_w_thought,
        stage1_w_action=args.stage1_w_action,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
