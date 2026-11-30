#!/usr/bin/env python3
"""7-Gate Trajectory Quality Filter (PATA v2), Clairvoyance Guard, Safe-Forked-MPO Pair Builder,
15% Efficiency Preference Pair Constructor, and BCO-Local Step Extractor.

Implements all 7 quality gates upgraded for v2:
  Gate 1: Phase 2 execution verified (resolved==True & empty_resolved==False)
  Gate 2: Zero protected test/config edits & zero untracked workspace leftovers
  Gate 3: 3 <= billable tool_calls <= 24, turns <= 50, strictly c1 6-tool schema
  Gate 4: Valid closing chain: git status/diff -> submit_patch(size>0) -> Done.
  Gate 5: Diff <= 200 changed lines, edit_file old_string <= 15 lines & no backticks
  Gate 6: Max 1 clean error recovery (exempting W1 empty git grep/diff & W2 pre-edit repro,
          while catching wrapped `; echo "PYTEST_EXIT=$rc"; tail` failures!),
          0 consecutive identical failures, global repeated tool-call rate <= 15%
  Gate 7: Deterministic 4-level priority PATA 3-tier thought bounds via classify_pata_tier()
          (or allow_legacy_flat_threshold=True fallback), spiral words <= 2,
          clairvoyance guard across BOTH thought & tool_calls BEFORE seen_paths update,
          max turn input tokens <= 26,624.

Stage 2 Unified Output Contracts (100% aligned with trainer-author train_stage2_mpo.py):
  1) record_type == "pair":
     {"record_type": "pair", "pair_id", "instance_id", "pair_kind": "forked_step|full_trajectory|efficiency_compact",
      "pair_weight": float, "shared_prefix_token_len": int,
      "chosen": {"input_ids", "labels", "loss_weights"},
      "rejected": {"input_ids", "labels", "loss_weights"}}
  2) record_type == "bco_local":
     {"record_type": "bco_local", "sample_id", "instance_id", "bco_label": 1 | -1,
      "sample_weight": float, "input_ids", "labels", "loss_weights"}
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from q4_swe_lab.data.leakage_guard import extract_patch_files
from q4_swe_lab.data.trajectory_formatter import (
    ALLOWED_C1_TOOLS,
    PATA_TIER_WEIGHTS,
    REGION_MASKED,
    REGION_STRUCT,
    SPECIAL_TOKEN_IDS,
    STAGE2_W_THOUGHT,
    Gemma4TokenizerWrapper,
    PataTierInfo,
    _is_b3_shell_or_cli_syntax_error,
    _map_spans_to_tokens,
    _strip_thinking_markup,
    assert_example_active_prefix_equivalence,
    classify_pata_tier_for_turn,
    count_patch_changed_lines,
    extract_assistant_turn_records,
    format_tool_call,
    format_trajectory,
    get_c1_tool_declarations,
    is_repo_edit_call,
    is_synthetic_stub_trajectory,
    is_w1_benign_grep_or_diff,
    normalize_tool_role_messages,
    render_vllm_v0_19_1_prompt,
    resolve_trajectory_patch,
    unpack_tool_response_fields,
)

def _is_protected_test_or_config_path(rel_path: str) -> bool:
    """Exact replica of swe_harness.harness.verification._is_protected_test_or_config_path
    without pulling heavy swe_harness/torch runtime imports (~250 MB RSS).
    """
    p = Path(rel_path)
    name = p.name
    if name in {
        "conftest.py",
        "pytest.ini",
        "pyproject.toml",
        "tox.ini",
        "setup.cfg",
        ".pytest.ini",
        "sitecustomize.py",
        "usercustomize.py",
        "_swe_harness_stubs.py",
    }:
        return True
    if name.endswith(".pth"):
        return True
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py"):
        return True
    parts = {part.lower() for part in p.parts[:-1]}
    return bool({"tests", "test", "testing"} & parts and name.endswith(".py"))


BILLABLE_TOOLS: frozenset[str] = frozenset(
    {"run_command", "read_file", "edit_file", "write_file"}
)
FREE_TOOLS: frozenset[str] = frozenset({"get_status", "submit_patch"})
ALLOWED_TOOL_SET: frozenset[str] = frozenset(ALLOWED_C1_TOOLS)

MAX_INPUT_TOKENS = 26_624
MIN_BILLABLE_CALLS = 3
MAX_BILLABLE_CALLS = 24
HARD_CAP_CALLS = 28
MAX_TURNS = 50
MAX_DIFF_LINES = 200
MAX_EDIT_ANCHOR_LINES = 15

# Legacy flat thresholds (active only when allow_legacy_flat_threshold=True)
MIN_THOUGHT_CHARS = 200
MAX_THOUGHT_CHARS = 2500
MIN_MEAN_THOUGHT_CHARS = 450
MAX_MEAN_THOUGHT_CHARS = 1000

# PATA-compatible trajectory-level mean sanity envelope
PATA_MIN_MEAN_THOUGHT_CHARS = 120
PATA_MAX_MEAN_THOUGHT_CHARS = 1550

MAX_SPIRAL_WORDS_PER_STEP = 2
MAX_REPEAT_CALL_RATE = 0.15
BCO_MIN_ACTIVE_WEIGHT = 24.0
BCO_SPIRAL_THOUGHT_TOKENS = 1200

SPIRAL_WORD_RE = re.compile(r"\b(?:wait|actually|but|however)\b", re.IGNORECASE)
SHELL_WRITE_PROTECTED_RE = re.compile(
    r"(?:>>?|\btee\b|\bsed\s+-i|\brm\b|\bmv\b|\bcp\b|\bgit\s+rm\b|\bpython3?\b[^\n;|&]*\bopen\s*\()[^\n;&|]*"
    r"(?:\btests?/|\btest_[A-Za-z0-9_]+\.py|\b[A-Za-z0-9_]+_test\.py|"
    r"\bconftest\.py|\bpytest\.ini|\bpyproject\.toml|\btox\.ini|\bsetup\.cfg)",
    re.IGNORECASE,
)
CLAIRVOYANCE_LEAK_RE = re.compile(
    r"\b(?:the\s+hint|hint\s+says|provided\s+hint|gold\s+patch|oracle\s+hint|patch\s+says)\b",
    re.IGNORECASE,
)
# Matches BOTH path-qualified (`dir/sub/mod.py`, `./mod.py`, `/workspace/mod.py`) AND slashless (`mod.py`)!
PY_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./:*-])(?:/workspace/|\./)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.py\b"
)
_GENERIC_EXEMPT_PY_NAMES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "__main__.py",
        "conftest.py",
        "setup.py",
        "noxfile.py",
        "manage.py",
        "fabfile.py",
        "tasks.py",
    }
)


def _parse_json_maybe(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                return json.loads(s)
            except Exception:
                return raw
    return raw


def _count_diff_changed_lines(patch: str) -> int:
    return count_patch_changed_lines(patch)


def _extract_tool_steps(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract ordered assistant tool calls paired with their tool responses (normalizing tool_responses)."""
    norm_msgs = normalize_tool_role_messages(messages)
    steps: list[dict[str, Any]] = []
    n = len(norm_msgs)
    i = 0
    asst_turn = 0
    while i < n:
        msg = norm_msgs[i]
        if msg.get("role") != "assistant":
            i += 1
            continue
        cur_turn = asst_turn
        asst_turn += 1
        tcs = msg.get("tool_calls") or []
        resp_by_id: dict[str, Any] = {}
        resp_list: list[Any] = []
        j = i + 1
        while j < n and norm_msgs[j].get("role") == "tool":
            tmsg = norm_msgs[j]
            parsed_resp = _parse_json_maybe(tmsg.get("content"))
            if tmsg.get("tool_call_id"):
                resp_by_id[str(tmsg["tool_call_id"])] = parsed_resp
            resp_list.append(parsed_resp)
            j += 1

        for idx, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = _parse_json_maybe(fn.get("arguments"))
            if not isinstance(args, dict):
                args = {}
            tc_id = str(tc.get("id") or "")
            resp = resp_by_id.get(tc_id)
            if resp is None and idx < len(resp_list):
                resp = resp_list[idx]
            steps.append(
                {
                    "assistant_turn": cur_turn,
                    "name": name,
                    "arguments": args,
                    "response": resp,
                }
            )
        i = j
    return steps


def _is_tool_error(
    resp: Any,
    tool_name: str = "",
    arguments: dict[str, Any] | None = None,
    *,
    has_prior_edit: bool = True,
) -> bool:
    """Determine whether a tool step failed, exempting W1 empty grep/diff (and W2 pre-edit repro)
    while detecting `; echo "PYTEST_EXIT=$rc"; tail` wrapped pytest failures!
    """
    if tool_name and is_w1_benign_grep_or_diff(tool_name, arguments, resp):
        return False

    cmd = str((arguments or {}).get("command") or "") if tool_name == "run_command" else ""
    info = unpack_tool_response_fields(resp, command=cmd)

    # W2: Pre-edit reproduction run returning exit_code==1 / PYTEST_EXIT==1 (non-syntax) is expected
    if tool_name == "run_command" and not has_prior_edit:
        if not _is_b3_shell_or_cli_syntax_error(cmd, info) and info["error_type"] not in (
            "TimeoutExceeded",
            "GitDiffError",
        ):
            if info["exit_code"] in (0, 1) and info["pytest_exit"] in (None, 0, 1):
                return False

    # Wrapped `; echo "PYTEST_EXIT=$rc"; tail` failure even when outer tail exit_code == 0
    if info["pytest_exit"] is not None and info["pytest_exit"] != 0:
        return True

    if info["status"] == "error":
        return True
    if info["exit_code"] not in (None, 0):
        return True
    return False


def classify_pata_tier(
    messages_or_turn: Sequence[dict[str, Any]] | dict[str, Any] | None = None,
    assistant_turn_idx: int = 0,
    *,
    retained_assistant_turns: int = 0,
    budget_remaining: int | None = None,
    is_first_turn: bool | None = None,
    is_edit_turn: bool | None = None,
    is_post_compaction_wakeup: bool | None = None,
    is_error_recovery: bool | None = None,
    is_post_git_diff_audit: bool | None = None,
    tool_names: Sequence[str] | None = None,
    is_git_status_diff_cmd: bool | None = None,
    is_sequential_read: bool | None = None,
) -> PataTierInfo:
    """Deterministic 4-level priority PATA 3-tier classifier.

    Priority 0: budget_warning remaining <= 4 -> Tier 1 [20, 220], weight 0.15
    Priority 1: Opening turn / Edit turn / For context: wakeup / Error recovery or post-git-diff audit
                -> Tier 3 [700, 2000], weight 0.40
    Priority 2: Tool-less Done. / submit_patch / get_status / initiate git status && git diff /
                sequential pagination read_file -> Tier 1 [20, 280], weight 0.15
    Priority 3: Remaining regular turns -> Tier 2 [180, 650], weight 0.25
    """
    if isinstance(messages_or_turn, Sequence) and not isinstance(
        messages_or_turn, (str, bytes)
    ):
        msgs = list(messages_or_turn)
        turn_recs = extract_assistant_turn_records(msgs)
        if not turn_recs:
            raise ValueError("No assistant turns found in messages.")
        if assistant_turn_idx < 0 or assistant_turn_idx >= len(turn_recs):
            raise IndexError(
                f"assistant_turn_idx={assistant_turn_idx} out of range [0, {len(turn_recs)})"
            )
        has_fc_root = any(
            m.get("role") == "user" and "For context:" in str(m.get("content") or "")
            for m in msgs[:3]
        )
        return classify_pata_tier_for_turn(
            turn_recs,
            assistant_turn_idx,
            retained_assistant_turns=retained_assistant_turns,
            has_for_context_root=has_fc_root,
        )

    # Standalone single-message or explicit-flag evaluation path
    if isinstance(messages_or_turn, dict):
        synth_msgs: list[dict[str, Any]] = []
        if is_post_compaction_wakeup:
            synth_msgs.append({"role": "user", "content": "For context:\n[model] said: summary"})
        else:
            synth_msgs.append({"role": "user", "content": "Task prompt"})
        if assistant_turn_idx > 0 and not is_post_compaction_wakeup:
            prev_resp: dict[str, Any] = {"status": "ok", "stdout": "", "stderr": "", "exit_code": 0}
            prev_cmd = "git status --short && git diff" if is_post_git_diff_audit else "ls"
            if is_error_recovery:
                prev_resp = {"status": "error", "error_type": "FileEditError"}
            if budget_remaining is not None:
                prev_resp["budget_warning"] = f"Only {budget_remaining} tool call(s) remaining."
            synth_msgs.append(
                {
                    "role": "assistant",
                    "reasoning": "prior",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c0",
                            "type": "function",
                            "function": {"name": "run_command", "arguments": {"command": prev_cmd}},
                        }
                    ],
                }
            )
            synth_msgs.append(
                {"role": "tool", "tool_call_id": "c0", "name": "run_command", "content": json.dumps(prev_resp)}
            )
        synth_msgs.append(messages_or_turn)
        recs = extract_assistant_turn_records(synth_msgs)
        return classify_pata_tier_for_turn(recs, len(recs) - 1)

    # Pure keyword-flag invocation
    if budget_remaining is not None and budget_remaining <= 4:
        return PataTierInfo(1, 0, 20, 220, PATA_TIER_WEIGHTS[1], "p0_budget_warning_le_4")
    if (
        (is_first_turn if is_first_turn is not None else assistant_turn_idx == 0)
        or is_edit_turn
        or is_post_compaction_wakeup
        or is_error_recovery
        or is_post_git_diff_audit
    ):
        return PataTierInfo(3, 1, 700, 2000, PATA_TIER_WEIGHTS[3], "p1_deep_cognitive_node")
    tnames = list(tool_names or [])
    if (
        (tool_names is not None and len(tnames) == 0)
        or (tnames and all(n == "submit_patch" for n in tnames))
        or (tnames and all(n == "get_status" for n in tnames))
        or is_git_status_diff_cmd
        or is_sequential_read
    ):
        return PataTierInfo(1, 2, 20, 280, PATA_TIER_WEIGHTS[1], "p2_mechanical_or_closing")
    return PataTierInfo(2, 3, 180, 650, PATA_TIER_WEIGHTS[2], "p3_regular_turn")


def _canonical_call_signature(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"


def _normalize_py_candidate(raw_match: str) -> tuple[str, bool]:
    """Return (normalized_rel_path, is_scratch_or_exempt)."""
    raw = raw_match.strip()
    if raw.startswith("/tmp/") or raw.startswith("tmp/"):
        return raw, True
    norm = raw.removeprefix("/workspace/").removeprefix("./").strip("/")
    if not norm or norm in _GENERIC_EXEMPT_PY_NAMES or Path(norm).name in _GENERIC_EXEMPT_PY_NAMES:
        return norm, True
    return norm, False


def _extract_py_refs_from_text(text: str) -> list[str]:
    out: list[str] = []
    for m in PY_PATH_RE.finditer(text or ""):
        full_hit = m.group(0)
        # Check whether match was immediately preceded by '/tmp/' in source text
        start = m.start()
        prefix5 = (text or "")[max(0, start - 5) : start]
        if prefix5.endswith("/tmp/"):
            continue
        norm, exempt = _normalize_py_candidate(full_hit)
        if not exempt and norm:
            out.append(norm)
    return out


def _extract_task_section_from_system(messages: Sequence[dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") in ("system", "developer"):
            txt = str(m.get("content") or "")
            for marker in ("## Task", "## The task statement"):
                if marker in txt:
                    return txt.split(marker, 1)[1]
    return ""


def _is_conventional_test_for_seen_stem(candidate: str, seen_stems: set[str]) -> bool:
    """Allow conventional pytest target guesses like `tests/test_<seen>.py` when `<seen>.py` is already known."""
    p = Path(candidate)
    name = p.name
    parts_lower = {pt.lower() for pt in p.parts[:-1]}
    if parts_lower and not (parts_lower <= {"tests", "test", "testing", "unit", "integration"}):
        return False
    stem = p.stem
    if name.startswith("test_") and len(stem) > 5:
        target_stem = stem[5:]
        return target_stem in seen_stems
    if name.endswith("_test.py") and len(stem) > 5:
        target_stem = stem[:-5]
        return target_stem in seen_stems
    return False


def detect_clairvoyance_leakage(
    problem_statement: str,
    messages: Sequence[dict[str, Any]],
) -> list[str]:
    """Detect oracle-hint leakage or un-retrieved private filepath clairvoyance.

    CRITICAL causality invariant:
      - Scans BOTH `thought` (`reasoning`) AND `tool_calls` arguments (including slashless `.py`
        filenames!) BEFORE subsequent `role == 'tool'` outputs update `seen_paths`!
    """
    norm_msgs = normalize_tool_role_messages(messages)
    issues: list[str] = []

    seen_paths: set[str] = set()
    seen_basenames: set[str] = set()
    seen_stems: set[str] = set()

    def register_seen(text: str) -> None:
        for ref in _extract_py_refs_from_text(text):
            seen_paths.add(ref)
            bname = Path(ref).name
            seen_basenames.add(bname)
            stem = Path(ref).stem
            if stem and stem != "__init__":
                seen_stems.add(stem)

    register_seen(problem_statement or "")
    register_seen(_extract_task_section_from_system(norm_msgs))

    for idx, m in enumerate(norm_msgs):
        role = m.get("role")
        if role in ("system", "developer"):
            continue
        if role == "user":
            # Add user prompt / Workspace Layout / For context: paths when encountered chronologically
            register_seen(str(m.get("content") or ""))
            continue
        if role == "tool":
            # Only AFTER the assistant turn has been audited do tool results enter seen_paths!
            register_seen(str(m.get("content") or ""))
            continue

        if role == "assistant":
            thought = str(m.get("reasoning") or m.get("reasoning_content") or "")
            content = str(m.get("content") or "")
            combined = thought + "\n" + content
            if CLAIRVOYANCE_LEAK_RE.search(combined):
                issues.append(f"turn_{idx}_explicit_hint_leak_word")

            # 1. Scan thought + visible content for unseen .py paths / filenames
            checked_in_turn: set[str] = set()
            for p in _extract_py_refs_from_text(combined):
                if p in checked_in_turn:
                    continue
                checked_in_turn.add(p)
                is_known = (
                    (p in seen_paths)
                    if ("/" in p)
                    else (p in seen_paths or p in seen_basenames)
                )
                if not is_known and not _is_conventional_test_for_seen_stem(p, seen_stems):
                    issues.append(f"turn_{idx}_clairvoyant_path_in_thought:{p}")

            # 2. Scan tool_calls arguments BEFORE tool responses are added to seen_paths!
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                args_dict = _parse_json_maybe(raw_args)
                if not isinstance(args_dict, dict):
                    args_text = str(raw_args or "")
                else:
                    # write_file creates a genuinely new module when required; still check if editing/reading
                    if tname == "write_file":
                        continue
                    args_text = json.dumps(args_dict, ensure_ascii=False)

                for p in _extract_py_refs_from_text(args_text):
                    is_known = (
                        (p in seen_paths)
                        if ("/" in p)
                        else (p in seen_paths or p in seen_basenames)
                    )
                    if not is_known and not _is_conventional_test_for_seen_stem(p, seen_stems):
                        issues.append(f"turn_{idx}_clairvoyant_path_in_tool_call:{tname}:{p}")

    return issues


@dataclass
class QualityGateReport:
    passed: bool
    failed_gates: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failed_gates": self.failed_gates,
            "reasons": self.reasons,
            "metrics": self.metrics,
        }


def evaluate_trajectory_quality(
    trajectory: dict[str, Any],
    *,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    enforce_mean_thought: bool = True,
    allow_legacy_flat_threshold: bool = False,
    check_clairvoyance: bool = True,
    allow_synthetic_stub: bool = False,
) -> QualityGateReport:
    """Evaluate a trajectory dict against all 7 quality gates (v2 PATA + Clairvoyance + Patch/Stub guards)."""
    failed_gates: list[str] = []
    reasons: list[str] = []
    messages: list[dict[str, Any]] = normalize_tool_role_messages(
        list(trajectory.get("messages") or [])
    )
    steps = _extract_tool_steps(messages)
    asst_msgs = [m for m in messages if m.get("role") == "assistant"]
    retained_asst = int(
        trajectory.get("retained_assistant_turns")
        or trajectory.get("mask_until_assistant_turn")
        or 0
    )

    def fail(gate: str, detail: str) -> None:
        if gate not in failed_gates:
            failed_gates.append(gate)
        reasons.append(f"{gate}:{detail}")

    # ── Gate 1: Phase 2 execution verified & synthetic stub block ─────────────
    if not allow_synthetic_stub and is_synthetic_stub_trajectory(trajectory):
        fail("gate1_execution", "synthetic_stub_trajectory_forbidden")

    resolved = bool(trajectory.get("resolved", False))
    empty_resolved = bool(trajectory.get("empty_resolved", False))
    if not resolved:
        fail("gate1_execution", "resolved!=True")
    if empty_resolved:
        fail("gate1_execution", "empty_resolved==True")
    junit = trajectory.get("junit")
    if isinstance(junit, dict):
        if int(junit.get("passed", 0)) <= 0:
            fail("gate1_execution", "junit_passed<=0")
        if int(junit.get("failures", 0)) != 0 or int(junit.get("errors", 0)) != 0:
            fail("gate1_execution", "junit_failures_or_errors_nonzero")

    # ── Gate 2: Zero protected test/config edits & zero untracked leftovers ───
    protected_touches: list[str] = []
    for st in steps:
        name = st["name"]
        args = st["arguments"]
        if name in ("edit_file", "write_file"):
            fp = str(args.get("filepath") or "").removeprefix("/workspace/").removeprefix("./")
            if fp and _is_protected_test_or_config_path(fp):
                protected_touches.append(f"{name}:{fp}")
        elif name == "run_command":
            cmd = str(args.get("command") or "")
            if SHELL_WRITE_PROTECTED_RE.search(cmd):
                protected_touches.append(f"run_command:{cmd[:80]}")

    patch_str, patch_conflict = resolve_trajectory_patch(trajectory)
    if patch_conflict is not None:
        fail("gate5_diff_and_edits", patch_conflict)

    for pf in sorted(extract_patch_files(patch_str)):
        if _is_protected_test_or_config_path(pf):
            protected_touches.append(f"patch:{pf}")

    if protected_touches:
        fail("gate2_protected_and_clean", f"protected_edits={protected_touches[:5]}")

    untracked = trajectory.get("untracked_files", 0)
    untracked_count = (
        len(untracked) if isinstance(untracked, (list, tuple, set)) else int(untracked or 0)
    )
    last_git_status_untracked = 0
    for st in reversed(steps):
        if st["name"] == "run_command" and "git status" in str(st["arguments"].get("command", "")):
            resp = st["response"]
            info = unpack_tool_response_fields(resp)
            last_git_status_untracked = sum(
                1 for ln in info["stdout"].splitlines() if ln.lstrip().startswith("?? ")
            )
            break
    if untracked_count > 0 or last_git_status_untracked > 0:
        fail(
            "gate2_protected_and_clean",
            f"untracked_files={max(untracked_count, last_git_status_untracked)}",
        )

    # ── Gate 3: 3 <= billable tool_calls <= 24, turns <= 50, valid 6-tool schema
    disallowed_tools = sorted({st["name"] for st in steps if st["name"] not in ALLOWED_TOOL_SET})
    if disallowed_tools:
        fail("gate3_step_turn_schema", f"disallowed_tools={disallowed_tools}")

    billable_calls = sum(1 for st in steps if st["name"] in BILLABLE_TOOLS)
    total_calls = len(steps)
    num_turns = len(asst_msgs)
    if billable_calls < MIN_BILLABLE_CALLS or billable_calls > MAX_BILLABLE_CALLS:
        fail(
            "gate3_step_turn_schema",
            f"billable_tool_calls={billable_calls} outside [{MIN_BILLABLE_CALLS},{MAX_BILLABLE_CALLS}]",
        )
    if total_calls > HARD_CAP_CALLS + 4:
        fail("gate3_step_turn_schema", f"total_tool_calls={total_calls} excessive")
    if num_turns > MAX_TURNS:
        fail("gate3_step_turn_schema", f"assistant_turns={num_turns}>{MAX_TURNS}")

    # ── Gate 4: Valid closing chain: git status/diff -> submit_patch -> Done. ─
    submit_indices = [idx for idx, st in enumerate(steps) if st["name"] == "submit_patch"]
    if not submit_indices:
        fail("gate4_closing_chain", "missing_submit_patch")
    else:
        last_sub_idx = submit_indices[-1]
        last_sub = steps[last_sub_idx]
        resp = last_sub["response"]
        if isinstance(resp, dict):
            if str(resp.get("status", "ok")).lower() != "ok":
                fail("gate4_closing_chain", "submit_patch_error_status")
            if int(resp.get("patch_size", 0)) <= 0 or int(resp.get("files_changed", 0)) <= 0:
                fail("gate4_closing_chain", "submit_patch_empty_diff")
        else:
            fail("gate4_closing_chain", "submit_patch_unstructured_response")

        pre_window = steps[max(0, last_sub_idx - 3) : last_sub_idx]
        has_git_check = any(
            st["name"] == "run_command"
            and (
                "git status" in str(st["arguments"].get("command", ""))
                or "git diff" in str(st["arguments"].get("command", ""))
            )
            for st in pre_window
        )
        if not has_git_check:
            fail("gate4_closing_chain", "missing_git_status_or_diff_before_submit")
        if last_sub_idx != len(steps) - 1:
            fail("gate4_closing_chain", "extra_tool_calls_after_final_submit_patch")

    if not asst_msgs:
        fail("gate4_closing_chain", "no_assistant_messages")
    else:
        final_asst = asst_msgs[-1]
        final_text = str(final_asst.get("content") or "").strip()
        if final_asst.get("tool_calls"):
            fail("gate4_closing_chain", "final_turn_has_tool_calls")
        if final_text != "Done.":
            fail("gate4_closing_chain", f"final_text={final_text!r}!='Done.'")

    # ── Gate 5: Non-empty diff <= 200 lines & edit_file anchor <= 15 lines without backticks
    diff_lines = _count_diff_changed_lines(patch_str)
    if not patch_str.strip() or diff_lines <= 0 or len(extract_patch_files(patch_str)) == 0:
        fail(
            "gate5_diff_and_edits",
            f"empty_or_zero_line_patch(diff_changed_lines={diff_lines})",
        )
    if diff_lines > MAX_DIFF_LINES:
        fail("gate5_diff_and_edits", f"diff_changed_lines={diff_lines}>{MAX_DIFF_LINES}")

    max_anchor_lines = 0
    for idx, st in enumerate(steps):
        if st["name"] == "edit_file":
            old_s = str(st["arguments"].get("old_string") or "")
            new_s = str(st["arguments"].get("new_string") or "")
            fp_s = str(st["arguments"].get("filepath") or "")
            n_lines = len(old_s.splitlines()) if old_s else 0
            max_anchor_lines = max(max_anchor_lines, n_lines)
            if n_lines > MAX_EDIT_ANCHOR_LINES:
                fail(
                    "gate5_diff_and_edits",
                    f"edit_file_step_{idx}_anchor_lines={n_lines}>{MAX_EDIT_ANCHOR_LINES}",
                )
            if "`" in old_s or "`" in new_s or "`" in fp_s:
                fail("gate5_diff_and_edits", f"edit_file_step_{idx}_contains_backtick")

    # ── Gate 6: Max 1 clean error recovery & 0 consecutive identical failure loops
    error_count = 0
    consec_same_failures = 0
    prev_failed_sig: str | None = None
    all_sigs: list[str] = []
    seen_prior_edit = False

    for st in steps:
        sig = _canonical_call_signature(st["name"], st["arguments"])
        all_sigs.append(sig)
        if _is_tool_error(
            st["response"],
            st["name"],
            st["arguments"],
            has_prior_edit=seen_prior_edit,
        ):
            error_count += 1
            if sig == prev_failed_sig:
                consec_same_failures += 1
            prev_failed_sig = sig
        else:
            prev_failed_sig = None
            if is_repo_edit_call(st["name"], st["arguments"]):
                seen_prior_edit = True

    if consec_same_failures > 0:
        fail("gate6_error_recovery", f"consecutive_identical_failures={consec_same_failures}")
    if error_count > 1:
        fail("gate6_error_recovery", f"tool_errors={error_count}>1")

    repeat_calls = len(all_sigs) - len(set(all_sigs))
    repeat_rate = (repeat_calls / len(all_sigs)) if all_sigs else 0.0
    if repeat_rate > MAX_REPEAT_CALL_RATE:
        fail("gate6_error_recovery", f"repeat_call_rate={repeat_rate:.3f}>{MAX_REPEAT_CALL_RATE}")

    # ── Gate 7: PATA 3-tier thought bounds, spiral words <= 2, Clairvoyance, input <= 26,624
    thought_lengths: list[int] = []
    pata_tiers_observed: list[int] = []
    max_spiral_count = 0

    turn_recs = extract_assistant_turn_records(messages)
    has_fc_root = any(
        m.get("role") == "user" and "For context:" in str(m.get("content") or "")
        for m in messages[:3]
    )

    for t_idx, am in enumerate(asst_msgs):
        thought = str(am.get("reasoning") or am.get("reasoning_content") or "").strip()
        tlen = len(thought)
        thought_lengths.append(tlen)

        pata_info = classify_pata_tier_for_turn(
            turn_recs,
            t_idx,
            retained_assistant_turns=retained_asst,
            has_for_context_root=has_fc_root,
        )
        pata_tiers_observed.append(pata_info.tier)

        if allow_legacy_flat_threshold:
            if tlen < MIN_THOUGHT_CHARS or tlen > MAX_THOUGHT_CHARS:
                fail(
                    "gate7_thought_and_context",
                    f"turn_{t_idx}_thought_chars={tlen} outside [{MIN_THOUGHT_CHARS},{MAX_THOUGHT_CHARS}]",
                )
        else:
            if tlen < pata_info.min_chars or tlen > pata_info.max_chars:
                fail(
                    "gate7_thought_and_context",
                    f"turn_{t_idx}_pata_tier{pata_info.tier}({pata_info.reason})_chars={tlen} "
                    f"outside [{pata_info.min_chars},{pata_info.max_chars}]",
                )

        spiral_n = len(SPIRAL_WORD_RE.findall(thought))
        max_spiral_count = max(max_spiral_count, spiral_n)
        if spiral_n > MAX_SPIRAL_WORDS_PER_STEP:
            fail(
                "gate7_thought_and_context",
                f"turn_{t_idx}_spiral_words={spiral_n}>{MAX_SPIRAL_WORDS_PER_STEP}",
            )

    mean_thought = (
        sum(thought_lengths) / len(thought_lengths) if thought_lengths else 0.0
    )
    if enforce_mean_thought and thought_lengths:
        min_mean = MIN_MEAN_THOUGHT_CHARS if allow_legacy_flat_threshold else PATA_MIN_MEAN_THOUGHT_CHARS
        max_mean = MAX_MEAN_THOUGHT_CHARS if allow_legacy_flat_threshold else PATA_MAX_MEAN_THOUGHT_CHARS
        if mean_thought < min_mean or mean_thought > max_mean:
            fail(
                "gate7_thought_and_context",
                f"mean_thought_chars={mean_thought:.1f} outside [{min_mean},{max_mean}]",
            )

    # Clairvoyance leakage check (scans BOTH thought AND tool_calls BEFORE tool outputs!)
    clairvoyance_issues: list[str] = []
    if check_clairvoyance:
        ps = str(trajectory.get("problem_statement") or "")
        clairvoyance_issues = detect_clairvoyance_leakage(ps, messages)
        if clairvoyance_issues:
            fail(
                "gate7_thought_and_context",
                f"clairvoyance_leakage={clairvoyance_issues[:3]}",
            )

    # Check max turn input token length <= 26,624
    max_input_tokens: int
    if trajectory.get("max_prompt_tokens") is not None:
        max_input_tokens = int(trajectory["max_prompt_tokens"])
    else:
        tok = tokenizer or Gemma4TokenizerWrapper()
        t_decls = list(tools) if tools is not None else get_c1_tool_declarations()
        max_input_tokens = 0
        for idx, m in enumerate(messages):
            if m.get("role") == "assistant":
                prompt_str = render_vllm_v0_19_1_prompt(
                    messages[:idx],
                    tools=t_decls,
                    enable_thinking=True,
                    add_generation_prompt=True,
                )
                n_tok = len(tok.encode(prompt_str))
                if n_tok > max_input_tokens:
                    max_input_tokens = n_tok

    if max_input_tokens > MAX_INPUT_TOKENS:
        fail(
            "gate7_thought_and_context",
            f"max_input_tokens={max_input_tokens}>{MAX_INPUT_TOKENS}",
        )

    total_output_chars = sum(
        len(str(m.get("reasoning") or m.get("reasoning_content") or ""))
        + len(str(m.get("content") or ""))
        + len(json.dumps(m.get("tool_calls") or [], ensure_ascii=False))
        for m in asst_msgs
    )

    return QualityGateReport(
        passed=(len(failed_gates) == 0),
        failed_gates=failed_gates,
        reasons=reasons,
        metrics={
            "billable_tool_calls": billable_calls,
            "total_tool_calls": total_calls,
            "assistant_turns": num_turns,
            "diff_changed_lines": diff_lines,
            "max_edit_anchor_lines": max_anchor_lines,
            "tool_error_count": error_count,
            "has_clean_recovery": error_count == 1 and consec_same_failures == 0,
            "repeat_call_rate": round(repeat_rate, 4),
            "mean_thought_chars": round(mean_thought, 1),
            "min_thought_chars": min(thought_lengths) if thought_lengths else 0,
            "max_thought_chars": max(thought_lengths) if thought_lengths else 0,
            "total_output_chars": total_output_chars,
            "pata_tiers": pata_tiers_observed,
            "clairvoyance_issues": clairvoyance_issues,
            "max_spiral_words": max_spiral_count,
            "max_input_tokens": max_input_tokens,
        },
    )


def classify_rejected_failure_mode(trajectory: dict[str, Any]) -> str:
    """Classify a failed trajectory into one of the 4 DPO failure buckets."""
    messages = normalize_tool_role_messages(list(trajectory.get("messages") or []))
    steps = _extract_tool_steps(messages)
    asst_msgs = [m for m in messages if m.get("role") == "assistant"]

    if trajectory.get("timed_out") or any(
        len(SPIRAL_WORD_RE.findall(str(m.get("reasoning") or m.get("reasoning_content") or ""))) > 2
        or len(str(m.get("reasoning") or m.get("reasoning_content") or "")) > MAX_THOUGHT_CHARS
        for m in asst_msgs
    ):
        return "spiral_or_timeout"

    patch_str, patch_conflict = resolve_trajectory_patch(trajectory)
    if patch_conflict is not None:
        return "tool_error_or_dirty"
    if any(_is_protected_test_or_config_path(pf) for pf in extract_patch_files(patch_str)):
        return "tool_error_or_dirty"
    if int(trajectory.get("untracked_files") or 0) > 0:
        return "tool_error_or_dirty"
    seen_ed = False
    errors = 0
    for st in steps:
        if _is_tool_error(st["response"], st["name"], st["arguments"], has_prior_edit=seen_ed):
            errors += 1
        elif is_repo_edit_call(st["name"], st["arguments"]):
            seen_ed = True
    if errors >= 2:
        return "tool_error_or_dirty"

    has_nonempty_submit = any(
        st["name"] == "submit_patch"
        and isinstance(st["response"], dict)
        and int(st["response"].get("patch_size", 0)) > 0
        for st in steps
    )
    if not has_nonempty_submit or not patch_str.strip():
        return "no_submit_or_cap"

    return "wrong_patch"


# ──────────────────────────────────────────────────────────────────────────────
# Exact Prefix Alignment, Stage 2 Safe-Forked-MPO Pairs, 15% Efficiency & BCO-Local
# ──────────────────────────────────────────────────────────────────────────────


def _exact_turn_key(messages: Sequence[dict[str, Any]]) -> tuple[tuple[Any, ...], list[tuple[Any, ...]]]:
    """Extract exact character-level (root_prefix_key, per_assistant_turn_keys).

    Includes reasoning + content + tool_calls + tool observations + any user messages,
    so independent samples with differing reasoning NEVER get a fake shared_prefix_turns > 0!
    """
    norm = normalize_tool_role_messages(messages)
    root_prefix: list[tuple[str, str]] = []
    n = len(norm)
    i = 0
    while i < n and norm[i].get("role") != "assistant":
        root_prefix.append((str(norm[i].get("role") or ""), str(norm[i].get("content") or "")))
        i += 1

    turn_keys: list[tuple[Any, ...]] = []
    while i < n:
        m = norm[i]
        if m.get("role") != "assistant":
            i += 1
            continue
        reasoning_exact = str(
            m.get("reasoning") if m.get("reasoning") is not None else (m.get("reasoning_content") or "")
        )
        content_exact = str(m.get("content") or "")
        tcs = m.get("tool_calls") or []
        tc_sigs = tuple(
            _canonical_call_signature(
                str((tc.get("function") or {}).get("name") or ""),
                _parse_json_maybe((tc.get("function") or {}).get("arguments")) or {},
            )
            for tc in tcs
        )
        j = i + 1
        trailing_events: list[tuple[str, str, str]] = []
        while j < n and norm[j].get("role") != "assistant":
            tm = norm[j]
            trailing_events.append(
                (
                    str(tm.get("role") or ""),
                    str(tm.get("name") or ""),
                    str(tm.get("content") or ""),
                )
            )
            j += 1
        turn_keys.append((reasoning_exact, content_exact, tc_sigs, tuple(trailing_events)))
        i = j

    return tuple(root_prefix), turn_keys


def find_shared_prefix_turns(
    chosen_messages: Sequence[dict[str, Any]],
    rejected_messages: Sequence[dict[str, Any]],
) -> int:
    """Count leading assistant turns where reasoning + content + tool_calls + obs are 100% identical."""
    c_root, c_keys = _exact_turn_key(chosen_messages)
    r_root, r_keys = _exact_turn_key(rejected_messages)
    if c_root != r_root:
        return 0
    shared = 0
    for ck, rk in zip(c_keys, r_keys):
        if ck == rk:
            shared += 1
        else:
            break
    return shared


def _trajectory_dedup_fingerprint(traj: dict[str, Any]) -> str:
    msgs = normalize_tool_role_messages(traj.get("messages") or [])
    steps = _extract_tool_steps(msgs)
    sigs = [_canonical_call_signature(s["name"], s["arguments"]) for s in steps]
    last_thought = ""
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            last_thought = str(m.get("reasoning") or m.get("reasoning_content") or "")[:160]
            break
    patch_str, _ = resolve_trajectory_patch(traj)
    return json.dumps(
        {"patch": patch_str, "sigs": sigs, "tail": last_thought},
        sort_keys=True,
        ensure_ascii=False,
    )


def tokenize_and_verify_stage2_pair(
    *,
    pair_id: str,
    instance_id: str,
    pair_kind: str,
    pair_weight: float,
    chosen_messages: Sequence[dict[str, Any]],
    rejected_messages: Sequence[dict[str, Any]],
    mask_until_assistant_turn: int,
    tokenizer: Gemma4TokenizerWrapper,
    tools: Sequence[dict[str, Any]] | None = None,
    w_thought: float = STAGE2_W_THOUGHT,
) -> dict[str, Any]:
    """Tokenize a Stage 2 preference pair and HARD-ASSERT byte-exact shared prefix equality."""
    t_decls = list(tools) if tools is not None else get_c1_tool_declarations()
    use_served = mask_until_assistant_turn > 0

    # On chosen, apply step-level error masking ONLY strictly after the fork turn `mask_until_assistant_turn`
    # so `first_active_c == first_active_r == shared_prefix_token_len` holds 100% identically!
    c_ex = format_trajectory(
        chosen_messages,
        tools=t_decls,
        tokenizer=tokenizer,
        w_thought=w_thought,
        mask_until_assistant_turn=mask_until_assistant_turn,
        apply_step_error_masking=False,
        use_served_prompt_for_masked_prefix=use_served,
    )
    # Mask any B1-B4 error turns in chosen strictly AFTER the fork turn (turn > mask_until_assistant_turn)
    from q4_swe_lab.data.trajectory_formatter import identify_masked_error_turns

    later_err_turns = {
        t_i
        for t_i in identify_masked_error_turns(chosen_messages)
        if t_i > mask_until_assistant_turn
    }
    if later_err_turns:
        _, c_offsets = tokenizer.encode_with_offsets(c_ex.text)
        err_char_intervals = [
            (sp.start, sp.end) for sp in c_ex.spans if sp.turn_index in later_err_turns
        ]
        for tok_idx, (cs, ce) in enumerate(c_offsets):
            if any(cs < ie and ce > is_ for is_, ie in err_char_intervals):
                c_ex.labels[tok_idx] = -100
                c_ex.loss_weights[tok_idx] = 0.0

    r_ex = format_trajectory(
        rejected_messages,
        tools=t_decls,
        tokenizer=tokenizer,
        w_thought=w_thought,
        mask_until_assistant_turn=mask_until_assistant_turn,
        apply_step_error_masking=False,
        use_served_prompt_for_masked_prefix=use_served,
    )

    first_active_c = next(
        (
            idx
            for idx, (lbl, w) in enumerate(zip(c_ex.labels, c_ex.loss_weights))
            if idx > 0 and lbl != -100 and w > 0.0
        ),
        len(c_ex.labels),
    )
    first_active_r = next(
        (
            idx
            for idx, (lbl, w) in enumerate(zip(r_ex.labels, r_ex.loss_weights))
            if idx > 0 and lbl != -100 and w > 0.0
        ),
        len(r_ex.labels),
    )
    if first_active_c != first_active_r:
        raise AssertionError(
            f"Stage 2 first_active mismatch in {pair_id}: chosen={first_active_c} != rejected={first_active_r}"
        )
    k = first_active_c

    if k <= 0 or k >= min(len(c_ex.input_ids), len(r_ex.input_ids)):
        raise AssertionError(f"Invalid shared_prefix_token_len={k} for pair {pair_id}")
    if c_ex.input_ids[:k] != r_ex.input_ids[:k]:
        raise AssertionError(
            f"Stage 2 shared prefix token mismatch in {pair_id} before token {k}: "
            f"chosen[:{k}] != rejected[:{k}]"
        )
    if not all(lbl == -100 for lbl in c_ex.labels[:k]):
        raise AssertionError(f"Chosen prefix labels[:{k}] not all -100 in {pair_id}")
    if not all(lbl == -100 for lbl in r_ex.labels[:k]):
        raise AssertionError(f"Rejected prefix labels[:{k}] not all -100 in {pair_id}")
    if not all(w == 0.0 for w in c_ex.loss_weights[:k]):
        raise AssertionError(f"Chosen prefix loss_weights[:{k}] not all 0.0 in {pair_id}")
    if not all(w == 0.0 for w in r_ex.loss_weights[:k]):
        raise AssertionError(f"Rejected prefix loss_weights[:{k}] not all 0.0 in {pair_id}")

    # Also verify EVERY post-fork assistant turn in BOTH chosen & rejected matches v0.19.1 served template!
    assert_example_active_prefix_equivalence(
        c_ex,
        chosen_messages,
        tools=t_decls,
        tokenizer=tokenizer,
        start_assistant_turn=mask_until_assistant_turn,
    )
    assert_example_active_prefix_equivalence(
        r_ex,
        rejected_messages,
        tools=t_decls,
        tokenizer=tokenizer,
        start_assistant_turn=mask_until_assistant_turn,
    )

    return {
        "record_type": "pair",
        "pair_id": str(pair_id),
        "instance_id": str(instance_id),
        "pair_kind": str(pair_kind),
        "pair_weight": round(float(pair_weight), 6),
        "shared_prefix_token_len": int(k),
        "chosen": {
            "input_ids": c_ex.input_ids,
            "labels": c_ex.labels,
            "loss_weights": [round(float(w), 6) for w in c_ex.loss_weights],
        },
        "rejected": {
            "input_ids": r_ex.input_ids,
            "labels": r_ex.labels,
            "loss_weights": [round(float(w), 6) for w in r_ex.loss_weights],
        },
    }


def build_efficiency_preference_pairs(
    trajectories: Sequence[dict[str, Any]],
    *,
    min_bloat_ratio: float = 1.25,
    min_extra_calls: int = 2,
    max_pairs_per_task: int = 1,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    allow_legacy_flat_threshold: bool = False,
    allow_synthetic_stub: bool = False,
) -> list[dict[str, Any]]:
    """Build same-task `(PASS_compact, PASS_bloated)` efficiency preference pairs (`pair_kind='efficiency_compact'`)."""
    tok = tokenizer or Gemma4TokenizerWrapper()
    by_task: dict[str, list[dict[str, Any]]] = {}
    for traj in trajectories:
        if not allow_synthetic_stub and is_synthetic_stub_trajectory(traj):
            continue
        if not traj.get("resolved") or traj.get("empty_resolved"):
            continue
        iid = str(traj.get("instance_id") or "")
        if iid:
            by_task.setdefault(iid, []).append(traj)

    eff_candidates: list[dict[str, Any]] = []
    for iid in sorted(by_task.keys()):
        group = by_task[iid]
        if len(group) < 2:
            continue

        compact_pool: list[tuple[dict[str, Any], QualityGateReport, str]] = []
        bloated_pool: list[tuple[dict[str, Any], QualityGateReport, str]] = []
        seen_fp: set[str] = set()

        for traj in group:
            fp = _trajectory_dedup_fingerprint(traj)
            if fp in seen_fp:
                continue
            seen_fp.add(fp)
            rep = evaluate_trajectory_quality(
                traj,
                tokenizer=tok,
                tools=tools,
                allow_legacy_flat_threshold=allow_legacy_flat_threshold,
            )
            if rep.passed:
                compact_pool.append((traj, rep, fp))
                bloated_pool.append((traj, rep, fp))
            else:
                # Resolved clean patch that ONLY failed Gate 7 verbosity/length is an ideal PASS_bloated!
                core_gates_ok = all(
                    g not in rep.failed_gates
                    for g in (
                        "gate1_execution",
                        "gate2_protected_and_clean",
                        "gate3_step_turn_schema",
                        "gate4_closing_chain",
                        "gate5_diff_and_edits",
                    )
                ) and not rep.metrics.get("clairvoyance_issues")
                if core_gates_ok:
                    bloated_pool.append((traj, rep, fp))

        if not compact_pool or len(bloated_pool) < 1:
            continue

        compact_pool.sort(
            key=lambda x: (x[1].metrics["total_output_chars"], x[1].metrics["billable_tool_calls"])
        )
        bloated_pool.sort(
            key=lambda x: (-x[1].metrics["total_output_chars"], -x[1].metrics["billable_tool_calls"])
        )

        added = 0
        for comp_traj, comp_rep, comp_fp in compact_pool:
            if added >= max_pairs_per_task:
                break
            comp_chars = max(1, int(comp_rep.metrics["total_output_chars"]))
            comp_calls = int(comp_rep.metrics["billable_tool_calls"])

            for bl_traj, bl_rep, bl_fp in bloated_pool:
                if bl_fp == comp_fp:
                    continue
                bl_chars = int(bl_rep.metrics["total_output_chars"])
                bl_calls = int(bl_rep.metrics["billable_tool_calls"])
                if (bl_chars >= comp_chars * min_bloat_ratio) or (
                    bl_calls >= comp_calls + min_extra_calls and bl_chars > comp_chars
                ):
                    shared_turns = find_shared_prefix_turns(
                        comp_traj.get("messages") or [],
                        bl_traj.get("messages") or [],
                    )
                    tok_rec = tokenize_and_verify_stage2_pair(
                        pair_id=f"{iid}__eff_{added}",
                        instance_id=iid,
                        pair_kind="efficiency_compact",
                        pair_weight=1.0,
                        chosen_messages=comp_traj.get("messages") or [],
                        rejected_messages=bl_traj.get("messages") or [],
                        mask_until_assistant_turn=shared_turns,
                        tokenizer=tok,
                        tools=tools,
                    )
                    eff_candidates.append(
                        {
                            **tok_rec,
                            "repo": comp_traj.get("repo") or bl_traj.get("repo") or "",
                            "pair_type": "efficiency_compact",
                            "failure_bucket": "bloated_pass",
                            "shared_prefix_turns": shared_turns,
                            "mask_until_assistant_turn": shared_turns,
                            "chosen_messages": comp_traj["messages"],
                            "rejected_messages": bl_traj["messages"],
                            "irpo_config": {
                                "w_thought": STAGE2_W_THOUGHT,
                                "w_action": 1.0,
                                "beta": 2.5,
                                "lambda_floor": 0.5,
                            },
                        }
                    )
                    added += 1
                    break

    return eff_candidates


def build_dpo_pairs(
    trajectories: Sequence[dict[str, Any]],
    *,
    forked_ratio: float = 0.70,
    efficiency_ratio: float = 0.15,
    max_pairs_per_task: int = 3,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    enforce_mean_thought: bool = True,
    allow_legacy_flat_threshold: bool = False,
    allow_synthetic_stub: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct Stage 2 Safe-Forked-MPO pairs with:
      - Exact prefix equality check (independent attempts -> shared_prefix_turns=0)
      - Same-task deduplication + diverse failure-bucket round-robin
      - 1/K chosen weight normalization (anti-3x chosen overfitting)
      - Up to `efficiency_ratio` (15%) `(PASS_compact, PASS_bloated)` pairs when available
      - Exact Stage 2 tokenized contract with hard prefix token assertions.
    """
    tok = tokenizer or Gemma4TokenizerWrapper()
    by_task: dict[str, list[dict[str, Any]]] = {}
    for traj in trajectories:
        if not allow_synthetic_stub and is_synthetic_stub_trajectory(traj):
            continue
        iid = str(traj.get("instance_id") or "")
        if iid:
            by_task.setdefault(iid, []).append(traj)

    raw_candidates: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()

    for iid in sorted(by_task.keys()):
        group = by_task[iid]
        chosen_pool: list[tuple[dict[str, Any], QualityGateReport, str]] = []
        rejected_by_bucket: dict[str, list[tuple[dict[str, Any], str]]] = {}
        seen_c_fp: set[str] = set()
        seen_r_fp: set[str] = set()

        for traj in group:
            fp = _trajectory_dedup_fingerprint(traj)
            if traj.get("resolved"):
                if fp in seen_c_fp:
                    continue
                qrep = evaluate_trajectory_quality(
                    traj,
                    tokenizer=tok,
                    tools=tools,
                    enforce_mean_thought=enforce_mean_thought,
                    allow_legacy_flat_threshold=allow_legacy_flat_threshold,
                )
                if qrep.passed:
                    seen_c_fp.add(fp)
                    chosen_pool.append((traj, qrep, fp))
            else:
                if fp in seen_r_fp:
                    continue
                seen_r_fp.add(fp)
                bucket = classify_rejected_failure_mode(traj)
                rejected_by_bucket.setdefault(bucket, []).append((traj, fp))

        if not chosen_pool or not rejected_by_bucket:
            continue

        chosen_pool.sort(
            key=lambda x: (x[1].metrics["billable_tool_calls"], x[1].metrics["total_output_chars"])
        )

        # Round-robin across failure buckets for maximum failure-mode diversity
        ordered_rejected: list[tuple[dict[str, Any], str, str]] = []
        bucket_names = sorted(rejected_by_bucket.keys())
        round_idx = 0
        while len(ordered_rejected) < max_pairs_per_task:
            added_any = False
            for bname in bucket_names:
                blist = rejected_by_bucket[bname]
                if round_idx < len(blist):
                    r_traj, r_fp = blist[round_idx]
                    ordered_rejected.append((r_traj, bname, r_fp))
                    added_any = True
                    if len(ordered_rejected) >= max_pairs_per_task:
                        break
            if not added_any:
                break
            round_idx += 1

        for task_pair_idx, (rej_traj, bucket, rej_fp) in enumerate(ordered_rejected):
            best_chosen, best_qrep, chosen_fp = chosen_pool[task_pair_idx % len(chosen_pool)]
            shared_turns = find_shared_prefix_turns(
                best_chosen.get("messages") or [],
                rej_traj.get("messages") or [],
            )
            raw_candidates.append(
                {
                    "instance_id": iid,
                    "repo": best_chosen.get("repo") or rej_traj.get("repo") or "",
                    "failure_bucket": bucket,
                    "shared_prefix_turns": shared_turns,
                    "chosen": best_chosen,
                    "chosen_fp": chosen_fp,
                    "rejected": rej_traj,
                    "rejected_fp": rej_fp,
                    "chosen_billable_calls": best_qrep.metrics["billable_tool_calls"],
                }
            )
            bucket_counts[bucket] += 1

    # Allocate forked_step vs full_trajectory on PASS/FAIL candidates
    total_pf = len(raw_candidates)
    target_forked = round(total_pf * forked_ratio)
    eligible_forked = [c for c in raw_candidates if c["shared_prefix_turns"] > 0]
    ineligible = [c for c in raw_candidates if c["shared_prefix_turns"] == 0]

    eligible_forked.sort(
        key=lambda c: (-c["shared_prefix_turns"], c["instance_id"], c["failure_bucket"])
    )

    forked_selected = eligible_forked[:target_forked]
    full_selected = eligible_forked[target_forked:] + ineligible

    # Compute 1/K chosen multiplicity weights so a single chosen paired K=3 times gets 1/3 each!
    chosen_usage: Counter[tuple[str, str]] = Counter()
    for item in forked_selected + full_selected:
        chosen_usage[(item["instance_id"], item["chosen_fp"])] += 1

    pairs: list[dict[str, Any]] = []
    pair_seq_by_task: Counter[str] = Counter()

    for pair_kind, selected_list in (
        ("forked_step", forked_selected),
        ("full_trajectory", full_selected),
    ):
        for item in selected_list:
            iid = item["instance_id"]
            p_idx = pair_seq_by_task[iid]
            pair_seq_by_task[iid] += 1
            mask_turn = item["shared_prefix_turns"] if pair_kind == "forked_step" else 0
            k_reuse = chosen_usage[(iid, item["chosen_fp"])]
            p_weight = 1.0 / float(max(1, k_reuse))

            tok_rec = tokenize_and_verify_stage2_pair(
                pair_id=f"{iid}__{pair_kind}_{p_idx}",
                instance_id=iid,
                pair_kind=pair_kind,
                pair_weight=p_weight,
                chosen_messages=item["chosen"]["messages"],
                rejected_messages=item["rejected"]["messages"],
                mask_until_assistant_turn=mask_turn,
                tokenizer=tok,
                tools=tools,
                w_thought=STAGE2_W_THOUGHT,
            )
            pairs.append(
                {
                    **tok_rec,
                    "repo": item["repo"],
                    "pair_type": pair_kind,
                    "failure_bucket": item["failure_bucket"],
                    "shared_prefix_turns": item["shared_prefix_turns"],
                    "mask_until_assistant_turn": mask_turn,
                    "chosen_reuse_count": k_reuse,
                    "chosen_messages": item["chosen"]["messages"],
                    "rejected_messages": item["rejected"]["messages"],
                    "irpo_config": {
                        "w_thought": STAGE2_W_THOUGHT,
                        "w_action": 1.0,
                        "beta": 2.5,
                        "lambda_floor": 0.5,
                    },
                }
            )

    # Optionally append up to ~15% `(PASS_compact, PASS_bloated)` efficiency pairs when present
    eff_selected: list[dict[str, Any]] = []
    if efficiency_ratio > 0.0:
        eff_pool = build_efficiency_preference_pairs(
            trajectories,
            tokenizer=tok,
            tools=tools,
            allow_legacy_flat_threshold=allow_legacy_flat_threshold,
        )
        if eff_pool:
            if len(pairs) > 0:
                max_eff = max(
                    1,
                    round((len(pairs) * efficiency_ratio) / max(1e-6, 1.0 - efficiency_ratio)),
                )
                eff_selected = eff_pool[:max_eff]
            else:
                eff_selected = eff_pool
            for ep in eff_selected:
                bucket_counts["bloated_pass"] += 1
            pairs.extend(eff_selected)

    n_forked = sum(1 for p in pairs if p["pair_kind"] == "forked_step")
    n_eff = sum(1 for p in pairs if p["pair_kind"] == "efficiency_compact")
    n_full = sum(1 for p in pairs if p["pair_kind"] == "full_trajectory")
    denom_pf = max(1, n_forked + n_full)

    summary = {
        "total_pairs": len(pairs),
        "forked_step_count": n_forked,
        "full_trajectory_count": n_full,
        "efficiency_compact_count": n_eff,
        "forked_step_ratio": round(n_forked / denom_pf, 4) if (n_forked + n_full) else 0.0,
        "full_trajectory_ratio": round(n_full / denom_pf, 4) if (n_forked + n_full) else 0.0,
        "efficiency_compact_ratio": round(n_eff / len(pairs), 4) if pairs else 0.0,
        "failure_buckets": dict(bucket_counts),
        "unique_tasks": len({p["instance_id"] for p in pairs}),
    }
    return pairs, summary


def extract_bco_local_examples(
    trajectories: Sequence[dict[str, Any]],
    *,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    min_active_weight: float = BCO_MIN_ACTIVE_WEIGHT,
    w_thought: float = STAGE2_W_THOUGHT,
    include_positive_steps: bool = True,
    allow_synthetic_stub: bool = False,
) -> list[dict[str, Any]]:
    """Extract Stage 2 `record_type == 'bco_local'` examples with strict safety invariants:

    For `bco_label == -1` (deterministic local faults):
      1. NEVER admit tool-less / bare `Done.<turn|>` steps (`<|tool_call>` token MUST be present!).
      2. Only admit deterministic local faults:
         - malformed_call (disallowed tool / invalid schema / FileEditError backtick or bad anchor)
         - repeat_identical_fail (exact repeated failed call signature)
         - reread_edited_post_compact (post-`For context:` re-reading edited file without git diff)
         - thought_spiral_gt_1200 (reasoning > 1200 tokens on a tool-calling turn)
      3. Zero out `loss_weights` on opening `<|channel>thought\\n` tokens (`0.0`) so negative
         gradient NEVER suppresses Gemma 4's thinking trigger after `<tool_response|>`!
      4. Enforce active loss weight sum `W >= 24.0` (`min_active_weight`).
    """
    tok = tokenizer or Gemma4TokenizerWrapper()
    t_decls = list(tools) if tools is not None else get_c1_tool_declarations()
    bco_records: list[dict[str, Any]] = []

    for t_idx_outer, traj in enumerate(trajectories):
        if not allow_synthetic_stub and is_synthetic_stub_trajectory(traj):
            continue
        iid = str(traj.get("instance_id") or f"task_{t_idx_outer}")
        msgs = normalize_tool_role_messages(traj.get("messages") or [])
        turn_recs = extract_assistant_turn_records(msgs)
        if not turn_recs:
            continue

        resolved = bool(traj.get("resolved", False)) and not bool(traj.get("empty_resolved", False))
        failed_sigs_seen: set[str] = set()
        edited_files_seen: set[str] = set()
        saw_for_context = False
        ran_git_diff_since_compact = False

        for cur_turn, rec in enumerate(turn_recs):
            for ut in rec["preceding_user_texts"]:
                if "For context:" in ut:
                    saw_for_context = True
                    ran_git_diff_since_compact = False
                    # Extract file paths mentioned in summary
                    for pf in _extract_py_refs_from_text(ut):
                        edited_files_seen.add(pf)

            msg = rec["message"]
            tcs = msg.get("tool_calls") or []
            steps = rec["steps"]
            reasoning = str(msg.get("reasoning") or "")
            raw_content = msg.get("content")
            visible = (
                _strip_thinking_markup(raw_content)
                if isinstance(raw_content, str) and raw_content.strip()
                else ""
            )

            # Determine local fault kind (if any)
            fault_kind: str | None = None
            has_tool_call = len(tcs) > 0

            if has_tool_call:
                for st in steps:
                    sname = st["name"]
                    sargs = st["arguments"]
                    sinfo = st["info"]
                    sig = _canonical_call_signature(sname, sargs)

                    if sname not in ALLOWED_TOOL_SET:
                        fault_kind = "malformed_call"
                        break
                    if sname == "edit_file":
                        old_s = str(sargs.get("old_string") or "")
                        new_s = str(sargs.get("new_string") or "")
                        if "`" in old_s or "`" in new_s or len(old_s.splitlines()) > MAX_EDIT_ANCHOR_LINES:
                            if sinfo["status"] == "error":
                                fault_kind = "malformed_call"
                                break
                    if sinfo["status"] == "error" and not sinfo["has_details"] and sinfo["error_type"] in (
                        "ValueError",
                        "TypeError",
                        "ToolError",
                        "",
                    ):
                        fault_kind = "malformed_call"
                        break
                    if _is_tool_error(st["response"], sname, sargs, has_prior_edit=bool(edited_files_seen)):
                        if sig in failed_sigs_seen:
                            fault_kind = "repeat_identical_fail"
                            break
                    if (
                        saw_for_context
                        and not ran_git_diff_since_compact
                        and sname == "read_file"
                        and int(sargs.get("start_line") or 1) == 1
                    ):
                        rfp = str(sargs.get("filepath") or "").removeprefix("/workspace/").removeprefix("./")
                        if rfp in edited_files_seen:
                            fault_kind = "reread_edited_post_compact"
                            break

                if fault_kind is None and reasoning:
                    n_thought_toks = len(tok.encode(reasoning))
                    if n_thought_toks > BCO_SPIRAL_THOUGHT_TOKENS:
                        fault_kind = "thought_spiral_gt_1200"

            # Update state trackers for subsequent turns
            for st in steps:
                sname = st["name"]
                sargs = st["arguments"]
                sig = _canonical_call_signature(sname, sargs)
                if _is_tool_error(st["response"], sname, sargs, has_prior_edit=bool(edited_files_seen)):
                    failed_sigs_seen.add(sig)
                else:
                    if sname in ("edit_file", "write_file"):
                        efp = str(sargs.get("filepath") or "").removeprefix("/workspace/").removeprefix("./")
                        if efp:
                            edited_files_seen.add(efp)
                    elif sname == "run_command" and "git diff" in str(sargs.get("command") or ""):
                        ran_git_diff_since_compact = True

            # Decide whether to emit a BCO-local step
            target_bco_label: int | None = None
            reason_tag = ""
            if not resolved and fault_kind is not None:
                # HARD GUARD: NEVER admit bare Done.<turn|> or tool-less turns into negative BCO!
                if not has_tool_call:
                    continue
                target_bco_label = -1
                reason_tag = fault_kind
            elif (
                resolved
                and include_positive_steps
                and fault_kind is None
                and has_tool_call
                and any(is_repo_edit_call(st["name"], st["arguments"]) for st in steps)
            ):
                target_bco_label = 1
                reason_tag = "clean_edit_step"

            if target_bco_label is None:
                continue

            # Build exact single-step example starting from served_prompt
            msg_idx = rec["message_index"]
            served_prompt = render_vllm_v0_19_1_prompt(
                msgs[:msg_idx],
                tools=t_decls,
                enable_thinking=True,
                add_generation_prompt=True,
            )
            from q4_swe_lab.data.trajectory_formatter import TextSpan

            chunks: list[str] = [served_prompt]
            spans: list[TextSpan] = [
                TextSpan(0, len(served_prompt), "served_prompt", True, 0.0, cur_turn, REGION_MASKED)
            ]
            cursor = len(served_prompt)
            thought_open_char_range: tuple[int, int] | None = None

            def emit_bco(seg: str, kind: str, weight: float) -> None:
                nonlocal cursor
                if not seg:
                    return
                spans.append(
                    TextSpan(
                        cursor,
                        cursor + len(seg),
                        kind,
                        False,
                        weight,
                        cur_turn,
                        REGION_STRUCT if "thought_" in kind else 3,
                    )
                )
                chunks.append(seg)
                cursor += len(seg)

            if reasoning:
                t_open_start = cursor
                # For bco_label == -1, opening `<|channel>thought\n` MUST have loss_weight = 0.0!
                open_w = 0.0 if target_bco_label == -1 else 1.0
                emit_bco("<|channel>thought\n", "thought_open", open_w)
                thought_open_char_range = (t_open_start, cursor)
                emit_bco(reasoning, "thought_body", w_thought)
                emit_bco("\n<channel|>", "thought_close", 1.0)

            if visible:
                emit_bco(visible, "breadcrumb", 1.0)

            for tc in tcs:
                fn = tc.get("function") or {}
                try:
                    tc_str = format_tool_call(str(fn.get("name") or "unknown"), fn.get("arguments"))
                except Exception:
                    tc_str = f"<|tool_call>call:{fn.get('name', 'unknown')}{{}}<tool_call|>"
                emit_bco(tc_str, "tool_call", 1.0)

            full_text = "".join(chunks)
            input_ids, offsets = tok.encode_with_offsets(full_text)
            _, labels, loss_weights, _ = _map_spans_to_tokens(tok, full_text, spans)

            # Enforce strict zero loss_weight on every token overlapping `<|channel>thought\n` when bco_label == -1
            if target_bco_label == -1 and thought_open_char_range is not None:
                to_s, to_e = thought_open_char_range
                for tok_i, (cs, ce) in enumerate(offsets):
                    if cs < to_e and ce > to_s:
                        loss_weights[tok_i] = 0.0

            # Hard guard for bco_label == -1: must contain `<|tool_call>` in active tokens!
            active_ids = [tid for tid, lbl in zip(input_ids, labels) if lbl != -100]
            if target_bco_label == -1:
                if SPECIAL_TOKEN_IDS["<|tool_call>"] not in active_ids:
                    continue

            active_w_sum = sum(
                w for lbl, w in zip(labels, loss_weights) if lbl != -100 and w > 0.0
            )
            if active_w_sum < min_active_weight:
                continue

            bco_records.append(
                {
                    "record_type": "bco_local",
                    "sample_id": f"{iid}__bco_t{cur_turn}_{'pos' if target_bco_label == 1 else 'neg'}",
                    "instance_id": iid,
                    "bco_label": int(target_bco_label),
                    "sample_weight": 1.0,
                    "fault_kind": reason_tag,
                    "active_weight_sum": round(float(active_w_sum), 4),
                    "input_ids": input_ids,
                    "labels": labels,
                    "loss_weights": [round(float(w), 6) for w in loss_weights],
                }
            )

    return bco_records
