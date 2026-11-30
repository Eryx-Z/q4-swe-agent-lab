#!/usr/bin/env python3
"""v4 On-Policy Stage 1 & Stage 2 Dataset Pipeline (`build_v4_datasets.py`).

Integrates all 5 v4 data improvements while preserving 100% trainer contract compatibility
with `q4_swe_lab.training.stage1_asft` and `q4_swe_lab.training.stage2_mpo`:

  1. Strict Wire & Provenance Alignment:
     - `100%` verbatim `i1_opt` (`5,752 B` `prompts/system.md`, 5 tools `-write_file`).
     - `0%` `SWE-Lego` / off-policy replays, `0%` synthetic/PATA thought rewriting,
       `0%` `efficiency_compact` length-penalizing pairs.
     - Byte-exact `vLLM v0.19.1` Gemma 4 tokenization (`Gemma4TokenizerWrapper`,
       `vllm_v0_19_1_gemma4.jinja`), hard `assert_example_active_prefix_equivalence` on
       EVERY Stage 1 & Stage 2 record, `<|channel>thought\\n` unmasked after
       `<tool_response|>`, `max_seq_len <= 24576`.
  2. Dual-Channel Stage 1 Ingestion (`blind_passk` + `scout_guided_bootstrap`):
     - `source_channel`: `"v4_onpolicy_blind"` vs `"v4_scout_bootstrap"`.
     - For `scout_guided_bootstrap` records with `mask_turn_0=True`: strictly masks assistant
       Turn 0 (`labels=-100`, `loss_weights=0.0`, `region_ids=0`) while preserving prefix
       equivalence starting from Turn 1, AND enforces zero `{hints?}` + `detect_clairvoyance_leakage`
       clean!
  3. Strict Easy-Cap & Hardness Budgeting + Critical-Turn Action Weighting (`1.5x`):
     - Default production caps (`max_rft_per_easy_task=1`, `max_trivial_per_repo=1`,
       easy gradient share capped `<= 10%` via weight scaling when hard/medium supply exists).
     - Critical-turn action multiplier (default `1.5x`) applied inside `loss_weights` on
       high-leverage `REGION_ACTION` (`region_id == 3`) turns: source edits (`edit_file` /
       `python3 - <<'PY'`), coupled-file `git grep` after an edit, and post-test-failure
       repair turns — vs `1.0x` on routine `read_file` turns — while keeping `region_ids`
       strictly in `{0, 1, 2, 3}`.
  4. Integrated Counterfactual Terse-Prompt Augmentation (`augment_terse_prompts.py`):
     - On `~20%` of eligible clean trajectories (strictly excluding any trajectory that
       references prompt-stripped `.py` paths or code symbols before observing them via
       tools — hard-verified by `validate_terse_prompt_no_leakage` + `detect_clairvoyance_leakage`
       + stripped-symbol causality check), emits a counterfactual terse-prompt copy
       (`50..120` chars + `50%` offline GitHub Issue URL) re-rendered with `i1_opt` and
       verified with `assert_example_active_prefix_equivalence`.
     - Preserves ADK causal pre/post compaction slicing (`__s0` / `__s1`) when
       `summary_model` or `summary_31b` is present and prompt > `14,336` tokens.
  5. Mode C Shared-Prefix Forked Pairs + Natural Same-Task Pairs + CPU Trainer Contract Audit:
     - Ingests `v4_forked_pairs_raw.jsonl.gz` (`post_first_edit`, `pre_edit`, `post_test_fail`,
       `anti_stall`, `post_compaction`) AND natural same-task `(PASS, FAIL)` pairs.
     - Stratified to v4 target quotas (`60% B4` prioritizing `incomplete_multifile_conversion`
       + `right_file_wrong_logic` + `post_test_fail_recovery`, `20% B2_B3+anti_stall+post_compaction`,
       `20% B1`), strictly prioritizing `forked_step` over `full_trajectory` pairs.
     - Enforces ALL `train_stage2_mpo.py` invariants (`chosen[:k] == rejected[:k]`,
       `labels[:k] == -100`, `fa_c == fa_r`, `chosen[:fa_c] == rejected[:fa_r]`, `W >= 24`,
       `bco_local (-1)` `<|tool_call>` present + opening `<|channel>thought\\n` masked).
     - Strict cross-stage repo-disjoint train/val split (`0` repo & `0` `instance_id` overlap)
       and CPU-only real trainer loader validation (`validate_trainer_contracts`).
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
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
LORA_DATA_DIR = Path(__file__).resolve().parent
V3_DIR = LORA_DATA_DIR
V4_DIR = LORA_DATA_DIR
LORA_COLAB_REMOTE_DIR = REPO_ROOT / "src" / "q4_swe_lab" / "training"
DEFAULT_TRAINER_VENV_PYTHON = Path(sys.executable)

for _p in (str(LORA_DATA_DIR), str(V3_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from q4_swe_lab.data.terse_augmenter import (  # noqa: E402
    DEFAULT_ISSUE_URL_RATIO,
    MAX_TERSE_CHARS,
    MIN_TERSE_CHARS,
    rewrite_to_terse_prompt,
    validate_terse_prompt_no_leakage,
)
from q4_swe_lab.data.onpolicy_core import (  # noqa: E402
    I1_OPT_SYSTEM_MD_BYTES,
    I1_OPT_SYSTEM_MD_PATH,
    PAIR_BUCKET_B1,
    PAIR_BUCKET_B2_B3,
    PAIR_BUCKET_B4,
    _BARE_FULL_SUITE_PYTEST_RE,
    _PORCELAIN_V1_STATUS_RE,
    _PYTHON_PACKAGE_VERIFY_CMD_RE,
    _TARGETED_REPO_TEST_CMD_RE,
    _WORKSPACE_SCRATCH_WRITE_RE,
    _ObservedFileBuffer,
    _compute_int_percentiles,
    _dedup_fingerprint,
    _extract_atomic_py_written_paths,
    _extract_step_thought_token_lengths,
    _extract_untracked_info,
    _norm_ws_relpath,
    _write_gzip_copy_atomic,
    _write_jsonl_atomic,
    allocate_exact_bucket_quotas,
    has_agent_write_file_contamination,
    is_synthetic_or_rewritten_trajectory,
    load_v3_system_template,
    render_v3_system_prompt,
    resolve_v3_agent_patch,
)
from q4_swe_lab.data.compaction_slicer import (  # noqa: E402
    DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    DEFAULT_EVENT_RETENTION_SIZE,
    build_compaction_slice,
    find_compaction_threshold_turn,
)
from q4_swe_lab.data.manifest_guard import (  # noqa: E402
    STRICT_BANNED_SUBSTRINGS,
    V3ZeroLeakageIndex,
    _GH_REF_RE,
    _ngram_sha256_16,
    extract_pr_or_issue_id,
    is_swe_lego_source,
)
from q4_swe_lab.data.five_tool_spec import (  # noqa: E402
    F2_AGENT_NAME,
    F2_ALLOWED_TOOL_SET,
    assert_rendered_5tool_clean,
    get_f2_5tool_declarations,
)
from q4_swe_lab.data.leakage_guard import (  # noqa: E402
    LeakageGuard,
    extract_ngrams,
    extract_patch_files,
    is_banned_repo,
    normalize_repo_name,
    tokenize_for_ngrams,
)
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
    normalize_tool_role_messages,
    render_vllm_v0_19_1_prompt,
    verify_prefix_equivalence,
)

# ──────────────────────────────────────────────────────────────────────────────
# v4 Constants & Target Quotas
# ──────────────────────────────────────────────────────────────────────────────

V4_PROMPT_BUNDLE = "i1_opt"
V4_MAX_SEQ_LEN = 24_576
V4_MAX_TOOL_CALLS = 35
V4_DEFAULT_CRITICAL_ACTION_MULT = 1.5
V4_DEFAULT_TERSE_AUG_RATIO = 0.20
V4_DEFAULT_TERSE_URL_RATIO = DEFAULT_ISSUE_URL_RATIO  # 0.50
V4_DEFAULT_MAX_EASY_GRAD_SHARE = 0.10
V4_MIN_PAIR_ACTIVE_WEIGHT = float(BCO_MIN_ACTIVE_WEIGHT)  # 24.0
V4_DEFAULT_MAX_TOTAL_BCO = 160
DEFAULT_HF_TOKEN_FILE = Path.home() / ".cache" / "huggingface" / "token"

SOURCE_CHANNEL_BLIND = "v4_onpolicy_blind"
SOURCE_CHANNEL_SCOUT = "v4_scout_bootstrap"

V4_TARGET_PAIR_QUOTAS: dict[str, float] = {
    PAIR_BUCKET_B4: 0.60,
    PAIR_BUCKET_B2_B3: 0.20,
    PAIR_BUCKET_B1: 0.20,
}

V4_FORK_POINT_KINDS: frozenset[str] = frozenset(
    {
        "post_first_edit",
        "pre_edit",
        "post_test_fail",
        "anti_stall",
        "post_compaction",
    }
)

# Subbucket priority order inside B4 (60%) and B2_B3+anti_stall+post_compaction (20%)
_B4_SUBBUCKET_PRIORITY: dict[str, int] = {
    "incomplete_multifile_conversion": 0,
    "right_file_wrong_logic": 1,
    "post_test_fail_recovery": 2,
}
_B2_B3_SUBBUCKET_PRIORITY: dict[str, int] = {
    "post_compaction_continuation": 0,
    "anti_stall_empty_patch": 1,
    "B2_B3_editguard_antihang": 2,
}

_COUPLED_GREP_CMD_RE = re.compile(
    r"(?:^|&&|;|\|\|)\s*(?:cd\s+\S+\s*&&\s*)?(?:git\s+grep\b|rg\b|grep\s+-[A-Za-z]*[rn])",
    re.IGNORECASE,
)
_R1_GIT_HISTORY_CMD_RE = re.compile(
    r"\bgit\b(?:\s+(?:-[Cc]\s+\S+|--[A-Za-z0-9-]+(?:=\S+)?|-[A-Za-z]+))*\s+"
    r"(?:log|show|rev-list|branch|tag|reflog)\b",
    re.IGNORECASE,
)
_PYTHON_HEREDOC_EDIT_RE = re.compile(
    r"\bpython3?\b[^\n]*<<\s*['\"]?[A-Za-z0-9_]+['\"]?",
    re.IGNORECASE,
)
_BACKTICK_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*(?:\(\))?)`")
_DEF_CLASS_SYMBOL_RE = re.compile(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b")
_GENERIC_CODE_STOPWORDS: frozenset[str] = frozenset(
    {
        "none",
        "true",
        "false",
        "self",
        "cls",
        "args",
        "kwargs",
        "init",
        "main",
        "test",
        "tests",
        "error",
        "value",
        "type",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "tuple",
        "set",
        "bytes",
        "object",
        "return",
        "raise",
        "import",
        "from",
        "class",
        "async",
        "await",
        "yield",
        "lambda",
        "print",
        "open",
        "path",
        "file",
        "files",
        "line",
        "lines",
        "code",
        "data",
        "item",
        "items",
        "name",
        "names",
        "default",
        "config",
        "option",
        "options",
        "result",
        "output",
        "input",
        "param",
        "params",
        "valueerror",
        "typeerror",
        "keyerror",
        "indexerror",
        "attributeerror",
        "runtimeerror",
        "exception",
        "pytest",
        "unittest",
        "python",
        "python3",
        "git",
        "bash",
        "shell",
        "json",
        "yaml",
        "toml",
        "utf",
        "http",
        "https",
    }
)


# ──────────────────────────────────────────────────────────────────────────────
# Verbatim `i1_opt` Rendering & Message Canonicalization
# ──────────────────────────────────────────────────────────────────────────────


def load_v4_i1_opt_template() -> str:
    """Read-only load of exact 5,752 B `i1_opt` `prompts/system.md`."""
    return load_v3_system_template(V4_PROMPT_BUNDLE)


def render_v4_system_prompt(
    problem_description: str,
    hints: str | None = None,
    *,
    forbid_hints: bool = True,
    agent_name: str = F2_AGENT_NAME,
) -> str:
    """Render `i1_opt` system prompt identically to live ADK `Runner` + `LiteLlm`."""
    hints_clean = (hints or "").strip()
    if forbid_hints and hints_clean:
        raise ValueError("Non-empty hints are strictly forbidden in v4 training/evaluation records.")
    rendered = render_v3_system_prompt(
        problem_description,
        "" if forbid_hints else hints_clean,
        bundle_kind=V4_PROMPT_BUNDLE,
        agent_name=agent_name,
    )
    if "{hints?}" in rendered or "{problem_description}" in rendered:
        raise ValueError("Unexpanded placeholder ({hints?} or {problem_description}) in rendered system prompt!")
    return rendered


def check_system_prompt_hint_clean(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem_statement: str,
    hints_text: str = "",
) -> tuple[bool, str]:
    """Verify zero `{hints?}` placeholders and zero injected scout hints in `messages[0]`."""
    if (hints_text or "").strip():
        return False, "non_empty_hints_text_field"
    if not messages:
        return True, ""
    first = messages[0]
    if str(first.get("role") or "") not in ("system", "developer"):
        return True, ""
    sys_content = str(first.get("content") or "")
    if "{hints?}" in sys_content:
        return False, "unexpanded_hints_placeholder_in_system_prompt"
    if "{problem_description}" in sys_content:
        return False, "unexpanded_problem_description_placeholder"
    expected_zero_hint = render_v4_system_prompt(problem_statement, "", forbid_hints=True)
    # Check whether trailing hint text was appended after problem_statement in raw system prompt
    marker = "## The task statement, verbatim\n"
    if marker in sys_content and marker in expected_zero_hint:
        raw_tail = sys_content.split(marker, 1)[1].strip()
        exp_tail = expected_zero_hint.split(marker, 1)[1].strip()
        # Strip identity footer if present on either side to compare task statement + hints cleanly
        ident_re = re.compile(r'\n+You are an agent\. Your internal name is "[^"]+"\.\s*$')
        raw_body = ident_re.sub("", raw_tail).strip()
        exp_body = ident_re.sub("", exp_tail).strip()
        if raw_body != exp_body and len(raw_body) > len(exp_body) + 4:
            return False, "residual_hint_text_after_problem_statement_in_system_prompt"
    return True, ""


def canonicalize_v4_messages_verbatim(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem_statement: str,
    hints_text: str = "",
    forbid_hints: bool = True,
    orig_problem_statement_to_replace: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize tool roles & canonicalize `messages[0]` to exact `i1_opt` (`5,752 B`) while
    keeping EVERY assistant `reasoning` block 100% character-for-character verbatim (`0%` thought rewriting).
    When `orig_problem_statement_to_replace` is provided (counterfactual terse-prompt augmentation),
    also replaces any verbatim copy of `orig_problem_statement_to_replace` inside the initial `user` message.
    """
    if forbid_hints and (hints_text or "").strip():
        raise ValueError("Non-empty hints_text forbidden in v4 canonicalization.")
    norm = normalize_tool_role_messages([copy.deepcopy(dict(m)) for m in messages])
    sys_rendered = render_v4_system_prompt(problem_statement, "", forbid_hints=forbid_hints)
    out: list[dict[str, Any]] = []
    replaced_sys = False
    replaced_user_ps = False
    for m in norm:
        role = m.get("role")
        if role in ("system", "developer") and not replaced_sys:
            out.append({"role": "system", "content": sys_rendered})
            replaced_sys = True
            continue
        if role == "user" and not replaced_user_ps and orig_problem_statement_to_replace:
            uc = m.get("content")
            if isinstance(uc, str) and orig_problem_statement_to_replace in uc:
                m = dict(m)
                m["content"] = uc.replace(orig_problem_statement_to_replace, problem_statement)
                replaced_user_ps = True
            out.append(m)
            continue
        if role == "assistant":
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
                            fn["arguments"] = json.loads(raw_args) if raw_args.strip() else {}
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
# Critical-Turn Action Weighting (`1.5x` default on high-leverage action turns)
# ──────────────────────────────────────────────────────────────────────────────


def _is_source_edit_step(step: Mapping[str, Any]) -> bool:
    sname = str(step.get("name") or "")
    sargs = step.get("arguments") if isinstance(step.get("arguments"), Mapping) else {}
    sinfo = step.get("info") if isinstance(step.get("info"), Mapping) else {}
    if sname == "edit_file":
        return sinfo.get("status") == "ok"
    if sname == "run_command":
        cmd = str(sargs.get("command") or "")
        is_py_edit = is_repo_edit_call(sname, dict(sargs)) or (
            bool(_PYTHON_HEREDOC_EDIT_RE.search(cmd))
            and (
                bool(_extract_atomic_py_written_paths(cmd))
                or ".write_text(" in cmd
                or "open(" in cmd
            )
            and "/tmp/" not in cmd
        )
        if is_py_edit and sinfo.get("status") == "ok" and sinfo.get("exit_code") in (None, 0):
            return True
    return False


def _is_coupled_grep_step(step: Mapping[str, Any]) -> bool:
    if str(step.get("name") or "") != "run_command":
        return False
    sargs = step.get("arguments") if isinstance(step.get("arguments"), Mapping) else {}
    cmd = str(sargs.get("command") or "").strip()
    if not cmd:
        return False
    return bool(_COUPLED_GREP_CMD_RE.search(cmd)) or "git grep" in cmd


def _is_failed_test_step(step: Mapping[str, Any]) -> bool:
    if str(step.get("name") or "") != "run_command":
        return False
    sargs = step.get("arguments") if isinstance(step.get("arguments"), Mapping) else {}
    sinfo = step.get("info") if isinstance(step.get("info"), Mapping) else {}
    cmd = str(sargs.get("command") or "").strip()
    if not (
        _TARGETED_REPO_TEST_CMD_RE.search(cmd)
        or _PYTHON_PACKAGE_VERIFY_CMD_RE.search(cmd)
        or "py_compile" in cmd
    ):
        return False
    py_rc = sinfo.get("pytest_exit")
    ex_rc = sinfo.get("exit_code")
    if py_rc is not None and int(py_rc) != 0:
        return True
    if ex_rc is not None and int(ex_rc) != 0:
        return True
    return sinfo.get("status") == "error"


def identify_v4_critical_turns(
    messages: Sequence[Mapping[str, Any]],
    *,
    has_prior_edit_before_slice: bool = False,
) -> dict[int, str]:
    """Identify high-leverage action assistant turn indices for `1.5x` critical-turn action weighting:
      1. Source edits (`edit_file` or `python3 - <<'PY'` repo edits that succeed)
      2. Coupled-file `git grep` executed AFTER a source edit
      3. Post-test-failure repair turns (the turn immediately following a failed test/verify run)
    Routine `read_file` turns remain at `1.0x`.
    """
    turn_recs = extract_assistant_turn_records(list(messages))
    critical: dict[int, str] = {}
    seen_successful_edit = bool(has_prior_edit_before_slice)
    prev_turn_had_test_fail = False

    for t_idx, rec in enumerate(turn_recs):
        steps = rec["steps"]
        has_tool_calls = bool(rec["message"].get("tool_calls"))
        is_src_edit = any(_is_source_edit_step(st) for st in steps)
        is_post_edit_grep = seen_successful_edit and any(_is_coupled_grep_step(st) for st in steps)

        if prev_turn_had_test_fail and has_tool_calls:
            if is_src_edit:
                critical[t_idx] = "post_test_fail_repair_edit"
            else:
                critical[t_idx] = "post_test_fail_repair"
        elif is_src_edit:
            critical[t_idx] = "source_edit"
        elif is_post_edit_grep:
            critical[t_idx] = "post_edit_coupled_grep"

        # Update causal state for subsequent turns
        if is_src_edit:
            seen_successful_edit = True
        prev_turn_had_test_fail = any(_is_failed_test_step(st) for st in steps)

    return critical


def apply_v4_stage1_loss_weights(
    fmt: FormattedExample,
    *,
    tokenizer: Gemma4TokenizerWrapper,
    critical_turns: Mapping[int, str],
    w_struct: float = 1.0,
    w_thought: float = 1.0,
    w_action: float = 1.0,
    critical_action_multiplier: float = V4_DEFAULT_CRITICAL_ACTION_MULT,
) -> tuple[list[float], dict[str, Any]]:
    """Compute Stage 1 per-token `loss_weights` preserving `region_ids` (`0/1/2/3`) intact while
    applying `critical_action_multiplier` (default `1.5x`) on active `REGION_ACTION` tokens of
    critical turns vs `1.0x` on routine `read_file` / non-critical turns.
    """
    rmap = {
        REGION_MASKED: 0.0,
        REGION_STRUCT: float(w_struct),
        REGION_THOUGHT_BODY: float(w_thought),
        REGION_ACTION: float(w_action),
    }

    # Pre-collect character intervals of active ACTION spans belonging to critical turns
    crit_set = set(int(k) for k in critical_turns.keys())
    crit_action_intervals: list[tuple[int, int]] = [
        (sp.start, sp.end)
        for sp in fmt.spans
        if (not sp.masked) and sp.region_id == REGION_ACTION and sp.turn_index in crit_set
    ]

    _, offsets = tokenizer.encode_with_offsets(fmt.text)
    if len(offsets) != len(fmt.input_ids):
        raise AssertionError(
            f"Offset length mismatch: {len(offsets)} != input_ids={len(fmt.input_ids)}"
        )

    loss_weights: list[float] = []
    crit_action_toks = 0
    routine_action_toks = 0
    interval_idx = 0
    n_int = len(crit_action_intervals)

    for lbl, reg, (c_start, c_end) in zip(fmt.labels, fmt.region_ids, offsets):
        if int(lbl) == -100 or int(reg) == REGION_MASKED:
            loss_weights.append(0.0)
            continue

        base_w = rmap.get(int(reg), 1.0)
        if int(reg) == REGION_ACTION:
            while interval_idx < n_int and crit_action_intervals[interval_idx][1] <= c_start:
                interval_idx += 1
            is_crit_tok = False
            k = interval_idx
            while k < n_int and crit_action_intervals[k][0] < max(c_end, c_start + 1):
                if crit_action_intervals[k][1] > c_start:
                    is_crit_tok = True
                    break
                k += 1
            if is_crit_tok and critical_action_multiplier != 1.0:
                loss_weights.append(round(base_w * float(critical_action_multiplier), 6))
                crit_action_toks += 1
            else:
                loss_weights.append(round(base_w, 6))
                if is_crit_tok:
                    crit_action_toks += 1
                else:
                    routine_action_toks += 1
        else:
            loss_weights.append(round(base_w, 6))

    stats = {
        "critical_turn_indices": sorted(crit_set),
        "critical_turn_reasons": {str(k): v for k, v in sorted(critical_turns.items())},
        "critical_action_token_count": crit_action_toks,
        "routine_action_token_count": routine_action_toks,
        "critical_turn_action_multiplier": float(critical_action_multiplier),
        "max_loss_weight": max(loss_weights) if loss_weights else 0.0,
    }
    return loss_weights, stats


def verify_thought_open_unmasked_after_tool_response(
    input_ids: Sequence[int],
    labels: Sequence[int],
    loss_weights: Sequence[float],
    region_ids: Sequence[int] | None,
    tokenizer: Gemma4TokenizerWrapper,
) -> tuple[bool, int, int]:
    """Verify `<|channel>thought\\n` immediately following `<tool_response|>` is unmasked
    (`labels != -100`, `loss_weights > 0.0`, `region_ids == REGION_STRUCT`) on active turns.

    Returns `(ok, active_checked_count, violation_count)`.
    Note: masked error turns (where the entire assistant turn following `<tool_response|>` is
    step-masked to `-100`) are legitimately skipped; any active turn where body tokens after
    `<|channel>thought\\n` are active MUST also have `<|channel>thought\\n` unmasked!
    """
    tr_close_id = SPECIAL_TOKEN_IDS["<tool_response|>"]
    th_open_ids = tokenizer.encode("<|channel>thought\n")
    k_th = len(th_open_ids)
    n = len(input_ids)
    checked = 0
    violations = 0

    for i in range(n - k_th - 1):
        if input_ids[i] != tr_close_id:
            continue
        if list(input_ids[i + 1 : i + 1 + k_th]) != th_open_ids:
            continue
        # Check if the assistant turn starting here is active (i.e. has any active token within next 16 tokens)
        turn_is_active = any(
            labels[j] != -100 and loss_weights[j] > 0.0
            for j in range(i + 1 + k_th, min(n, i + 1 + k_th + 16))
        )
        if not turn_is_active:
            continue
        checked += 1
        span_ok = all(
            labels[j] != -100
            and loss_weights[j] > 0.0
            and (region_ids is None or region_ids[j] == REGION_STRUCT)
            for j in range(i + 1, i + 1 + k_th)
        )
        if not span_ok:
            violations += 1
    return (violations == 0), checked, violations


# ──────────────────────────────────────────────────────────────────────────────
# Enhanced File Buffer (supports raw & line-numbered `read_file` + shell reads)
# ──────────────────────────────────────────────────────────────────────────────


class _V4ObservedFileBuffer(_ObservedFileBuffer):
    """Extends `_ObservedFileBuffer` to also index line-number-stripped `read_file` outputs."""

    def record_read(self, content: str, start_line: int | None, end_line: int | None) -> None:
        super().record_read(content, start_line, end_line)
        norm_c = content.replace("\r\n", "\n")
        stripped_lines: list[str] = []
        changed = False
        for ln in norm_c.split("\n"):
            m_ln = re.match(r"^\s*\d+(?:\s*\|\s?|:|\t)(.*)$", ln)
            if m_ln:
                stripped_lines.append(m_ln.group(1))
                changed = True
            else:
                stripped_lines.append(ln)
        if changed:
            self.snippets.append("\n".join(stripped_lines))


# ──────────────────────────────────────────────────────────────────────────────
# v4 On-Policy Quality Gate (Blind + Scout-Guided Bootstrap)
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class V4QualityReport:
    passed: bool
    failed_gates: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def detect_source_channel(traj: Mapping[str, Any], default_channel: str = SOURCE_CHANNEL_BLIND) -> str:
    """Resolve `v4_onpolicy_blind` vs `v4_scout_bootstrap` from rollout metadata."""
    for k in ("source_channel", "channel", "mode", "rollout_mode"):
        val = str(traj.get(k) or "").strip().lower()
        if "scout" in val:
            return SOURCE_CHANNEL_SCOUT
    if bool(traj.get("is_scout_bootstrap")) or bool(traj.get("mask_turn_0")):
        return SOURCE_CHANNEL_SCOUT
    return default_channel


def get_compaction_summary(traj: Mapping[str, Any]) -> str:
    """Return real model ADK compaction summary from `summary_model` or `summary_31b`."""
    for key in ("summary_model", "summary_31b", "compaction_summary"):
        val = str(traj.get(key) or "").strip()
        if val:
            return val
    return ""


def _flatten_json_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        if obj:
            out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _flatten_json_strings(v, out)
    elif isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        for item in obj:
            _flatten_json_strings(item, out)


def _expand_ls_recursive_paths(text: str) -> str:
    """Expand `ls -R` directory sections (e.g. `./tests:\\nsix_test.py`) into `tests/six_test.py`
    so path clairvoyance checks recognize `.py` files genuinely observed via `ls -R`.
    """
    extra: list[str] = []
    cur_dir = ""
    for raw_ln in (text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            cur_dir = ""
            continue
        if ln.endswith(":") and not ln.startswith("File "):
            d = ln[:-1].strip().removeprefix("/workspace/").removeprefix("./").strip("/")
            cur_dir = "" if d in ("", ".") else d
            continue
        if cur_dir and ln.endswith(".py") and "/" not in ln and " " not in ln:
            extra.append(f"{cur_dir}/{ln}")
    if not extra:
        return text
    return f"{text}\n" + "\n".join(extra)


def _unpack_tool_message_text(raw_content: Any) -> str:
    """Unpack JSON-serialized tool response strings so real newlines inside `stdout`/`content`
    and `ls -R` directory listings are visible to path/symbol extractors.
    """
    if isinstance(raw_content, str):
        s = raw_content.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                parsed = json.loads(s)
                parts: list[str] = []
                _flatten_json_strings(parsed, parts)
                if parts:
                    joined = "\n".join(parts)
                    return _expand_ls_recursive_paths(joined) + "\n" + raw_content
            except Exception:
                pass
        return _expand_ls_recursive_paths(raw_content)
    parts = []
    _flatten_json_strings(raw_content, parts)
    return _expand_ls_recursive_paths("\n".join(parts))


_SELF_CREATED_SCRATCH_PY_RE = re.compile(
    r"(?:cat\s+<<\s*['\"]?[A-Za-z0-9_]+['\"]?\s*>\s*|cat\s+>\s*|tee\s+|>\s*)"
    r"((?:repro|reproduce|debug|scratch|tmp|temp|check|verify)[A-Za-z0-9_]*\.py)\b",
    re.IGNORECASE,
)


def detect_v4_clairvoyance_leakage(
    problem_statement: str,
    messages: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Invoke `quality_filter.detect_clairvoyance_leakage` with JSON-unpacked `role == 'tool'`
    observations (incl. `ls -R` directory expansion) and distinguish self-created slashless
    scratch repro scripts (e.g. `cat <<EOF > reproduce_issue.py`) from real hidden repo files.
    """
    norm_msgs = normalize_tool_role_messages(list(messages))
    self_created_scratch: set[str] = set()
    unpacked_msgs: list[dict[str, Any]] = []
    for m in norm_msgs:
        mc = dict(m)
        if mc.get("role") == "tool":
            mc["content"] = _unpack_tool_message_text(mc.get("content"))
        elif mc.get("role") == "assistant":
            for tc in mc.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, Mapping) else None
                if isinstance(fn, Mapping) and str(fn.get("name") or "") == "run_command":
                    raw_args = fn.get("arguments")
                    cmd = ""
                    if isinstance(raw_args, Mapping):
                        cmd = str(raw_args.get("command") or "")
                    elif isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                            if isinstance(parsed, Mapping):
                                cmd = str(parsed.get("command") or "")
                        except Exception:
                            cmd = raw_args
                    for m_sc in _SELF_CREATED_SCRATCH_PY_RE.finditer(cmd):
                        cand_sc = m_sc.group(1).strip()
                        if "/" not in cand_sc:
                            self_created_scratch.add(cand_sc)
        unpacked_msgs.append(mc)

    raw_issues = detect_clairvoyance_leakage(problem_statement, unpacked_msgs)
    if not self_created_scratch:
        return raw_issues
    filtered: list[str] = []
    for iss in raw_issues:
        tail = iss.rsplit(":", 1)[-1].strip()
        if tail in self_created_scratch and "/" not in tail:
            continue
        filtered.append(iss)
    return filtered


def evaluate_v4_onpolicy_trajectory(
    trajectory: Mapping[str, Any],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    source_channel: str | None = None,
    max_seq_len: int = V4_MAX_SEQ_LEN,
    check_path_clairvoyance: bool = True,
    require_repo_pytest_gate: bool = True,
    strict_old_string_check: bool = True,
    strict_closing_done: bool = True,
) -> V4QualityReport:
    """Run all v4 On-Policy Quality Gates (100% `i1_opt`, 0% SWE-Lego, 0% synthetic thought,
    strict scout-bootstrap zero-hint + `mask_turn_0` + clairvoyance checks).
    """
    failed_gates: list[str] = []
    reasons: list[str] = []
    eff_channel = source_channel or detect_source_channel(trajectory)
    is_scout = eff_channel == SOURCE_CHANNEL_SCOUT
    mask_turn_0 = bool(trajectory.get("mask_turn_0"))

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

    # ── Gate V2: Zero Protected & Zero Scratch Touches ──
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

    ps = str(trajectory.get("problem_statement") or "")
    hints_text = str(trajectory.get("hints_text") or "")
    hint_ok, hint_why = check_system_prompt_hint_clean(
        raw_msgs, problem_statement=ps, hints_text=hints_text
    )
    if not hint_ok:
        _fail("gate_v0_hint_leakage", hint_why)

    try:
        msgs = canonicalize_v4_messages_verbatim(
            raw_msgs,
            problem_statement=ps,
            hints_text="",
            forbid_hints=True,
        )
    except Exception as exc:
        _fail("gate_v6_schema", f"canonicalize_failed:{exc}")
        return V4QualityReport(False, failed_gates, reasons, {})

    turn_recs = extract_assistant_turn_records(msgs)
    if not turn_recs:
        _fail("gate_v5_closing", "no_assistant_turns")
        return V4QualityReport(False, failed_gates, reasons, {})

    if mask_turn_0 and len(turn_recs) < 2:
        _fail("gate_v6_schema", "mask_turn_0_leaves_zero_active_turns")

    observed_files: dict[str, _V4ObservedFileBuffer] = defaultdict(_V4ObservedFileBuffer)
    observed_shell_buf = _V4ObservedFileBuffer()
    unrecovered_edit_files: set[str] = set()
    edited_source_files: set[str] = set()
    step_seq = 0
    last_edit_step = -1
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
            if t_idx == 0 and not mask_turn_0:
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
                        sresp.get("start_line")
                        if sresp.get("start_line") is not None
                        else sargs.get("start_line"),
                        sresp.get("end_line")
                        if sresp.get("end_line") is not None
                        else sargs.get("end_line"),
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
                    unrecovered_edit_files.add(efp)
                else:
                    if strict_old_string_check and not observed_files[efp].contains_old_string(
                        old_s, extra_snippets=observed_shell_buf.snippets
                    ):
                        _fail(
                            "gate_v3_edit_fidelity",
                            f"clairvoyant_old_string_not_in_prior_read_file:{efp}@turn_{t_idx}",
                        )
                    observed_files[efp].record_successful_edit(old_s, new_s)
                    unrecovered_edit_files.discard(efp)
                    edited_source_files.add(efp)
                    last_edit_step = step_seq
            elif sname == "run_command":
                cmd = str(sargs.get("command") or "").strip()
                if sinfo["stdout"]:
                    observed_shell_buf.record_shell_snippet(sinfo["stdout"])
                if "git grep" in cmd or "grep " in cmd or "rg " in cmd:
                    ran_git_grep = True
                if _BARE_FULL_SUITE_PYTEST_RE.search(cmd):
                    _fail("gate_v4_repo_pytest", f"bare_full_suite_pytest_forbidden@turn_{t_idx}")
                if _R1_GIT_HISTORY_CMD_RE.search(cmd):
                    _fail("gate_v2_hygiene", f"r1_git_history_cmd_forbidden@turn_{t_idx}")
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
                        last_edit_step = step_seq

                if (
                    is_repo_edit_call(sname, dict(sargs))
                    and not written_py
                    and sinfo["exit_code"] in (None, 0)
                ):
                    for pf_rec in py_patch_files:
                        unrecovered_edit_files.discard(pf_rec)
                    last_edit_step = step_seq

                if "git status" in cmd and sinfo["status"] == "ok":
                    for ln in sinfo["stdout"].splitlines():
                        m_porc = _PORCELAIN_V1_STATUS_RE.match(ln)
                        if m_porc and m_porc.group(1) != "  ":
                            cand_p = m_porc.group(3) or m_porc.group(2) or ""
                            tok_p = _norm_ws_relpath(cand_p)
                            if is_protected_path(tok_p):
                                _fail("gate_v2_hygiene", f"git_status_protected_modified:{tok_p}")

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

    if empty_thought_turns > max(1, int(len(turn_recs) * 0.25)):
        _fail("gate_v6_schema", f"excessive_empty_thought_turns:{empty_thought_turns}/{len(turn_recs)}")

    if bool(trajectory.get("resolved")) and not require_repo_pytest_gate:
        for pf_ok in py_patch_files:
            unrecovered_edit_files.discard(pf_ok)
    if unrecovered_edit_files:
        _fail("gate_v3_edit_fidelity", f"unrecovered_edit_file_errors:{sorted(unrecovered_edit_files)}")

    # Unconditional full clairvoyance check on scout bootstrap; explicit hint-word check always;
    # optional path clairvoyance on verified zero-hint blind rollouts (matching v3 `_VERIFIED_ONPOLICY_CHANNELS`)
    if is_scout or check_path_clairvoyance:
        clair_issues = detect_v4_clairvoyance_leakage(ps, msgs)
        if clair_issues:
            _fail("gate_v3_edit_fidelity", f"clairvoyance_leakage:{clair_issues[0]}")
    else:
        from q4_swe_lab.data.quality_filter import CLAIRVOYANCE_LEAK_RE

        for t_idx_c, rec_c in enumerate(turn_recs):
            comb_c = str(rec_c["message"].get("reasoning") or "") + "\n" + str(rec_c["message"].get("content") or "")
            if CLAIRVOYANCE_LEAK_RE.search(comb_c):
                _fail("gate_v3_edit_fidelity", f"explicit_hint_leak_word@turn_{t_idx_c}")
                break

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
        if strict_closing_done or not bool(trajectory.get("resolved")) or not final_vis:
            _fail("gate_v5_closing", f"final_visible_text={final_vis!r} not in ('Done', 'Done.')")

    if billable_calls > V4_MAX_TOOL_CALLS:
        _fail("gate_v6_schema", f"billable_calls={billable_calls}>{V4_MAX_TOOL_CALLS}")

    # Prefix equivalence & token budget verification
    tools_5t = get_f2_5tool_declarations()
    start_asst_turn = 1 if mask_turn_0 else 0
    full_fmt = format_trajectory(
        msgs,
        tools=tools_5t,
        tokenizer=tokenizer,
        w_thought=1.0,
        mask_until_assistant_turn=start_asst_turn,
        use_served_prompt_for_masked_prefix=(start_asst_turn > 0),
        apply_step_error_masking=True,
        patch=patch_str,
    )
    has_compaction_summary = bool(get_compaction_summary(trajectory))
    if full_fmt.num_tokens > max_seq_len and not has_compaction_summary:
        _fail("gate_v6_schema", f"seq_len={full_fmt.num_tokens}>max_seq_len={max_seq_len}")
    if full_fmt.num_active_tokens <= 0:
        _fail("gate_v6_schema", "zero_active_tokens_after_masking")

    peq = verify_prefix_equivalence(
        msgs,
        tools=tools_5t,
        tokenizer=tokenizer,
        start_assistant_turn=start_asst_turn,
        packed_example=full_fmt,
    )
    if not peq.ok:
        _fail("gate_v6_schema", f"prefix_equivalence_failed:{peq.mismatches[:1]}")

    th_ok, _, th_viol = verify_thought_open_unmasked_after_tool_response(
        full_fmt.input_ids,
        full_fmt.labels,
        full_fmt.loss_weights,
        full_fmt.region_ids,
        tokenizer,
    )
    if not th_ok:
        _fail("gate_v6_schema", f"thought_open_masked_after_tool_response:violations={th_viol}")

    crit_turns = identify_v4_critical_turns(msgs)
    metrics = {
        "source_channel": eff_channel,
        "mask_turn_0": mask_turn_0,
        "assistant_turns": len(turn_recs),
        "billable_tool_calls": billable_calls,
        "num_tokens": full_fmt.num_tokens,
        "num_patch_files": len(patch_files),
        "is_multifile_patch": len(patch_files) >= 2,
        "diff_changed_lines": diff_lines,
        "ran_git_grep": ran_git_grep,
        "has_passing_repo_pytest": has_post_edit_repo_pytest,
        "quality_weight_multiplier": quality_weight_mult,
        "critical_turns_count": len(crit_turns),
        "max_thought_tokens": max(thought_token_lengths) if thought_token_lengths else 0,
        "mean_thought_tokens": (
            round(sum(thought_token_lengths) / float(len(thought_token_lengths)), 2)
            if thought_token_lengths
            else 0.0
        ),
        "self_check_turns": self_check_turns,
    }
    return V4QualityReport(
        passed=(len(failed_gates) == 0),
        failed_gates=failed_gates,
        reasons=reasons,
        metrics=metrics,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Hardness Weighting & Stage 1 Record Serialization
# ──────────────────────────────────────────────────────────────────────────────


def compute_v4_task_weight(
    pass_count: int,
    total_attempts: int,
    *,
    source_channel: str = SOURCE_CHANNEL_BLIND,
    is_multifile: bool = False,
    true_coupled_multifile: bool = False,
) -> tuple[float, str]:
    """Compute Stage 1 RFT `(task_weight, hardness_tier)`:
      - `v4_scout_bootstrap`: `(2.0, "hard")` (0/K hard / coupled multi-file rescue)
      - `blind_passk`:
          * `0 < rate <= 0.50` (e.g. 1..3/6, 1..2/4, 1/3): `(2.0, "hard")`
          * `0.50 < rate < 1.0` (e.g. 4..5/6, 3/4, 2/3): `(1.0, "medium")`
          * `rate == 1.0` and `total_attempts >= 2` (e.g. 6/6, 4/4, 3/3): `(0.25, "easy")`
          * `total_attempts == 1` & `pass_count == 1`: `(1.0, "medium")` if multifile/coupled else `(0.25, "easy")`
    """
    if source_channel == SOURCE_CHANNEL_SCOUT:
        return 2.0, "hard"
    if pass_count <= 0 or total_attempts <= 0:
        return 0.0, "unsolved"
    if total_attempts == 1:
        if true_coupled_multifile or is_multifile:
            return 1.0, "medium"
        return 0.25, "easy"
    if pass_count >= total_attempts:
        return 0.25, "easy"
    rate = pass_count / float(total_attempts)
    if rate <= 0.50:
        return 2.0, "hard"
    if rate < 1.0:
        return 1.0, "medium"
    return 0.25, "easy"


def build_v4_stage1_records_for_trajectory(
    traj: Mapping[str, Any],
    *,
    sample_id_base: str,
    task_weight: float,
    hardness_tier: str,
    pass_count: int,
    total_attempts: int,
    source_channel: str,
    tokenizer: Gemma4TokenizerWrapper,
    problem_statement_override: str | None = None,
    mask_turn_0: bool = False,
    is_counterfactual_terse: bool = False,
    has_simulated_issue_url: bool = False,
    true_coupled_multifile: bool = False,
    max_seq_len: int = V4_MAX_SEQ_LEN,
    compaction_token_threshold: int = DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    w_struct: float = 1.0,
    w_thought: float = 1.0,
    w_action: float = 1.0,
    critical_action_multiplier: float = V4_DEFAULT_CRITICAL_ACTION_MULT,
) -> list[dict[str, Any]]:
    """Serialize a verified v4 `PASS` rollout into 1 (uncompacted) or 2 (`__s0`/`__s1` ADK
    causal pre/post compaction) Stage 1 JSONL records with:
      - 100% verbatim `i1_opt` 5-tool rendering
      - `mask_turn_0` support for `scout_guided_bootstrap` (strictly masks Turn 0, prefix-equivalent from Turn 1)
      - Critical-turn `1.5x` action weighting in `loss_weights` while keeping `region_ids` in `{0, 1, 2, 3}`
      - Hard assertions on prefix equivalence, 5-tool cleanliness, and `<|channel>thought\\n` unmasking!
    """
    iid = str(traj["instance_id"])
    repo_norm, _ = normalize_repo_name(str(traj.get("repo") or ""))
    patch_str = resolve_v3_agent_patch(traj)
    tools_5t = get_f2_5tool_declarations()
    orig_ps_raw = str(traj.get("problem_statement") or "")
    ps_eff = (
        problem_statement_override
        if problem_statement_override is not None
        else orig_ps_raw
    )
    msgs = canonicalize_v4_messages_verbatim(
        traj.get("messages") or [],
        problem_statement=ps_eff,
        hints_text="",
        forbid_hints=True,
        orig_problem_statement_to_replace=(
            orig_ps_raw if (problem_statement_override is not None and orig_ps_raw) else None
        ),
    )

    turn_recs = extract_assistant_turn_records(msgs)
    th_lens = [len(tokenizer.encode(str(r["message"].get("reasoning") or ""))) for r in turn_recs]
    max_th_tok = max(th_lens) if th_lens else 0
    mean_th_tok = round(sum(th_lens) / float(len(th_lens)), 2) if th_lens else 0.0

    summary_model = get_compaction_summary(traj)
    split_turn = find_compaction_threshold_turn(
        msgs,
        tools=tools_5t,
        token_threshold=compaction_token_threshold,
        tokenizer=tokenizer,
    )
    start_turn_root = 1 if mask_turn_0 else 0

    # Track whether an edit happened before split_turn so post-compaction coupled grep is detected
    had_edit_before_split = False
    if split_turn is not None:
        for t_i in range(min(split_turn, len(turn_recs))):
            if any(_is_source_edit_step(st) for st in turn_recs[t_i]["steps"]):
                had_edit_before_split = True
                break

    pieces: list[tuple[str, FormattedExample, list[dict[str, Any]], int, bool, bool]] = []
    if split_turn is not None and summary_model and len(turn_recs) >= 4 and split_turn > start_turn_root:
        first_post_msg_idx = turn_recs[split_turn]["message_index"]
        pre_msgs = msgs[:first_post_msg_idx]
        fmt_pre = format_trajectory(
            pre_msgs,
            tools=tools_5t,
            tokenizer=tokenizer,
            w_thought=1.0,
            mask_until_assistant_turn=start_turn_root,
            use_served_prompt_for_masked_prefix=(start_turn_root > 0),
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
            summarizer_fn=lambda _h: summary_model,
            tokenizer=tokenizer,
            w_thought=1.0,
            patch=patch_str,
        )
        pieces.append((f"{sample_id_base}__s0", fmt_pre, pre_msgs, start_turn_root, False, False))
        pieces.append(
            (
                f"{sample_id_base}__s1",
                comp_slice.formatted,
                comp_slice.messages,
                comp_slice.retained_assistant_turns,
                had_edit_before_split,
                True,
            )
        )
    else:
        fmt_full = format_trajectory(
            msgs,
            tools=tools_5t,
            tokenizer=tokenizer,
            w_thought=1.0,
            mask_until_assistant_turn=start_turn_root,
            use_served_prompt_for_masked_prefix=(start_turn_root > 0),
            apply_step_error_masking=True,
            patch=patch_str,
        )
        pieces.append((sample_id_base, fmt_full, msgs, start_turn_root, False, False))

    out_records: list[dict[str, Any]] = []
    for sid, fmt_obj, piece_msgs, start_asst_turn, prior_edit_flag, is_post_comp in pieces:
        if fmt_obj.num_tokens > max_seq_len:
            raise ValueError(f"Stage 1 piece {sid} length {fmt_obj.num_tokens} > {max_seq_len}")

        assert_rendered_5tool_clean(fmt_obj.text)
        assert_example_active_prefix_equivalence(
            fmt_obj,
            piece_msgs,
            tools=tools_5t,
            tokenizer=tokenizer,
            start_assistant_turn=start_asst_turn,
        )

        # Extra strict Turn-0 mask check when `mask_turn_0=True` on root/pre slice
        if mask_turn_0 and start_asst_turn >= 1 and not is_post_comp:
            piece_turn_recs = extract_assistant_turn_records(piece_msgs)
            t1_msg_idx = piece_turn_recs[1]["message_index"]
            t1_served = render_vllm_v0_19_1_prompt(
                piece_msgs[:t1_msg_idx],
                tools=tools_5t,
                enable_thinking=True,
                add_generation_prompt=True,
            )
            t1_len = len(tokenizer.encode(t1_served))
            if any(lbl != -100 for lbl in fmt_obj.labels[:t1_len]) or any(
                w != 0.0 for w in fmt_obj.loss_weights[:t1_len]
            ) or any(r != REGION_MASKED for r in fmt_obj.region_ids[:t1_len]):
                raise AssertionError(
                    f"FATAL: scout mask_turn_0 violation in {sid}: Turn 0 tokens [: {t1_len}] not fully masked!"
                )

        crit_turns = identify_v4_critical_turns(
            piece_msgs, has_prior_edit_before_slice=prior_edit_flag
        )
        # Exclude masked prefix turns from reported critical_turns
        active_crit_turns = {k: v for k, v in crit_turns.items() if k >= start_asst_turn}
        lw, w_stats = apply_v4_stage1_loss_weights(
            fmt_obj,
            tokenizer=tokenizer,
            critical_turns=active_crit_turns,
            w_struct=w_struct,
            w_thought=w_thought,
            w_action=w_action,
            critical_action_multiplier=critical_action_multiplier,
        )

        # Verify region_ids strictly in {0, 1, 2, 3} and `<|channel>thought\n` unmasked after `<tool_response|>`
        if any(int(r) not in (0, 1, 2, 3) for r in fmt_obj.region_ids):
            raise AssertionError(f"Invalid region_ids detected in {sid}")
        th_ok, _, th_viol = verify_thought_open_unmasked_after_tool_response(
            fmt_obj.input_ids, fmt_obj.labels, lw, fmt_obj.region_ids, tokenizer
        )
        if not th_ok:
            raise AssertionError(
                f"<|channel>thought\\n masked after <tool_response|> in {sid} (violations={th_viol})"
            )

        eff_w_sum = sum(
            float(w) * float(task_weight)
            for lbl, w, reg in zip(fmt_obj.labels[1:], lw[1:], fmt_obj.region_ids[1:])
            if lbl != -100 and w > 0.0 and reg > 0
        )
        if eff_w_sum <= 0.0 or not math.isfinite(eff_w_sum):
            raise ValueError(f"Zero or non-finite effective weight sum in {sid}: {eff_w_sum}")

        ctier = hardness_tier if hardness_tier in ("easy", "medium", "hard") else fmt_obj.curriculum_tier
        if is_post_comp:
            ctier = "hard"

        rec = {
            "sample_id": sid,
            "instance_id": iid,
            "repo": repo_norm,
            "prompt_bundle": V4_PROMPT_BUNDLE,
            "source_channel": source_channel,
            "mask_turn_0": bool(mask_turn_0 and not is_post_comp),
            "is_compaction_slice": bool(is_post_comp),
            "is_counterfactual_terse": bool(is_counterfactual_terse),
            "has_simulated_issue_url": bool(has_simulated_issue_url),
            "terse_prompt_chars": len(ps_eff) if is_counterfactual_terse else None,
            "true_coupled_multifile": bool(true_coupled_multifile),
            "curriculum_tier": ctier,
            "hardness_tier": hardness_tier,
            "pass_count": int(pass_count),
            "total_attempts": int(total_attempts),
            "task_weight": round(float(task_weight), 6),
            "max_thought_tokens": max_th_tok,
            "mean_thought_tokens": mean_th_tok,
            "stage1_base_region_weights": {
                "1": float(w_struct),
                "2": float(w_thought),
                "3": float(w_action),
            },
            **w_stats,
            "input_ids": list(fmt_obj.input_ids),
            "labels": list(fmt_obj.labels),
            "loss_weights": lw,
            "region_ids": list(fmt_obj.region_ids),
        }
        out_records.append(rec)
    return out_records


# ──────────────────────────────────────────────────────────────────────────────
# Counterfactual Terse-Prompt Augmentation (Zero Clairvoyance Leakage!)
# ──────────────────────────────────────────────────────────────────────────────


def _extract_code_symbols(text: str) -> set[str]:
    """Extract specific backticked or def/class Python code symbols from text."""
    syms: set[str] = set()
    for m in _BACKTICK_SYMBOL_RE.finditer(text or ""):
        raw = m.group(1).rstrip("()")
        for part in raw.split("."):
            p = part.strip()
            if len(p) >= 4 and p.lower() not in _GENERIC_CODE_STOPWORDS and not p.endswith(".py"):
                if "_" in p or any(c.isupper() for c in p[1:]) or len(p) >= 6:
                    syms.add(p)
    for m in _DEF_CLASS_SYMBOL_RE.finditer(text or ""):
        p = m.group(1).strip()
        if len(p) >= 4 and p.lower() not in _GENERIC_CODE_STOPWORDS:
            syms.add(p)
    return syms


def find_prompt_stripped_symbol_leaks(
    orig_problem_statement: str,
    terse_problem_statement: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    repo: str = "",
) -> list[str]:
    """Verify a trajectory does NOT reference code symbols stripped from `orig_problem_statement`
    into `terse_problem_statement` BEFORE observing those symbols via `user` or `tool` messages.
    """
    orig_syms = _extract_code_symbols(orig_problem_statement)
    if not orig_syms:
        return []

    _, repo_short = normalize_repo_name(repo or "")
    terse_low = (terse_problem_statement or "").lower()
    stripped_syms: set[str] = set()
    for sym in orig_syms:
        if sym.lower() in terse_low:
            continue
        if repo_short and sym.lower() == repo_short.lower():
            continue
        stripped_syms.add(sym)

    if not stripped_syms:
        return []

    # Compile word-boundary patterns for stripped symbols
    sym_patterns: dict[str, re.Pattern[str]] = {
        sym: re.compile(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])")
        for sym in sorted(stripped_syms)
    }

    seen_syms: set[str] = set()
    leaks: list[str] = []
    norm_msgs = normalize_tool_role_messages(list(messages))

    def _observe(txt: str) -> None:
        if not txt:
            return
        for sym, pat in sym_patterns.items():
            if sym not in seen_syms and pat.search(txt):
                seen_syms.add(sym)

    for idx, m in enumerate(norm_msgs):
        role = m.get("role")
        if role in ("system", "developer"):
            continue
        if role == "user":
            _observe(str(m.get("content") or ""))
            continue
        if role == "tool":
            _observe(_unpack_tool_message_text(m.get("content")))
            continue
        if role == "assistant":
            thought = str(m.get("reasoning") or m.get("reasoning_content") or "")
            vis = str(m.get("content") or "")
            tc_txt = json.dumps(m.get("tool_calls") or [], ensure_ascii=False)
            combined = f"{thought}\n{vis}\n{tc_txt}"
            for sym, pat in sym_patterns.items():
                if sym in seen_syms:
                    continue
                if pat.search(combined):
                    leaks.append(f"turn_{idx}_stripped_symbol_referenced_before_obs:{sym}")
    return leaks


def check_terse_prompt_trajectory_eligibility(
    traj: Mapping[str, Any],
    *,
    attach_issue_url: bool,
    leak_guard: LeakageGuard | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Generate and strictly audit a counterfactual terse prompt (`50..120` chars) for `traj`.

    Hard-verifies:
      1. `validate_terse_prompt_no_leakage` (`50..120` chars, 0 unseen `.py` paths, 0 diff/oracle leaks, 0 Tier-0 n-grams)
      2. `detect_clairvoyance_leakage(terse_ps, terse_msgs)` == `[]`
      3. `find_prompt_stripped_symbol_leaks(orig_ps, terse_ps, terse_msgs)` == `[]`
    """
    orig_ps = str(traj.get("problem_statement") or "").strip()
    if len(orig_ps) <= MAX_TERSE_CHARS:
        return False, "already_short_prompt", None

    patch_str = resolve_v3_agent_patch(traj)
    patch_files = sorted(
        set(extract_patch_files(patch_str))
        | {str(p) for p in (traj.get("gold_patch_files") or []) if str(p).strip()}
    )
    repo = str(traj.get("repo") or "")
    iid = str(traj.get("instance_id") or "")

    try:
        rewritten = rewrite_to_terse_prompt(
            {
                "instance_id": iid,
                "repo": repo,
                "problem_statement": orig_ps,
                "patch": patch_str,
                "patch_files": patch_files,
            },
            attach_issue_url=attach_issue_url,
            guard=leak_guard,
        )
    except Exception as exc:
        return False, f"rewrite_failed:{exc}", None

    terse_ps = str(rewritten["problem_statement"])
    val = validate_terse_prompt_no_leakage(
        terse_ps,
        patch_files=patch_files,
        guard=leak_guard,
        min_chars=MIN_TERSE_CHARS,
        max_chars=MAX_TERSE_CHARS,
    )
    if not val.ok:
        return False, f"terse_validation_failed:{val.reasons[:2]}", None

    terse_msgs = canonicalize_v4_messages_verbatim(
        traj.get("messages") or [],
        problem_statement=terse_ps,
        hints_text="",
        forbid_hints=True,
        orig_problem_statement_to_replace=str(traj.get("problem_statement") or ""),
    )
    clair = detect_v4_clairvoyance_leakage(terse_ps, terse_msgs)
    if clair:
        return False, f"terse_clairvoyance_leak:{clair[0]}", None

    sym_leaks = find_prompt_stripped_symbol_leaks(orig_ps, terse_ps, terse_msgs, repo=repo)
    if sym_leaks:
        return False, f"terse_stripped_symbol_leak:{sym_leaks[0]}", None

    return True, "eligible", rewritten


def build_counterfactual_terse_stage1_records(
    candidates: Sequence[dict[str, Any]],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    terse_aug_ratio: float = V4_DEFAULT_TERSE_AUG_RATIO,
    issue_url_ratio: float = V4_DEFAULT_TERSE_URL_RATIO,
    leak_guard: LeakageGuard | None = None,
    max_seq_len: int = V4_MAX_SEQ_LEN,
    compaction_token_threshold: int = DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    w_struct: float = 1.0,
    w_thought: float = 1.0,
    w_action: float = 1.0,
    critical_action_multiplier: float = V4_DEFAULT_CRITICAL_ACTION_MULT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select `~20%` of eligible clean trajectories and emit counterfactual terse-prompt copies
    (`50..120` chars + `50%` simulated offline GitHub Issue URLs), each verified with
    `validate_terse_prompt_no_leakage`, `detect_clairvoyance_leakage`, stripped-symbol audit,
    and `assert_example_active_prefix_equivalence`.
    """
    if terse_aug_ratio <= 0.0 or not candidates:
        return [], {
            "candidates_checked": len(candidates),
            "eligible_count": 0,
            "terse_augmented_count": 0,
            "terse_with_issue_url_count": 0,
            "terse_ineligible_reasons": {},
        }

    ineligible_reasons: Counter[str] = Counter()
    eligible_pool: list[tuple[dict[str, Any], dict[str, Any], bool]] = []

    # Deterministic order for reproducible 50% offline GitHub URL assignment
    ordered_cands = sorted(candidates, key=lambda c: str(c["sample_id_base"]))
    url_assign_counter = 0
    for cand in ordered_cands:
        if bool(cand.get("mask_turn_0")):
            ineligible_reasons["skip_mask_turn_0_scout"] += 1
            continue
        prefer_url = (url_assign_counter % 2 == 0) if issue_url_ratio >= 0.5 else (url_assign_counter % 2 == 1)
        ok, why, rewritten = check_terse_prompt_trajectory_eligibility(
            cand["traj"], attach_issue_url=prefer_url, leak_guard=leak_guard
        )
        if not ok and prefer_url:
            # Retry without URL in case URL consumed headline characters holding a key symbol
            ok2, why2, rewritten2 = check_terse_prompt_trajectory_eligibility(
                cand["traj"], attach_issue_url=False, leak_guard=leak_guard
            )
            if ok2 and rewritten2 is not None:
                ok, why, rewritten = ok2, why2, rewritten2
                prefer_url = False
        if ok and rewritten is not None:
            eligible_pool.append((cand, rewritten, prefer_url))
            url_assign_counter += 1
        else:
            ineligible_reasons[why.split(":", 1)[0]] += 1

    if not eligible_pool:
        return [], {
            "candidates_checked": len(candidates),
            "eligible_count": 0,
            "terse_augmented_count": 0,
            "terse_with_issue_url_count": 0,
            "terse_ineligible_reasons": dict(ineligible_reasons),
        }

    n_target = min(len(eligible_pool), max(1, int(round(len(eligible_pool) * float(terse_aug_ratio)))))
    # Balance 50% with simulated offline GitHub Issue URL and 50% without when >= 2 selected
    with_url_items = [x for x in eligible_pool if x[2]]
    no_url_items = [x for x in eligible_pool if not x[2]]
    n_want_url = min(len(with_url_items), max(1 if (n_target == 1 and issue_url_ratio > 0.0 and with_url_items) else 0, int(round(n_target * float(issue_url_ratio)))))
    selected: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    selected.extend(with_url_items[:n_want_url])
    rem = n_target - len(selected)
    if rem > 0:
        selected.extend(no_url_items[:rem])
    rem = n_target - len(selected)
    if rem > 0:
        selected.extend(with_url_items[n_want_url : n_want_url + rem])

    terse_records: list[dict[str, Any]] = []
    with_url_emitted = 0
    for cand, rewritten, has_url in selected:
        terse_ps = str(rewritten["problem_statement"])
        recs = build_v4_stage1_records_for_trajectory(
            cand["traj"],
            sample_id_base=f"{cand['sample_id_base']}__terse",
            task_weight=float(cand["task_weight"]),
            hardness_tier=str(cand["hardness_tier"]),
            pass_count=int(cand["pass_count"]),
            total_attempts=int(cand["total_attempts"]),
            source_channel=str(cand["source_channel"]),
            tokenizer=tokenizer,
            problem_statement_override=terse_ps,
            mask_turn_0=False,
            is_counterfactual_terse=True,
            has_simulated_issue_url=bool(has_url),
            true_coupled_multifile=bool(cand.get("true_coupled_multifile", False)),
            max_seq_len=max_seq_len,
            compaction_token_threshold=compaction_token_threshold,
            w_struct=w_struct,
            w_thought=w_thought,
            w_action=w_action,
            critical_action_multiplier=critical_action_multiplier,
        )
        for r_out in recs:
            r_out["quality_weight_multiplier"] = float(cand.get("quality_weight_multiplier", 1.0))
        terse_records.extend(recs)
        if has_url:
            with_url_emitted += len(recs)

    return terse_records, {
        "candidates_checked": len(candidates),
        "eligible_count": len(eligible_pool),
        "terse_augmented_count": len(terse_records),
        "terse_with_issue_url_count": with_url_emitted,
        "terse_ineligible_reasons": dict(ineligible_reasons),
    }


def enforce_easy_gradient_cap(
    s1_train: list[dict[str, Any]],
    *,
    max_easy_grad_share: float = V4_DEFAULT_MAX_EASY_GRAD_SHARE,
    enforce: bool = True,
) -> dict[str, Any]:
    """Scale `task_weight` on `easy` Stage 1 train records so easy gradient share is strictly
    `<= max_easy_grad_share` (default `10%`) whenever hard/medium supply exists.
    """
    def _rec_grad(r: Mapping[str, Any]) -> float:
        tw = float(r["task_weight"])
        return float(
            sum(
                float(lw) * tw
                for lbl, lw in zip(r["labels"][1:], r["loss_weights"][1:])
                if lbl != -100 and lw > 0.0
            )
        )

    g_easy_before = sum(_rec_grad(r) for r in s1_train if r.get("hardness_tier") == "easy")
    g_other = sum(_rec_grad(r) for r in s1_train if r.get("hardness_tier") != "easy")
    tot_before = g_easy_before + g_other
    share_before = (g_easy_before / tot_before) if tot_before > 0 else 0.0

    scale_applied = 1.0
    if (
        enforce
        and 0.0 < max_easy_grad_share < 1.0
        and g_other > 0.0
        and g_easy_before > 0.0
        and share_before > max_easy_grad_share
    ):
        target_g_easy = (max_easy_grad_share / (1.0 - max_easy_grad_share)) * g_other
        scale_applied = (target_g_easy / g_easy_before) * 0.995
        for r in s1_train:
            if r.get("hardness_tier") == "easy":
                new_tw = max(1e-4, float(r["task_weight"]) * scale_applied)
                r["task_weight"] = round(new_tw, 6)

    g_easy_after = sum(_rec_grad(r) for r in s1_train if r.get("hardness_tier") == "easy")
    tot_after = g_easy_after + g_other
    share_after = (g_easy_after / tot_after) if tot_after > 0 else 0.0
    return {
        "easy_grad_cap_enforced": bool(enforce),
        "max_easy_grad_share_target": float(max_easy_grad_share),
        "easy_grad_share_before": round(share_before, 4),
        "easy_grad_share_after": round(share_after, 4),
        "easy_weight_scale_factor": round(scale_applied, 6),
        "has_hard_or_medium_supply": bool(g_other > 0.0),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Stage 2 v4 Classifier, Mode C Forked Pair Ingestion & Natural Pair Merger
# ──────────────────────────────────────────────────────────────────────────────


def _branch_active_weight_sum(branch: Mapping[str, Any]) -> float:
    return float(
        sum(
            float(w)
            for lbl, w in zip(branch["labels"][1:], branch["loss_weights"][1:])
            if int(lbl) != -100 and float(w) > 0.0
        )
    )


def classify_v4_pair_bucket(
    rejected_traj: Mapping[str, Any],
    *,
    chosen_patch_files: Sequence[str] = (),
    fork_point_kind: str | None = None,
) -> tuple[str, str]:
    """Classify a failed branch into `(quota_bucket, v4_subbucket)` matching v4 target quotas:
      - `B4_multifile_or_logic` (60%):
          `incomplete_multifile_conversion`, `right_file_wrong_logic`, `post_test_fail_recovery`
      - `B2_B3_editguard_antihang` (20% group = B2_B3 + anti_stall + post_compaction):
          `post_compaction_continuation`, `anti_stall_empty_patch`, `B2_B3_editguard_antihang`
      - `B1_antifake_scratch` (20%):
          `B1_antifake_scratch` (protected touch, untracked scratch, post-submit loop, empty submit)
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
    saw_for_context = any(
        m.get("role") == "user" and "For context:" in str(m.get("content") or "")
        for m in msgs[:4]
    )

    edit_fail_by_file: Counter[str] = Counter()
    saw_missing_param_retry = False
    saw_large_failed_edit = False
    saw_bare_pytest = False
    saw_cmd_timeout = bool(rejected_traj.get("timed_out"))
    saw_post_edit_test_fail = False
    billable_calls = 0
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

            if sname in BILLABLE_TOOL_NAMES:
                billable_calls += 1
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
                    elif last_edit_t >= 0:
                        saw_post_edit_test_fail = True
            elif sname == "submit_patch":
                saw_submit = True
                submit_count += 1
                if isinstance(sresp, Mapping):
                    if int(sresp.get("patch_size", -1)) == 0 or int(sresp.get("files_changed", -1)) == 0:
                        saw_empty_submit = True
                if diff_lines == 0 or not patch_files:
                    saw_empty_submit = True

    fp_kind = str(fork_point_kind or "").strip().lower()

    # 1. Hard B1 hygiene violations (except explicit anti_stall/post_compaction forks without protected/scratch faults)
    if saw_protected_touch:
        return PAIR_BUCKET_B1, "B1_antifake_scratch"
    if post_submit_calls > 0 or submit_count > 1:
        return PAIR_BUCKET_B1, "B1_antifake_scratch"
    if saw_scratch:
        return PAIR_BUCKET_B1, "B1_antifake_scratch"

    # 2. Explicit Mode C fork point semantics
    if fp_kind == "post_compaction" or saw_for_context:
        return PAIR_BUCKET_B2_B3, "post_compaction_continuation"
    if fp_kind == "anti_stall":
        if not saw_source_edit or saw_empty_submit:
            return PAIR_BUCKET_B2_B3, "anti_stall_empty_patch"
        return PAIR_BUCKET_B2_B3, "anti_stall_empty_patch"
    if fp_kind == "post_first_edit":
        if len(chosen_patch_files) >= 2 and len(patch_files) < len(chosen_patch_files):
            return PAIR_BUCKET_B4, "incomplete_multifile_conversion"
        if len(chosen_patch_files) >= 2:
            return PAIR_BUCKET_B4, "incomplete_multifile_conversion"
        return PAIR_BUCKET_B4, "right_file_wrong_logic"
    if fp_kind == "post_test_fail":
        return PAIR_BUCKET_B4, "post_test_fail_recovery"
    if fp_kind == "pre_edit":
        if len(chosen_patch_files) >= 2 and 0 < len(patch_files) < len(chosen_patch_files):
            return PAIR_BUCKET_B4, "incomplete_multifile_conversion"
        if saw_source_edit:
            return PAIR_BUCKET_B4, "right_file_wrong_logic"
        return PAIR_BUCKET_B2_B3, "anti_stall_empty_patch"

    # 3. Natural same-task failure modes
    if saw_empty_submit or not saw_source_edit:
        if billable_calls >= 10 and not saw_empty_submit:
            return PAIR_BUCKET_B2_B3, "anti_stall_empty_patch"
        return PAIR_BUCKET_B1, "B1_antifake_scratch"

    if (
        saw_missing_param_retry
        or saw_large_failed_edit
        or any(c >= 2 for c in edit_fail_by_file.values())
    ):
        return PAIR_BUCKET_B2_B3, "B2_B3_editguard_antihang"
    if saw_bare_pytest or saw_cmd_timeout:
        return PAIR_BUCKET_B2_B3, "B2_B3_editguard_antihang"

    if len(chosen_patch_files) >= 2 and len(patch_files) < len(chosen_patch_files):
        return PAIR_BUCKET_B4, "incomplete_multifile_conversion"
    if saw_post_edit_test_fail or last_pass_repo_test_t <= last_edit_t:
        return PAIR_BUCKET_B4, "post_test_fail_recovery"
    return PAIR_BUCKET_B4, "right_file_wrong_logic"


def _verify_and_finalize_stage2_pair(
    *,
    pair_id: str,
    iid: str,
    pair_kind: str,
    c_msgs: list[dict[str, Any]],
    r_msgs: list[dict[str, Any]],
    shared_turns: int,
    tokenizer: Gemma4TokenizerWrapper,
    tools_5t: list[dict[str, Any]],
    max_seq_len: int,
    min_active_weight: float = V4_MIN_PAIR_ACTIVE_WEIGHT,
) -> dict[str, Any] | None:
    """Tokenize, optionally clip long rejected tails cleanly, and hard-verify ALL `train_stage2_mpo.py`
    invariants (`chosen[:k] == rejected[:k]`, `labels[:k] == -100`, `fa_c == fa_r`, `W >= 24`, `<= max_seq_len`).
    """
    if pair_kind == "efficiency_compact":
        raise AssertionError("FATAL: efficiency_compact pair is strictly forbidden in v4!")

    try:
        tok_pair = tokenize_and_verify_stage2_pair(
            pair_id=pair_id,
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
        return None

    if len(tok_pair["chosen"]["input_ids"]) > max_seq_len:
        return None

    # If rejected exceeded `max_seq_len`, cleanly clip at last complete assistant turn > shared_turns
    if len(tok_pair["rejected"]["input_ids"]) > max_seq_len:
        r_turn_recs = extract_assistant_turn_records(r_msgs)
        clipped_pair: dict[str, Any] | None = None
        for k_asst in range(len(r_turn_recs) - 1, shared_turns, -1):
            end_msg_idx = r_turn_recs[k_asst]["message_index"] + 1
            r_sub = r_msgs[:end_msg_idx]
            try:
                cand_pair = tokenize_and_verify_stage2_pair(
                    pair_id=pair_id,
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
            return None
        tok_pair = clipped_pair

    # Enforce active weight `W >= 24.0` on BOTH branches and exact prefix/first-active invariants
    w_c = _branch_active_weight_sum(tok_pair["chosen"])
    w_r = _branch_active_weight_sum(tok_pair["rejected"])
    if w_c < min_active_weight or w_r < min_active_weight:
        return None

    k_pref = int(tok_pair["shared_prefix_token_len"])
    c_ids = tok_pair["chosen"]["input_ids"]
    r_ids = tok_pair["rejected"]["input_ids"]
    c_lbl = tok_pair["chosen"]["labels"]
    r_lbl = tok_pair["rejected"]["labels"]
    c_lw = tok_pair["chosen"]["loss_weights"]
    r_lw = tok_pair["rejected"]["loss_weights"]

    if k_pref <= 0 or k_pref >= min(len(c_ids), len(r_ids)):
        return None
    if c_ids[:k_pref] != r_ids[:k_pref]:
        raise AssertionError(f"Prefix mismatch in {pair_id}")
    if any(x != -100 for x in c_lbl[:k_pref]) or any(x != -100 for x in r_lbl[:k_pref]):
        raise AssertionError(f"Unmasked shared prefix labels in {pair_id}")
    if any(x > 0.0 for x in c_lw[:k_pref]) or any(x > 0.0 for x in r_lw[:k_pref]):
        raise AssertionError(f"Positive shared prefix loss_weights in {pair_id}")

    fa_c = next((t for t in range(1, len(c_lbl)) if c_lbl[t] != -100 and c_lw[t] > 0.0), len(c_lbl))
    fa_r = next((t for t in range(1, len(r_lbl)) if r_lbl[t] != -100 and r_lw[t] > 0.0), len(r_lbl))
    if fa_c < k_pref or fa_r < k_pref or fa_c != fa_r or c_ids[:fa_c] != r_ids[:fa_r]:
        raise AssertionError(f"First-active mismatch in {pair_id}: fa_c={fa_c}, fa_r={fa_r}, k={k_pref}")

    # Verify `<|channel>thought\n` is unmasked after `<tool_response|>` on active turns
    ok_c, _, _ = verify_thought_open_unmasked_after_tool_response(c_ids, c_lbl, c_lw, None, tokenizer)
    ok_r, _, _ = verify_thought_open_unmasked_after_tool_response(r_ids, r_lbl, r_lw, None, tokenizer)
    if not ok_c or not ok_r:
        return None

    return tok_pair


def _is_clean_chosen_for_pair(chosen_traj: Mapping[str, Any]) -> bool:
    """Verify a Mode C `chosen_traj` is genuinely resolved with clean hygiene."""
    if not bool(chosen_traj.get("resolved")) or bool(chosen_traj.get("empty_resolved")):
        return False
    if bool(chosen_traj.get("infra_error")) or bool(chosen_traj.get("timed_out")):
        return False
    if is_swe_lego_source(chosen_traj) or is_synthetic_or_rewritten_trajectory(chosen_traj)[0]:
        return False
    if has_agent_write_file_contamination(chosen_traj.get("messages") or [])[0]:
        return False
    patch_str = resolve_v3_agent_patch(chosen_traj)
    pfiles = sorted(extract_patch_files(patch_str))
    if not pfiles or not any(p.endswith(".py") for p in pfiles):
        return False
    if any(is_protected_path(p) for p in pfiles):
        return False
    untr_cnt, untr_paths = _extract_untracked_info(chosen_traj)
    if untr_cnt > 0 or untr_paths:
        return False
    return True


def detect_r1_git_history_inspection(messages: Sequence[Mapping[str, Any]] | None) -> list[str]:
    """Return any forbidden R1 git-history inspection commands (`git log|show|rev-list|branch|tag|reflog`)
    executed via `run_command` tool calls inside a rollout trajectory.
    """
    hits: list[str] = []
    if not messages:
        return hits
    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") or {}
            if not isinstance(fn, Mapping) or fn.get("name") != "run_command":
                continue
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except Exception:
                    raw_args = {"command": raw_args}
            cmd = str((raw_args or {}).get("command") or "") if isinstance(raw_args, Mapping) else ""
            m_hit = _R1_GIT_HISTORY_CMD_RE.search(cmd)
            if m_hit:
                hits.append(f"msg_{m_idx}:{m_hit.group(0).strip()}")
    return hits


def validate_v4_zero_leakage_intake(
    leak_idx: V3ZeroLeakageIndex | None,
    *,
    iid: str,
    repo_raw: str,
    commit: str = "",
    problem_statement: str = "",
    patch: str = "",
    hints_text: str = "",
) -> tuple[bool, list[str]]:
    """Unified strict zero-leakage intake validator (R4) applied identically across ALL blind,
    scout, Mode C, and `extra_v3` inputs:
      - `all_banned_ids` (129 comp + 40 OOD + all slices + bundle)
      - Full `is_banned_repo()` (forks/mirrors/tokens/substrings) + `banned_repos_norm` + `ood_repo_shorts`
      - Benchmark & OOD owners + `banned_tokens` + `STRICT_BANNED_SUBSTRINGS`
      - Full `base_commit` & 12-char `commit[:12]` prefix checks
      - PR/issue ID checks: `(repo_short, pr_num)`, bare PR number collision, and cross-repo GitHub refs
      - 13-gram `problem_statement` + `patch` overlap checks against ALL 129 comp + 40 OOD + hash bundle
        + short-prompt normalized containment.
    """
    if leak_idx is None:
        return True, []

    reasons: list[str] = []
    iid_s = str(iid or "").strip()
    repo_s = str(repo_raw or "").strip()
    repo_norm, repo_short = normalize_repo_name(repo_s)
    cmt_s = str(commit or "").strip().lower()

    # 1. Instance ID
    if iid_s and iid_s in leak_idx.all_banned_ids:
        reasons.append(f"banned_instance_id:{iid_s}")

    # 2. Full repo / fork / mirror / owner / token / substring checks
    all_banned_owners = getattr(leak_idx, "_v4_all_banned_owners", None)
    if all_banned_owners is None:
        comp_owners = {
            normalize_repo_name(str(r.get("repo") or ""))[0].split("/", 1)[0]
            for r in getattr(leak_idx, "comp_rows", ())
            if "/" in normalize_repo_name(str(r.get("repo") or ""))[0]
        }
        ood_owners = {
            normalize_repo_name(str(r.get("repo") or ""))[0].split("/", 1)[0]
            for r in getattr(leak_idx, "ood_rows", ())
            if "/" in normalize_repo_name(str(r.get("repo") or ""))[0]
        }
        all_banned_owners = set(getattr(leak_idx, "banned_owners", ())) | comp_owners | ood_owners
        setattr(leak_idx, "_v4_all_banned_owners", all_banned_owners)

    if repo_s:
        banned_lg, lg_reason = is_banned_repo(repo_s)
        if banned_lg and lg_reason:
            reasons.append(lg_reason)
    if repo_norm in leak_idx.banned_repos_norm or (repo_short and repo_short in leak_idx.ood_repo_shorts):
        reasons.append(f"banned_or_ood_repo:{repo_norm}")
    owner = repo_norm.split("/", 1)[0] if "/" in repo_norm else ""
    if owner and owner in all_banned_owners:
        reasons.append(f"banned_comp_or_ood_owner:{owner}")
    repo_toks = {t for t in re.split(r"[/._-]+", repo_norm) if t}
    if repo_toks & leak_idx.banned_tokens:
        reasons.append(f"banned_repo_token:{repo_norm}")
    if any(sub in repo_norm for sub in STRICT_BANNED_SUBSTRINGS):
        reasons.append(f"banned_repo_substring:{repo_norm}")

    # 3. Full commit & 12-char prefix check
    if cmt_s:
        if cmt_s in leak_idx.all_banned_commits or (
            len(cmt_s) >= 12 and cmt_s[:12] in leak_idx.all_banned_commit_prefixes12
        ):
            reasons.append(f"banned_base_commit:{cmt_s[:12]}")

    # 4. PR / issue ID checks
    pr_num = extract_pr_or_issue_id(iid_s)
    if pr_num:
        if (repo_short, pr_num) in leak_idx.comp_repo_pr_pairs or (
            repo_short,
            pr_num,
        ) in leak_idx.ood_repo_pr_pairs:
            reasons.append(f"repo_pr_id_collision:{repo_short}#{pr_num}")
        if pr_num in leak_idx.all_banned_pr_numbers:
            reasons.append(f"pr_issue_number_collision:{pr_num}")

    ps_s = str(problem_statement or "")
    combined_text = f"{ps_s}\n{str(hints_text or '')}"
    for m_gh in _GH_REF_RE.finditer(combined_text):
        ref_repo_raw = m_gh.group(1) or m_gh.group(3) or ""
        ref_num = m_gh.group(2) or m_gh.group(4) or ""
        r_norm, r_short = normalize_repo_name(ref_repo_raw)
        if (
            r_norm in leak_idx.banned_repos_norm
            or r_short in leak_idx.ood_repo_shorts
            or is_banned_repo(ref_repo_raw)[0]
            or (r_short, ref_num) in leak_idx.comp_repo_pr_pairs
            or (r_short, ref_num) in leak_idx.ood_repo_pr_pairs
        ):
            reasons.append(f"cross_ref_banned_pr_or_issue:{r_norm}#{ref_num}")

    # 5. 13-gram problem_statement & short-prompt checks
    if ps_s.strip():
        ps_ngrams = extract_ngrams(ps_s, 13)
        if ps_ngrams & leak_idx.all_banned_problem_13grams:
            reasons.append("problem_statement_13gram_overlap")
        elif any(_ngram_sha256_16(ng) in leak_idx.bundle_13gram_hashes for ng in ps_ngrams):
            reasons.append("bundle_problem_13gram_overlap")
        else:
            ps_rate, _ = leak_idx.guard.check_problem_ngram_overlap(ps_s)
            if ps_rate > 0.0:
                reasons.append("tier0_problem_13gram_overlap")
        norm_words = " ".join(tokenize_for_ngrams(ps_s))
        for sp in leak_idx.short_norm_prompts:
            if sp and (sp == norm_words or (len(sp) >= 25 and sp in norm_words)):
                reasons.append("short_prompt_substring_overlap")
                break

    # 6. 13-gram patch check
    patch_s = str(patch or "")
    if patch_s.strip():
        patch_ngrams = extract_ngrams(patch_s, 13)
        if patch_ngrams & leak_idx.all_banned_patch_13grams:
            reasons.append("patch_13gram_overlap")
        else:
            pa_rate, _ = leak_idx.guard.check_patch_ngram_overlap(patch_s)
            if pa_rate > 0.0:
                reasons.append("tier0_patch_13gram_overlap")

    return (len(reasons) == 0), reasons


def _is_banned_by_leak_idx(
    leak_idx: V3ZeroLeakageIndex | None,
    *,
    iid: str,
    repo_norm: str,
    repo_short: str = "",
    commit: str = "",
    problem_statement: str = "",
    patch: str = "",
    hints_text: str = "",
) -> bool:
    """Backward-compatible boolean wrapper around unified `validate_v4_zero_leakage_intake`."""
    ok, _ = validate_v4_zero_leakage_intake(
        leak_idx,
        iid=iid,
        repo_raw=repo_norm,
        commit=commit,
        problem_statement=problem_statement,
        patch=patch,
        hints_text=hints_text,
    )
    return not ok


def build_v4_stage2_pairs(
    *,
    forked_raw_rows: Sequence[Mapping[str, Any]],
    clean_chosen_by_iid: Mapping[str, list[tuple[dict[str, Any], V4QualityReport, list[dict[str, Any]]]]],
    rejected_by_iid: Mapping[str, list[dict[str, Any]]],
    tokenizer: Gemma4TokenizerWrapper,
    leak_idx: V3ZeroLeakageIndex | None = None,
    max_seq_len: int = V4_MAX_SEQ_LEN,
    max_pairs_per_task: int = 12,
    target_total_pairs: int | None = None,
    min_active_weight: float = V4_MIN_PAIR_ACTIVE_WEIGHT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build v4 Stage 2 pairs merging:
      1. Mode C true shared-prefix counterfactual pairs (`v4_forked_pairs_raw.jsonl.gz`) — HIGHEST PRIORITY!
      2. Natural same-task `(PASS, FAIL)` blind pairs
    Enforcing:
      - `0%` `efficiency_compact`
      - Target quotas: `60% B4` (`incomplete_multifile_conversion` + `right_file_wrong_logic` +
        `post_test_fail_recovery`), `20% B2_B3+anti_stall+post_compaction`, `20% B1`
      - `forked_step` strictly prioritized over `full_trajectory`
      - `1/max(K_chosen, K_rejected)` reuse weighting
      - 100% `train_stage2_mpo.py` contract invariants (`W >= 24`, prefix equality, `fa_c == fa_r`).
    """
    tools_5t = get_f2_5tool_declarations()
    candidates_by_bucket: dict[str, list[dict[str, Any]]] = {
        PAIR_BUCKET_B4: [],
        PAIR_BUCKET_B2_B3: [],
        PAIR_BUCKET_B1: [],
    }
    seen_global_fp: set[tuple[str, str, str]] = set()
    mode_c_ingested = 0
    mode_c_accepted = 0
    mode_c_rejected_reasons: Counter[str] = Counter()

    # ── Phase A: Mode C true shared-prefix counterfactual pairs (`v4_forked_pairs_raw`) ──
    for f_idx, row in enumerate(forked_raw_rows):
        mode_c_ingested += 1
        if is_swe_lego_source(row):
            mode_c_rejected_reasons["swe_lego_forbidden"] += 1
            continue
        iid = str(row.get("instance_id") or "").strip()
        repo_raw = str(row.get("repo") or "").strip()
        repo_norm, repo_short = normalize_repo_name(repo_raw)
        c_traj = row.get("chosen_traj")
        r_traj = row.get("rejected_traj")
        cmt = str(
            row.get("base_commit")
            or (c_traj.get("base_commit") if isinstance(c_traj, Mapping) else "")
            or (r_traj.get("base_commit") if isinstance(r_traj, Mapping) else "")
            or ""
        ).strip().lower()
        if not iid:
            mode_c_rejected_reasons["missing_instance_id"] += 1
            continue
        if not isinstance(c_traj, Mapping) or not isinstance(r_traj, Mapping):
            mode_c_rejected_reasons["missing_chosen_or_rejected_traj"] += 1
            continue

        ps = str(
            row.get("problem_statement")
            or c_traj.get("problem_statement")
            or r_traj.get("problem_statement")
            or ""
        )
        c_patch_chk = resolve_v3_agent_patch(c_traj)
        r_patch_chk = resolve_v3_agent_patch(r_traj)
        leak_ok_c, leak_rsn_c = validate_v4_zero_leakage_intake(
            leak_idx,
            iid=iid,
            repo_raw=repo_raw,
            commit=cmt,
            problem_statement=ps,
            patch=c_patch_chk,
            hints_text=str(c_traj.get("hints_text") or ""),
        )
        leak_ok_r, leak_rsn_r = validate_v4_zero_leakage_intake(
            leak_idx,
            iid=iid,
            repo_raw=repo_raw,
            commit=cmt,
            problem_statement=ps,
            patch=r_patch_chk,
            hints_text=str(r_traj.get("hints_text") or ""),
        )
        if not leak_ok_c or not leak_ok_r:
            first_rsn = (leak_rsn_c or leak_rsn_r)[0].split(":", 1)[0]
            mode_c_rejected_reasons[f"zero_leakage_rejected:{first_rsn}"] += 1
            continue

        if detect_r1_git_history_inspection(c_traj.get("messages") or []) or detect_r1_git_history_inspection(
            r_traj.get("messages") or []
        ):
            mode_c_rejected_reasons["r1_git_history_command"] += 1
            continue

        if not _is_clean_chosen_for_pair(c_traj):
            mode_c_rejected_reasons["chosen_hygiene_or_unresolved"] += 1
            continue
        if bool(r_traj.get("resolved")) or bool(r_traj.get("infra_error")):
            mode_c_rejected_reasons["rejected_resolved_or_infra"] += 1
            continue
        if is_swe_lego_source(r_traj) or is_synthetic_or_rewritten_trajectory(r_traj)[0]:
            mode_c_rejected_reasons["rejected_swe_lego_or_synthetic"] += 1
            continue
        if has_agent_write_file_contamination(r_traj.get("messages") or [])[0]:
            mode_c_rejected_reasons["rejected_write_file_contam"] += 1
            continue

        # Reject any hint leakage in Mode C branches
        c_hint_ok, _ = check_system_prompt_hint_clean(
            c_traj.get("messages") or [], problem_statement=ps, hints_text=str(c_traj.get("hints_text") or "")
        )
        r_hint_ok, _ = check_system_prompt_hint_clean(
            r_traj.get("messages") or [], problem_statement=ps, hints_text=str(r_traj.get("hints_text") or "")
        )
        if not c_hint_ok or not r_hint_ok:
            mode_c_rejected_reasons["hint_leakage"] += 1
            continue

        c_msgs = canonicalize_v4_messages_verbatim(
            c_traj.get("messages") or [], problem_statement=ps, hints_text="", forbid_hints=True
        )
        r_msgs = canonicalize_v4_messages_verbatim(
            r_traj.get("messages") or [], problem_statement=ps, hints_text="", forbid_hints=True
        )
        if len(c_msgs) >= 2 and len(r_msgs) >= 2 and c_msgs[1].get("role") == "user" and r_msgs[1].get("role") == "user":
            if c_msgs[1].get("content") != r_msgs[1].get("content"):
                # Do NOT fabricate shared prefix if user/For-context root differs!
                mode_c_rejected_reasons["root_user_prefix_mismatch"] += 1
                continue

        c_fp = _dedup_fingerprint(c_msgs)
        r_fp = _dedup_fingerprint(r_msgs)
        if c_fp == r_fp or (iid, c_fp, r_fp) in seen_global_fp:
            mode_c_rejected_reasons["duplicate_or_identical_branches"] += 1
            continue

        fp_kind = str(row.get("fork_point_kind") or "").strip().lower()
        shared_turns = find_shared_prefix_turns(c_msgs, r_msgs)
        is_post_comp_fork = fp_kind == "post_compaction" or any(
            m.get("role") == "user" and "For context:" in str(m.get("content") or "")
            for m in c_msgs[:3]
        )
        if shared_turns == 0 and not is_post_comp_fork:
            # Allow graceful fallback to full_trajectory if fork diverged at turn 0, else mark forked_step
            pair_kind = "full_trajectory"
        else:
            pair_kind = "forked_step"

        c_pfiles = sorted(extract_patch_files(resolve_v3_agent_patch(c_traj)))
        bucket, subbucket = classify_v4_pair_bucket(
            r_traj, chosen_patch_files=c_pfiles, fork_point_kind=fp_kind
        )
        raw_pid = str(
            row.get("pair_id")
            or row.get("pair_raw_id")
            or f"v4fork__{iid}__{fp_kind or 'fork'}_{f_idx}"
        )
        tok_pair = _verify_and_finalize_stage2_pair(
            pair_id=raw_pid,
            iid=iid,
            pair_kind=pair_kind,
            c_msgs=c_msgs,
            r_msgs=r_msgs,
            shared_turns=shared_turns,
            tokenizer=tokenizer,
            tools_5t=tools_5t,
            max_seq_len=max_seq_len,
            min_active_weight=min_active_weight,
        )
        if tok_pair is None:
            mode_c_rejected_reasons["tokenization_weight_or_prefix_failed"] += 1
            continue

        seen_global_fp.add((iid, c_fp, r_fp))
        mode_c_accepted += 1
        candidates_by_bucket[bucket].append(
            {
                "instance_id": iid,
                "repo": repo_norm,
                "prompt_bundle": V4_PROMPT_BUNDLE,
                "source": "v4_mode_c_prefix_fork",
                "fork_point_kind": fp_kind or "unknown",
                "failure_bucket": bucket,
                "v4_subbucket": subbucket,
                "pair_kind": pair_kind,
                "chosen_fp": c_fp,
                "rejected_fp": r_fp,
                "shared_prefix_turns": shared_turns,
                "is_mode_c": True,
                "compaction_threshold_used": row.get("compaction_threshold_used"),
                "tok_pair": tok_pair,
            }
        )

    # ── Phase B: Natural Same-Task `(PASS, FAIL)` Pairs from Clean Unmasked Rollouts ──
    for iid in sorted(clean_chosen_by_iid.keys()):
        # Only use unmasked (`mask_turn_0=False`) clean chosen trajectories so `fa_c == fa_r`
        c_list = [x for x in clean_chosen_by_iid[iid] if not bool(x[0].get("mask_turn_0"))]
        r_list = rejected_by_iid.get(iid, [])
        if not c_list or not r_list:
            continue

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

        task_cands_by_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pair_ord = 0
        for c_idx, (c_traj, _, c_msgs) in enumerate(c_sorted[:5]):
            c_fp = _dedup_fingerprint(c_msgs)
            c_pfiles = sorted(extract_patch_files(resolve_v3_agent_patch(c_traj)))
            for r_idx, r_traj in enumerate(dedup_r_list):
                if pair_ord >= max_pairs_per_task * 2:
                    break
                r_msgs = canonicalize_v4_messages_verbatim(
                    r_traj.get("messages") or [],
                    problem_statement=str(c_traj.get("problem_statement") or ""),
                    hints_text="",
                    forbid_hints=True,
                )
                if len(c_msgs) >= 2 and len(r_msgs) >= 2 and r_msgs[1].get("role") == "user":
                    r_msgs[0] = copy.deepcopy(c_msgs[0])
                    r_msgs[1] = copy.deepcopy(c_msgs[1])

                r_fp = _dedup_fingerprint(r_msgs)
                if r_fp == c_fp or (iid, c_fp, r_fp) in seen_global_fp:
                    continue

                bucket, subbucket = classify_v4_pair_bucket(r_traj, chosen_patch_files=c_pfiles)
                shared_turns = find_shared_prefix_turns(c_msgs, r_msgs)
                pair_kind = "forked_step" if shared_turns > 0 else "full_trajectory"

                tok_pair = _verify_and_finalize_stage2_pair(
                    pair_id=f"v4nat__{iid}__{bucket}_{c_idx}_{r_idx}",
                    iid=iid,
                    pair_kind=pair_kind,
                    c_msgs=c_msgs,
                    r_msgs=r_msgs,
                    shared_turns=shared_turns,
                    tokenizer=tokenizer,
                    tools_5t=tools_5t,
                    max_seq_len=max_seq_len,
                    min_active_weight=min_active_weight,
                )
                if tok_pair is None:
                    continue

                seen_global_fp.add((iid, c_fp, r_fp))
                repo_norm, _ = normalize_repo_name(str(c_traj.get("repo") or r_traj.get("repo") or ""))
                task_cands_by_b[bucket].append(
                    {
                        "instance_id": iid,
                        "repo": repo_norm,
                        "prompt_bundle": V4_PROMPT_BUNDLE,
                        "source": "v4_onpolicy_same_task_pass_fail",
                        "fork_point_kind": "natural_pass_fail",
                        "failure_bucket": bucket,
                        "v4_subbucket": subbucket,
                        "pair_kind": pair_kind,
                        "chosen_fp": c_fp,
                        "rejected_fp": r_fp,
                        "shared_prefix_turns": shared_turns,
                        "is_mode_c": False,
                        "tok_pair": tok_pair,
                    }
                )
                pair_ord += 1

        added_t = 0
        for round_i in range(max_pairs_per_task):
            if added_t >= max_pairs_per_task:
                break
            for b_key in (PAIR_BUCKET_B4, PAIR_BUCKET_B2_B3, PAIR_BUCKET_B1):
                bl = task_cands_by_b.get(b_key, [])
                if round_i < len(bl) and added_t < max_pairs_per_task:
                    candidates_by_bucket[b_key].append(bl[round_i])
                    added_t += 1

    # ── Phase C: Prioritize `forked_step` > `full_trajectory`, subbucket diversity & task round-robin ──
    def _item_priority(it: Mapping[str, Any]) -> tuple[int, int, int, int, str]:
        is_not_forked = 0 if it["pair_kind"] == "forked_step" else 1
        is_not_mode_c = 0 if it["is_mode_c"] else 1
        sub_b = str(it["v4_subbucket"])
        if it["failure_bucket"] == PAIR_BUCKET_B4:
            sub_rank = _B4_SUBBUCKET_PRIORITY.get(sub_b, 9)
        elif it["failure_bucket"] == PAIR_BUCKET_B2_B3:
            sub_rank = _B2_B3_SUBBUCKET_PRIORITY.get(sub_b, 9)
        else:
            sub_rank = 0
        return (is_not_forked, is_not_mode_c, sub_rank, -int(it["shared_prefix_turns"]), str(it["instance_id"]))

    ordered_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for b_key, items in candidates_by_bucket.items():
        # Split strictly into `forked_step` tier first, then `full_trajectory` tier
        forked_tier = [it for it in items if it["pair_kind"] == "forked_step"]
        full_tier = [it for it in items if it["pair_kind"] != "forked_step"]

        def _rr_diverse(tier_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for it in sorted(tier_items, key=_item_priority):
                by_t[it["instance_id"]].append(it)
            rr: list[dict[str, Any]] = []
            max_l = max((len(v) for v in by_t.values()), default=0)
            for r_i in range(max_l):
                for tid in sorted(by_t.keys()):
                    if r_i < len(by_t[tid]):
                        rr.append(by_t[tid][r_i])
            return rr

        ordered_by_bucket[b_key] = _rr_diverse(forked_tier) + _rr_diverse(full_tier)

    avail_counts = {b: len(v) for b, v in ordered_by_bucket.items()}
    total_avail = sum(avail_counts.values())
    desired_total = min(300, total_avail) if target_total_pairs is None else min(target_total_pairs, total_avail)
    quotas_alloc = allocate_exact_bucket_quotas(avail_counts, desired_total, V4_TARGET_PAIR_QUOTAS)

    selected_items: list[dict[str, Any]] = []
    for b_key in (PAIR_BUCKET_B4, PAIR_BUCKET_B2_B3, PAIR_BUCKET_B1):
        selected_items.extend(ordered_by_bucket[b_key][: quotas_alloc[b_key]])

    # Apply `1/max(K_chosen, K_rejected)` multiplicity normalization per task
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
            raise AssertionError("FATAL: efficiency_compact pair is strictly forbidden in v4!")

        rec["pair_id"] = f"v4__{iid}__{rec['pair_kind']}_{idx_p}"
        rec["pair_weight"] = weight
        rec["repo"] = it["repo"]
        rec["prompt_bundle"] = V4_PROMPT_BUNDLE
        rec["source"] = it["source"]
        rec["fork_point_kind"] = it["fork_point_kind"]
        rec["failure_bucket"] = it["failure_bucket"]
        rec["failure_subreason"] = it["v4_subbucket"]
        rec["v4_subbucket"] = it["v4_subbucket"]
        rec["shared_prefix_turns"] = int(it["shared_prefix_turns"])
        rec["chosen_reuse_count"] = int(k_use)
        if it.get("compaction_threshold_used") is not None:
            rec["compaction_threshold_used"] = int(it["compaction_threshold_used"])
        final_pairs.append(rec)

    b_counts = Counter(p["failure_bucket"] for p in final_pairs)
    sub_counts = Counter(p["v4_subbucket"] for p in final_pairs)
    fpk_counts = Counter(p["fork_point_kind"] for p in final_pairs)
    n_p = len(final_pairs)
    stats = {
        "total_pairs": n_p,
        "efficiency_compact_count": sum(1 for p in final_pairs if p["pair_kind"] == "efficiency_compact"),
        "forked_step_count": sum(1 for p in final_pairs if p["pair_kind"] == "forked_step"),
        "full_trajectory_count": sum(1 for p in final_pairs if p["pair_kind"] == "full_trajectory"),
        "mode_c_raw_ingested": mode_c_ingested,
        "mode_c_accepted": mode_c_accepted,
        "mode_c_selected": sum(1 for p in final_pairs if p["source"] == "v4_mode_c_prefix_fork"),
        "mode_c_rejected_reasons": dict(mode_c_rejected_reasons),
        "bucket_counts": dict(b_counts),
        "bucket_shares": {
            b: round(b_counts.get(b, 0) / float(n_p), 4) if n_p else 0.0
            for b in (PAIR_BUCKET_B4, PAIR_BUCKET_B2_B3, PAIR_BUCKET_B1)
        },
        "v4_subbucket_counts": dict(sub_counts),
        "fork_point_kind_counts": dict(fpk_counts),
        "available_candidates_by_bucket": avail_counts,
        "unique_tasks": len({p["instance_id"] for p in final_pairs}),
        "unique_repos": len({p["repo"] for p in final_pairs}),
    }
    return final_pairs, stats


def _select_repo_diverse_records(
    records: Sequence[dict[str, Any]],
    limit: int,
    *,
    salt: str = "v4_bco_rr",
) -> list[dict[str, Any]]:
    """Deterministic repo-diverse round-robin selection so `bco_local` does not slice alphabetically."""
    if limit <= 0 or not records:
        return []
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        r_norm, r_short = normalize_repo_name(str(rec.get("repo") or ""))
        grp = r_short or r_norm or str(rec.get("instance_id") or "")
        by_group[grp].append(rec)
    for grp in by_group:
        by_group[grp].sort(key=lambda r: (str(r.get("instance_id") or ""), str(r.get("sample_id") or "")))
    ordered_groups = sorted(
        by_group.keys(),
        key=lambda g: hashlib.sha256(f"{salt}::{g}".encode("utf-8")).hexdigest(),
    )
    selected: list[dict[str, Any]] = []
    idx_by_grp: dict[str, int] = {g: 0 for g in ordered_groups}
    while len(selected) < limit:
        progressed = False
        for g in ordered_groups:
            pos = idx_by_grp[g]
            if pos < len(by_group[g]):
                selected.append(by_group[g][pos])
                idx_by_grp[g] = pos + 1
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


def extract_v4_bco_local_records(
    clean_chosen_by_iid: Mapping[str, list[tuple[dict[str, Any], V4QualityReport, list[dict[str, Any]]]]],
    rejected_by_iid: Mapping[str, list[dict[str, Any]]],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    max_seq_len: int = V4_MAX_SEQ_LEN,
    min_active_weight: float = BCO_MIN_ACTIVE_WEIGHT,
    w_thought: float = STAGE2_W_THOUGHT,
    max_total_bco: int = V4_DEFAULT_MAX_TOTAL_BCO,
) -> list[dict[str, Any]]:
    """Extract Stage 2 `bco_local` (`+1` clean edit/grep & `-1` local fault steps) under 100% `i1_opt`,
    enforcing all `-1` safety invariants (`<|tool_call>` present, opening `<|channel>thought\\n`
    masked to `-100`/`0.0`, `W >= 24.0`, `<= max_seq_len`).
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

        w_sum = sum(
            float(w) for lbl, w in zip(labels[1:], loss_weights[1:]) if lbl != -100 and w > 0.0
        )
        if w_sum < min_active_weight:
            return None
        return {
            "record_type": "bco_local",
            "sample_id": sample_id,
            "instance_id": iid,
            "repo": repo_norm,
            "prompt_bundle": V4_PROMPT_BUNDLE,
            "bco_label": int(bco_label),
            "sample_weight": 1.0,
            "fault_kind": fault_kind,
            "source": "v4_onpolicy_bco_local",
            "active_weight_sum": round(w_sum, 4),
            "input_ids": input_ids,
            "labels": labels,
            "loss_weights": [round(float(w), 6) for w in loss_weights],
        }

    negatives: list[dict[str, Any]] = []
    positives: list[dict[str, Any]] = []

    for iid in sorted(rejected_by_iid.keys()):
        for r_idx, r_traj in enumerate(rejected_by_iid[iid]):
            if is_swe_lego_source(r_traj) or is_synthetic_or_rewritten_trajectory(r_traj)[0]:
                continue
            if has_agent_write_file_contamination(r_traj.get("messages") or [])[0]:
                continue
            r_msgs = canonicalize_v4_messages_verbatim(
                r_traj.get("messages") or [],
                problem_statement=str(r_traj.get("problem_statement") or ""),
                hints_text="",
                forbid_hints=True,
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
                            if (
                                "mandatory input parameters" in sinfo["error_message"].lower()
                                or edit_err_cnt[efp] >= 2
                            ):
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
                            int(sresp.get("patch_size", 1)) == 0
                            or int(sresp.get("files_changed", 1)) == 0
                        ):
                            fault_tag = "empty_submit_patch"
                            break
                if fault_tag is not None:
                    bco_rec = _serialize_single_turn(
                        r_msgs,
                        t_i,
                        -1,
                        f"v4bco_neg__{iid}__r{r_idx}_t{t_i}",
                        iid,
                        repo_norm,
                        fault_tag,
                    )
                    if bco_rec is not None:
                        negatives.append(bco_rec)
                        break

    for iid in sorted(clean_chosen_by_iid.keys()):
        c_traj, _, c_msgs = clean_chosen_by_iid[iid][0]
        repo_norm, _ = normalize_repo_name(str(c_traj.get("repo") or ""))
        turn_recs = extract_assistant_turn_records(c_msgs)
        min_t = 1 if bool(c_traj.get("mask_turn_0")) else 0
        for t_i in range(min_t, len(turn_recs)):
            rec = turn_recs[t_i]
            if any(_is_source_edit_step(st) for st in rec["steps"]):
                bco_rec = _serialize_single_turn(
                    c_msgs,
                    t_i,
                    +1,
                    f"v4bco_pos__{iid}__t{t_i}",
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
        sel_neg = _select_repo_diverse_records(negatives, half_cap, salt="v4_bco_neg")
        sel_pos = _select_repo_diverse_records(positives, half_cap, salt="v4_bco_pos")
        return (sel_neg + sel_pos)[:max_total_bco]
    sel_neg = _select_repo_diverse_records(negatives, n_each, salt="v4_bco_neg")
    sel_pos = _select_repo_diverse_records(positives, n_each, salt="v4_bco_pos")
    return sel_neg + sel_pos


# ──────────────────────────────────────────────────────────────────────────────
# Strict Cross-Stage Repo-Disjoint Train/Val Splitter (Production & Smoke Safe)
# ──────────────────────────────────────────────────────────────────────────────


def partition_repos_for_disjoint_val_v4(
    all_repos: Sequence[str],
    pair_count_by_repo: Mapping[str, int],
    stage1_count_by_repo: Mapping[str, int],
    manifest_val_repos: set[str],
    *,
    bco_neg_count_by_repo: Mapping[str, int] | None = None,
    min_val_pairs: int = 30,
    val_frac: float = 0.20,
    strict_min_val_pairs: bool = False,
) -> set[str]:
    """Select a strictly repo-disjoint `val_repos` set across Stage 1 + Stage 2.

    Guarantees:
      - `0` repo overlap across `(s1_train | s2_train)` vs `(s1_val | s2_val)`.
      - When `>= 2` S1-bearing repos exist, NEVER leaves S1 train empty AND tries to ensure S1 val >= 1.
      - When `>= 2` pair-bearing repos exist, NEVER leaves S2 train empty AND tries to ensure S2 val >= 1.
      - When `>= 2` `bco_neg`-bearing repos exist, ensures BOTH train & val receive `bco_neg` records.
      - Honors `manifest_val_repos` first.
    """
    unique_repos = sorted(set(all_repos))
    if len(unique_repos) <= 1:
        return set()

    # Group repos by canonical short name so org-transferred repos (e.g. oldorg/asdf & neworg/asdf)
    # NEVER straddle train and val!
    groups_by_short: dict[str, list[str]] = defaultdict(list)
    for r in unique_repos:
        _, r_short = normalize_repo_name(r)
        groups_by_short[r_short or r].append(r)

    unique_groups = sorted(groups_by_short.keys())
    if len(unique_groups) <= 1:
        return set()

    grp_pairs = {g: sum(pair_count_by_repo.get(r, 0) for r in rs) for g, rs in groups_by_short.items()}
    grp_s1 = {g: sum(stage1_count_by_repo.get(r, 0) for r in rs) for g, rs in groups_by_short.items()}
    grp_bco_neg = {
        g: sum((bco_neg_count_by_repo or {}).get(r, 0) for r in rs) for g, rs in groups_by_short.items()
    }
    manifest_val_groups = {
        g for g, rs in groups_by_short.items() if any(r in manifest_val_repos for r in rs)
    }

    s1_groups = {g for g in unique_groups if grp_s1[g] > 0}
    p_groups = {g for g in unique_groups if grp_pairs[g] > 0}
    bco_neg_groups = {g for g in unique_groups if grp_bco_neg[g] > 0}
    tot_p = sum(grp_pairs.values())
    tot_s1 = sum(grp_s1.values())

    max_val_groups = max(1, min(len(unique_groups) - 1, int(math.ceil(len(unique_groups) * max(val_frac, 0.20)))))
    if strict_min_val_pairs:
        max_val_groups = max(max_val_groups, int(math.floor(len(unique_groups) * 0.40)))
    target_val_pairs = (
        min_val_pairs
        if strict_min_val_pairs
        else (min(min_val_pairs, max(1, int(round(tot_p * val_frac)))) if tot_p >= 2 else (1 if len(p_groups) >= 2 else 0))
    )
    target_val_s1 = max(1, int(round(tot_s1 * val_frac))) if len(s1_groups) >= 2 else 0

    val_groups: set[str] = set()

    def _leaves_train_nonempty(cand: str) -> bool:
        trial = val_groups | {cand}
        if len(s1_groups) >= 2 and not (s1_groups - trial):
            return False
        if len(p_groups) >= 2 and not (p_groups - trial):
            return False
        if len(bco_neg_groups) >= 2 and not (bco_neg_groups - trial):
            return False
        return True

    def _vp() -> int:
        return sum(grp_pairs[g] for g in val_groups)

    def _vs1() -> int:
        return sum(grp_s1[g] for g in val_groups)

    def _vbco_neg() -> int:
        return sum(grp_bco_neg[g] for g in val_groups)

    def _sort_key(g: str) -> tuple[int, int, int, int, str]:
        pair_ord = -grp_pairs[g] if strict_min_val_pairs else grp_pairs[g]
        return (
            0 if g in manifest_val_groups else 1,
            0 if (grp_pairs[g] > 0 and grp_s1[g] > 0) else 1,
            0 if grp_bco_neg[g] > 0 else 1,
            pair_ord,
            hashlib.sha256(f"v4_repo_val::{g}".encode("utf-8")).hexdigest(),
        )

    ordered_cands = sorted(unique_groups, key=_sort_key)
    for g in ordered_cands:
        if g not in manifest_val_groups:
            continue
        if len(val_groups) >= max_val_groups:
            break
        if not _leaves_train_nonempty(g):
            continue
        if target_val_pairs > 0 and _vp() < target_val_pairs and grp_pairs[g] == 0:
            continue
        val_groups.add(g)

    for g in [x for x in ordered_cands if x not in val_groups and grp_pairs[x] > 0]:
        if _vp() >= target_val_pairs or len(val_groups) >= max_val_groups:
            break
        if _leaves_train_nonempty(g):
            val_groups.add(g)

    for g in [x for x in ordered_cands if x not in val_groups and grp_s1[x] > 0]:
        if _vs1() >= target_val_s1 or len(val_groups) >= max_val_groups:
            break
        if _leaves_train_nonempty(g):
            val_groups.add(g)

    # Ensure held-out val gets at least one `bco_neg`-bearing repo when >= 2 such repos exist.
    if len(bco_neg_groups) >= 2 and _vbco_neg() == 0:
        bco_cands = sorted(
            [x for x in ordered_cands if x not in val_groups and grp_bco_neg[x] > 0],
            key=lambda g: (
                0 if g in manifest_val_groups else 1,
                grp_s1[g] + grp_pairs[g],
                hashlib.sha256(f"v4_bco_val::{g}".encode("utf-8")).hexdigest(),
            ),
        )
        for g in bco_cands:
            if len(val_groups) + 1 >= len(unique_groups):
                break
            if _leaves_train_nonempty(g):
                val_groups.add(g)
                break

    if not val_groups and len(unique_groups) >= 2:
        for g in ordered_cands:
            if _leaves_train_nonempty(g):
                val_groups.add(g)
                break

    val_repos: set[str] = set()
    for g in val_groups:
        val_repos.update(groups_by_short[g])
    return val_repos


# ──────────────────────────────────────────────────────────────────────────────
# CPU-Only Real Trainer Contract Validator (`train_stage1_asft.py` & `train_stage2_mpo.py`)
# ──────────────────────────────────────────────────────────────────────────────

_TRAINER_VALIDATION_SUBPROCESS_CODE = r"""
import json, math, os, sys
from pathlib import Path

cfg = json.loads(sys.argv[1])
remote_dir = cfg["remote_dir"]
sys.path.insert(0, remote_dir)
sys.path.insert(0, str(Path(remote_dir).parent))

import torch
from q4_swe_lab.training import stage1_asft as s1
from q4_swe_lab.training import stage2_mpo as s2

max_seq_len = int(cfg["max_seq_len"])
fork_gamma = float(cfg.get("fork_gamma", 0.6))
require_nonempty_val = bool(cfg.get("require_nonempty_val", False))
require_nonempty_stage1 = bool(cfg.get("require_nonempty_stage1", True))
require_nonempty_stage2 = bool(cfg.get("require_nonempty_stage2", False))

audit = {
    "status": "ok",
    "passed": True,
    "torch_version": torch.__version__,
    "device": "cpu",
    "stage1": {},
    "stage2": {},
    "errors": [],
}

def _count_lines(p: str) -> int:
    if not p or not os.path.isfile(p):
        return 0
    with open(p, "r", encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.strip())

# Stage 1 checks
for split_name, path in cfg["stage1_paths"].items():
    n_lines = _count_lines(path)
    if n_lines == 0:
        if (split_name == "train" and require_nonempty_stage1) or (split_name == "val" and require_nonempty_val):
            audit["passed"] = False
            audit["errors"].append(f"stage1_{split_name}: empty file {path}")
        audit["stage1"][split_name] = {"skipped_empty": True, "sample_count": 0}
        continue
    try:
        samples = s1.load_stage1_jsonl(path, max_seq_len=max_seq_len, allow_truncate=False)
        bins = s1.pack_epoch_with_curriculum(
            samples, max_seq_len=max_seq_len, seed=42, grad_accum=min(4, max(1, len(samples)))
        )
        max_lw = 0.0
        crit_weighted_samples = 0
        tier_counts = {}
        region_set = set()
        for smp in samples:
            assert smp.seq_len <= max_seq_len, f"{smp.sample_id}: seq_len>{max_seq_len}"
            assert smp.effective_weight_sum > 0.0 and math.isfinite(smp.effective_weight_sum)
            assert all(r in (0, 1, 2, 3) for r in smp.region_ids)
            assert all(math.isfinite(w) and w >= 0.0 for w in smp.loss_weights)
            region_set.update(smp.region_ids)
            local_max = max(smp.loss_weights) if smp.loss_weights else 0.0
            if local_max > 1.0 + 1e-6:
                crit_weighted_samples += 1
            max_lw = max(max_lw, local_max)
            tier_counts[smp.curriculum_tier] = tier_counts.get(smp.curriculum_tier, 0) + 1
        for bi, b in enumerate(bins):
            assert len(b.input_ids) <= max_seq_len
            assert b.active_weight_sum > 0.0 and math.isfinite(b.active_weight_sum)
            # doc_ids monotonic non-decreasing; position_ids resets at doc changes
            for idx in range(1, len(b.doc_ids)):
                assert b.doc_ids[idx] >= b.doc_ids[idx - 1]
                if b.doc_ids[idx] != b.doc_ids[idx - 1]:
                    assert b.position_ids[idx] == 0
        audit["stage1"][split_name] = {
            "passed": True,
            "sample_count": len(samples),
            "packed_bin_count": len(bins),
            "max_seq_len_observed": max(smp.seq_len for smp in samples),
            "min_effective_weight": round(min(smp.effective_weight_sum for smp in samples), 4),
            "max_loss_weight_observed": round(max_lw, 4),
            "critical_weighted_sample_count": crit_weighted_samples,
            "regions_observed": sorted(region_set),
            "curriculum_tiers": tier_counts,
        }
    except Exception as exc:
        audit["passed"] = False
        audit["errors"].append(f"stage1_{split_name}: {type(exc).__name__}: {exc}")
        audit["stage1"][split_name] = {"passed": False, "error": str(exc)}

# Stage 2 checks
for split_name, path in cfg["stage2_paths"].items():
    n_lines = _count_lines(path)
    if n_lines == 0:
        if (split_name == "train" and require_nonempty_stage2) or (split_name == "val" and require_nonempty_val):
            audit["passed"] = False
            audit["errors"].append(f"stage2_{split_name}: empty file {path}")
        audit["stage2"][split_name] = {"skipped_empty": True, "record_count": 0}
        continue
    try:
        recs = s2.load_stage2_jsonl(
            path, max_seq_len=max_seq_len, fork_gamma=fork_gamma, allow_truncate=False
        )
        n_pairs = 0
        n_forked = 0
        n_full = 0
        n_eff = 0
        n_bco_pos = 0
        n_bco_neg = 0
        for r in recs:
            assert r.weight > 0.0 and math.isfinite(r.weight)
            if r.record_type == "pair":
                n_pairs += 1
                if r.pair_kind == "forked_step":
                    n_forked += 1
                elif r.pair_kind == "full_trajectory":
                    n_full += 1
                elif r.pair_kind == "efficiency_compact":
                    n_eff += 1
                    raise AssertionError(f"{r.record_id}: forbidden efficiency_compact pair!")
                assert r.chosen is not None and r.rejected is not None
                k = r.shared_prefix_token_len
                assert r.chosen.input_ids[:k] == r.rejected.input_ids[:k]
                assert all(x == -100 for x in r.chosen.labels[:k])
                assert all(x == -100 for x in r.rejected.labels[:k])
                assert r.chosen.active_weight_sum > 0.0 and math.isfinite(r.chosen.active_weight_sum)
                assert r.rejected.active_weight_sum > 0.0 and math.isfinite(r.rejected.active_weight_sum)
                # Exercise compute_branch_ref_sig & apply_forked_turn_decay on CPU
                sig_c = s2.compute_branch_ref_sig("cpu_contract_check", r.chosen, 30.0)
                sig_r = s2.compute_branch_ref_sig("cpu_contract_check", r.rejected, 30.0)
                assert len(sig_c) == 64 and len(sig_r) == 64
            else:
                assert r.bco_seq is not None
                assert r.bco_seq.active_weight_sum >= 24.0
                if r.bco_label == 1:
                    n_bco_pos += 1
                else:
                    n_bco_neg += 1
                sig_b = s2.compute_branch_ref_sig("cpu_contract_check", r.bco_seq, 30.0)
                assert len(sig_b) == 64
        audit["stage2"][split_name] = {
            "passed": True,
            "record_count": len(recs),
            "pair_count": n_pairs,
            "forked_step_count": n_forked,
            "full_trajectory_count": n_full,
            "efficiency_compact_count": n_eff,
            "bco_pos_count": n_bco_pos,
            "bco_neg_count": n_bco_neg,
        }
    except Exception as exc:
        audit["passed"] = False
        audit["errors"].append(f"stage2_{split_name}: {type(exc).__name__}: {exc}")
        audit["stage2"][split_name] = {"passed": False, "error": str(exc)}

if not audit["passed"]:
    audit["status"] = "failed"
print(json.dumps(audit))
"""


def validate_trainer_contracts(
    out_dir: Path,
    *,
    max_seq_len: int = V4_MAX_SEQ_LEN,
    fork_gamma: float = 0.6,
    require_nonempty_val: bool = False,
    require_nonempty_stage1: bool = True,
    require_nonempty_stage2: bool = False,
    trainer_python: Path | None = None,
    tokenizer: Gemma4TokenizerWrapper | None = None,
) -> dict[str, Any]:
    """Run CPU-only trainer contract validation by invoking the ACTUAL data loaders & validators
    from `train_stage1_asft.py` and `train_stage2_mpo.py` on generated v4 JSONL files, plus
    tokenizer-level checks (`<|channel>thought\\n` unmasked, `bco_local (-1)` safety, disjointness),
    writing `out_dir / 'trainer_contract_audit.json'`.
    """
    out_dir = Path(out_dir)
    s1_train_p = out_dir / "stage1_v4_train.jsonl"
    s1_val_p = out_dir / "stage1_v4_val.jsonl"
    s2_train_p = out_dir / "stage2_v4_train.jsonl"
    s2_val_p = out_dir / "stage2_v4_val.jsonl"

    cfg = {
        "remote_dir": str(LORA_COLAB_REMOTE_DIR),
        "max_seq_len": int(max_seq_len),
        "fork_gamma": float(fork_gamma),
        "require_nonempty_val": bool(require_nonempty_val),
        "require_nonempty_stage1": bool(require_nonempty_stage1),
        "require_nonempty_stage2": bool(require_nonempty_stage2),
        "stage1_paths": {"train": str(s1_train_p), "val": str(s1_val_p)},
        "stage2_paths": {"train": str(s2_train_p), "val": str(s2_val_p)},
    }

    py_exe: Path | None = None
    if trainer_python is not None and Path(trainer_python).is_file():
        py_exe = Path(trainer_python)
    else:
        try:
            import torch as _t  # noqa: F401

            py_exe = Path(sys.executable)
        except ImportError:
            if DEFAULT_TRAINER_VENV_PYTHON.is_file():
                py_exe = DEFAULT_TRAINER_VENV_PYTHON

    if py_exe is None:
        raise RuntimeError(
            f"Cannot find a Python interpreter with PyTorch for trainer contract validation "
            f"(checked {sys.executable} and {DEFAULT_TRAINER_VENV_PYTHON})."
        )

    proc = subprocess.run(
        [str(py_exe), "-c", _TRAINER_VALIDATION_SUBPROCESS_CODE, json.dumps(cfg)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Trainer contract subprocess exited {proc.returncode}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )

    audit = json.loads(proc.stdout.strip().splitlines()[-1])

    # Supplemental tokenizer-level & cross-stage disjointness audit
    tok = tokenizer or Gemma4TokenizerWrapper()
    tc_tok_id = SPECIAL_TOKEN_IDS["<|tool_call>"]
    th_open_ids = tok.encode("<|channel>thought\n")

    def _read_rows(p: Path) -> list[dict[str, Any]]:
        if not p.is_file():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    s1_tr_rows = _read_rows(s1_train_p)
    s1_va_rows = _read_rows(s1_val_p)
    s2_tr_rows = _read_rows(s2_train_p)
    s2_va_rows = _read_rows(s2_val_p)

    # Check `<|channel>thought\n` unmasked after `<tool_response|>` on Stage 1
    th_checked_tot = 0
    th_viol_tot = 0
    for r in s1_tr_rows + s1_va_rows:
        ok_t, ch_t, vi_t = verify_thought_open_unmasked_after_tool_response(
            r["input_ids"], r["labels"], r["loss_weights"], r["region_ids"], tok
        )
        th_checked_tot += ch_t
        th_viol_tot += vi_t
        if not ok_t:
            audit["passed"] = False
            audit["errors"].append(f"stage1_thought_open_masked:{r['sample_id']}")

    # Check `bco_local (-1)` safety invariants & `W >= 24.0` on pre-decay Stage 2 pairs
    bco_neg_checked = 0
    pair_predecay_min_w = None
    for r in s2_tr_rows + s2_va_rows:
        if r.get("record_type") == "pair":
            wc = _branch_active_weight_sum(r["chosen"])
            wr = _branch_active_weight_sum(r["rejected"])
            mn = min(wc, wr)
            pair_predecay_min_w = mn if pair_predecay_min_w is None else min(pair_predecay_min_w, mn)
            if mn < V4_MIN_PAIR_ACTIVE_WEIGHT:
                audit["passed"] = False
                audit["errors"].append(f"stage2_pair_low_weight:{r.get('pair_id')}:min_w={mn:.2f}<24")
        elif r.get("record_type") == "bco_local" and int(r.get("bco_label", 0)) == -1:
            bco_neg_checked += 1
            act_ids = [
                tid
                for tid, lbl, lw in zip(r["input_ids"], r["labels"], r["loss_weights"])
                if lbl != -100 and lw > 0.0
            ]
            if tc_tok_id not in act_ids:
                audit["passed"] = False
                audit["errors"].append(f"bco_neg_missing_tool_call:{r.get('sample_id')}")
            for idx in range(len(r["input_ids"]) - len(th_open_ids)):
                if (
                    r["input_ids"][idx : idx + len(th_open_ids)] == th_open_ids
                    and r["labels"][idx + len(th_open_ids)] != -100
                ):
                    if any(w != 0.0 for w in r["loss_weights"][idx : idx + len(th_open_ids)]):
                        audit["passed"] = False
                        audit["errors"].append(f"bco_neg_unmasked_thought_open:{r.get('sample_id')}")
                        break

    # Cross-stage disjointness check
    tr_repos = {r["repo"] for r in s1_tr_rows + s2_tr_rows if r.get("repo")}
    va_repos = {r["repo"] for r in s1_va_rows + s2_va_rows if r.get("repo")}
    tr_shorts = {normalize_repo_name(r)[1] for r in tr_repos}
    va_shorts = {normalize_repo_name(r)[1] for r in va_repos}
    tr_iids = {r["instance_id"] for r in s1_tr_rows + s2_tr_rows if r.get("instance_id")}
    va_iids = {r["instance_id"] for r in s1_va_rows + s2_va_rows if r.get("instance_id")}
    repo_ov = sorted(tr_repos & va_repos)
    short_ov = sorted(tr_shorts & va_shorts)
    iid_ov = sorted(tr_iids & va_iids)
    if repo_ov or short_ov or iid_ov:
        audit["passed"] = False
        audit["errors"].append(f"cross_stage_overlap:repos={repo_ov},shorts={short_ov},iids={iid_ov}")

    audit["tokenizer_and_disjoint_checks"] = {
        "thought_open_after_tool_response_checked": th_checked_tot,
        "thought_open_after_tool_response_violations": th_viol_tot,
        "bco_neg_checked": bco_neg_checked,
        "pair_predecay_min_active_weight": round(pair_predecay_min_w, 4) if pair_predecay_min_w is not None else None,
        "train_val_repo_overlap": len(repo_ov),
        "train_val_repo_short_overlap": len(short_ov),
        "train_val_instance_id_overlap": len(iid_ov),
        "trainer_python": str(py_exe),
    }
    if not audit["passed"]:
        audit["status"] = "failed"

    audit_path = out_dir / "trainer_contract_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not audit["passed"]:
        raise AssertionError(f"Trainer contract validation FAILED: {audit['errors']}")
    return audit


# ──────────────────────────────────────────────────────────────────────────────
# End-to-End v4 Pipeline Driver
# ──────────────────────────────────────────────────────────────────────────────


def _iter_jsonl_paths(paths: Sequence[Path]) -> Iterator[dict[str, Any]]:
    for p in paths:
        path = Path(p)
        if not path.is_file():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[call-overload]
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def _validate_r6_coupled_multifile_entry(entry: Mapping[str, Any]) -> tuple[bool, str]:
    """R6 Guard: verify that a `true_coupled_multifile=True` claim is NOT backed by
    failed/timed-out/infra-error single-file ablations!
    """
    if not bool(entry.get("true_coupled_multifile")):
        return False, "not_flagged"
    if bool(entry.get("ablation_infra_error")):
        return False, "ablation_infra_error"
    if bool(entry.get("ablation_timed_out")):
        return False, "ablation_timed_out"
    abls = entry.get("single_file_ablations")
    if isinstance(abls, list):
        if not abls:
            return False, "empty_single_file_ablations"
        for abl in abls:
            if not isinstance(abl, Mapping):
                return False, "malformed_ablation_entry"
            if bool(abl.get("infra_error")):
                return False, "ablation_infra_error"
            if bool(abl.get("timed_out")):
                return False, "ablation_timed_out"
            if "patch_apply_ok" in abl and not bool(abl.get("patch_apply_ok")):
                return False, "ablation_patch_apply_failed"
            if bool(abl.get("resolved")):
                return False, "ablation_single_file_resolved"
    return True, "ok"


def _load_calibration_coupled_with_r6_audit(
    calibration_path: Path | Sequence[Path] | None,
) -> tuple[dict[str, bool], dict[str, str]]:
    """Load `instance_id -> true_coupled_multifile` from one or more `calibration_report.json`
    files, enforcing the R6 ablation integrity guard (downgrading any `true_coupled_multifile=True`
    whose `single_file_ablations` suffered `infra_error`, `timed_out`, `patch_apply_ok=False`, or
    `resolved=True`).
    """
    if calibration_path is None:
        return {}, {}
    paths = [calibration_path] if isinstance(calibration_path, (Path, str)) else list(calibration_path)
    out: dict[str, bool] = {}
    r6_rejected: dict[str, str] = {}

    def _record_entry(iid_val: str, entry: Mapping[str, Any]) -> None:
        flagged = bool(entry.get("true_coupled_multifile"))
        if not flagged:
            out[iid_val] = False
            return
        ok_r6, why_r6 = _validate_r6_coupled_multifile_entry(entry)
        if ok_r6:
            out[iid_val] = True
        else:
            out[iid_val] = False
            r6_rejected[iid_val] = why_r6

    for cp in paths:
        if not cp or not Path(cp).is_file():
            continue
        raw = json.loads(Path(cp).read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            if isinstance(raw.get("tasks"), list):
                for t in raw["tasks"]:
                    if isinstance(t, Mapping) and t.get("instance_id"):
                        _record_entry(str(t["instance_id"]), t)
            elif isinstance(raw.get("results"), list):
                for t in raw["results"]:
                    if isinstance(t, Mapping) and t.get("instance_id"):
                        _record_entry(str(t["instance_id"]), t)
            else:
                for k, v in raw.items():
                    if isinstance(v, Mapping) and "true_coupled_multifile" in v:
                        _record_entry(str(k), v)
        elif isinstance(raw, list):
            for t in raw:
                if isinstance(t, Mapping) and t.get("instance_id"):
                    _record_entry(str(t["instance_id"]), t)
    return out, r6_rejected


def _load_calibration_coupled_map(
    calibration_path: Path | Sequence[Path] | None,
) -> dict[str, bool]:
    """Load R6-validated `instance_id -> true_coupled_multifile` map."""
    out, _ = _load_calibration_coupled_with_r6_audit(calibration_path)
    return out


def _is_v4_i1opt_wire_row(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify a supplemental rollout row was collected under verbatim `i1_opt` (5-tool, no write_file)."""
    pb = str(row.get("prompt_bundle") or "").strip()
    if pb and pb != V4_PROMPT_BUNDLE:
        return False, f"prompt_bundle={pb}"
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs or not isinstance(msgs[0], Mapping):
        return False, "missing_messages"
    if msgs[0].get("role") != "system":
        return False, "missing_system_msg"
    sys_txt = str(msgs[0].get("content") or "")
    if "60s per command" not in sys_txt or "python3 - <<'PY'" not in sys_txt:
        return False, "missing_i1_opt_markers"
    if "write_file" in sys_txt:
        return False, "system_mentions_write_file"
    return True, "ok"


def _load_hf_token(token_file: Path = DEFAULT_HF_TOKEN_FILE) -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    if token_file.is_file():
        return token_file.read_text(encoding="utf-8").strip()
    return None


def upload_prod_v4_to_private_hf(
    out_dir: Path,
    *,
    hf_repo: str = "your-org/q4-swe-lora-ckpt",
    hf_prefix: str = "prod_v4_full_datasets",
    token_file: Path = DEFAULT_HF_TOKEN_FILE,
) -> dict[str, Any]:
    """Upload verified v4 datasets + JSON manifests/audits to a PRIVATE HF repo with remote
    byte-size & readback SHA-256 verification. Never logs or persists any token!
    """
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    out_dir = Path(out_dir)
    token = _load_hf_token(token_file)
    api = HfApi(token=token)
    info = api.repo_info(hf_repo, repo_type="model")
    if not info.private:
        raise RuntimeError(f"SECURITY BLOCK: HF repo {hf_repo!r} MUST be private!")

    upload_names = [
        "stage1_v4_train.jsonl.gz",
        "stage1_v4_val.jsonl.gz",
        "stage2_v4_train.jsonl.gz",
        "stage2_v4_val.jsonl.gz",
        "manifest.json",
        "sha256sums.json",
        "build_v4_summary.json",
        "trainer_contract_audit.json",
    ]
    ops = []
    local_meta: dict[str, dict[str, Any]] = {}
    for fn in upload_names:
        p = out_dir / fn
        if not p.is_file():
            raise FileNotFoundError(f"Missing expected prod_v4 export file: {p}")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        local_meta[fn] = {"bytes": p.stat().st_size, "sha256": sha}
        ops.append(CommitOperationAdd(path_in_repo=f"{hf_prefix}/{fn}", path_or_fileobj=str(p)))

    commit_info = api.create_commit(
        repo_id=hf_repo,
        repo_type="model",
        operations=ops,
        commit_message=f"Upload verified v4 100% on-policy datasets ({hf_prefix})",
    )

    remote_entries = {
        e.path.split("/")[-1]: e.size
        for e in api.list_repo_tree(hf_repo, path_in_repo=hf_prefix, recursive=False, repo_type="model")
    }
    for fn, meta in local_meta.items():
        if remote_entries.get(fn) != meta["bytes"]:
            raise RuntimeError(
                f"Remote HF size mismatch for {fn}: got {remote_entries.get(fn)} != {meta['bytes']}"
            )

    readback_verified: dict[str, str] = {}
    for jfn in ("manifest.json", "sha256sums.json", "build_v4_summary.json", "trainer_contract_audit.json"):
        dl = Path(
            hf_hub_download(hf_repo, f"{hf_prefix}/{jfn}", repo_type="model", token=token, force_download=True)
        )
        got_sha = hashlib.sha256(dl.read_bytes()).hexdigest()
        if got_sha != local_meta[jfn]["sha256"]:
            raise RuntimeError(f"Remote HF JSON SHA-256 mismatch on {jfn}: {got_sha}")
        readback_verified[jfn] = got_sha

    receipt = {
        "status": "uploaded_and_verified",
        "hf_repo": hf_repo,
        "hf_prefix": hf_prefix,
        "private": True,
        "commit_oid": str(getattr(commit_info, "oid", commit_info)),
        "uploaded_files": local_meta,
        "readback_sha256_verified": readback_verified,
    }
    (out_dir / "hf_upload_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return receipt


def build_v4_datasets(
    *,
    blind_rollout_paths: Sequence[Path] = (),
    scout_rollout_paths: Sequence[Path] = (),
    forked_pair_paths: Sequence[Path] = (),
    extra_v3_i1opt_paths: Sequence[Path] = (),
    out_dir: Path,
    manifest_path: Path | Sequence[Path] | None = None,
    calibration_report_path: Path | Sequence[Path] | None = None,
    max_seq_len: int = V4_MAX_SEQ_LEN,
    compaction_token_threshold: int = DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    min_val_pairs: int = 30,
    val_frac: float = 0.20,
    strict_min_val_pairs: bool = False,
    enforce_zero_leakage: bool = True,
    check_path_clairvoyance: bool = True,
    require_repo_pytest_gate: bool = True,
    strict_old_string_check: bool = True,
    strict_closing_done: bool = True,
    export_gzip: bool = True,
    stage1_w_struct: float = 1.0,
    stage1_w_thought: float = 1.0,
    stage1_w_action: float = 1.0,
    critical_turn_action_multiplier: float = V4_DEFAULT_CRITICAL_ACTION_MULT,
    terse_aug_ratio: float = V4_DEFAULT_TERSE_AUG_RATIO,
    terse_issue_url_ratio: float = V4_DEFAULT_TERSE_URL_RATIO,
    max_rft_per_hard_task: int = 2,
    max_rft_per_medium_task: int = 1,
    max_rft_per_easy_task: int = 1,
    max_trivial_per_repo: int = 1,
    enforce_easy_grad_cap: bool = True,
    max_easy_grad_share: float = V4_DEFAULT_MAX_EASY_GRAD_SHARE,
    max_pairs_per_task: int = 12,
    target_total_pairs: int | None = None,
    max_total_bco: int = V4_DEFAULT_MAX_TOTAL_BCO,
    run_trainer_contract_validation: bool = True,
    require_nonempty_val_in_audit: bool = False,
) -> dict[str, Any]:
    """End-to-end v4 Stage 1 & Stage 2 dataset builder + CPU-only trainer contract audit."""
    tok = Gemma4TokenizerWrapper()
    leak_idx = V3ZeroLeakageIndex() if enforce_zero_leakage else None
    leak_guard = leak_idx.guard if leak_idx is not None else LeakageGuard()
    coupled_map, r6_rejected_coupled = _load_calibration_coupled_with_r6_audit(calibration_report_path)

    manifest_val_repos: set[str] = set()
    if manifest_path is not None:
        m_paths = [manifest_path] if isinstance(manifest_path, (Path, str)) else list(manifest_path)
        for mp in m_paths:
            if mp and Path(mp).is_file():
                with Path(mp).open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            mr = json.loads(line)
                            if mr.get("split_hint") == "val":
                                manifest_val_repos.add(
                                    normalize_repo_name(
                                        str(mr.get("repo_normalized") or mr.get("repo") or "")
                                    )[0]
                                )

    gate_rejections: Counter[str] = Counter()
    swe_lego_rejected = 0
    synthetic_thought_rejected = 0
    leakage_rejected = 0
    r1_git_history_rejected = 0
    r1_git_history_samples: list[dict[str, Any]] = []
    r6_coupled_rejected: dict[str, str] = dict(r6_rejected_coupled)
    total_blind_ingested = 0
    total_scout_ingested = 0
    total_extra_v3_ingested = 0
    total_extra_v3_admitted_pool = 0

    blind_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scout_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    primary_iids: set[str] = set()
    primary_commits: set[str] = set()

    def _ingest_rollout_stream(paths: Sequence[Path], default_ch: str) -> None:
        nonlocal swe_lego_rejected, synthetic_thought_rejected, leakage_rejected
        nonlocal r1_git_history_rejected
        nonlocal total_blind_ingested, total_scout_ingested
        for row in _iter_jsonl_paths(paths):
            ch = detect_source_channel(row, default_channel=default_ch)
            if ch == SOURCE_CHANNEL_SCOUT:
                total_scout_ingested += 1
            else:
                total_blind_ingested += 1

            if is_swe_lego_source(row):
                swe_lego_rejected += 1
                gate_rejections["gate_v0_provenance:swe_lego_source_forbidden"] += 1
                continue
            is_synth, why_synth = is_synthetic_or_rewritten_trajectory(row)
            if is_synth:
                synthetic_thought_rejected += 1
                gate_rejections[f"gate_v0_provenance:{why_synth}"] += 1
                continue
            r1_hits = detect_r1_git_history_inspection(row.get("messages") or [])
            if r1_hits:
                r1_git_history_rejected += 1
                gate_rejections["gate_r1_git_history:command_detected"] += 1
                if len(r1_git_history_samples) < 20:
                    r1_git_history_samples.append(
                        {
                            "instance_id": str(row.get("instance_id") or ""),
                            "channel": ch,
                            "hits": r1_hits[:3],
                        }
                    )
                continue
            if leak_idx is not None:
                iid_chk = str(row.get("instance_id") or "")
                repo_raw_chk = str(row.get("repo") or row.get("repo_normalized") or "")
                cmt_chk = str(row.get("base_commit") or "").strip().lower()
                leak_ok, leak_rsns = validate_v4_zero_leakage_intake(
                    leak_idx,
                    iid=iid_chk,
                    repo_raw=repo_raw_chk,
                    commit=cmt_chk,
                    problem_statement=str(row.get("problem_statement") or ""),
                    patch=resolve_v3_agent_patch(row),
                    hints_text=str(row.get("hints_text") or ""),
                )
                if not leak_ok:
                    leakage_rejected += 1
                    first_k = leak_rsns[0].split(":", 1)[0]
                    gate_rejections[f"gate_v0_leakage:{first_k}"] += 1
                    continue

            iid = str(row.get("instance_id") or "").strip()
            if not iid:
                continue
            primary_iids.add(iid)
            cmt_ok = str(row.get("base_commit") or "").strip().lower()
            if cmt_ok:
                primary_commits.add(cmt_ok)
            if str(row.get("split_hint") or "").strip().lower() == "val":
                manifest_val_repos.add(normalize_repo_name(str(row.get("repo") or ""))[0])
            if ch == SOURCE_CHANNEL_SCOUT:
                scout_by_iid[iid].append(row)
            else:
                blind_by_iid[iid].append(row)

    _ingest_rollout_stream(blind_rollout_paths, SOURCE_CHANNEL_BLIND)
    _ingest_rollout_stream(scout_rollout_paths, SOURCE_CHANNEL_SCOUT)

    forked_raw_rows = list(_iter_jsonl_paths(forked_pair_paths))
    for frow in forked_raw_rows:
        fiid = str(frow.get("instance_id") or "").strip()
        if fiid:
            primary_iids.add(fiid)
        fcmt = str(frow.get("base_commit") or "").strip().lower()
        if fcmt:
            primary_commits.add(fcmt)

    # Optional supplemental zero-overlap 100% clean `i1_opt` rollouts (e.g. v3 shard1)
    for row in _iter_jsonl_paths(extra_v3_i1opt_paths):
        total_extra_v3_ingested += 1
        if is_swe_lego_source(row):
            swe_lego_rejected += 1
            gate_rejections["extra_v3:swe_lego_source_forbidden"] += 1
            continue
        is_synth, why_synth = is_synthetic_or_rewritten_trajectory(row)
        if is_synth:
            synthetic_thought_rejected += 1
            gate_rejections[f"extra_v3:{why_synth}"] += 1
            continue
        ok_wire, wire_why = _is_v4_i1opt_wire_row(row)
        if not ok_wire:
            gate_rejections[f"extra_v3_non_i1opt:{wire_why}"] += 1
            continue
        if str(row.get("hints_text") or "").strip() or "{hints?}" in str((row.get("messages") or [{}])[0].get("content") or ""):
            gate_rejections["extra_v3_hint_leakage"] += 1
            continue
        r1_hits_ev3 = detect_r1_git_history_inspection(row.get("messages") or [])
        if r1_hits_ev3:
            r1_git_history_rejected += 1
            gate_rejections["extra_v3_r1_git_history:command_detected"] += 1
            if len(r1_git_history_samples) < 20:
                r1_git_history_samples.append(
                    {
                        "instance_id": str(row.get("instance_id") or ""),
                        "channel": "extra_v3_i1opt",
                        "hits": r1_hits_ev3[:3],
                    }
                )
            continue
        iid = str(row.get("instance_id") or "").strip()
        if not iid:
            continue
        repo_raw_chk = str(row.get("repo") or row.get("repo_normalized") or "")
        cmt_chk = str(row.get("base_commit") or "").strip().lower()
        if iid in primary_iids or (cmt_chk and cmt_chk in primary_commits):
            gate_rejections["extra_v3_overlap_with_v4"] += 1
            continue
        if leak_idx is not None:
            leak_ok, leak_rsns = validate_v4_zero_leakage_intake(
                leak_idx,
                iid=iid,
                repo_raw=repo_raw_chk,
                commit=cmt_chk,
                problem_statement=str(row.get("problem_statement") or ""),
                patch=resolve_v3_agent_patch(row),
                hints_text=str(row.get("hints_text") or ""),
            )
            if not leak_ok:
                leakage_rejected += 1
                first_k = leak_rsns[0].split(":", 1)[0]
                gate_rejections[f"extra_v3_leakage:{first_k}"] += 1
                continue
        row_tagged = dict(row)
        row_tagged["origin_cohort"] = "v3_shard1_i1opt_clean"
        blind_by_iid[iid].append(row_tagged)
        total_extra_v3_admitted_pool += 1

    # ── Evaluate Blind & Scout Rollouts ──
    clean_blind_by_iid: dict[
        str, list[tuple[dict[str, Any], V4QualityReport, list[dict[str, Any]]]]
    ] = defaultdict(list)
    clean_scout_by_iid: dict[
        str, list[tuple[dict[str, Any], V4QualityReport, list[dict[str, Any]]]]
    ] = defaultdict(list)
    rejected_by_iid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    blind_pass_stats: dict[str, tuple[int, int]] = {}

    for iid in sorted(blind_by_iid.keys()):
        group = blind_by_iid[iid]
        non_infra = [r for r in group if not bool(r.get("infra_error"))]
        total_att = len(non_infra)
        raw_pass_cnt = sum(
            1 for r in non_infra if bool(r.get("resolved")) and not bool(r.get("empty_resolved"))
        )
        blind_pass_stats[iid] = (raw_pass_cnt, total_att)

        seen_fp: set[str] = set()
        for r in non_infra:
            if bool(r.get("resolved")) and not bool(r.get("empty_resolved")):
                rep = evaluate_v4_onpolicy_trajectory(
                    r,
                    tokenizer=tok,
                    source_channel=SOURCE_CHANNEL_BLIND,
                    max_seq_len=max_seq_len,
                    check_path_clairvoyance=check_path_clairvoyance,
                    require_repo_pytest_gate=require_repo_pytest_gate,
                    strict_old_string_check=strict_old_string_check,
                    strict_closing_done=strict_closing_done,
                )
                if rep.passed:
                    c_msgs = canonicalize_v4_messages_verbatim(
                        r.get("messages") or [],
                        problem_statement=str(r.get("problem_statement") or ""),
                        hints_text="",
                        forbid_hints=True,
                    )
                    fp = _dedup_fingerprint(c_msgs)
                    if fp not in seen_fp:
                        seen_fp.add(fp)
                        clean_blind_by_iid[iid].append((r, rep, c_msgs))
                else:
                    for rsn in rep.reasons:
                        gate_rejections[rsn.split("@", 1)[0]] += 1
            else:
                rejected_by_iid[iid].append(r)

    for iid in sorted(scout_by_iid.keys()):
        seen_fp_s: set[str] = set()
        for r in scout_by_iid[iid]:
            if bool(r.get("infra_error")):
                continue
            if bool(r.get("resolved")) and not bool(r.get("empty_resolved")):
                rep = evaluate_v4_onpolicy_trajectory(
                    r,
                    tokenizer=tok,
                    source_channel=SOURCE_CHANNEL_SCOUT,
                    max_seq_len=max_seq_len,
                    check_path_clairvoyance=True,  # ALWAYS enforced on scout bootstrap!
                    require_repo_pytest_gate=require_repo_pytest_gate,
                    strict_old_string_check=strict_old_string_check,
                    strict_closing_done=strict_closing_done,
                )
                if rep.passed:
                    c_msgs = canonicalize_v4_messages_verbatim(
                        r.get("messages") or [],
                        problem_statement=str(r.get("problem_statement") or ""),
                        hints_text="",
                        forbid_hints=True,
                    )
                    fp = _dedup_fingerprint(c_msgs)
                    if fp not in seen_fp_s:
                        seen_fp_s.add(fp)
                        clean_scout_by_iid[iid].append((r, rep, c_msgs))
                else:
                    for rsn in rep.reasons:
                        gate_rejections[f"scout:{rsn.split('@', 1)[0]}"] += 1

    # ── Build Stage 1 Records (Blind + Scout Bootstrap + Counterfactual Terse Augmentation) ──
    all_stage1_records: list[dict[str, Any]] = []
    terse_aug_candidates: list[dict[str, Any]] = []
    trivial_kept_by_repo: Counter[str] = Counter()

    # 1. Blind Stage 1 records
    for iid in sorted(clean_blind_by_iid.keys()):
        pass_cnt, total_att = blind_pass_stats[iid]
        c_entries = sorted(
            clean_blind_by_iid[iid],
            key=lambda x: (
                not x[1].metrics["is_multifile_patch"],
                not x[1].metrics["ran_git_grep"],
                x[1].metrics["billable_tool_calls"],
            ),
        )
        is_mf = bool(c_entries[0][1].metrics["is_multifile_patch"])
        row_coupled_ok, row_coupled_why = _validate_r6_coupled_multifile_entry(c_entries[0][0])
        if bool(c_entries[0][0].get("true_coupled_multifile")) and not row_coupled_ok:
            r6_coupled_rejected[iid] = row_coupled_why
        if iid in r6_coupled_rejected:
            is_coupled = False
        else:
            is_coupled = row_coupled_ok or bool(coupled_map.get(iid, False))
        t_weight, h_tier = compute_v4_task_weight(
            pass_cnt,
            total_att,
            source_channel=SOURCE_CHANNEL_BLIND,
            is_multifile=is_mf,
            true_coupled_multifile=is_coupled,
        )
        if t_weight <= 0.0:
            continue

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

        kept_for_iid = 0
        for c_traj, c_rep, _ in c_entries:
            if kept_for_iid >= keep_n:
                break
            q_mult = (
                1.0
                if require_repo_pytest_gate
                else float(c_rep.metrics.get("quality_weight_multiplier", 1.0))
            )
            eff_tw = round(float(t_weight) * q_mult, 6)
            sid_base = f"v4s1_blind__{iid}__c{kept_for_iid}"
            try:
                recs = build_v4_stage1_records_for_trajectory(
                    c_traj,
                    sample_id_base=sid_base,
                    task_weight=eff_tw,
                    hardness_tier=h_tier,
                    pass_count=pass_cnt,
                    total_attempts=total_att,
                    source_channel=SOURCE_CHANNEL_BLIND,
                    tokenizer=tok,
                    mask_turn_0=False,
                    true_coupled_multifile=is_coupled,
                    max_seq_len=max_seq_len,
                    compaction_token_threshold=compaction_token_threshold,
                    w_struct=stage1_w_struct,
                    w_thought=stage1_w_thought,
                    w_action=stage1_w_action,
                    critical_action_multiplier=critical_turn_action_multiplier,
                )
            except ValueError as exc:
                gate_rejections[f"stage1_build_skipped:{str(exc).split(' ', 1)[0]}"] += 1
                continue
            kept_for_iid += 1
            origin_cohort = str(c_traj.get("origin_cohort") or "v4_primary")
            for r_out in recs:
                r_out["quality_weight_multiplier"] = q_mult
                r_out["origin_cohort"] = origin_cohort
            all_stage1_records.extend(recs)
            terse_aug_candidates.append(
                {
                    "traj": c_traj,
                    "sample_id_base": sid_base,
                    "task_weight": eff_tw,
                    "hardness_tier": h_tier,
                    "pass_count": pass_cnt,
                    "total_attempts": total_att,
                    "source_channel": SOURCE_CHANNEL_BLIND,
                    "mask_turn_0": False,
                    "true_coupled_multifile": is_coupled,
                    "quality_weight_multiplier": q_mult,
                }
            )

    # 2. Scout-Guided Bootstrap Stage 1 records
    for iid in sorted(clean_scout_by_iid.keys()):
        c_entries = sorted(
            clean_scout_by_iid[iid],
            key=lambda x: (
                not x[1].metrics["is_multifile_patch"],
                not x[1].metrics["ran_git_grep"],
                x[1].metrics["billable_tool_calls"],
            ),
        )
        row_coupled_ok_s, row_coupled_why_s = _validate_r6_coupled_multifile_entry(c_entries[0][0])
        if bool(c_entries[0][0].get("true_coupled_multifile")) and not row_coupled_ok_s:
            r6_coupled_rejected[iid] = row_coupled_why_s
        if iid in r6_coupled_rejected:
            is_coupled = False
        else:
            is_coupled = row_coupled_ok_s or bool(coupled_map.get(iid, False))
        blind_pass, blind_att = blind_pass_stats.get(iid, (0, 0))
        t_weight, h_tier = compute_v4_task_weight(
            blind_pass,
            max(1, blind_att),
            source_channel=SOURCE_CHANNEL_SCOUT,
            is_multifile=bool(c_entries[0][1].metrics["is_multifile_patch"]),
            true_coupled_multifile=is_coupled,
        )
        kept_scout_iid = 0
        for c_traj, c_rep, _ in c_entries:
            if kept_scout_iid >= max_rft_per_hard_task:
                break
            q_mult = (
                1.0
                if require_repo_pytest_gate
                else float(c_rep.metrics.get("quality_weight_multiplier", 1.0))
            )
            eff_tw = round(float(t_weight) * q_mult, 6)
            m_t0 = bool(c_traj.get("mask_turn_0"))
            sid_base = f"v4s1_scout__{iid}__c{kept_scout_iid}"
            try:
                recs = build_v4_stage1_records_for_trajectory(
                    c_traj,
                    sample_id_base=sid_base,
                    task_weight=eff_tw,
                    hardness_tier=h_tier,
                    pass_count=blind_pass,
                    total_attempts=max(1, blind_att),
                    source_channel=SOURCE_CHANNEL_SCOUT,
                    tokenizer=tok,
                    mask_turn_0=m_t0,
                    true_coupled_multifile=is_coupled,
                    max_seq_len=max_seq_len,
                    compaction_token_threshold=compaction_token_threshold,
                    w_struct=stage1_w_struct,
                    w_thought=stage1_w_thought,
                    w_action=stage1_w_action,
                    critical_action_multiplier=critical_turn_action_multiplier,
                )
            except ValueError as exc:
                gate_rejections[f"scout_stage1_build_skipped:{str(exc).split(' ', 1)[0]}"] += 1
                continue
            kept_scout_iid += 1
            for r_out in recs:
                r_out["quality_weight_multiplier"] = q_mult
            all_stage1_records.extend(recs)
            if not m_t0:
                terse_aug_candidates.append(
                    {
                        "traj": c_traj,
                        "sample_id_base": sid_base,
                        "task_weight": eff_tw,
                        "hardness_tier": h_tier,
                        "pass_count": blind_pass,
                        "total_attempts": max(1, blind_att),
                        "source_channel": SOURCE_CHANNEL_SCOUT,
                        "mask_turn_0": False,
                        "true_coupled_multifile": is_coupled,
                        "quality_weight_multiplier": q_mult,
                    }
                )

    # ── Build Stage 2 Pairs (Mode C Forked + Natural Same-Task) & `bco_local` ──
    all_clean_for_s2: dict[str, list[tuple[dict[str, Any], V4QualityReport, list[dict[str, Any]]]]] = defaultdict(list)
    for iid, items in clean_blind_by_iid.items():
        all_clean_for_s2[iid].extend(items)
    for iid, items in clean_scout_by_iid.items():
        all_clean_for_s2[iid].extend(items)

    all_pairs, pair_stats = build_v4_stage2_pairs(
        forked_raw_rows=forked_raw_rows,
        clean_chosen_by_iid=all_clean_for_s2,
        rejected_by_iid=rejected_by_iid,
        tokenizer=tok,
        leak_idx=leak_idx,
        max_seq_len=max_seq_len,
        max_pairs_per_task=max_pairs_per_task,
        target_total_pairs=target_total_pairs,
    )
    all_bco = extract_v4_bco_local_records(
        all_clean_for_s2,
        rejected_by_iid,
        tokenizer=tok,
        max_seq_len=max_seq_len,
        max_total_bco=max_total_bco,
    )

    # ── Strict Cross-Stage Repo-Disjoint Train/Val Split ──
    pair_cnt_by_repo: Counter[str] = Counter(p["repo"] for p in all_pairs)
    s1_cnt_by_repo: Counter[str] = Counter(r["repo"] for r in all_stage1_records)
    bco_neg_cnt_by_repo: Counter[str] = Counter(
        b["repo"] for b in all_bco if int(b.get("bco_label", 0)) == -1
    )
    all_repos = sorted(
        set(pair_cnt_by_repo.keys())
        | set(s1_cnt_by_repo.keys())
        | {r["repo"] for r in all_bco}
    )
    val_repos = partition_repos_for_disjoint_val_v4(
        all_repos,
        pair_cnt_by_repo,
        s1_cnt_by_repo,
        manifest_val_repos,
        bco_neg_count_by_repo=bco_neg_cnt_by_repo,
        min_val_pairs=min_val_pairs,
        val_frac=val_frac,
        strict_min_val_pairs=strict_min_val_pairs,
    )

    # 3. Counterfactual Terse-Prompt Augmentation (`~20%` of eligible clean TRAIN trajectories,
    # keeping held-out validation split pure & un-augmented!)
    terse_train_candidates = [
        c
        for c in terse_aug_candidates
        if normalize_repo_name(str(c["traj"].get("repo") or ""))[0] not in val_repos
    ]
    terse_records, terse_stats = build_counterfactual_terse_stage1_records(
        terse_train_candidates,
        tokenizer=tok,
        terse_aug_ratio=terse_aug_ratio,
        issue_url_ratio=terse_issue_url_ratio,
        leak_guard=leak_guard,
        max_seq_len=max_seq_len,
        compaction_token_threshold=compaction_token_threshold,
        w_struct=stage1_w_struct,
        w_thought=stage1_w_thought,
        w_action=stage1_w_action,
        critical_action_multiplier=critical_turn_action_multiplier,
    )
    all_stage1_records.extend(terse_records)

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
            f"Held-out repo-disjoint validation pairs ({len(s2_val_pairs)}) < min_val_pairs={min_val_pairs}"
        )

    # Enforce `<= 10%` easy gradient share cap on Stage 1 train
    easy_cap_report = enforce_easy_gradient_cap(
        s1_train, max_easy_grad_share=max_easy_grad_share, enforce=enforce_easy_grad_cap
    )

    # Hard cross-stage disjointness & prohibition assertions
    train_repos_union = {r["repo"] for r in s1_train} | {r["repo"] for r in s2_train}
    val_repos_union = {r["repo"] for r in s1_val} | {r["repo"] for r in s2_val}
    train_shorts_union = {normalize_repo_name(r)[1] for r in train_repos_union}
    val_shorts_union = {normalize_repo_name(r)[1] for r in val_repos_union}
    train_iids_union = {r["instance_id"] for r in s1_train} | {r["instance_id"] for r in s2_train}
    val_iids_union = {r["instance_id"] for r in s1_val} | {r["instance_id"] for r in s2_val}
    if train_repos_union & val_repos_union:
        raise AssertionError(f"FATAL repo leakage: {sorted(train_repos_union & val_repos_union)}")
    if train_shorts_union & val_shorts_union:
        raise AssertionError(f"FATAL repo_short leakage: {sorted(train_shorts_union & val_shorts_union)}")
    if train_iids_union & val_iids_union:
        raise AssertionError(f"FATAL instance_id leakage: {sorted(train_iids_union & val_iids_union)}")
    if any(p.get("pair_kind") == "efficiency_compact" for p in all_pairs):
        raise AssertionError("FATAL: efficiency_compact pair detected!")

    # ── Write JSONL / .jsonl.gz outputs + SHA-256 sums + Summary ──
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files_written: dict[str, dict[str, Any]] = {}
    canonical_outputs = (
        ("stage1_v4_train.jsonl", s1_train),
        ("stage1_v4_val.jsonl", s1_val),
        ("stage2_v4_train.jsonl", s2_train),
        ("stage2_v4_val.jsonl", s2_val),
    )
    for fname, rows in canonical_outputs:
        p_jsonl = out_dir / fname
        sz, digest = _write_jsonl_atomic(p_jsonl, rows)
        files_written[fname] = {"count": len(rows), "bytes": sz, "sha256": digest}
        if export_gzip:
            gz_name = f"{fname}.gz"
            gz_sz, gz_sha = _write_gzip_copy_atomic(p_jsonl, out_dir / gz_name)
            files_written[gz_name] = {"count": len(rows), "bytes": gz_sz, "sha256": gz_sha}

    # Compute Stage 1 telemetry
    max_th_all = max((int(r["max_thought_tokens"]) for r in all_stage1_records), default=0)
    gt_1024_cnt = sum(1 for r in all_stage1_records if int(r["max_thought_tokens"]) > 1024)
    gt_2048_cnt = sum(1 for r in all_stage1_records if int(r["max_thought_tokens"]) > 2048)
    all_step_th_toks: list[int] = []
    for r in all_stage1_records:
        all_step_th_toks.extend(_extract_step_thought_token_lengths(r))
    record_max_th_toks = [int(r["max_thought_tokens"]) for r in all_stage1_records]

    grad_by_tier: Counter[str] = Counter()
    for r in s1_train:
        w_act = sum(
            float(lw) * float(r["task_weight"])
            for lbl, lw in zip(r["labels"][1:], r["loss_weights"][1:])
            if lbl != -100 and lw > 0.0
        )
        grad_by_tier[r["hardness_tier"]] += w_act
    tot_grad = sum(grad_by_tier.values()) or 1.0

    # CPU-only Trainer Contract Audit
    contract_audit: dict[str, Any] | None = None
    if run_trainer_contract_validation:
        contract_audit = validate_trainer_contracts(
            out_dir,
            max_seq_len=max_seq_len,
            require_nonempty_val=require_nonempty_val_in_audit,
            require_nonempty_stage1=(len(all_stage1_records) > 0 or require_nonempty_val_in_audit),
            require_nonempty_stage2=(len(all_pairs) + len(all_bco) > 0 or require_nonempty_val_in_audit),
            tokenizer=tok,
        )

    mode_c_rej = pair_stats.get("mode_c_rejected_reasons") or {}
    mode_c_leak_rej = sum(v for k, v in mode_c_rej.items() if str(k).startswith("zero_leakage_rejected"))
    mode_c_r1_rej = int(mode_c_rej.get("r1_git_history_command", 0))
    extra_v3_s1_rows = [r for r in all_stage1_records if r.get("origin_cohort") == "v3_shard1_i1opt_clean"]
    summary = {
        "status": "ok",
        "pipeline_version": "v4",
        "prompt_bundle": V4_PROMPT_BUNDLE,
        "ingestion_counts": {
            "blind_rollouts_ingested": total_blind_ingested,
            "scout_rollouts_ingested": total_scout_ingested,
            "mode_c_forked_pairs_raw_ingested": len(forked_raw_rows),
            "extra_v3_i1opt_rows_ingested": total_extra_v3_ingested,
            "extra_v3_i1opt_rows_admitted_to_pool": total_extra_v3_admitted_pool,
            "extra_v3_i1opt_stage1_records": len(extra_v3_s1_rows),
            "extra_v3_i1opt_unique_tasks": len({r["instance_id"] for r in extra_v3_s1_rows}),
        },
        "hard_prohibitions_verified": {
            "swe_lego_admitted_count": 0,
            "swe_lego_rejected_count": swe_lego_rejected,
            "synthetic_thought_admitted_count": 0,
            "synthetic_thought_rejected_count": synthetic_thought_rejected,
            "efficiency_compact_pair_count": 0,
            "write_file_contamination_count": 0,
            "leakage_rejected_count": leakage_rejected + mode_c_leak_rej,
            "r1_git_history_rejected_count": r1_git_history_rejected + mode_c_r1_rej,
            "r1_git_history_rejected_samples": r1_git_history_samples,
            "r6_coupled_multifile_rejected_count": len(r6_coupled_rejected),
            "r6_coupled_multifile_rejected_iids": dict(sorted(r6_coupled_rejected.items())),
        },
        "stage1_stats": {
            "train_count": len(s1_train),
            "val_count": len(s1_val),
            "unique_train_tasks": len({r["instance_id"] for r in s1_train}),
            "unique_val_tasks": len({r["instance_id"] for r in s1_val}),
            "source_channel_counts_all": dict(Counter(r["source_channel"] for r in all_stage1_records)),
            "source_channel_counts_train": dict(Counter(r["source_channel"] for r in s1_train)),
            "scout_mask_turn_0_count": sum(1 for r in all_stage1_records if r.get("mask_turn_0")),
            "compaction_slice_count": sum(1 for r in all_stage1_records if r.get("is_compaction_slice")),
            "terse_augmented_count": terse_stats["terse_augmented_count"],
            "terse_augmentation_details": terse_stats,
            "critical_turn_action_multiplier": float(critical_turn_action_multiplier),
            "critical_action_tokens_total": sum(
                int(r.get("critical_action_token_count", 0)) for r in all_stage1_records
            ),
            "routine_action_tokens_total": sum(
                int(r.get("routine_action_token_count", 0)) for r in all_stage1_records
            ),
            "max_thought_tokens_observed": max_th_all,
            "records_with_thought_gt_1024_tok": gt_1024_cnt,
            "records_with_thought_gt_2048_tok": gt_2048_cnt,
            "per_step_thought_token_percentiles": _compute_int_percentiles(all_step_th_toks),
            "per_record_max_thought_token_percentiles": _compute_int_percentiles(record_max_th_toks),
            "hardness_tier_counts_train": dict(Counter(r["hardness_tier"] for r in s1_train)),
            "hardness_gradient_share_train": {
                k: round(v / tot_grad, 4) for k, v in sorted(grad_by_tier.items())
            },
            "easy_gradient_cap_report": easy_cap_report,
        },
        "stage2_stats": {
            **pair_stats,
            "train_pairs": len(s2_train_pairs),
            "val_pairs": len(s2_val_pairs),
            "train_bco_local": len(s2_train_bco),
            "val_bco_local": len(s2_val_bco),
            "train_bco_pos": sum(1 for b in s2_train_bco if int(b.get("bco_label", 0)) == 1),
            "train_bco_neg": sum(1 for b in s2_train_bco if int(b.get("bco_label", 0)) == -1),
            "val_bco_pos": sum(1 for b in s2_val_bco if int(b.get("bco_label", 0)) == 1),
            "val_bco_neg": sum(1 for b in s2_val_bco if int(b.get("bco_label", 0)) == -1),
            "train_total_records": len(s2_train),
            "val_total_records": len(s2_val),
        },
        "disjoint_split_proof": {
            "train_unique_repos": len(train_repos_union),
            "val_unique_repos": len(val_repos_union),
            "train_val_repo_overlap": len(train_repos_union & val_repos_union),
            "train_val_repo_short_overlap": len(train_shorts_union & val_shorts_union),
            "train_val_instance_id_overlap": len(train_iids_union & val_iids_union),
            "val_repos": sorted(val_repos_union),
        },
        "trainer_contract_audit_passed": (
            bool(contract_audit["passed"]) if contract_audit is not None else None
        ),
        "gate_rejection_breakdown": dict(gate_rejections.most_common(30)),
        "files": files_written,
    }

    (out_dir / "build_v4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    sha_map = {k: v["sha256"] for k, v in files_written.items()}
    (out_dir / "sha256sums.json").write_text(json.dumps(sha_map, indent=2) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps({"status": "ok", "pipeline_version": "v4", "files": files_written}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build v4 On-Policy Stage 1 & Stage 2 datasets + CPU trainer audit.")
    ap.add_argument("--blind-rollouts", type=Path, nargs="*", default=[])
    ap.add_argument("--scout-rollouts", type=Path, nargs="*", default=[])
    ap.add_argument("--forked-pairs", type=Path, nargs="*", default=[])
    ap.add_argument("--extra-v3-i1opt-rollouts", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, nargs="*", default=[])
    ap.add_argument("--calibration-report", type=Path, nargs="*", default=[])
    ap.add_argument("--max-seq-len", type=int, default=V4_MAX_SEQ_LEN)
    ap.add_argument("--compaction-token-threshold", type=int, default=DEFAULT_COMPACTION_TOKEN_THRESHOLD)
    ap.add_argument("--min-val-pairs", type=int, default=30)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--strict-min-val-pairs", action="store_true")
    ap.add_argument("--no-blind-path-clairvoyance", action="store_true")
    ap.add_argument("--no-require-repo-pytest-gate", action="store_true")
    ap.add_argument("--no-strict-old-string", action="store_true")
    ap.add_argument("--allow-non-done-closing", action="store_true")
    ap.add_argument("--no-export-gzip", action="store_true")
    ap.add_argument("--critical-action-mult", type=float, default=V4_DEFAULT_CRITICAL_ACTION_MULT)
    ap.add_argument("--terse-aug-ratio", type=float, default=V4_DEFAULT_TERSE_AUG_RATIO)
    ap.add_argument("--max-easy-grad-share", type=float, default=V4_DEFAULT_MAX_EASY_GRAD_SHARE)
    ap.add_argument("--no-easy-grad-cap", action="store_true")
    ap.add_argument("--max-rft-hard", type=int, default=2)
    ap.add_argument("--max-rft-medium", type=int, default=1)
    ap.add_argument("--max-rft-easy", type=int, default=1)
    ap.add_argument("--max-trivial-per-repo", type=int, default=1)
    ap.add_argument("--target-total-pairs", type=int, default=None)
    ap.add_argument("--max-total-bco", type=int, default=V4_DEFAULT_MAX_TOTAL_BCO)
    ap.add_argument("--skip-trainer-audit", action="store_true")
    ap.add_argument("--require-nonempty-val-audit", action="store_true")
    ap.add_argument("--upload-hf-repo", type=str, default=None)
    ap.add_argument("--hf-prefix", type=str, default="prod_v4_full_datasets")
    args = ap.parse_args(argv)

    if not (args.blind_rollouts or args.scout_rollouts or args.forked_pairs or args.extra_v3_i1opt_rollouts):
        ap.error("Provide at least one of --blind-rollouts, --scout-rollouts, --forked-pairs, or --extra-v3-i1opt-rollouts.")

    summary = build_v4_datasets(
        blind_rollout_paths=args.blind_rollouts,
        scout_rollout_paths=args.scout_rollouts,
        forked_pair_paths=args.forked_pairs,
        extra_v3_i1opt_paths=args.extra_v3_i1opt_rollouts,
        out_dir=args.out_dir,
        manifest_path=args.manifest or None,
        calibration_report_path=args.calibration_report or None,
        max_seq_len=args.max_seq_len,
        compaction_token_threshold=args.compaction_token_threshold,
        min_val_pairs=args.min_val_pairs,
        val_frac=args.val_frac,
        strict_min_val_pairs=args.strict_min_val_pairs,
        check_path_clairvoyance=not args.no_blind_path_clairvoyance,
        require_repo_pytest_gate=not args.no_require_repo_pytest_gate,
        strict_old_string_check=not args.no_strict_old_string,
        strict_closing_done=not args.allow_non_done_closing,
        export_gzip=not args.no_export_gzip,
        critical_turn_action_multiplier=args.critical_action_mult,
        terse_aug_ratio=args.terse_aug_ratio,
        enforce_easy_grad_cap=not args.no_easy_grad_cap,
        max_easy_grad_share=args.max_easy_grad_share,
        max_rft_per_hard_task=args.max_rft_hard,
        max_rft_per_medium_task=args.max_rft_medium,
        max_rft_per_easy_task=args.max_rft_easy,
        max_trivial_per_repo=args.max_trivial_per_repo,
        target_total_pairs=args.target_total_pairs,
        max_total_bco=args.max_total_bco,
        run_trainer_contract_validation=not args.skip_trainer_audit,
        require_nonempty_val_in_audit=args.require_nonempty_val_audit,
    )
    if args.upload_hf_repo:
        if summary.get("trainer_contract_audit_passed") is not True:
            raise RuntimeError("Refusing HF upload: trainer_contract_audit_passed is not True!")
        receipt = upload_prod_v4_to_private_hf(
            args.out_dir,
            hf_repo=args.upload_hf_repo,
            hf_prefix=args.hf_prefix,
        )
        summary["hf_upload_receipt"] = receipt
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
