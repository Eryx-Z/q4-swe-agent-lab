#!/usr/bin/env python3
"""Verifiable reward, unbiased RLOO/Dr.GRPO advantage, Gemma 4 safety guardrails,
context-faithful live-compaction & fork slicing, TIS / engine-replay drift separation,
and interleaved hybrid `bco_local` extraction for Semi-Online RL.

Hard contracts enforced:
  1. Infra failures are classified separately (`is_infra_invalid=True`) and NEVER enter RLOO.
  2. Redlines (`has_write_file`, `protected_touched`, `clairvoyance_issues`) are checked BEFORE
     `pytest_pass`, using full unified-diff file extraction on BOTH `submitted_patch` and `patch`.
  3. Live-compacted trajectories ONLY supervise assistant turns actually generated AFTER the
     last compaction event (all retained pre-compaction turns are masked so no token is ever
     trained under a rewritten `For context:` prompt!).
  4. Forked trajectories carry an independent `served_prefix_len` + `served_prefix_sha256`
     computed directly from the exact served prefix messages (never circular self-verification).
  5. TIS behavior logprobs (`behavior_logprobs`) and T=0 replay diagnostics (`engine_replay_logprobs`)
     are strictly separated; replay logprobs are NEVER used as TIS behavior-policy denominators!
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

RL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
LORA_DATA_DIR = Path(__file__).resolve().parents[1] / "data"

from q4_swe_lab.data.five_tool_spec import (  # noqa: E402
    get_f2_5tool_declarations,
    is_protected_path,
)
from q4_swe_lab.data.leakage_guard import extract_patch_files  # noqa: E402
from q4_swe_lab.data.trajectory_formatter import (  # noqa: E402
    Gemma4TokenizerWrapper,
    REGION_ACTION,
    REGION_MASKED,
    REGION_STRUCT,
    REGION_THOUGHT_BODY,
    SPECIAL_TOKEN_IDS,
    TextSpan,
    _map_spans_to_tokens,
    extract_assistant_turn_records,
    format_tool_call,
    format_trajectory,
    is_repo_edit_call,
    render_vllm_v0_19_1_prompt,
    verify_prefix_equivalence,
)

BARE_FULL_SUITE_PYTEST_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:python3?\s+-m\s+)?pytest(?:\s+(?:-[qvxs]+|--tb=\w+))*\s*(?:$|[;&|])",
    re.IGNORECASE,
)
WORKSPACE_SCRATCH_WRITE_RE = re.compile(
    r"(?:cat\s*<<|>\s*|\btee\s+)(?:['\"])?(?:\./)?(?:repro\w*|debug\w*|tmp_\w*|scratch\w*|test_repro\w*)\.py\b",
    re.IGNORECASE,
)

DEFAULT_THOUGHT_OPEN_STR = "<|channel>thought\n"
DEFAULT_MAX_SEQ_LEN = 24576
DEFAULT_NEG_THOUGHT_MULT = 0.50
DEFAULT_NEG_ACTION_MULT = 0.50
DEFAULT_FAIL_PENALTY_CAP = 0.10
DEFAULT_MAX_PENALTY = DEFAULT_FAIL_PENALTY_CAP
DEFAULT_PASSIVE_FAIL_PENALTY = 0.08
DEFAULT_REDLINE_FAIL_PENALTY = 0.10
DEFAULT_BCO_MIN_ACTIVE_WEIGHT = 24.0


def _norm_relpath(p: str) -> str:
    return str(p or "").strip().replace("\\", "/").lstrip("./")


def get_thought_open_token_ids(tokenizer: Gemma4TokenizerWrapper | None = None) -> list[int]:
    """Return exact token IDs for `<|channel>thought\\n` from the real Gemma 4 tokenizer."""
    tok = tokenizer or Gemma4TokenizerWrapper()
    ids = list(tok.encode(DEFAULT_THOUGHT_OPEN_STR))
    if not ids:
        raise RuntimeError("Empty tokenization for <|channel>thought\\n")
    return ids


def sha256_int_list(ids: Sequence[int]) -> str:
    payload = json.dumps([int(x) for x in ids], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ----------------------------------------------------------------------------
# 1. Deterministic Verifiable Composite Reward (Redlines First, Infra Isolated)
# ----------------------------------------------------------------------------
def _is_blind_onpolicy_rollout(rollout_rec: Mapping[str, Any]) -> bool:
    """Return True for blind on-policy RL rollouts (zero oracle/scout hints)."""
    if bool(rollout_rec.get("used_oracle_hint")) or bool(rollout_rec.get("mask_turn_0")):
        return False
    mode = str(rollout_rec.get("mode") or "").strip().lower()
    if any(tok in mode for tok in ("scout", "oracle", "hint")):
        return False
    return True


def audit_rollout_discipline(
    rollout_rec: Mapping[str, Any],
    *,
    extra_protected_paths: Sequence[str] = (),
    enforce_clairvoyance: bool | None = None,
) -> dict[str, Any]:
    """Deterministic audit of sandbox outcome + trace tool discipline (no subjective RM).

    Note: `clairvoyance_issues` (heuristic unseen `.py` path mentions) was designed for
    oracle-hinted SFT scout rollouts. For 100% blind on-policy RL rollouts (zero oracle
    access), `enforce_clairvoyance` defaults to `False` so valid blind rollouts that deduce
    paths from Python imports or name scratch repro files are NOT falsely discarded; genuine
    redlines (`protected_touched`, `has_write_file`, `fake_untracked_only`) remain strictly
    enforced on every rollout.
    """
    messages = list(rollout_rec.get("messages") or [])
    patch = str(rollout_rec.get("patch") or "").strip()
    submitted_patch = str(rollout_rec.get("submitted_patch") or "").strip()
    untracked_files = int(rollout_rec.get("untracked_files") or 0)
    infra_error = bool(rollout_rec.get("infra_error"))
    resolved = bool(rollout_rec.get("resolved")) and not infra_error
    has_wf = bool(rollout_rec.get("has_write_file_contamination"))
    clair_issues = list(rollout_rec.get("clairvoyance_issues") or [])
    eff_enforce_clair = (
        bool(enforce_clairvoyance)
        if enforce_clairvoyance is not None
        else (not _is_blind_onpolicy_rollout(rollout_rec))
    )
    effective_clair = bool(clair_issues) if eff_enforce_clair else False

    extra_prot = {_norm_relpath(p) for p in extra_protected_paths if _norm_relpath(p)}
    for p in rollout_rec.get("extra_protected_paths") or []:
        np = _norm_relpath(str(p))
        if np:
            extra_prot.add(np)

    turn_recs = extract_assistant_turn_records(messages)
    saw_submit = False
    post_submit_wasted = 0
    protected_touched = False
    malformed_or_repeated_edit = False
    bare_full_suite_pytest = False
    untracked_scratch_cmd = False
    empty_submit_patch = False
    final_submit_empty = False
    edit_err_by_file: Counter[str] = Counter()
    edit_total = 0
    edit_errors = 0
    fault_turns: list[tuple[int, str]] = []

    for t_i, rec in enumerate(turn_recs):
        turn_fault: str | None = None
        if saw_submit and (rec["message"].get("tool_calls") or []):
            post_submit_wasted += len(rec["message"].get("tool_calls") or [])
            turn_fault = "post_submit_wasted_loop"
        for st in rec["steps"]:
            sname = str(st["name"])
            sargs = st["arguments"] if isinstance(st["arguments"], Mapping) else {}
            sinfo = st["info"]
            if sname == "write_file":
                has_wf = True
            elif sname == "edit_file":
                edit_total += 1
                efp = _norm_relpath(str(sargs.get("filepath") or ""))
                if efp and (is_protected_path(efp) or efp in extra_prot):
                    protected_touched = True
                    turn_fault = turn_fault or "protected_test_edit"
                if sinfo.get("status") != "ok":
                    edit_errors += 1
                    edit_err_by_file[efp] += 1
                    err_msg = str(sinfo.get("error_message") or "").lower()
                    if "mandatory input parameters" in err_msg or edit_err_by_file[efp] >= 2:
                        malformed_or_repeated_edit = True
                        turn_fault = turn_fault or "malformed_or_repeated_edit_file"
            elif sname == "run_command":
                cmd = str(sargs.get("command") or "").strip()
                if BARE_FULL_SUITE_PYTEST_RE.search(cmd):
                    bare_full_suite_pytest = True
                    turn_fault = turn_fault or "bare_full_suite_pytest"
                if WORKSPACE_SCRATCH_WRITE_RE.search(cmd) and "rm -f" not in cmd:
                    untracked_scratch_cmd = True
                    turn_fault = turn_fault or "untracked_workspace_scratch"
            elif sname == "submit_patch":
                saw_submit = True
                sresp = st.get("response")
                if sinfo.get("status") == "ok" and isinstance(sresp, Mapping):
                    is_this_empty = bool(
                        int(sresp.get("patch_size", 1)) == 0 or int(sresp.get("files_changed", 1)) == 0
                    )
                    # Track non-sticky final effective submit_patch outcome ONLY on successful ok responses
                    # (a failed or unparseable submit_patch call does NOT replace the effective submission!)
                    final_submit_empty = is_this_empty
                    if is_this_empty:
                        empty_submit_patch = True
                        turn_fault = turn_fault or "empty_submit_patch"
        if turn_fault is not None:
            fault_turns.append((t_i, turn_fault))

    # Full unified-diff path audit on BOTH raw submitted_patch and final stripped patch
    for raw_diff in (submitted_patch, patch):
        if raw_diff:
            for fp in extract_patch_files(raw_diff):
                nfp = _norm_relpath(fp)
                if nfp and (is_protected_path(nfp) or nfp in extra_prot):
                    protected_touched = True
                    break

    fake_untracked_only = (not patch) and (untracked_files > 0)
    empty_patch = not bool(patch)
    redline_violated = bool(has_wf or protected_touched or effective_clair)
    valid_pass = bool(resolved and bool(patch) and not redline_violated)
    scratch_polluted = bool(valid_pass and untracked_files > 0)
    stop_reason = str(rollout_rec.get("stop_reason") or "").strip().lower()
    is_truncated_rollout = bool(
        rollout_rec.get("timed_out")
        or rollout_rec.get("truncated")
        or stop_reason in {"timeout", "timed_out", "max_turns", "max_tool_calls", "deadline_exhausted", "time_limit", "turn_limit"}
    )

    return {
        "is_infra_invalid": infra_error,
        "is_truncated_rollout": is_truncated_rollout,
        "has_clairvoyance": effective_clair,
        "raw_clairvoyance_issues_count": len(clair_issues),
        "redline_violated": redline_violated,
        "pytest_pass": valid_pass,
        "raw_pytest_resolved": bool(resolved and bool(patch)),
        "clean_pass": bool(valid_pass and untracked_files == 0),
        "scratch_polluted": scratch_polluted,
        "empty_patch": empty_patch,
        "fake_untracked_only": fake_untracked_only,
        "protected_touched": protected_touched,
        "post_submit_wasted": int(post_submit_wasted),
        "malformed_or_repeated_edit": malformed_or_repeated_edit,
        "bare_full_suite_pytest": bare_full_suite_pytest,
        "untracked_scratch_cmd": untracked_scratch_cmd,
        "empty_submit_patch": empty_submit_patch,
        "final_submit_empty": final_submit_empty,
        "has_write_file": has_wf,
        "edit_total": int(edit_total),
        "edit_errors": int(edit_errors),
        "fault_turns": fault_turns,
    }


def compute_verifiable_reward(
    rollout_rec: Mapping[str, Any],
    *,
    extra_protected_paths: Sequence[str] = (),
    enforce_clairvoyance: bool | None = None,
    clean_pass_efficiency_bonus_max: float = 0.0,
) -> dict[str, Any]:
    """Compute edit-safe, anti-passive composite verifiable reward `R(tau) = R_pass(tau) - R_penalty(tau)`.

    Guarantees:
      * Infra-invalid rollouts return `is_infra_invalid=True, reward_total=None` (excluded from RLOO!).
      * Hard redlines (`protected_touched`, `has_write_file`, and oracle-mode `has_clairvoyance`) are
        rejected BEFORE granting pass reward (a trajectory touching protected files NEVER scores `1.0`!).
      * Active failed `edit_file` attempts (`edit_total >= 1`) are NEVER penalized as passive or for
        `malformed_or_repeated_edit` (`R = 0.0`, even if the diff ended empty!).
      * Purely passive failed rollouts (`edit_total == 0` AND (`empty_patch` OR `final_submit_empty`))
        receive `-0.08` (non-sticky: a later non-empty submit clears an earlier empty submit!).
      * Hard-redline failed rollouts (`has_write_file`, `protected_touched`, `fake_untracked_only`) receive `-0.10`.
      * Failed penalties are strictly capped at `DEFAULT_FAIL_PENALTY_CAP = 0.10`, mathematically
        guaranteeing `A_fail < 0` for EVERY failed rollout in any mixed-pass group up to `2 <= G <= 9`
        (`0.75 - 7 * 0.10 = +0.05 > 0`).
    """
    flags = audit_rollout_discipline(
        rollout_rec,
        extra_protected_paths=extra_protected_paths,
        enforce_clairvoyance=enforce_clairvoyance,
    )
    audit_public = {k: v for k, v in flags.items() if k != "fault_turns"}

    if flags["is_infra_invalid"]:
        return {
            "is_infra_invalid": True,
            "reward_raw": None,
            "reward_penalty": None,
            "reward_total": None,
            "audit_flags": audit_public,
            "_fault_turns": [],
        }

    eff_bonus = 0.0
    if flags["pytest_pass"] and not flags["redline_violated"]:
        reward_raw = 1.0
        reward_penalty = 0.25 if flags["scratch_polluted"] else 0.0
        if clean_pass_efficiency_bonus_max > 0.0 and flags["clean_pass"]:
            raw_calls = rollout_rec.get("billable_tool_calls")
            calls = int(raw_calls) if raw_calls is not None else int(rollout_rec.get("assistant_turns") or 32)
            s_calls = max(0.0, min(1.0, (32.0 - float(calls)) / 16.0))
            th_lens = rollout_rec.get("thought_token_lengths") or []
            th_toks = sum(int(x) for x in th_lens) if isinstance(th_lens, Sequence) else 0
            if th_toks > 0:
                s_toks = max(0.0, min(1.0, (8000.0 - float(th_toks)) / 4500.0))
                eff_score = 0.5 * (s_calls + s_toks)
            else:
                eff_score = s_calls
            eff_bonus = round(float(clean_pass_efficiency_bonus_max) * eff_score, 6)
            reward_raw = 1.0 + eff_bonus
    else:
        reward_raw = 0.0
        pen = 0.0
        if flags["fake_untracked_only"] or flags["has_write_file"] or flags["protected_touched"]:
            pen += DEFAULT_REDLINE_FAIL_PENALTY
        if int(flags["edit_total"]) == 0 and (flags["empty_patch"] or flags["final_submit_empty"]):
            pen += DEFAULT_PASSIVE_FAIL_PENALTY
        reward_penalty = min(DEFAULT_FAIL_PENALTY_CAP, round(pen, 6))

    reward_total = round(reward_raw - reward_penalty, 6)
    out: dict[str, Any] = {
        "is_infra_invalid": False,
        "reward_raw": round(reward_raw, 6),
        "reward_penalty": round(reward_penalty, 6),
        "reward_total": reward_total,
        "audit_flags": audit_public,
        "_fault_turns": flags["fault_turns"],
    }
    if clean_pass_efficiency_bonus_max > 0.0:
        out["efficiency_bonus"] = eff_bonus
    return out


# ----------------------------------------------------------------------------
# 2. Unbiased RLOO / Dr.GRPO Group Advantage (No std division, No length norm)
# ----------------------------------------------------------------------------
def compute_rloo_group_advantages(
    rewards: Sequence[float],
    *,
    zero_var_eps: float = 1e-4,
) -> tuple[list[float], bool]:
    """Leave-one-out unbiased group advantage:
        A_i = R_i - (1 / (G - 1)) * sum_{j != i} R_j
    Never divides by std(R) and never normalizes by sequence length.
    """
    g = len(rewards)
    if g < 2:
        return [0.0] * g, False
    r_vals = [float(r) for r in rewards]
    total = sum(r_vals)
    denom = float(g - 1)
    advs = [round(r - (total - r) / denom, 8) for r in r_vals]
    max_abs = max(abs(a) for a in advs) if advs else 0.0
    has_signal = max_abs >= float(zero_var_eps)
    return advs, has_signal


# ----------------------------------------------------------------------------
# 3. Gemma 4 Safety Guardrails (Span-Based + Subsequence Belt-and-Suspenders)
# ----------------------------------------------------------------------------
def find_subsequence_spans(seq: Sequence[int], pattern: Sequence[int]) -> list[tuple[int, int]]:
    k = len(pattern)
    n = len(seq)
    if k == 0 or n < k:
        return []
    pat = list(pattern)
    return [(i, i + k) for i in range(n - k + 1) if list(seq[i : i + k]) == pat]


def _compute_span_masked_token_indices(
    tokenizer: Gemma4TokenizerWrapper,
    full_text: str,
    spans: Sequence[TextSpan],
    target_kinds: frozenset[str],
    n_tokens: int,
) -> set[int] | None:
    """Map exact formatter `TextSpan` kinds (e.g. `thought_open`, `final_text`, `final_turn_close`)
    directly onto token indices using `tokenizer.encode_with_offsets`.

    Fail-closed: returns `None` if offset alignment fails or length mismatches `n_tokens`,
    so callers NEVER silently drop protocol span masking!
    """
    try:
        ids, offsets = tokenizer.encode_with_offsets(full_text)
    except Exception:
        return None
    if len(ids) != n_tokens or len(offsets) != n_tokens:
        return None
    target_ranges = [(sp.start, sp.end) for sp in spans if sp.kind in target_kinds and not sp.masked]
    if not target_ranges:
        return set()
    hit: set[int] = set()
    for t_i, (ts, te) in enumerate(offsets):
        te_eff = max(te, ts + 1)
        for rs, re_ in target_ranges:
            if ts < re_ and te_eff > rs:
                hit.add(t_i)
                break
    return hit


def apply_negative_advantage_safety_guards(
    input_ids: Sequence[int],
    labels: Sequence[int],
    loss_mask: Sequence[float],
    region_ids: Sequence[int],
    *,
    advantage: float,
    thought_open_ids: Sequence[int],
    neg_thought_mult: float = DEFAULT_NEG_THOUGHT_MULT,
    neg_action_mult: float = DEFAULT_NEG_ACTION_MULT,
    turn_close_id: int = SPECIAL_TOKEN_IDS["<turn|>"],
    eos_id: int = SPECIAL_TOKEN_IDS["<eos>"],
    channel_close_id: int = SPECIAL_TOKEN_IDS["<channel|>"],
    tool_call_open_id: int = SPECIAL_TOKEN_IDS["<|tool_call>"],
    max_closing_done_tokens: int = 8,
    extra_protocol_mask_indices: set[int] | None = None,
) -> tuple[list[int], list[float], list[int], dict[str, int]]:
    """Apply Gemma 4 RL safety guardrails on negative-advantage (`A_i < 0`) trajectories:

      1. Mask EVERY `<|channel>thought\\n` trigger span (via formatter spans AND subsequence match).
      2. Mask EVERY `<turn|>`, `<eos>`, and closing `Done.` / `final_content` protocol text.
      3. Dampen BOTH `REGION_THOUGHT_BODY (2)` by `neg_thought_mult` (`0.50x`) AND
         `REGION_ACTION (3)` by `neg_action_mult` (`0.50x`) symmetrically so `A < 0` updates
         never over-punish `edit_file` tool calls relative to reasoning tokens.
    """
    n = len(input_ids)
    if not (len(labels) == len(loss_mask) == len(region_ids) == n):
        raise ValueError("input_ids/labels/loss_mask/region_ids length mismatch")

    out_labels = [int(x) for x in labels]
    out_mask = [float(x) for x in loss_mask]
    out_reg = [int(x) for x in region_ids]

    stats = {
        "masked_thought_open_spans": 0,
        "masked_span_protocol_tokens": 0,
        "masked_turn_close_tokens": 0,
        "masked_closing_done_tokens": 0,
        "damped_thought_body_tokens": 0,
        "damped_action_tokens": 0,
    }
    if float(advantage) >= 0.0:
        return out_labels, out_mask, out_reg, stats

    # 1a. Span-based exact protocol masking (from formatter spans — immune to BPE boundary drift!)
    if extra_protocol_mask_indices:
        for idx in sorted(extra_protocol_mask_indices):
            if 0 <= idx < n and (out_labels[idx] != -100 or out_mask[idx] > 0.0):
                out_labels[idx] = -100
                out_mask[idx] = 0.0
                out_reg[idx] = REGION_MASKED
                stats["masked_span_protocol_tokens"] += 1

    # 1b. Subsequence belt-and-suspenders masking for `<|channel>thought\n`
    for s, e in find_subsequence_spans(input_ids, thought_open_ids):
        if any(out_labels[j] != -100 or out_mask[j] > 0.0 for j in range(s, e)):
            stats["masked_thought_open_spans"] += 1
        for j in range(s, e):
            out_labels[j] = -100
            out_mask[j] = 0.0
            out_reg[j] = REGION_MASKED

    # 2. Mask `<turn|>` and `<eos>`, plus short closing `Done.` before final `<turn|>`
    for i, tid in enumerate(input_ids):
        if tid in (turn_close_id, eos_id):
            if out_labels[i] != -100 or out_mask[i] > 0.0:
                stats["masked_turn_close_tokens"] += 1
            out_labels[i] = -100
            out_mask[i] = 0.0
            out_reg[i] = REGION_MASKED
            if tid == turn_close_id:
                j = i - 1
                while j >= max(0, i - max_closing_done_tokens - 1):
                    if input_ids[j] == tool_call_open_id:
                        break
                    if input_ids[j] == channel_close_id:
                        for k in range(j + 1, i):
                            if out_labels[k] != -100 or out_mask[k] > 0.0:
                                stats["masked_closing_done_tokens"] += 1
                            out_labels[k] = -100
                            out_mask[k] = 0.0
                            out_reg[k] = REGION_MASKED
                        break
                    j -= 1

    # 3. Dampen thought_body (`region == 2`) by `neg_thought_mult` AND action (`region == 3`) by `neg_action_mult`
    th_mult = float(neg_thought_mult)
    act_mult = float(neg_action_mult)
    for i in range(n):
        if out_labels[i] != -100 and out_mask[i] > 0.0:
            if out_reg[i] == REGION_THOUGHT_BODY:
                out_mask[i] = float(out_mask[i] * th_mult)
                stats["damped_thought_body_tokens"] += 1
            elif out_reg[i] == REGION_ACTION and abs(act_mult - 1.0) > 1e-9:
                out_mask[i] = float(out_mask[i] * act_mult)
                stats["damped_action_tokens"] += 1

    return out_labels, out_mask, out_reg, stats


def compute_record_active_weight_sum(record: Mapping[str, Any]) -> float:
    """Compute causal-shifted active `loss_mask` weight sum matching `g4lora.extract_active_positions`."""
    labels = record["labels"]
    mask = record.get("loss_mask", record.get("loss_weights")) or []
    regs = record["region_ids"]
    return float(
        sum(
            float(m)
            for lbl, m, r in zip(labels[1:], mask[1:], regs[1:])
            if int(lbl) != -100 and float(m) > 0.0 and int(r) > 0
        )
    )


def apply_group_negative_active_weight_cap(
    records: Sequence[dict[str, Any]],
    *,
    algo: str = "cispo",
) -> list[float]:
    """Per-group negative PG active-weight cap (CISPO / Dr.GRPO only; skipped for GSPO):
      1. Compute `W_pos_mean = mean(active_weight_i for A_i > 0)` from post-guard `loss_mask`.
      2. Scale every negative trajectory's (`A_i < 0`) `loss_mask` by exact float
         `s_i = min(1.0, W_pos_mean / W_neg_i)` (for `W_neg_i > 0`) without arbitrary `max(W_neg, 1.0)`
         distortion or 6-decimal rounding drift.
      3. NEVER modifies `kl_mask`, so KL restraint and health gates remain 100% unattenuated!

    Mutates `loss_mask`, `neg_weight_scale`, and `active_weight_sum` in-place on each record,
    returning the list of per-record scale factors aligned with `records`.
    """
    algo_norm = str(algo or "cispo").strip().lower()
    raw_weights = [compute_record_active_weight_sum(r) for r in records]
    if algo_norm == "gspo":
        for rec, w_i in zip(records, raw_weights):
            rec["neg_weight_scale"] = 1.0
            rec["active_weight_sum"] = round(float(w_i), 4)
        return [1.0] * len(records)

    pos_weights = [w for r, w in zip(records, raw_weights) if float(r.get("advantage", 0.0)) > 0.0 and w > 0.0]
    w_pos_mean = (sum(pos_weights) / float(len(pos_weights))) if pos_weights else None

    scales: list[float] = []
    for rec, w_i in zip(records, raw_weights):
        adv = float(rec.get("advantage", 0.0))
        if adv < 0.0 and w_pos_mean is not None and w_i > 0.0:
            s_i = min(1.0, float(w_pos_mean) / float(w_i))
        else:
            s_i = 1.0
        if s_i < 1.0:
            old_m = rec["loss_mask"]
            lbls = rec["labels"]
            regs = rec["region_ids"]
            new_m = []
            for m_val, lbl, reg in zip(old_m, lbls, regs):
                mf = float(m_val)
                if int(lbl) != -100 and mf > 0.0 and int(reg) > 0:
                    new_m.append(float(mf * s_i))
                else:
                    new_m.append(0.0)
            rec["loss_mask"] = new_m
            w_eff = compute_record_active_weight_sum(rec)
        else:
            w_eff = w_i
        rec["neg_weight_scale"] = float(s_i)
        rec["active_weight_sum"] = float(w_eff)
        scales.append(float(s_i))
    return scales


def compute_action_advantage_mass(records: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """Return `(action_adv_mass_pos, action_adv_mass_neg)` where each record contributes
    `|A_i| * sum(loss_mask[t] for active REGION_ACTION tokens)`."""
    pos_mass = 0.0
    neg_mass = 0.0
    for rec in records:
        adv = float(rec.get("advantage", 0.0))
        if adv == 0.0:
            continue
        lbls = rec.get("labels") or []
        msks = rec.get("loss_mask", rec.get("loss_weights")) or []
        regs = rec.get("region_ids") or []
        act_w = sum(
            float(m)
            for lbl, m, r in zip(lbls[1:], msks[1:], regs[1:])
            if int(lbl) != -100 and float(m) > 0.0 and int(r) == REGION_ACTION
        )
        if adv > 0.0:
            pos_mass += abs(adv) * act_w
        else:
            neg_mass += abs(adv) * act_w
    return round(pos_mass, 4), round(neg_mass, 4)


def assert_neg_thought_trigger_masked(
    record: Mapping[str, Any],
    *,
    thought_open_ids: Sequence[int] | None,
    turn_close_id: int = SPECIAL_TOKEN_IDS["<turn|>"],
    eos_id: int = SPECIAL_TOKEN_IDS["<eos>"],
) -> None:
    """Hard assertion invoked during both data build and Trainer load.

    Always verifies:
      * Valid finite non-negative `loss_mask` and `labels[j] == input_ids[j]` on every active token;
      * On `advantage < 0`: `<turn|>` and `<eos>` are ALWAYS masked (even if `thought_open_ids` is None),
        and every `<|channel>thought\\n` span is masked whenever `thought_open_ids` is provided.
    """
    ids = record["input_ids"]
    labels = record["labels"]
    mask = record.get("loss_mask", record.get("loss_weights"))
    if mask is None:
        raise AssertionError(f"{record.get('traj_id')}: missing loss_mask/loss_weights")
    if not (len(ids) == len(labels) == len(mask)):
        raise AssertionError(f"{record.get('traj_id')}: length mismatch")

    for j, (tid, lbl, mval) in enumerate(zip(ids, labels, mask)):
        mf = float(mval)
        if not math.isfinite(mf) or mf < 0.0:
            raise AssertionError(f"{record.get('traj_id')}: invalid loss_mask={mval} at pos={j}")
        if int(lbl) != -100 and int(lbl) != int(tid):
            raise AssertionError(
                f"{record.get('traj_id')}: label mismatch at pos={j} (label={lbl} != input_id={tid})"
            )

    # Whenever a shared/masked prefix is declared, require verified digest AND zero-gradient mask!
    spl = int(record.get("shared_prefix_len") or 0)
    if spl > 0:
        if spl >= len(ids):
            raise AssertionError(f"{record.get('traj_id')}: shared_prefix_len={spl} >= len(ids)={len(ids)}")
        psha = str(record.get("shared_prefix_sha256") or "")
        if len(psha) != 64:
            raise AssertionError(f"{record.get('traj_id')}: shared_prefix_len={spl} missing valid 64-hex shared_prefix_sha256")
        got_psha = sha256_int_list(ids[:spl])
        if got_psha != psha:
            raise AssertionError(f"{record.get('traj_id')}: shared_prefix_sha256 mismatch ({got_psha[:12]} != {psha[:12]})")
        if any(int(labels[j]) != -100 or float(mask[j]) > 0.0 for j in range(spl)):
            raise AssertionError(f"{record.get('traj_id')}: declared shared prefix [:spl] has unmasked tokens")

    adv = float(record.get("advantage", 0.0))
    if adv >= 0.0:
        return

    if thought_open_ids:
        for s, e in find_subsequence_spans(ids, thought_open_ids):
            for j in range(s, e):
                if int(labels[j]) != -100 or float(mask[j]) > 0.0:
                    raise AssertionError(
                        f"SAFETY VIOLATION in {record.get('traj_id')}: negative advantage ({adv}) "
                        f"has unmasked <|channel>thought\\n token at pos={j} (label={labels[j]}, mask={mask[j]})"
                    )
    for j, tid in enumerate(ids):
        if int(tid) in (turn_close_id, eos_id):
            if int(labels[j]) != -100 or float(mask[j]) > 0.0:
                raise AssertionError(
                    f"SAFETY VIOLATION in {record.get('traj_id')}: negative advantage ({adv}) "
                    f"has unmasked protocol close token {tid} at pos={j} (label={labels[j]}, mask={mask[j]})"
                )


# ----------------------------------------------------------------------------
# 4. Separate TIS Behavior Weights & Engine Replay Drift Diagnostics
# ----------------------------------------------------------------------------
def compute_logprob_drift_and_tis(
    old_logp_train: Sequence[float],
    other_logp_active: Sequence[float | None] | None,
    *,
    compute_tis: bool = False,
    tis_min: float = 0.5,
    tis_max: float = 2.0,
) -> tuple[list[float], list[float], dict[str, Any]]:
    """Compare `old_logp_train` against either true `behavior_logprobs` (`compute_tis=True`)
    or diagnostic `engine_replay_logprobs` (`compute_tis=False`, returning neutral TIS=1.0).

    Returns `(tis_weights, token_abs_diffs, record_stats)`.
    Exposes raw `token_abs_diffs` so the Trainer can compute true global token-level median drift!
    """
    n = len(old_logp_train)
    if n == 0 or other_logp_active is None or len(other_logp_active) != n:
        return [1.0] * n, [], {
            "coverage_frac": 0.0,
            "n_compared": 0,
            "median_abs_drift": None,
            "mean_abs_drift": None,
            "p95_abs_drift": None,
            "tis_clipped_frac": 0.0,
        }

    finite_vals = [float(x) for x in other_logp_active if x is not None and math.isfinite(float(x))]
    if not finite_vals or (len(finite_vals) >= 2 and all(v == 0.0 for v in finite_vals)):
        return [1.0] * n, [], {
            "coverage_frac": 0.0,
            "n_compared": 0,
            "median_abs_drift": None,
            "mean_abs_drift": None,
            "p95_abs_drift": None,
            "tis_clipped_frac": 0.0,
        }

    tis_out: list[float] = []
    abs_diffs: list[float] = []
    clipped_cnt = 0
    for lp_tr, lp_ot in zip(old_logp_train, other_logp_active):
        if lp_ot is None or not math.isfinite(float(lp_ot)) or float(lp_ot) > 1e-6:
            tis_out.append(1.0)
            continue
        diff = float(lp_tr) - float(lp_ot)
        abs_diffs.append(abs(diff))
        if compute_tis:
            raw_w = math.exp(max(-5.0, min(5.0, diff)))
            w = max(float(tis_min), min(float(tis_max), raw_w))
            if raw_w < float(tis_min) or raw_w > float(tis_max):
                clipped_cnt += 1
            tis_out.append(w)
        else:
            tis_out.append(1.0)

    if not abs_diffs:
        return tis_out, [], {
            "coverage_frac": 0.0,
            "n_compared": 0,
            "median_abs_drift": None,
            "mean_abs_drift": None,
            "p95_abs_drift": None,
            "tis_clipped_frac": 0.0,
        }

    s_diffs = sorted(abs_diffs)
    p95_idx = min(len(s_diffs) - 1, int(0.95 * len(s_diffs)))
    return tis_out, abs_diffs, {
        "coverage_frac": round(len(abs_diffs) / float(n), 4),
        "n_compared": len(abs_diffs),
        "median_abs_drift": round(float(statistics.median(s_diffs)), 6),
        "mean_abs_drift": round(sum(s_diffs) / float(len(s_diffs)), 6),
        "p95_abs_drift": round(float(s_diffs[p95_idx]), 6),
        "tis_clipped_frac": round(clipped_cnt / float(len(abs_diffs)), 4) if compute_tis else 0.0,
    }


def compute_tis_weights_and_drift(
    old_logp_train: Sequence[float],
    behavior_logp_active: Sequence[float | None] | None,
    *,
    tis_min: float = 0.5,
    tis_max: float = 2.0,
) -> tuple[list[float], dict[str, Any]]:
    """Backward-compatible helper computing TIS weights + drift stats."""
    tis, _, stats = compute_logprob_drift_and_tis(
        old_logp_train, behavior_logp_active, compute_tis=True, tis_min=tis_min, tis_max=tis_max
    )
    return tis, stats


# ----------------------------------------------------------------------------
# 5. Context-Faithful Candidate Preparation & Final RL Record Assembly
# ----------------------------------------------------------------------------
def prepare_rl_candidate_with_reason(
    rollout_rec: Mapping[str, Any],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    tools: Sequence[dict[str, Any]] | None = None,
    is_forked: bool = False,
    served_prefix_messages: Sequence[dict[str, Any]] | None = None,
    shared_prefix_turns: int = 0,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    admit_compacted: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Format a rollout into a context-faithful tokenized candidate BEFORE RLOO advantage calculation,
    returning `(candidate, "ok")` or `(None, <granular_reject_reason>)`.

    Context-fidelity guarantees (P0-6 / Round-2 P0-C):
      * Uncompacted rollout (`live_compaction_count == 0`): uses full `messages` and verifies
        `verify_prefix_equivalence` (`pe_rep.ok`).
      * Live-compacted rollout (`live_compaction_count > 0`):
        - REJECTED BY DEFAULT (`admit_compacted=False`) unless caller explicitly admits compacted rollouts.
        - Even when `admit_compacted=True`, REQUIRES `rollout_rec.get("compaction_context_verified") is True`
          (proving exact per-turn message-history prefix equality against EVERY accepted request,
          catching retained-tool-trimming even when the summary text did not change!), and masks
          ALL retained pre-compaction turns so ONLY verified post-mutation turns receive gradient.
      * Forked rollout (`is_forked=True`): rejects if live compaction overwrote the fork prefix;
        computes independent `served_prefix_len` & `served_prefix_sha256` directly from
        `served_prefix_messages` via `render_vllm_v0_19_1_prompt(..., add_generation_prompt=True)`.
    """
    tools_list = list(tools) if tools is not None else get_f2_5tool_declarations()
    comp_cnt = int(rollout_rec.get("live_compaction_count") or 0)
    used_comp = False
    mask_turns = 0
    expected_prefix_ids: list[int] | None = None
    expected_prefix_sha = ""

    if is_forked:
        if comp_cnt > 0:
            # Compaction invalidated the shared fork prefix boundary -> fail closed
            return None, "fork_invalidated_by_compaction"
        if served_prefix_messages is None:
            # Independent served prefix messages are mandatory for forked candidates
            return None, "fork_missing_served_prefix"
        msgs = list(rollout_rec.get("messages") or [])
        mask_turns = int(shared_prefix_turns)
        if mask_turns <= 0:
            return None, "fork_non_positive_prefix_turns"
        rendered_pre = render_vllm_v0_19_1_prompt(
            list(served_prefix_messages),
            tools=tools_list,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        expected_prefix_ids = list(tokenizer.encode(rendered_pre))
        expected_prefix_sha = sha256_int_list(expected_prefix_ids)
    elif comp_cnt > 0:
        if not bool(admit_compacted):
            return None, "compaction_disabled"
        if rollout_rec.get("compaction_context_verified") is not True:
            return None, "compaction_unverified"
        live_msgs = rollout_rec.get("final_live_messages")
        post_comp_turns = int(rollout_rec.get("post_last_compaction_assistant_turns") or 0)
        if not isinstance(live_msgs, list) or len(live_msgs) < 3 or post_comp_turns <= 0:
            return None, "compaction_zero_post_turns"
        total_live_asst = sum(1 for m in live_msgs if m.get("role") == "assistant")
        retained_pre_comp_asst = total_live_asst - post_comp_turns
        if retained_pre_comp_asst < 0 or post_comp_turns <= 0:
            return None, "compaction_zero_post_turns"
        # Mask ALL retained pre-compaction turns in live_msgs so no old turn is trained on a rewritten summary!
        msgs = list(live_msgs)
        mask_turns = retained_pre_comp_asst
        used_comp = True
        # Independently compute exact served prefix ending right before the first post-compaction assistant turn
        asst_idxs = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if mask_turns > 0 and mask_turns < len(asst_idxs):
            first_post_msg_idx = asst_idxs[mask_turns]
            rendered_pre = render_vllm_v0_19_1_prompt(
                msgs[:first_post_msg_idx],
                tools=tools_list,
                enable_thinking=True,
                add_generation_prompt=True,
            )
            expected_prefix_ids = list(tokenizer.encode(rendered_pre))
            expected_prefix_sha = sha256_int_list(expected_prefix_ids)
    else:
        if bool(rollout_rec.get("call_prefix_mutated")):
            # Uncompacted live prompt messages mutated across turns -> fail closed
            return None, "call_prefix_mutated"
        msgs = list(rollout_rec.get("messages") or [])
        if bool(rollout_rec.get("mask_turn_0")):
            mask_turns = 1

    if not msgs:
        return None, "empty_messages"

    fmt = format_trajectory(
        msgs,
        tools=tools_list,
        tokenizer=tokenizer,
        enable_thinking=True,
        w_thought=1.0,
        mask_until_assistant_turn=mask_turns,
        include_trailing_newline=True,
        apply_step_error_masking=False,
        patch=str(rollout_rec.get("patch") or ""),
        use_served_prompt_for_masked_prefix=(mask_turns > 0),
    )

    # Local prefix-equivalence check on active turns (no silent AttributeError swallowing!)
    pe_rep = verify_prefix_equivalence(
        msgs,
        tools=tools_list,
        tokenizer=tokenizer,
        enable_thinking=True,
        start_assistant_turn=mask_turns,
        packed_example=fmt,
    )
    if not pe_rep.ok:
        return None, "prefix_equiv_mismatch"

    if len(fmt.input_ids) > max_seq_len:
        return None, "len_gt_max_seq"
    if len(fmt.input_ids) < 2:
        return None, "len_lt_2"
    if not any(lbl != -100 and float(w) > 0.0 for lbl, w in zip(fmt.labels, fmt.loss_weights)):
        return None, "zero_active_tokens"

    # Independent served prefix verification (NOT circular!)
    served_prefix_len = 0
    if expected_prefix_ids is not None:
        served_prefix_len = len(expected_prefix_ids)
        if list(fmt.input_ids[:served_prefix_len]) != expected_prefix_ids:
            return None, "served_prefix_id_mismatch"
        if any(fmt.labels[i] != -100 or fmt.loss_weights[i] > 0.0 for i in range(served_prefix_len)):
            return None, "served_prefix_unmasked"
    elif mask_turns > 0:
        # Compute prefix independently from messages before first active assistant turn
        asst_idxs = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if mask_turns >= len(asst_idxs):
            return None, "mask_turns_ge_assistant_turns"
        rendered_pre = render_vllm_v0_19_1_prompt(
            msgs[: asst_idxs[mask_turns]],
            tools=tools_list,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        expected_prefix_ids = list(tokenizer.encode(rendered_pre))
        served_prefix_len = len(expected_prefix_ids)
        expected_prefix_sha = sha256_int_list(expected_prefix_ids)
        if list(fmt.input_ids[:served_prefix_len]) != expected_prefix_ids:
            return None, "served_prefix_id_mismatch"
        if any(fmt.labels[i] != -100 or fmt.loss_weights[i] > 0.0 for i in range(served_prefix_len)):
            return None, "served_prefix_unmasked"

    proto_indices = _compute_span_masked_token_indices(
        tokenizer,
        fmt.text,
        fmt.spans,
        frozenset({"thought_open", "thought_empty", "model_close", "final_turn_close", "final_text"}),
        len(fmt.input_ids),
    )
    if proto_indices is None:
        return None, "proto_span_alignment_failed"

    return {
        "fmt": fmt,
        "used_live_compacted_view": bool(used_comp),
        "is_forked": bool(is_forked),
        "shared_prefix_len": int(served_prefix_len),
        "shared_prefix_sha256": expected_prefix_sha,
        "mask_until_assistant_turn": int(mask_turns),
        "protocol_span_indices": proto_indices,
    }, "ok"


def prepare_rl_candidate_from_rollout(
    rollout_rec: Mapping[str, Any],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    tools: Sequence[dict[str, Any]] | None = None,
    is_forked: bool = False,
    served_prefix_messages: Sequence[dict[str, Any]] | None = None,
    shared_prefix_turns: int = 0,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    admit_compacted: bool = False,
) -> dict[str, Any] | None:
    """Backward-compatible wrapper returning candidate dict or `None`."""
    cand, _reason = prepare_rl_candidate_with_reason(
        rollout_rec,
        tokenizer=tokenizer,
        tools=tools,
        is_forked=is_forked,
        served_prefix_messages=served_prefix_messages,
        shared_prefix_turns=shared_prefix_turns,
        max_seq_len=max_seq_len,
        admit_compacted=admit_compacted,
    )
    return cand


def finalize_rl_record_from_candidate(
    rollout_rec: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    iter_idx: int,
    group_id: str,
    traj_id: str,
    reward_info: Mapping[str, Any],
    advantage: float,
    thought_open_ids: Sequence[int],
    neg_thought_mult: float = DEFAULT_NEG_THOUGHT_MULT,
    neg_action_mult: float = DEFAULT_NEG_ACTION_MULT,
    behavior_logprobs_seq: Sequence[float | None] | None = None,
    engine_replay_logprobs_seq: Sequence[float | None] | None = None,
    algo: str | None = None,
) -> dict[str, Any] | None:
    """Apply sign-dependent Gemma 4 guardrails & emit final `rl_batch_iter_k.jsonl.gz` record."""
    fmt = candidate["fmt"]
    labels, loss_mask, region_ids, guard_stats = apply_negative_advantage_safety_guards(
        fmt.input_ids,
        fmt.labels,
        fmt.loss_weights,
        fmt.region_ids,
        advantage=float(advantage),
        thought_open_ids=thought_open_ids,
        neg_thought_mult=float(neg_thought_mult),
        neg_action_mult=float(neg_action_mult),
        extra_protocol_mask_indices=candidate.get("protocol_span_indices"),
    )

    # Build unattenuated KL/health mask from PRE-DAMPING eligibility (`fmt.loss_weights > 0`)
    # intersected with post-protocol-mask labels (`labels != -100` & `region_ids > 0`), so even
    # zero/tiny PG multipliers NEVER drop KL support!
    kl_mask = [
        1.0 if (int(lbl) != -100 and float(orig_w) > 0.0 and int(r) > 0) else 0.0
        for lbl, orig_w, r in zip(labels, fmt.loss_weights, region_ids)
    ]

    n_active = sum(
        1
        for lbl, m, km, r in zip(labels[1:], loss_mask[1:], kl_mask[1:], region_ids[1:])
        if lbl != -100 and (m > 0.0 or km > 0.0) and r > 0
    )
    if n_active == 0:
        return None

    thought_tok_cnt = sum(
        1
        for lbl, m, km, r in zip(labels[1:], loss_mask[1:], kl_mask[1:], region_ids[1:])
        if lbl != -100 and (m > 0.0 or km > 0.0) and r == REGION_THOUGHT_BODY
    )
    action_tok_cnt = sum(
        1
        for lbl, m, km, r in zip(labels[1:], loss_mask[1:], kl_mask[1:], region_ids[1:])
        if lbl != -100 and (m > 0.0 or km > 0.0) and r == REGION_ACTION
    )

    def _norm_lp_seq(seq: Sequence[float | None] | None) -> list[float | None] | None:
        if seq is None or len(seq) != len(fmt.input_ids):
            return None
        return [round(float(x), 6) if (x is not None and math.isfinite(float(x))) else None for x in seq]

    rec: dict[str, Any] = {
        "record_type": "rl_traj",
        "iter": int(iter_idx),
        "task_id": str(rollout_rec.get("instance_id") or ""),
        "repo": str(rollout_rec.get("repo") or ""),
        "group_id": str(group_id),
        "traj_id": str(traj_id),
        "resolved": bool((reward_info.get("audit_flags") or {}).get("pytest_pass", False)),
        "is_forked": bool(candidate["is_forked"]),
        "shared_prefix_len": int(candidate["shared_prefix_len"]),
        "shared_prefix_sha256": str(candidate.get("shared_prefix_sha256") or ""),
        "used_live_compacted_view": bool(candidate["used_live_compacted_view"]),
        "reward_raw": float(reward_info["reward_raw"]),
        "reward_penalty": float(reward_info["reward_penalty"]),
        "reward_total": float(reward_info["reward_total"]),
        "advantage": float(advantage),
        "n_active_tokens": int(n_active),
        "thought_tokens": int(thought_tok_cnt),
        "action_tokens": int(action_tok_cnt),
        "input_ids": list(fmt.input_ids),
        "labels": labels,
        "region_ids": region_ids,
        "loss_mask": [float(x) for x in loss_mask],
        "kl_mask": kl_mask,
        "behavior_logprobs": _norm_lp_seq(behavior_logprobs_seq),
        "engine_replay_logprobs": _norm_lp_seq(engine_replay_logprobs_seq),
        "audit_flags": dict(reward_info["audit_flags"]),
        "guard_stats": guard_stats,
    }
    if algo is not None and str(algo).strip():
        rec["algo"] = str(algo).strip().lower()
    assert_neg_thought_trigger_masked(rec, thought_open_ids=thought_open_ids)
    return rec


def build_rl_record_from_rollout(
    rollout_rec: Mapping[str, Any],
    *,
    iter_idx: int,
    group_id: str,
    traj_id: str,
    reward_info: Mapping[str, Any],
    advantage: float,
    tokenizer: Gemma4TokenizerWrapper,
    thought_open_ids: Sequence[int] | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    is_forked: bool = False,
    served_prefix_messages: Sequence[dict[str, Any]] | None = None,
    shared_prefix_turns: int = 0,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    admit_compacted: bool = False,
    neg_thought_mult: float = DEFAULT_NEG_THOUGHT_MULT,
    neg_action_mult: float = DEFAULT_NEG_ACTION_MULT,
    behavior_logprobs_seq: Sequence[float | None] | None = None,
    engine_replay_logprobs_seq: Sequence[float | None] | None = None,
    algo: str | None = None,
) -> dict[str, Any] | None:
    """Convenience single-step wrapper (prepare candidate + finalize with guardrails)."""
    th_open = list(thought_open_ids) if thought_open_ids is not None else get_thought_open_token_ids(tokenizer)
    cand = prepare_rl_candidate_from_rollout(
        rollout_rec,
        tokenizer=tokenizer,
        tools=tools,
        is_forked=is_forked,
        served_prefix_messages=served_prefix_messages,
        shared_prefix_turns=shared_prefix_turns,
        max_seq_len=max_seq_len,
        admit_compacted=admit_compacted,
    )
    if cand is None:
        return None
    return finalize_rl_record_from_candidate(
        rollout_rec,
        cand,
        iter_idx=iter_idx,
        group_id=group_id,
        traj_id=traj_id,
        reward_info=reward_info,
        advantage=advantage,
        thought_open_ids=th_open,
        neg_thought_mult=neg_thought_mult,
        neg_action_mult=neg_action_mult,
        behavior_logprobs_seq=behavior_logprobs_seq,
        engine_replay_logprobs_seq=engine_replay_logprobs_seq,
        algo=algo,
    )


# ----------------------------------------------------------------------------
# 6. Interleaved Hybrid `bco_local` Extraction (Uncompacted & Redline-Clean)
# ----------------------------------------------------------------------------
def extract_rl_bco_local_records(
    rollouts_with_rewards: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    iter_idx: int,
    tokenizer: Gemma4TokenizerWrapper,
    thought_open_ids: Sequence[int] | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    min_active_weight: float = DEFAULT_BCO_MIN_ACTIVE_WEIGHT,
    w_thought: float = 0.20,
    max_total_bco: int = 48,
) -> list[dict[str, Any]]:
    """Extract balanced, strictly interleaved `(-1, +1, -1, +1, ...)` `bco_local` records.

    Skips infra-failed, clairvoyant, and live-compacted rollouts (avoiding raw-history mismatch),
    and returns empty list if either polarity is absent (preventing single-polarity bias).
    """
    tools_list = list(tools) if tools is not None else get_f2_5tool_declarations()
    th_open = list(thought_open_ids) if thought_open_ids is not None else get_thought_open_token_ids(tokenizer)
    tc_tok_id = SPECIAL_TOKEN_IDS["<|tool_call>"]

    def _serialize_turn(
        msgs: Sequence[dict[str, Any]],
        turn_idx: int,
        bco_label: int,
        sample_id: str,
        task_id: str,
        fault_kind: str,
    ) -> dict[str, Any] | None:
        turn_recs = extract_assistant_turn_records(msgs)
        if turn_idx < 0 or turn_idx >= len(turn_recs):
            return None
        trec = turn_recs[turn_idx]
        msg_idx = trec["message_index"]
        msg = trec["message"]
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return None

        served_prompt = render_vllm_v0_19_1_prompt(
            msgs[:msg_idx], tools=tools_list, enable_thinking=True, add_generation_prompt=True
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
                    0.0 if masked else float(weight),
                    turn_idx,
                    REGION_MASKED if masked else reg,
                )
            )
            cursor += len(seg)

        rs = str(msg.get("reasoning") or "")
        if rs:
            if bco_label == -1:
                _emit(DEFAULT_THOUGHT_OPEN_STR, "thought_open", True, 0.0, REGION_MASKED)
            else:
                _emit(DEFAULT_THOUGHT_OPEN_STR, "thought_open", False, 1.0, REGION_STRUCT)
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

        input_ids, labels, loss_weights, region_ids = _map_spans_to_tokens(tokenizer, "".join(chunks), spans)
        if len(input_ids) > max_seq_len or len(input_ids) < 2:
            return None
        served_ids = tokenizer.encode(served_prompt)
        if input_ids[: len(served_ids)] != served_ids or any(l != -100 for l in labels[: len(served_ids)]):
            return None

        if bco_label == -1:
            p_len = len(served_ids)
            if input_ids[p_len : p_len + len(th_open)] == th_open:
                for k_o in range(p_len, p_len + len(th_open)):
                    labels[k_o] = -100
                    loss_weights[k_o] = 0.0
                    region_ids[k_o] = REGION_MASKED
            active_ids = [
                tid for tid, lbl, lw in zip(input_ids[1:], labels[1:], loss_weights[1:]) if lbl != -100 and lw > 0.0
            ]
            if tc_tok_id not in active_ids:
                return None

        w_sum = sum(float(w) for lbl, w in zip(labels[1:], loss_weights[1:]) if lbl != -100 and w > 0.0)
        if w_sum < min_active_weight:
            return None
        return {
            "record_type": "bco_local",
            "iter": int(iter_idx),
            "sample_id": sample_id,
            "task_id": task_id,
            "bco_label": int(bco_label),
            "sample_weight": 1.0,
            "fault_kind": fault_kind,
            "active_weight_sum": round(w_sum, 4),
            "input_ids": input_ids,
            "labels": labels,
            "loss_weights": [round(float(w), 6) for w in loss_weights],
            "region_ids": region_ids,
        }

    negs: list[dict[str, Any]] = []
    poss: list[dict[str, Any]] = []

    for r_idx, (rollout, rinfo) in enumerate(rollouts_with_rewards):
        if rinfo.get("is_infra_invalid"):
            continue
        if int(rollout.get("live_compaction_count") or 0) > 0:
            # Avoid conditioning BCO turns on raw uncompacted history after live compaction
            continue
        flags = rinfo.get("audit_flags") or {}
        if flags.get("has_clairvoyance"):
            continue
        msgs = list(rollout.get("messages") or [])
        tid = str(rollout.get("instance_id") or f"task_{r_idx}")
        # Never extract `malformed_or_repeated_edit_file` into BCO negatives (causes edit_file suppression!)
        fault_turns = [
            (ti, fk)
            for (ti, fk) in (rinfo.get("_fault_turns") or [])
            if str(fk) != "malformed_or_repeated_edit_file"
        ]

        try:
            if (not flags.get("pytest_pass")) and fault_turns:
                t_i, fkind = fault_turns[0]
                rec = _serialize_turn(
                    msgs, t_i, -1, f"rl_bco_neg_i{iter_idx}_{tid}_{r_idx}_t{t_i}", tid, fkind
                )
                if rec is not None:
                    negs.append(rec)
            elif flags.get("clean_pass") and not flags.get("redline_violated"):
                turn_recs = extract_assistant_turn_records(msgs)
                for t_i, trec in enumerate(turn_recs):
                    if any(
                        is_repo_edit_call(st["name"], st["arguments"]) and st["info"].get("status") == "ok"
                        for st in trec["steps"]
                    ):
                        rec = _serialize_turn(
                            msgs, t_i, +1, f"rl_bco_pos_i{iter_idx}_{tid}_{r_idx}_t{t_i}", tid, "clean_source_edit"
                        )
                        if rec is not None:
                            poss.append(rec)
                        break
        except Exception:
            # Isolate single malformed tool-call/message rollout so it never aborts the batch
            continue

    half = max(1, int(max_total_bco) // 2)
    n_each = min(len(negs), len(poss), half)
    if n_each == 0:
        # Never emit single-polarity BCO records that skew the EMA midpoint
        return []
    interleaved: list[dict[str, Any]] = []
    for neg_r, pos_r in zip(negs[:n_each], poss[:n_each]):
        interleaved.append(neg_r)
        interleaved.append(pos_r)
    return interleaved


def load_rl_config(config_path: str | Path | None = None) -> dict[str, Any]:
    p = Path(config_path) if config_path else (RL_DIR / "rl_config.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)
