#!/usr/bin/env python3
"""Exact ADK 1.36.1 Post-Compaction Continuation Slicer & Partition-of-Unity Disjoint Splitter.

Replicates ADK EventsCompactionConfig(15, 2, 14336, 5) directly via google.adk:
  - Uses _safe_token_compaction_split_index(..., event_retention_size=5) to split
    without orphaning tool calls/responses.
  - Uses LlmEventSummarizer._format_events_for_prompt (note: ADK reads ALL part.text
    INCLUDING part.thought=True, so thought-internalized CONTRACT:/STATE: lines are
    100% preserved in the summary without visible breadcrumb turn-breaking!).
  - Runs _process_compaction_events + _get_contents(..., agent_name='swe_agent')
    producing exact user-role text:
        For context:
        [model] said: <summary>
    followed by the 5 retained events.
  - Renders the masked `For context:` + retained prefix directly with
    `render_vllm_v0_19_1_prompt(..., add_generation_prompt=True)` (all -100),
    guaranteeing 100% `verify_prefix_equivalence == True` on continuation turns!
  - Implements `slice_trajectory_disjoint()` (Partition-of-Unity):
      * Trajectories never exceeding 14,336 prompt tokens -> 1 unsplit segment [0, T)
      * Trajectories exceeding 14,336 at turn T_split -> 2 strictly disjoint segments:
        Segment_pre supervising [0, T_split) and Segment_post supervising [T_split, T),
        eliminating 2x tail repetition completely!
"""
from __future__ import annotations

import argparse
import json
import re
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

if TYPE_CHECKING:
    from google.adk.events.event import Event
    from google.genai import types as genai_types

from q4_swe_lab.data.trajectory_formatter import (
    FormattedExample,
    Gemma4TokenizerWrapper,
    assert_example_active_prefix_equivalence,
    build_breadcrumb_segment_examples,
    count_patch_changed_lines,
    extract_assistant_turn_records,
    extract_patch_files,
    format_trajectory,
    get_c1_tool_declarations,
    is_synthetic_stub_trajectory,
    normalize_tool_role_messages,
    render_vllm_v0_19_1_prompt,
    resolve_trajectory_patch,
    verify_prefix_equivalence,
)

DEFAULT_COMPACTION_TOKEN_THRESHOLD = 14_336
DEFAULT_EVENT_RETENTION_SIZE = 5
DEFAULT_AGENT_NAME = "swe_agent"

SUMMARY_PROMPT_SIGNATURES: tuple[str, ...] = (
    "The following is a conversation history between a user and an AI agent. Please summarize the conversation",
    "Please summarize the conversation, focusing on key information and decisions made",
)


def is_summary_request(item: dict[str, Any] | Sequence[dict[str, Any]]) -> bool:
    """Detect ADK LlmEventSummarizer internal summary calls (for --skip-kinds summary)."""
    if isinstance(item, dict):
        kind = str(item.get("kind") or item.get("request_kind") or "").strip().lower()
        if kind == "summary":
            return True
        if "messages" in item and isinstance(item["messages"], list):
            messages = item["messages"]
        elif isinstance(item.get("request"), dict) and isinstance(
            item["request"].get("messages"), list
        ):
            messages = item["request"]["messages"]
        else:
            messages = [item]
    else:
        messages = list(item)

    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            text = "\n".join(
                str(p.get("text") or "")
                for p in content
                if isinstance(p, dict)
            )
        else:
            text = str(content or "")
        for sig in SUMMARY_PROMPT_SIGNATURES:
            if sig in text:
                return True
    return False


def filter_records_by_skip_kinds(
    records: Sequence[dict[str, Any]],
    skip_kinds: Sequence[str] = ("summary",),
) -> list[dict[str, Any]]:
    """Filter captured request/trajectory records according to --skip-kinds."""
    skip_set = {k.strip().lower() for k in skip_kinds if k.strip()}
    kept: list[dict[str, Any]] = []
    for rec in records:
        rec_kind = str(rec.get("kind") or rec.get("request_kind") or "").strip().lower()
        if rec_kind and rec_kind in skip_set:
            continue
        if "summary" in skip_set and is_summary_request(rec):
            continue
        kept.append(rec)
    return kept


def _parse_args_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _parse_resp_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return {"result": raw}
    return {"result": str(raw or "")}


def messages_to_adk_events(
    messages: Sequence[dict[str, Any]],
    *,
    agent_name: str = DEFAULT_AGENT_NAME,
    start_timestamp: float = 1000.0,
) -> list["Event"]:
    """Convert OpenAI-format non-system messages into authentic ADK Event objects."""
    from google.adk.events.event import Event
    from google.genai import types as genai_types

    norm_msgs = normalize_tool_role_messages(messages)
    events: list[Event] = []
    ts = float(start_timestamp)
    call_name_by_id: dict[str, str] = {}
    auto_id = 0

    for msg in norm_msgs:
        role = msg.get("role")
        if role in ("system", "developer"):
            continue
        ts += 1.0

        if role == "user":
            text = str(msg.get("content") or "")
            events.append(
                Event(
                    author="user",
                    timestamp=ts,
                    invocation_id=f"inv_{int(ts)}",
                    content=genai_types.Content(
                        role="user", parts=[genai_types.Part(text=text)]
                    ),
                )
            )
            continue

        if role == "assistant":
            parts: list[genai_types.Part] = []
            reasoning = msg.get("reasoning") or msg.get("reasoning_content")
            if reasoning:
                parts.append(genai_types.Part(text=str(reasoning), thought=True))
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                parts.append(genai_types.Part(text=content))
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                auto_id += 1
                cid = str(tc.get("id") or f"call_{auto_id}")
                cname = str(fn.get("name") or "unknown")
                call_name_by_id[cid] = cname
                parts.append(
                    genai_types.Part(
                        function_call=genai_types.FunctionCall(
                            id=cid,
                            name=cname,
                            args=_parse_args_dict(fn.get("arguments")),
                        )
                    )
                )
            events.append(
                Event(
                    author=agent_name,
                    timestamp=ts,
                    invocation_id=f"inv_{int(ts)}",
                    content=genai_types.Content(role="model", parts=parts),
                )
            )
            continue

        if role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            cname = str(msg.get("name") or call_name_by_id.get(cid) or "unknown")
            resp_dict = _parse_resp_dict(msg.get("content"))
            events.append(
                Event(
                    author="user",
                    timestamp=ts,
                    invocation_id=f"inv_{int(ts)}",
                    content=genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(
                                function_response=genai_types.FunctionResponse(
                                    id=cid or None,
                                    name=cname,
                                    response=resp_dict,
                                )
                            )
                        ],
                    ),
                )
            )

    return events


def adk_contents_to_openai_messages(
    contents: Sequence["genai_types.Content"],
) -> list[dict[str, Any]]:
    """Convert ADK Content list (post-compaction) back into OpenAI-format messages."""
    out: list[dict[str, Any]] = []
    auto_id = 0

    for content in contents:
        role = content.role or "user"
        parts = list(content.parts or [])
        func_resps = [p for p in parts if p.function_response is not None]
        if func_resps:
            for p in func_resps:
                fr = p.function_response
                assert fr is not None
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": fr.id or "",
                        "name": fr.name or "unknown",
                        "content": json.dumps(fr.response, ensure_ascii=False),
                    }
                )
            continue

        if role == "user":
            text_parts = [p.text for p in parts if p.text is not None and not p.thought]
            out.append({"role": "user", "content": "\n".join(text_parts)})
        else:
            thoughts = [p.text for p in parts if p.thought and p.text]
            texts = [
                p.text
                for p in parts
                if p.text is not None and not p.thought and p.function_call is None
            ]
            tcs = []
            for p in parts:
                if p.function_call is not None:
                    fc = p.function_call
                    auto_id += 1
                    tcs.append(
                        {
                            "id": fc.id or f"call_ret_{auto_id}",
                            "type": "function",
                            "function": {
                                "name": fc.name or "unknown",
                                "arguments": dict(fc.args or {}),
                            },
                        }
                    )
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(texts).strip() or None,
            }
            if thoughts:
                msg["reasoning"] = "\n".join(thoughts)
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)

    return out


def default_offline_breadcrumb_summarizer(formatted_history: str) -> str:
    """Offline fallback summarizer extracting thought-internalized CONTRACT:/STATE: milestones.

    Note: In production single-GPU 96GB synthesis, pass a real Gemma 4 31B callback via `summarizer_fn`.
    """
    expanded = (formatted_history or "").replace("\\n", "\n")
    lines = [ln.strip() for ln in expanded.splitlines() if ln.strip()]
    breadcrumbs: list[str] = []
    for ln in lines:
        for tag in ("CONTRACT:", "STATE:"):
            pos = ln.find(tag)
            if pos != -1:
                breadcrumbs.append(ln[pos:].strip())
                break
    if breadcrumbs:
        return (
            "Summary of prior investigation and workspace state:\n"
            + "\n".join(f"- {b}" for b in breadcrumbs[-6:])
        )
    snippet = " ".join(lines[:3])[:400]
    return f"Prior workspace exploration completed. Key context: {snippet}"


@dataclass
class CompactionSliceResult:
    compaction_split_event_index: int
    compacted_event_count: int
    retained_event_count: int
    retained_assistant_turns: int
    post_compaction_assistant_turns: int
    summary_text: str
    compaction_user_message: str
    messages: list[dict[str, Any]]
    formatted: FormattedExample


@dataclass
class DisjointSegment:
    segment_kind: str  # "full_uncompacted" | "disjoint_pre_compaction" | "disjoint_post_compaction"
    supervised_turn_start: int  # inclusive original assistant turn index
    supervised_turn_end: int  # exclusive original assistant turn index
    task_weight: float
    messages: list[dict[str, Any]]
    formatted: FormattedExample
    compaction_meta: dict[str, Any]


def build_compaction_slice(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    compaction_after_assistant_turn: int | None = None,
    event_retention_size: int = DEFAULT_EVENT_RETENTION_SIZE,
    agent_name: str = DEFAULT_AGENT_NAME,
    summarizer_fn: Callable[[str], str] | None = None,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    w_thought: float | None = None,
    patch: str = "",
) -> CompactionSliceResult:
    """Create an exact ADK post-compaction continuation training slice.

    Renders the masked `For context:` + retained prefix directly via
    `render_vllm_v0_19_1_prompt(..., add_generation_prompt=True)` (all -100),
    supervising ONLY `[compaction_after_assistant_turn, T)` with 100% prefix equivalence!
    """
    from google.adk.apps.compaction import _safe_token_compaction_split_index
    from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
    from google.adk.events.event import Event
    from google.adk.events.event_actions import EventActions, EventCompaction
    from google.adk.flows.llm_flows.contents import (
        _get_contents,
        _present_other_agent_message,
        _process_compaction_events,
    )
    from google.genai import types as genai_types

    if is_summary_request(messages):
        raise ValueError("Cannot slice a summary-kind request (--skip-kinds summary).")

    norm_msgs = normalize_tool_role_messages(messages)
    system_msgs = [m for m in norm_msgs if m.get("role") in ("system", "developer")]
    body_msgs = [m for m in norm_msgs if m.get("role") not in ("system", "developer")]

    asst_positions = [i for i, m in enumerate(body_msgs) if m.get("role") == "assistant"]
    if len(asst_positions) < 4:
        raise ValueError(
            f"Trajectory too short for compaction slicing (assistant_turns={len(asst_positions)} < 4)."
        )

    if compaction_after_assistant_turn is None:
        compaction_after_assistant_turn = max(3, int(len(asst_positions) * 0.6))
    if compaction_after_assistant_turn >= len(asst_positions):
        compaction_after_assistant_turn = len(asst_positions) - 1

    first_post_msg_idx = asst_positions[compaction_after_assistant_turn]
    prefix_body = body_msgs[:first_post_msg_idx]
    continuation_body = body_msgs[first_post_msg_idx:]

    # 1. Convert prefix into real ADK Events and run ADK's _safe_token_compaction_split_index
    prefix_events = messages_to_adk_events(prefix_body, agent_name=agent_name)
    split_idx = _safe_token_compaction_split_index(
        candidate_events=prefix_events,
        event_retention_size=event_retention_size,
    )
    if split_idx <= 0:
        raise ValueError(
            f"Not enough events ({len(prefix_events)}) before turn {compaction_after_assistant_turn} "
            f"to compact with event_retention_size={event_retention_size}."
        )

    events_to_compact = prefix_events[:split_idx]
    retained_events = prefix_events[split_idx:]

    # 2. Format compacted events using REAL LlmEventSummarizer._format_events_for_prompt
    formatted_for_summarizer = LlmEventSummarizer._format_events_for_prompt(
        None, events_to_compact  # type: ignore[arg-type]
    )
    summarize = summarizer_fn or default_offline_breadcrumb_summarizer
    summary_text = summarize(formatted_for_summarizer).strip()

    # 3. Build real ADK EventCompaction -> _process_compaction_events + _get_contents
    compaction_event = Event(
        author="user",
        timestamp=events_to_compact[-1].timestamp + 0.5,
        invocation_id="inv_compaction",
        actions=EventActions(
            compaction=EventCompaction(
                start_timestamp=events_to_compact[0].timestamp,
                end_timestamp=events_to_compact[-1].timestamp,
                compacted_content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text=summary_text)],
                ),
            )
        ),
    )

    combined_events = list(prefix_events) + [compaction_event]
    processed_events = _process_compaction_events(combined_events)
    assert processed_events[0].author == "model", "ADK contents.py:395 must set author='model'"
    presented = _present_other_agent_message(processed_events[0])
    assert presented is not None and presented.content is not None
    adk_contents = _get_contents(
        current_branch=None,
        events=combined_events,
        agent_name=agent_name,
        preserve_function_call_ids=True,
    )

    compacted_prefix_msgs = adk_contents_to_openai_messages(adk_contents)
    compaction_user_msg = str(compacted_prefix_msgs[0].get("content") or "")
    if not compaction_user_msg.startswith("For context:\n[model] said: "):
        raise AssertionError(
            f"Unexpected ADK compaction prefix: {compaction_user_msg[:120]!r}"
        )

    retained_asst_turns = sum(
        1 for m in compacted_prefix_msgs if m.get("role") == "assistant"
    )
    post_asst_turns = sum(1 for m in continuation_body if m.get("role") == "assistant")

    full_post_compaction_msgs = (
        list(system_msgs) + compacted_prefix_msgs + list(continuation_body)
    )
    t_decls = list(tools) if tools is not None else get_c1_tool_declarations()
    tok = tokenizer or Gemma4TokenizerWrapper()

    # Render `For context:` + retained prefix directly with render_vllm_v0_19_1_prompt (all -100)!
    formatted_ex = format_trajectory(
        full_post_compaction_msgs,
        tools=t_decls,
        tokenizer=tok,
        enable_thinking=True,
        w_thought=w_thought,
        mask_until_assistant_turn=retained_asst_turns,
        use_served_prompt_for_masked_prefix=True,
        patch=patch,
    )
    formatted_ex.curriculum_tier = "hard"

    return CompactionSliceResult(
        compaction_split_event_index=split_idx,
        compacted_event_count=len(events_to_compact),
        retained_event_count=len(retained_events),
        retained_assistant_turns=retained_asst_turns,
        post_compaction_assistant_turns=post_asst_turns,
        summary_text=summary_text,
        compaction_user_message=compaction_user_msg,
        messages=full_post_compaction_msgs,
        formatted=formatted_ex,
    )


def find_compaction_threshold_turn(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    token_threshold: int = DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    event_retention_size: int = DEFAULT_EVENT_RETENTION_SIZE,
    agent_name: str = DEFAULT_AGENT_NAME,
) -> int | None:
    """Find the earliest assistant turn `T_split` where served prompt tokens > `token_threshold`
    AND ADK `_safe_token_compaction_split_index` can validly split prefix events.
    """
    tok = tokenizer or Gemma4TokenizerWrapper()
    t_decls = list(tools) if tools is not None else get_c1_tool_declarations()
    norm_msgs = normalize_tool_role_messages(messages)
    body_msgs = [m for m in norm_msgs if m.get("role") not in ("system", "developer")]
    turn_recs = extract_assistant_turn_records(norm_msgs)
    body_asst_positions = [i for i, m in enumerate(body_msgs) if m.get("role") == "assistant"]

    if len(turn_recs) < 4:
        return None

    for t_idx, rec in enumerate(turn_recs):
        if t_idx < 2 or t_idx >= len(turn_recs):
            continue
        msg_idx = rec["message_index"]
        served_prompt = render_vllm_v0_19_1_prompt(
            norm_msgs[:msg_idx],
            tools=t_decls,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        n_prompt_toks = len(tok.encode(served_prompt))
        if n_prompt_toks <= token_threshold:
            continue

        from google.adk.apps.compaction import _safe_token_compaction_split_index

        body_cut = body_asst_positions[t_idx]
        prefix_events = messages_to_adk_events(body_msgs[:body_cut], agent_name=agent_name)
        split_idx = _safe_token_compaction_split_index(
            candidate_events=prefix_events,
            event_retention_size=event_retention_size,
        )
        if split_idx > 0:
            return t_idx

    return None


def _verify_or_segment_disjoint_piece(
    piece_msgs: list[dict[str, Any]],
    *,
    base_kind: str,
    base_weight: float,
    start_assistant_turn: int,
    orig_turn_offset: int,
    compaction_meta: dict[str, Any],
    tools: Sequence[dict[str, Any]],
    tokenizer: Gemma4TokenizerWrapper,
    w_thought: float | None,
    patch: str,
    curriculum_override: str | None = None,
    allow_breadcrumb_fallback: bool = True,
) -> list[DisjointSegment]:
    """Format a disjoint piece and strictly verify every supervised turn against `vllm_v0_19_1_gemma4.jinja`.

    If legacy visible content + tool_calls (or mid-trajectory user nudges) break single-pass
    equivalence, automatically segments at those boundaries via `build_breadcrumb_segment_examples`
    and re-asserts 100% prefix equivalence on every resulting sub-segment!
    """
    turn_recs = extract_assistant_turn_records(piece_msgs)
    total_piece_turns = len(turn_recs)
    ex = format_trajectory(
        piece_msgs,
        tools=tools,
        tokenizer=tokenizer,
        enable_thinking=True,
        w_thought=w_thought,
        mask_until_assistant_turn=start_assistant_turn,
        use_served_prompt_for_masked_prefix=(start_assistant_turn > 0),
        patch=patch,
    )
    if curriculum_override:
        ex.curriculum_tier = curriculum_override

    peq = verify_prefix_equivalence(
        piece_msgs,
        tools=tools,
        tokenizer=tokenizer,
        start_assistant_turn=start_assistant_turn,
        packed_example=ex,
    )
    if peq.ok:
        assert_example_active_prefix_equivalence(
            ex,
            piece_msgs,
            tools=tools,
            tokenizer=tokenizer,
            start_assistant_turn=start_assistant_turn,
            end_assistant_turn=total_piece_turns - 1,
        )
        return [
            DisjointSegment(
                segment_kind=base_kind,
                supervised_turn_start=orig_turn_offset + start_assistant_turn,
                supervised_turn_end=orig_turn_offset + total_piece_turns,
                task_weight=base_weight,
                messages=list(piece_msgs),
                formatted=ex,
                compaction_meta=dict(compaction_meta),
            )
        ]

    if not allow_breadcrumb_fallback:
        raise AssertionError(
            f"{base_kind} failed prefix equivalence: {peq.mismatches[:2]}"
        )

    bc_segs = build_breadcrumb_segment_examples(
        piece_msgs,
        tools=tools,
        tokenizer=tokenizer,
        enable_thinking=True,
        w_thought=w_thought,
        start_assistant_turn=start_assistant_turn,
        apply_step_error_masking=True,
        patch=patch,
    )
    if not bc_segs:
        raise ValueError(f"Failed to build prefix-equivalent segments for {base_kind}.")

    # Hard second-pass assertion on EVERY sub-segment!
    for seg in bc_segs:
        s_t, e_t = seg.metadata["segment_turn_range"]
        assert_example_active_prefix_equivalence(
            seg,
            piece_msgs,
            tools=tools,
            tokenizer=tokenizer,
            start_assistant_turn=s_t,
            end_assistant_turn=e_t,
        )
        if curriculum_override:
            seg.curriculum_tier = curriculum_override

    n_active = max(1, sum(1 for s in bc_segs if s.num_active_tokens > 0))
    per_w = base_weight / float(n_active)
    out: list[DisjointSegment] = []
    for sub_i, seg in enumerate(bc_segs):
        s_t, e_t = seg.metadata["segment_turn_range"]
        meta_copy = dict(compaction_meta)
        meta_copy["breadcrumb_subsegment_index"] = sub_i
        meta_copy["breadcrumb_subsegment_count"] = len(bc_segs)
        out.append(
            DisjointSegment(
                segment_kind=f"{base_kind}_bcseg{sub_i}" if len(bc_segs) > 1 else base_kind,
                supervised_turn_start=orig_turn_offset + s_t,
                supervised_turn_end=orig_turn_offset + e_t + 1,
                task_weight=per_w if seg.num_active_tokens > 0 else 0.0,
                messages=list(piece_msgs),
                formatted=seg,
                compaction_meta=meta_copy,
            )
        )
    return out


def slice_trajectory_disjoint(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    token_threshold: int = DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    event_retention_size: int = DEFAULT_EVENT_RETENTION_SIZE,
    agent_name: str = DEFAULT_AGENT_NAME,
    summarizer_fn: Callable[[str], str] | None = None,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    w_thought: float | None = None,
    patch: str = "",
    verify_equivalence: bool = True,
    allow_breadcrumb_fallback: bool = True,
) -> list[DisjointSegment]:
    """Partition-of-Unity disjoint trajectory slicer (100% prefix-equivalence enforced):

    - If trajectory never exceeds `token_threshold` (14,336): returns `full_uncompacted`
      supervising `[0, T)` with `task_weight = 1.0` (or breadcrumb-segmented sub-slices if
      legacy visible breadcrumbs are present, each verified 100% against `vllm_v0_19_1_gemma4.jinja`).
    - If trajectory exceeds `token_threshold` at turn `T_split`: splits into strictly
      non-overlapping `Segment_pre` `[0, T_split)` and `Segment_post` `[T_split, T)`.
    """
    if not verify_equivalence:
        raise ValueError(
            "verify_equivalence=False is forbidden: all Stage 1 segments must verify 100% prefix equivalence."
        )
    if is_summary_request(messages):
        raise ValueError("Cannot slice a summary-kind request (--skip-kinds summary).")

    tok = tokenizer or Gemma4TokenizerWrapper()
    t_decls = list(tools) if tools is not None else get_c1_tool_declarations()
    norm_msgs = normalize_tool_role_messages(messages)
    turn_recs = extract_assistant_turn_records(norm_msgs)
    total_turns = len(turn_recs)
    if total_turns == 0:
        raise ValueError("Trajectory contains 0 assistant turns.")

    t_split = find_compaction_threshold_turn(
        norm_msgs,
        tools=t_decls,
        tokenizer=tok,
        token_threshold=token_threshold,
        event_retention_size=event_retention_size,
        agent_name=agent_name,
    )

    # Case 1: Under 14,336 tokens -> keep full trajectory once (or segment legacy breadcrumbs)!
    if t_split is None:
        return _verify_or_segment_disjoint_piece(
            list(norm_msgs),
            base_kind="full_uncompacted",
            base_weight=1.0,
            start_assistant_turn=0,
            orig_turn_offset=0,
            compaction_meta={"compacted": False, "token_threshold": token_threshold},
            tools=t_decls,
            tokenizer=tok,
            w_thought=w_thought,
            patch=patch,
            allow_breadcrumb_fallback=allow_breadcrumb_fallback,
        )

    # Case 2: Exceeds 14,336 at T_split -> strictly disjoint Segment_pre [0, T_split) + Segment_post [T_split, T)
    split_msg_idx = turn_recs[t_split]["message_index"]
    pre_msgs = list(norm_msgs[:split_msg_idx])

    post_slice = build_compaction_slice(
        norm_msgs,
        tools=t_decls,
        compaction_after_assistant_turn=t_split,
        event_retention_size=event_retention_size,
        agent_name=agent_name,
        summarizer_fn=summarizer_fn,
        tokenizer=tok,
        w_thought=w_thought,
        patch=patch,
    )

    pre_segments = _verify_or_segment_disjoint_piece(
        pre_msgs,
        base_kind="disjoint_pre_compaction",
        base_weight=0.5,
        start_assistant_turn=0,
        orig_turn_offset=0,
        compaction_meta={
            "compacted": True,
            "t_split": t_split,
            "token_threshold": token_threshold,
        },
        tools=t_decls,
        tokenizer=tok,
        w_thought=w_thought,
        patch=patch,
        allow_breadcrumb_fallback=allow_breadcrumb_fallback,
    )
    post_segments = _verify_or_segment_disjoint_piece(
        post_slice.messages,
        base_kind="disjoint_post_compaction",
        base_weight=0.5,
        start_assistant_turn=post_slice.retained_assistant_turns,
        orig_turn_offset=t_split - post_slice.retained_assistant_turns,
        compaction_meta={
            "compacted": True,
            "t_split": t_split,
            "token_threshold": token_threshold,
            "compacted_event_count": post_slice.compacted_event_count,
            "retained_event_count": post_slice.retained_event_count,
            "retained_assistant_turns": post_slice.retained_assistant_turns,
            "post_compaction_assistant_turns": post_slice.post_compaction_assistant_turns,
            "summary_text": post_slice.summary_text,
        },
        tools=t_decls,
        tokenizer=tok,
        w_thought=w_thought,
        patch=patch,
        curriculum_override="hard",
        allow_breadcrumb_fallback=allow_breadcrumb_fallback,
    )
    return pre_segments + post_segments


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Partition-of-Unity ADK 14,336 disjoint compaction slicer for Stage 1 JSONL."
    )
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--skip-kinds",
        nargs="+",
        default=["summary"],
        help="Request/event kinds to skip (default: summary).",
    )
    parser.add_argument(
        "--token-threshold",
        type=int,
        default=DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    )
    parser.add_argument("--retention-size", type=int, default=DEFAULT_EVENT_RETENTION_SIZE)
    parser.add_argument("--w-thought", type=float, default=None)
    parser.add_argument(
        "--export-stage1",
        action="store_true",
        help="Export 100% prefix-verified tokenized Stage 1 contract records.",
    )
    parser.add_argument(
        "--allow-synthetic-stub",
        action="store_true",
        help="Test-only flag to allow synthetic stub trajectories.",
    )
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    filtered = filter_records_by_skip_kinds(rows, skip_kinds=args.skip_kinds)
    tok = Gemma4TokenizerWrapper()
    t_decls = get_c1_tool_declarations()
    written = 0
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as out_fh:
        for rec_i, rec in enumerate(filtered):
            if not args.allow_synthetic_stub and is_synthetic_stub_trajectory(rec):
                raise ValueError(
                    f"Record {rec.get('instance_id', rec_i)} has is_synthetic_stub=True; refusing export."
                )
            patch, patch_err = resolve_trajectory_patch(rec)
            if patch_err is not None:
                raise ValueError(
                    f"Record {rec.get('instance_id', rec_i)} patch conflict: {patch_err}"
                )
            if args.export_stage1 and rec.get("resolved") is True:
                if (
                    not patch.strip()
                    or count_patch_changed_lines(patch) <= 0
                    or len(extract_patch_files(patch)) == 0
                ):
                    raise ValueError(
                        f"Record {rec.get('instance_id', rec_i)} has resolved=True but empty/0-line patch."
                    )

            msgs = rec.get("messages") or []
            if not any(isinstance(m, dict) and m.get("role") == "assistant" for m in msgs):
                continue
            iid = str(rec.get("instance_id") or f"sample_{rec_i}")

            segments = slice_trajectory_disjoint(
                msgs,
                tools=t_decls,
                token_threshold=args.token_threshold,
                event_retention_size=args.retention_size,
                tokenizer=tok,
                w_thought=args.w_thought,
                patch=patch,
                verify_equivalence=True,
                allow_breadcrumb_fallback=True,
            )

            for seg_i, seg in enumerate(segments):
                if seg.formatted.num_active_tokens == 0:
                    continue
                if args.export_stage1:
                    payload = seg.formatted.to_stage1_record(
                        sample_id=f"{iid}__{seg.segment_kind}_{seg_i}",
                        instance_id=iid,
                        task_weight=seg.task_weight,
                    )
                else:
                    payload = {
                        "instance_id": iid,
                        "slice_type": seg.segment_kind,
                        "supervised_turn_range": [
                            seg.supervised_turn_start,
                            seg.supervised_turn_end,
                        ],
                        "task_weight": seg.task_weight,
                        "curriculum_tier": seg.formatted.curriculum_tier,
                        "messages": seg.messages,
                        "num_tokens": seg.formatted.num_tokens,
                        "num_active_tokens": seg.formatted.num_active_tokens,
                        **seg.compaction_meta,
                    }
                out_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                written += 1

    print(
        json.dumps(
            {
                "input_records": len(rows),
                "after_skip_kinds": len(filtered),
                "segments_written": written,
                "output": str(args.output_jsonl),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
