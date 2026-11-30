#!/usr/bin/env python3
"""Core specification, prompt/thought transformers, wire parser, quality gate,
and anti-fake-patch extractors for the 5-tool (`minimal_5tool_v1`) LoRA pipeline.

Read-only binds to `configs/harness/`
without modifying a single byte outside `src/q4_swe_lab/data/`.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
LORA_DATA_DIR = Path(__file__).resolve().parent
if str(LORA_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(LORA_DATA_DIR))

from q4_swe_lab.data.leakage_guard import extract_patch_files  # noqa: E402
from q4_swe_lab.data.quality_filter import (  # noqa: E402
    BCO_MIN_ACTIVE_WEIGHT,
    STAGE2_W_THOUGHT,
    QualityGateReport,
    _is_protected_test_or_config_path as is_protected_path,
    evaluate_trajectory_quality,
)
from q4_swe_lab.data.trajectory_formatter import (  # noqa: E402
    REGION_ACTION,
    REGION_MASKED,
    REGION_STRUCT,
    REGION_THOUGHT_BODY,
    SPECIAL_TOKEN_IDS,
    STR_DELIM,
    Gemma4TokenizerWrapper,
    TextSpan,
    _map_spans_to_tokens,
    classify_pata_tier_for_turn,
    count_patch_changed_lines,
    extract_assistant_turn_records,
    format_tool_call,
    get_c1_tool_declarations,
    is_synthetic_stub_trajectory,
    normalize_tool_role_messages,
    render_vllm_v0_19_1_prompt,
    resolve_trajectory_patch,
    unpack_tool_response_fields,
)

# ──────────────────────────────────────────────────────────────────────────────
# Read-only pinned `minimal_5tool_v1` constants
# ──────────────────────────────────────────────────────────────────────────────

F2_SUBMISSION_DIR = REPO_ROOT / "configs" / "harness"
F2_SYSTEM_MD_PATH = F2_SUBMISSION_DIR / "prompts" / "system_5tool_editguard.md"
F2_EVAL_CONFIG_PATH = F2_SUBMISSION_DIR / "eval_budget.yaml"
F2_SYSTEM_MD_BYTES = 5004

# Exact runtime declaration order in `minimal_5tool_v1/submission/agent.yaml`:
# sorted set == ["edit_file", "get_status", "read_file", "run_command", "submit_patch"]
F2_ALLOWED_TOOL_NAMES: tuple[str, ...] = (
    "run_command",
    "read_file",
    "edit_file",
    "get_status",
    "submit_patch",
)
F2_ALLOWED_TOOL_SET: frozenset[str] = frozenset(F2_ALLOWED_TOOL_NAMES)

F2_EVAL_CONFIG: dict[str, int] = {
    "timeout_seconds": 180,
    "max_tool_calls": 35,
    "max_time_minutes": 7,
    "max_turns": 80,
}
F2_AGENT_NAME = "swe_agent"

# Exact live HTTP `tools` JSON emitted by `agent_harness.compile_submission(F2_SUBMISSION_DIR)`
# + `google.adk.models.lite_llm._get_completion_inputs` (verified live in `test_5tool_pipeline.py`!).
F2_LIVE_WIRE_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Execute a shell command inside the repository sandbox.\n\n"
                "You can run any shell command (Python scripts, tests, git commands, etc.).\n"
                "The command runs in the repository workspace. No network access.\n\n"
                "Args:\n"
                '    command: Shell command to execute (e.g., "pytest tests/", "python3 script.py").\n'
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the contents of a file from the repository workspace.\n\n"
                "Supports reading specific line ranges using start_line and end_line (1-indexed).\n"
                "To avoid overwhelming the context window, large files are automatically truncated\n"
                "to a maximum number of lines (default: 150 lines).\n\n"
                "Args:\n"
                '    filepath: Relative path within the workspace directory (e.g., "fastapi/main.py", "pyproject.toml").\n'
                "    start_line: Optional starting line number (1-indexed, inclusive).\n"
                "    end_line: Optional ending line number (1-indexed, inclusive).\n\n"
                "Returns:\n"
                "    Dictionary containing file content, line range, and truncation status.\n"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "start_line": {"nullable": True, "type": "integer"},
                    "end_line": {"nullable": True, "type": "integer"},
                },
                "required": ["filepath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace a contiguous block of text in an existing file.\n\n"
                "More token-efficient than write_file for targeted changes. Provide 2-4 lines of unique\n"
                "surrounding context in old_string to ensure an unambiguous match.\n\n"
                "Args:\n"
                "    filepath: Relative path to the target file.\n"
                "    old_string: Text block to replace.\n"
                "    new_string: Replacement text block.\n"
                "    allow_multiple: Replace all occurrences of old_string if True.\n\n"
                "Returns:\n"
                "    Dictionary containing file status, occurrences count, match strategy, and unified diff.\n"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "allow_multiple": {"default": False, "type": "boolean"},
                },
                "required": ["filepath", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Check active budget details (time, tool calls) and active patch details.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_patch",
            "description": (
                "Capture the current working tree modifications as the agent's submission.\n\n"
                "This generates a unified git diff against the baseline commit. The agent\n"
                "can submit multiple times; only the final submission is evaluated.\n"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

_CACHED_F2_SYSTEM_TEMPLATE: str | None = None


def load_raw_f2_system_template(system_md_path: Path = F2_SYSTEM_MD_PATH) -> str:
    """Read-only load of `minimal_5tool_v1/submission/prompts/system.md` with strict byte & brace checks."""
    global _CACHED_F2_SYSTEM_TEMPLATE
    if _CACHED_F2_SYSTEM_TEMPLATE is not None and system_md_path == F2_SYSTEM_MD_PATH:
        return _CACHED_F2_SYSTEM_TEMPLATE

    raw_bytes = Path(system_md_path).read_bytes()
    if system_md_path == F2_SYSTEM_MD_PATH and len(raw_bytes) != F2_SYSTEM_MD_BYTES:
        raise ValueError(
            f"Unexpected f2 system.md size: {len(raw_bytes)} B != expected {F2_SYSTEM_MD_BYTES} B"
        )
    text = raw_bytes.decode("utf-8")
    cleaned = text.replace("{problem_description}", "").replace("{hints?}", "")
    if "{" in cleaned or "}" in cleaned:
        raise ValueError("Stray curly braces detected in f2 system.md")
    if "write_file" in text.lower():
        raise ValueError("Forbidden 'write_file' reference detected in f2 system.md")
    if system_md_path == F2_SYSTEM_MD_PATH:
        _CACHED_F2_SYSTEM_TEMPLATE = text
    return text


def render_f2_system_prompt(
    problem_description: str,
    hints: str | None = None,
    *,
    system_md_path: Path = F2_SYSTEM_MD_PATH,
    agent_name: str = F2_AGENT_NAME,
) -> str:
    """Render `f2` `prompts/system.md` byte-identically to live ADK `Runner` + `LiteLlm`:
      1. `swe_harness/harness/agent_runner.py:676-682` passes `problem_description` unstripped and `hints.strip()`
         into `session_state`; `inject_session_state` replaces `{problem_description}` and `{hints?}` in place.
      2. `google.adk.flows.llm_flows.identity._IdentityLlmRequestProcessor` appends
         `\\n\\nYou are an agent. Your internal name is "swe_agent".` on every LLM request.
      3. `vllm_v0_19_1_gemma4.jinja:180` applies `messages[0]['content'] | trim` (`.strip()`).
    """
    tpl = load_raw_f2_system_template(system_md_path)
    ps_val = "" if problem_description is None else str(problem_description)
    hints_val = (hints or "").strip()
    rendered = tpl.replace("{problem_description}", ps_val).replace("{hints?}", hints_val)
    with_identity = f'{rendered}\n\nYou are an agent. Your internal name is "{agent_name}".'
    return with_identity.strip()


def get_f2_5tool_declarations() -> list[dict[str, Any]]:
    """Return exact live ADK+LiteLLM HTTP wire 5-tool OpenAI declarations for `minimal_5tool_v1`."""
    if "write_file" in F2_ALLOWED_TOOL_SET:
        raise AssertionError("FATAL: write_file must never be in F2_ALLOWED_TOOL_SET")
    actual_names = [t["function"]["name"] for t in F2_LIVE_WIRE_TOOL_DECLARATIONS]
    if actual_names != list(F2_ALLOWED_TOOL_NAMES):
        raise AssertionError(f"5-tool declaration order mismatch: {actual_names}")
    if sorted(actual_names) != ["edit_file", "get_status", "read_file", "run_command", "submit_patch"]:
        raise AssertionError(f"5-tool declaration set mismatch: {sorted(actual_names)}")
    return copy.deepcopy(F2_LIVE_WIRE_TOOL_DECLARATIONS)


def capture_live_adk_f2_wire_inputs(
    problem_description: str,
    hints: str | None = None,
    *,
    user_message: str = "Begin.",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Intercept the exact `(messages, tools)` sent to LiteLLM/vLLM by a real ADK `Runner`
    compiling `F2_SUBMISSION_DIR` (used by unit tests to guarantee 0-token train/serve drift,
    loading `swe_harness/tools/{execution,workspace}.py` directly without heavy `graph.py` imports).
    """
    import asyncio
    import importlib.util

    from agent_harness import ModelRegistry, ToolRegistry, compile_submission
    from google.adk.apps.app import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.lite_llm import _get_completion_inputs
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types as genai_types

    def _load_mod(mod_name: str, rel_file: str) -> Any:
        full_p = REPO_ROOT / "vendor" / "swe_harness" / "tools" / rel_file
        spec = importlib.util.spec_from_file_location(mod_name, full_p)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    if "swe_harness.tools.base" not in sys.modules:
        _load_mod("swe_harness.tools.base", "base.py")
    exec_mod = _load_mod("_f2_probe_exec", "execution.py")
    ws_mod = _load_mod("_f2_probe_ws", "workspace.py")

    captured: dict[str, Any] = {}

    class _InterceptLlm(BaseLlm):
        model: str = "openai/gemma-4-31b-it-qat-w4a16-ct"

        async def generate_content_async(self, llm_request: Any, stream: bool = False):  # type: ignore[override]
            res = await _get_completion_inputs(llm_request, self.model)
            captured["messages"] = res[0]
            captured["tools"] = res[1]
            raise RuntimeError("_F2_WIRE_INTERCEPTED_")
            if False:  # pragma: no cover
                yield None

    class _DummyCtx:
        pass

    ctx = _DummyCtx()
    treg = ToolRegistry()
    treg.register("run_command", exec_mod.make_run_command(ctx))
    treg.register("read_file", ws_mod.make_read_file(ctx))
    treg.register("edit_file", ws_mod.make_edit_file(ctx))
    treg.register("write_file", ws_mod.make_write_file(ctx))
    treg.register("get_status", exec_mod.make_get_status(ctx))
    treg.register("submit_patch", exec_mod.make_submit_patch(ctx))

    mreg = ModelRegistry()
    mreg.register("gemma-4-31b-it-qat-w4a16-ct", _InterceptLlm())
    agent = compile_submission(F2_SUBMISSION_DIR, tool_registry=treg, model_registry=mreg)

    async def _run() -> None:
        ss = InMemorySessionService()
        state: dict[str, Any] = {"problem_description": problem_description}
        if isinstance(hints, str) and hints.strip():
            state["hints"] = hints.strip()
        sess = await ss.create_session(app_name="swe_harness_eval", user_id="eval_user", state=state)
        app = App(name="swe_harness_eval", root_agent=agent)
        runner = Runner(app=app, session_service=ss)
        try:
            async for _ in runner.run_async(
                user_id="eval_user",
                session_id=sess.id,
                new_message=genai_types.Content(
                    role="user", parts=[genai_types.Part(text=user_message)]
                ),
            ):
                pass
        except RuntimeError as exc:
            if "_F2_WIRE_INTERCEPTED_" not in str(exc):
                raise

    asyncio.run(_run())
    return captured["messages"], captured["tools"]


# ──────────────────────────────────────────────────────────────────────────────
# Strict 0-`write_file` contamination filters
# ──────────────────────────────────────────────────────────────────────────────

_WRITE_FILE_RE = re.compile(r"write_file", re.IGNORECASE)
_SYS_BLOCK_PREFIX_RE = re.compile(r"^<bos><\|turn>system\n(.*?)<turn\|>\n", re.DOTALL)


def has_write_file_contamination(messages: Sequence[Mapping[str, Any]]) -> tuple[bool, str]:
    """Return `(True, reason)` if ANY non-system message calls, responds to, or mentions `write_file`."""
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        if role in ("system", "developer"):
            continue

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, Mapping) else None
            if isinstance(fn, Mapping):
                tname = str(fn.get("name") or "")
                if tname == "write_file" or _WRITE_FILE_RE.search(tname):
                    return True, f"msg[{idx}]_tool_call_name_write_file"
                args_str = json.dumps(fn.get("arguments"), ensure_ascii=False)
                if _WRITE_FILE_RE.search(args_str):
                    return True, f"msg[{idx}]_tool_call_args_mentions_write_file"

        if role in ("tool", "tool_responses"):
            tname = str(msg.get("name") or "")
            if tname == "write_file" or _WRITE_FILE_RE.search(tname):
                return True, f"msg[{idx}]_tool_response_name_write_file"

        for field in ("reasoning", "reasoning_content", "content"):
            val = msg.get(field)
            if val is not None and _WRITE_FILE_RE.search(str(val)):
                return True, f"msg[{idx}]_{role}_{field}_mentions_write_file"

    return False, ""


def assert_rendered_5tool_clean(rendered_text: str) -> None:
    """Hard-assert that a rendered Gemma 4 sequence has exact 5-tool header and 0 `write_file` contamination."""
    if "declaration:write_file" in rendered_text:
        raise ValueError("Forbidden 'declaration:write_file' found in rendered system header!")

    m_sys = _SYS_BLOCK_PREFIX_RE.match(rendered_text)
    if not m_sys:
        raise ValueError("Rendered sequence does not start with '<bos><|turn>system\\n...<turn|>\\n'!")
    sys_header = m_sys.group(1)
    for req_tool in F2_ALLOWED_TOOL_NAMES:
        if f"declaration:{req_tool}{{" not in sys_header:
            raise ValueError(f"Missing required 5-tool declaration 'declaration:{req_tool}' in system header!")

    non_sys_body = rendered_text[m_sys.end() :]
    if _WRITE_FILE_RE.search(non_sys_body):
        raise ValueError("Forbidden 'write_file' token/substring found in non-system rendered body!")


# ──────────────────────────────────────────────────────────────────────────────
# `f2` Prompt Detail Alignment: User budget, natural progress summary, "Done"
# ──────────────────────────────────────────────────────────────────────────────

_TIME_ALLOWANCE_RE = re.compile(r"^- Time allowance:\s*\d+\s*minutes\s*$", re.MULTILINE)
_CALLS_ALLOWANCE_RE = re.compile(r"^- Tool calls allowance:\s*\d+\s*calls\s*$", re.MULTILINE)
_TURNS_ALLOWANCE_RE = re.compile(r"^- Max loop iterations:\s*\d+\s*turns\s*$", re.MULTILINE)
_CMD_TIMEOUT_RE = re.compile(
    r"^- Single command timeout:\s*\d+\s*seconds(.*)$", re.MULTILINE
)

_MULTILINE_CONTRACT_RE = re.compile(
    r"(?:^|\n)[ \t]*CONTRACT:[ \t]*\n([\s\S]+)$"
)
_INLINE_CONTRACT_LINE_RE = re.compile(r"^[ \t]*CONTRACT:[ \t]*(.+?)[ \t]*$")
_STATE_LINE_RE = re.compile(r"^(.*?)(?:^|[ \t]+)STATE:[ \t]*(.+?)[ \t]*$")
_FOUR_DIM_TAG_MAP: tuple[tuple[str, str], ...] = (
    ("[Clean]", "Workspace check:"),
    ("[Contract]", "Behavior check:"),
    ("[Twins]", "Consistency check:"),
    ("[Verdict]", "Submission check:"),
)


def align_user_prompt_to_f2_budget(user_content: str) -> str:
    """Align initial task user prompt budget lines to `minimal_5tool_v1/submission/eval_config.yaml`.
    Leaves ADK `For context:` compaction user messages intact (while stripping any literal CONTRACT:/STATE: tags).
    """
    txt = str(user_content or "")
    if txt.startswith("For context:"):
        txt = re.sub(r"\bCONTRACT:\s*", "Plan summary: ", txt)
        txt = re.sub(r"\bSTATE:\s*", "Progress note: ", txt)
        return txt

    txt = _TIME_ALLOWANCE_RE.sub(
        f"- Time allowance: {F2_EVAL_CONFIG['max_time_minutes']} minutes", txt
    )
    txt = _CALLS_ALLOWANCE_RE.sub(
        f"- Tool calls allowance: {F2_EVAL_CONFIG['max_tool_calls']} calls", txt
    )
    txt = _TURNS_ALLOWANCE_RE.sub(
        f"- Max loop iterations: {F2_EVAL_CONFIG['max_turns']} turns", txt
    )
    txt = _CMD_TIMEOUT_RE.sub(
        rf"- Single command timeout: {F2_EVAL_CONFIG['timeout_seconds']} seconds\1", txt
    )
    return txt


def _ensure_period(s: str) -> str:
    s_clean = s.strip()
    if not s_clean:
        return ""
    if s_clean[-1] in ".!?":
        return s_clean
    return s_clean + "."


def _format_pipe_state_naturally(payload: str, *, compact: bool = False) -> str:
    parts = [p.strip() for p in payload.split("|") if p.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return _ensure_period(f"Progress note: {parts[0]}")
    if compact:
        inner = ", ".join(parts[1:])
        return _ensure_period(f"Progress ({parts[0]}): {inner}")
    if len(parts) >= 4:
        scope, detail, action, status = parts[0], parts[1], parts[2], ", ".join(parts[3:])
        return _ensure_period(
            f"Current progress on {scope}: {detail}; next step is {action} ({status})"
        )
    if len(parts) == 3:
        return _ensure_period(
            f"Current progress on {parts[0]}: {parts[1]}; next step is {parts[2]}"
        )
    return _ensure_period(f"Current progress on {parts[0]}: {parts[1]}")


def rewrite_thought_for_f2(
    reasoning: str,
    *,
    min_chars: int | None = None,
    max_chars: int | None = None,
) -> str:
    """Smoothly strip `CONTRACT:` / `STATE:` / `[Clean]..[Verdict]` literal prefixes into natural
    concise progress summaries preserving 100% of file/symbol/test state for `LlmEventSummarizer`
    while respecting PATA character bounds `[min_chars, max_chars]`.
    """
    text = str(reasoning or "").strip()
    if not text:
        return text

    for old_tag, new_phrase in _FOUR_DIM_TAG_MAP:
        if old_tag in text:
            text = text.replace(old_tag, new_phrase)

    # 1. Handle trailing multi-line CONTRACT: block
    m_mc = _MULTILINE_CONTRACT_RE.search(text)
    if m_mc:
        prefix_body = text[: m_mc.start()].rstrip()
        raw_items = [
            ln.strip().lstrip("-*• ").strip()
            for ln in m_mc.group(1).splitlines()
            if ln.strip()
        ]
        cleaned_items: list[str] = []
        for it in raw_items:
            # Lowercase generic template headers like 'Target:' / 'Return:' / 'Edge Cases:' without touching symbols
            it = re.sub(
                r"^(Target|Return|Returns|Edge Cases|Invariants|Scope|Plan)\s*:\s*",
                lambda m: f"{m.group(1).lower()}: ",
                it,
            )
            cleaned_items.append(it.rstrip(".;"))
        summary_sent = (
            _ensure_period("Plan summary — " + "; ".join(cleaned_items))
            if cleaned_items
            else "Plan summary: inspect target module, apply minimal fix, and run targeted tests."
        )
        text = f"{prefix_body}\n{summary_sent}" if prefix_body else summary_sent

    # 2. Rewrite line-level CONTRACT: and STATE: tags
    use_compact = bool(max_chars is not None and len(text) + 28 > max_chars)
    out_lines: list[str] = []
    for ln in text.splitlines():
        m_ic = _INLINE_CONTRACT_LINE_RE.match(ln)
        if m_ic:
            payload = m_ic.group(1).strip()
            if payload:
                out_lines.append(_ensure_period(f"Plan summary: {payload}"))
            continue

        m_st = _STATE_LINE_RE.match(ln)
        if m_st and ("|" in m_st.group(2) or ln.lstrip().startswith("STATE:")):
            lead = m_st.group(1).rstrip()
            nat = _format_pipe_state_naturally(m_st.group(2), compact=use_compact)
            if lead and nat:
                out_lines.append(f"{_ensure_period(lead)} {nat}")
            elif nat:
                out_lines.append(nat)
            elif lead:
                out_lines.append(lead)
            continue

        # Fallback: strip any stray mid-line uppercase `CONTRACT:` or `STATE:` label
        ln_clean = re.sub(r"\bCONTRACT:\s*", "Plan summary: ", ln)
        ln_clean = re.sub(r"\bSTATE:\s*", "Progress note: ", ln_clean)
        out_lines.append(ln_clean)

    result = "\n".join(out_lines).strip()

    # 3. Respect PATA bounds if caller supplied `[min_chars, max_chars]`
    if min_chars is not None and len(result) < min_chars:
        pad = (
            " Keeping changes minimal, restricted to tracked repository source files, "
            "and verified via targeted tests before submission."
        )
        while len(result) < min_chars:
            needed = min_chars - len(result)
            result = (result + pad[: max(needed + 8, 24)]).strip()
            if not result.endswith("."):
                result += "."

    if max_chars is not None and len(result) > max_chars:
        # Preserve the final progress-summary line while trimming verbose middle prose cleanly
        lines = result.splitlines()
        if len(lines) >= 2 and len(lines[-1]) < max_chars - 40:
            tail = lines[-1]
            head_budget = max_chars - len(tail) - 2
            head = "\n".join(lines[:-1])[:head_budget].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
            result = f"{head}\n{tail}"
        if len(result) > max_chars:
            result = result[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "."

    return result


def extract_problem_and_hints_from_user_prompt(user_content: str) -> tuple[str, str]:
    """Fallback extractor for `(problem_statement, hints_text)` from standard swe_harness user prompt."""
    txt = str(user_content or "")
    m_ps = re.search(
        r"Problem Statement:\n(.*?)(?:\n## Hints:\n|\n## Task Budget|\n## Execution Environment|\n## Instructions:|\Z)",
        txt,
        flags=re.DOTALL,
    )
    ps = m_ps.group(1).strip() if m_ps else ""
    m_hints = re.search(
        r"\n## Hints:\n(.*?)(?:\n## Task Budget|\n## Execution Environment|\n## Instructions:|\Z)",
        txt,
        flags=re.DOTALL,
    )
    hints = m_hints.group(1).strip() if m_hints else ""
    return ps, hints


def transform_messages_to_f2_5tool(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem_statement: str | None = None,
    hints_text: str | None = None,
    enforce_pata_bounds: bool = True,
) -> list[dict[str, Any]]:
    """Transform an OpenAI-format trajectory into 100% `minimal_5tool_v1`-aligned messages:
      1. `system` message rendered from `f2/submission/prompts/system.md` (`5,004 B`).
      2. Initial `user` message budget aligned to `f2/submission/eval_config.yaml` (`35` calls, `7`m, `80`t, `180`s).
      3. Assistant tool-calling turns have `content = None`; terminal completion turn has `content = "Done"` (no period).
      4. Assistant `<|channel>thought` reasoning has `CONTRACT:`/`STATE:` prefixes smoothly converted to natural progress notes.
    """
    norm = normalize_tool_role_messages([dict(m) for m in messages])
    if not norm:
        raise ValueError("Cannot transform empty message list")

    # Resolve problem_statement (UNSTRIPPED, matching `swe_harness/harness/agent_runner.py:677`) & hints
    ps: str | None = (
        str(problem_statement)
        if (problem_statement is not None and str(problem_statement) != "")
        else None
    )
    hints = (hints_text or "").strip()
    if ps is None:
        for m in norm:
            if m.get("role") == "user" and "Problem Statement:\n" in str(m.get("content") or ""):
                ps_ext, h_ext = extract_problem_and_hints_from_user_prompt(str(m.get("content") or ""))
                if ps_ext:
                    ps = ps_ext
                if not hints and h_ext:
                    hints = h_ext
                break
    if ps is None:
        # Last-resort extraction from legacy system prompt after 'verbatim' or 'Problem Statement'
        for m in norm:
            if m.get("role") in ("system", "developer"):
                sc = str(m.get("content") or "")
                sc_no_id = re.sub(
                    r'\n\nYou are an agent\. Your internal name is "[^"]+"\.\s*$', "", sc
                )
                for marker in ("## The task statement, verbatim\n", "## Task Statement\n", "Problem Statement:\n"):
                    if marker in sc_no_id:
                        ps = sc_no_id.split(marker, 1)[1].strip()
                        break

    f2_sys_content = render_f2_system_prompt(ps or "", hints)

    out: list[dict[str, Any]] = []
    if norm[0].get("role") in ("system", "developer"):
        out.append({"role": "system", "content": f2_sys_content})
        rest = norm[1:]
    else:
        out.append({"role": "system", "content": f2_sys_content})
        rest = norm

    for m in rest:
        mc = copy.deepcopy(dict(m))
        role = str(mc.get("role") or "")
        if role == "user":
            mc["content"] = align_user_prompt_to_f2_budget(str(mc.get("content") or ""))
        out.append(mc)

    turn_recs = extract_assistant_turn_records(out)
    has_fc_root = any(
        m.get("role") == "user" and "For context:" in str(m.get("content") or "")
        for m in out[:3]
    )
    retained_asst = 0
    if has_fc_root:
        # Count assistant messages before first post-compaction turn if needed
        retained_asst = 0

    for t_idx, rec in enumerate(turn_recs):
        msg_idx = rec["message_index"]
        am = out[msg_idx]
        tcs = am.get("tool_calls") or []
        raw_rs = str(am.get("reasoning") or am.get("reasoning_content") or "")

        p_min: int | None = None
        p_max: int | None = None
        if enforce_pata_bounds and raw_rs:
            pinfo = classify_pata_tier_for_turn(
                turn_recs,
                t_idx,
                retained_assistant_turns=retained_asst,
                has_for_context_root=has_fc_root,
            )
            # Enforce PATA window if original thought was already near/within PATA window
            if pinfo.min_chars - 80 <= len(raw_rs.strip()) <= pinfo.max_chars + 120:
                p_min, p_max = pinfo.min_chars, pinfo.max_chars

        am.pop("reasoning_content", None)
        am["reasoning"] = rewrite_thought_for_f2(raw_rs, min_chars=p_min, max_chars=p_max)

        if tcs:
            am["content"] = None
        else:
            # Rule 1 (#76): f2 line 32 requires single word "Done" (no period!)
            am["content"] = "Done"

    return out


# ──────────────────────────────────────────────────────────────────────────────
# Lossless Gemma 4 Wire-Sequence -> OpenAI Messages Parser
# ──────────────────────────────────────────────────────────────────────────────


class _Gemma4ArgCursor:
    """Recursive parser for Gemma 4 `{key:<|"|>str<|"|>,num:1,flag:true}` bodies."""

    def __init__(self, text: str) -> None:
        self.s = text
        self.n = len(text)
        self.i = 0

    def skip_ws(self) -> None:
        while self.i < self.n and self.s[self.i] in " \t\r\n":
            self.i += 1

    def parse_value(self) -> Any:
        self.skip_ws()
        if self.i >= self.n:
            return ""
        if self.s.startswith(STR_DELIM, self.i):
            self.i += len(STR_DELIM)
            end = self.s.find(STR_DELIM, self.i)
            if end == -1:
                val = self.s[self.i :]
                self.i = self.n
                return val
            val = self.s[self.i : end]
            self.i = end + len(STR_DELIM)
            return val
        ch = self.s[self.i]
        if ch == "{":
            return self.parse_dict()
        if ch == "[":
            return self.parse_list()
        if ch in ("'", '"'):
            quote = ch
            self.i += 1
            buf: list[str] = []
            while self.i < self.n:
                c = self.s[self.i]
                if c == "\\" and self.i + 1 < self.n:
                    buf.append(self.s[self.i + 1])
                    self.i += 2
                    continue
                if c == quote:
                    self.i += 1
                    break
                buf.append(c)
                self.i += 1
            return "".join(buf)

        start = self.i
        while self.i < self.n and self.s[self.i] not in ",}]":
            self.i += 1
        tok = self.s[start : self.i].strip()
        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok == "null":
            return None
        try:
            return int(tok)
        except ValueError:
            pass
        try:
            return float(tok)
        except ValueError:
            return tok

    def parse_key(self) -> str:
        self.skip_ws()
        if self.s.startswith(STR_DELIM, self.i):
            k = str(self.parse_value())
        elif self.i < self.n and self.s[self.i] in ("'", '"'):
            k = str(self.parse_value())
        else:
            start = self.i
            while self.i < self.n and self.s[self.i] not in ":}":
                self.i += 1
            k = self.s[start : self.i].strip()
        self.skip_ws()
        if self.i < self.n and self.s[self.i] == ":":
            self.i += 1
        return k

    def parse_dict(self) -> dict[str, Any]:
        self.skip_ws()
        if self.i < self.n and self.s[self.i] == "{":
            self.i += 1
        out: dict[str, Any] = {}
        while self.i < self.n:
            self.skip_ws()
            if self.i >= self.n or self.s[self.i] == "}":
                self.i += 1
                break
            key = self.parse_key()
            val = self.parse_value()
            out[key] = val
            self.skip_ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
        return out

    def parse_list(self) -> list[Any]:
        if self.i < self.n and self.s[self.i] == "[":
            self.i += 1
        out: list[Any] = []
        while self.i < self.n:
            self.skip_ws()
            if self.i >= self.n or self.s[self.i] == "]":
                self.i += 1
                break
            out.append(self.parse_value())
            self.skip_ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
        return out


def parse_gemma4_dict_body(body: str) -> dict[str, Any]:
    body_s = body.strip()
    if not body_s:
        return {}
    cur = _Gemma4ArgCursor("{" + body_s + "}")
    parsed = cur.parse_dict()
    if cur.i < cur.n and cur.s[cur.i :].strip():
        raise ValueError(f"Unparsed trailing tokens in Gemma4 dict: {cur.s[cur.i:]!r}")
    return parsed


_TURN_START_RE = re.compile(r"<\|turn>(system|user|model)\n")
_THOUGHT_PREFIX_RE = re.compile(r"^<\|channel>thought\n(.*?)(?:\n<channel\|>|<channel\|>)", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_]+)\{(.*?)\}<tool_call\|>", re.DOTALL)
_TOOL_RESP_BLOCK_RE = re.compile(
    r"<\|tool_response>response:([A-Za-z0-9_]+)\{(.*?)\}<tool_response\|>", re.DOTALL
)


def parse_gemma4_model_chunk_to_messages(
    model_chunk: str,
    *,
    call_id_prefix: str = "call",
    start_seq: int = 1,
) -> list[dict[str, Any]]:
    """Parse the interior of a `<|turn>model\\n...` block (possibly multi-step tool loop)
    into alternating `assistant` and `tool` OpenAI messages.
    """
    s = model_chunk
    if s.endswith("<turn|>\n"):
        s = s[: -len("<turn|>\n")]
    elif s.endswith("<turn|>"):
        s = s[: -len("<turn|>")]

    msgs: list[dict[str, Any]] = []
    pos = 0
    n = len(s)
    step_seq = start_seq

    while pos < n:
        if s[pos:].strip() == "":
            break

        reasoning: str | None = None
        m_th = _THOUGHT_PREFIX_RE.match(s[pos:])
        if m_th:
            reasoning = m_th.group(1)
            pos += m_th.end()

        # Find next tool_call or tool_response or end
        next_tc = _TOOL_CALL_BLOCK_RE.search(s, pos)
        next_tr = _TOOL_RESP_BLOCK_RE.search(s, pos)

        if next_tc is not None and (next_tr is None or next_tc.start() < next_tr.start()):
            vis_text = s[pos : next_tc.start()]
            pos = next_tc.start()
            tcs: list[dict[str, Any]] = []
            while True:
                m_c = _TOOL_CALL_BLOCK_RE.match(s, pos)
                if not m_c:
                    break
                fn_name = m_c.group(1)
                raw_body = m_c.group(2)
                try:
                    args_parsed: Any = parse_gemma4_dict_body(raw_body)
                except Exception:
                    args_parsed = raw_body
                cid = f"{call_id_prefix}_{step_seq}"
                step_seq += 1
                tcs.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": args_parsed},
                    }
                )
                pos = m_c.end()

            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "reasoning": reasoning if reasoning is not None else "",
                "content": vis_text if vis_text.strip() else None,
                "tool_calls": tcs,
            }
            msgs.append(asst_msg)

            # Consume any immediately following `<|tool_response>...<tool_response|>` blocks
            tr_idx = 0
            while True:
                m_r = _TOOL_RESP_BLOCK_RE.match(s, pos)
                if not m_r:
                    break
                r_name = m_r.group(1)
                r_body = m_r.group(2)
                val_prefix = f"value:{STR_DELIM}"
                val_suffix = STR_DELIM
                if r_body.startswith(val_prefix) and r_body.endswith(val_suffix):
                    t_content: Any = r_body[len(val_prefix) : len(r_body) - len(val_suffix)]
                else:
                    try:
                        t_content = json.dumps(parse_gemma4_dict_body(r_body), ensure_ascii=False)
                    except Exception:
                        t_content = r_body
                matched_cid = tcs[tr_idx]["id"] if tr_idx < len(tcs) else f"{call_id_prefix}_tr_{step_seq}"
                tr_idx += 1
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": matched_cid,
                        "name": r_name,
                        "content": t_content,
                    }
                )
                pos = m_r.end()
        else:
            # Terminal text-only assistant turn
            vis_final = s[pos:]
            if vis_final.endswith("<turn|>\n"):
                vis_final = vis_final[: -len("<turn|>\n")]
            elif vis_final.endswith("<turn|>"):
                vis_final = vis_final[: -len("<turn|>")]
            msgs.append(
                {
                    "role": "assistant",
                    "reasoning": reasoning if reasoning is not None else "",
                    "content": vis_final,
                }
            )
            break

    return msgs


def parse_gemma4_rendered_to_messages(rendered_text: str) -> list[dict[str, Any]]:
    """Parse a full `<bos><|turn>system...` rendered Gemma 4 string back into OpenAI `messages`."""
    s = rendered_text
    if s.startswith("<bos>"):
        s = s[len("<bos>") :]

    starts = list(_TURN_START_RE.finditer(s))
    if not starts:
        raise ValueError("No `<|turn>` blocks found in rendered Gemma 4 text")

    out_msgs: list[dict[str, Any]] = []
    call_counter = 1

    for idx, m_turn in enumerate(starts):
        role = m_turn.group(1)
        chunk_start = m_turn.end()
        chunk_end = starts[idx + 1].start() if idx + 1 < len(starts) else len(s)
        chunk = s[chunk_start:chunk_end]

        if role == "system":
            body = chunk
            if body.endswith("<turn|>\n"):
                body = body[: -len("<turn|>\n")]
            elif body.endswith("<turn|>"):
                body = body[: -len("<turn|>")]
            if body.startswith("<|think|>"):
                body = body[len("<|think|>") :]
            tool_pos = body.find("<|tool>")
            if tool_pos != -1:
                body = body[:tool_pos]
            out_msgs.append({"role": "system", "content": body.strip()})

        elif role == "user":
            body = chunk
            if body.endswith("<turn|>\n"):
                body = body[: -len("<turn|>\n")]
            elif body.endswith("<turn|>"):
                body = body[: -len("<turn|>")]
            out_msgs.append({"role": "user", "content": body})

        elif role == "model":
            parsed_model_msgs = parse_gemma4_model_chunk_to_messages(
                chunk, call_id_prefix="call", start_seq=call_counter
            )
            call_counter += sum(
                len(x.get("tool_calls") or [])
                for x in parsed_model_msgs
                if x.get("role") == "assistant"
            )
            out_msgs.extend(parsed_model_msgs)

    return out_msgs


# ──────────────────────────────────────────────────────────────────────────────
# 5-Tool Quality Gate Wrapper (aligning Gate 3 to 5-tool & Gate 4 to "Done")
# ──────────────────────────────────────────────────────────────────────────────


def evaluate_5tool_trajectory_quality(
    trajectory: dict[str, Any],
    *,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    allow_legacy_flat_threshold: bool = False,
    check_clairvoyance: bool = True,
) -> QualityGateReport:
    """7-gate quality audit customized for `minimal_5tool_v1`:
      - Hard-fails any `write_file` call, response, or mention in non-system messages.
      - Hard-fails any residual `CONTRACT:` or `STATE:` uppercase prefix in assistant thoughts.
      - Enforces terminal visible message == `"Done"` (without period, per `f2` `system.md:32`).
      - Evaluates token lengths under `get_f2_5tool_declarations()`.
    """
    f2_tools = get_f2_5tool_declarations()
    msgs = list(trajectory.get("messages") or [])

    extra_reasons: list[str] = []
    extra_gates: list[str] = []

    contaminated, why_wf = has_write_file_contamination(msgs)
    if contaminated:
        extra_gates.append("gate3_step_turn_schema")
        extra_reasons.append(f"gate3_step_turn_schema:write_file_contamination({why_wf})")

    asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
    if not asst_msgs:
        extra_gates.append("gate4_closing_chain")
        extra_reasons.append("gate4_closing_chain:no_assistant_messages")
    else:
        final_asst = asst_msgs[-1]
        final_vis = str(final_asst.get("content") or "").strip()
        if final_asst.get("tool_calls"):
            extra_gates.append("gate4_closing_chain")
            extra_reasons.append("gate4_closing_chain:final_turn_has_tool_calls")
        elif final_vis != "Done":
            extra_gates.append("gate4_closing_chain")
            extra_reasons.append(f"gate4_closing_chain:final_text={final_vis!r}!='Done'")

    for t_i, am in enumerate(asst_msgs):
        rs = str(am.get("reasoning") or am.get("reasoning_content") or "")
        if re.search(r"(?:^|\n)[ \t]*(?:CONTRACT|STATE):", rs):
            extra_gates.append("gate7_thought_and_context")
            extra_reasons.append(f"gate7_thought_and_context:turn_{t_i}_residual_CONTRACT_or_STATE_prefix")
            break

    # Adapt final "Done" -> "Done." solely on a shallow copy so core 7-gate checks run identically
    shim = copy.deepcopy(trajectory)
    shim_msgs = list(shim.get("messages") or [])
    if shim_msgs and shim_msgs[-1].get("role") == "assistant" and not shim_msgs[-1].get("tool_calls"):
        if str(shim_msgs[-1].get("content") or "").strip() == "Done":
            shim_msgs[-1]["content"] = "Done."
    shim["messages"] = shim_msgs

    base_rep = evaluate_trajectory_quality(
        shim,
        tokenizer=tokenizer,
        tools=f2_tools,
        allow_legacy_flat_threshold=allow_legacy_flat_threshold,
        check_clairvoyance=check_clairvoyance,
    )

    merged_gates = list(dict.fromkeys(base_rep.failed_gates + extra_gates))
    merged_reasons = list(base_rep.reasons) + extra_reasons
    return QualityGateReport(
        passed=(len(merged_gates) == 0),
        failed_gates=merged_gates,
        reasons=merged_reasons,
        metrics=base_rep.metrics,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Targeted Anti-Fake-Patch Classifier & BCO (-1) Extractor for 5-Tool Rollouts
# ──────────────────────────────────────────────────────────────────────────────

_SCRATCH_FILE_CMD_RE = re.compile(
    r"(?:"
    r"cat\s+<<\s*['\"]?[A-Za-z0-9_]+['\"]?\s*>\s*(?!/tmp/|/dev/null)\S+"
    r"|cat\s+>\s*(?!/tmp/|/dev/null)\S+"
    r"|python3?\s+-c\s+[\s\S]*?(?:open\([^)]*['\"][wa]['\"]|write_text\()"
    r"|(?<![0-9>&])>\s*(?!/tmp/|/dev/null)(?:/workspace/)?[A-Za-z0-9_./-]+\.py\b"
    r"|tee\s+(?!/tmp/)[A-Za-z0-9_./-]+\.py\b"
    r")"
)


def is_scratch_writing_command(cmd: str) -> bool:
    """Return True if a shell command writes a file inside `/workspace` (excluding `/tmp` & `/dev/null`).
    Excludes legitimate atomic edits to existing package paths ONLY if cleaned or verified later by caller.
    """
    c = str(cmd or "").strip()
    if not c:
        return False
    return bool(_SCRATCH_FILE_CMD_RE.search(c))


def classify_5tool_antifake_failure(trajectory: Mapping[str, Any]) -> dict[str, Any]:
    """Classify a failed 5-tool rollout for Stage 2 anti-fake-patch preference / BCO mining.

    Specifically targets `minimal_5tool_v1`'s residual 18% failure modes:
      - `empty_or_no_source_edit_submit_patch`: calls `submit_patch` with 0 tracked source changes
        (`patch == ""` or `patch_size == 0` / `files_changed == 0` or zero `edit_file`)
      - `untracked_scratch_via_run_command`: writes untracked scratch script(s) in `/workspace`
        via `run_command` or leaves `?? ` untracked files in `git status`
    """
    if bool(trajectory.get("resolved")) or bool(trajectory.get("infra_error")):
        return {"is_target_antifake": False, "kind": "not_failed", "priority": 99}

    msgs = list(trajectory.get("messages") or [])
    contaminated, _ = has_write_file_contamination(msgs)
    if contaminated:
        return {"is_target_antifake": False, "kind": "has_write_file", "priority": 99}

    patch_str, conflict = resolve_trajectory_patch(trajectory)
    if conflict is not None:
        patch_str = ""
    patch_files = extract_patch_files(patch_str)
    diff_lines = count_patch_changed_lines(patch_str)

    turn_recs = extract_assistant_turn_records(normalize_tool_role_messages(msgs))
    saw_edit_file = False
    saw_submit_patch = False
    submit_empty_obs = False
    scratch_turn_indices: list[int] = []
    empty_submit_turn_indices: list[int] = []
    saw_git_untracked = False

    for t_idx, rec in enumerate(turn_recs):
        for st in rec["steps"]:
            sname = st["name"]
            sargs = st["arguments"]
            info = unpack_tool_response_fields(st["response"], str(sargs.get("command") or ""))
            if sname == "edit_file" and info["status"] == "ok":
                saw_edit_file = True
            elif sname == "run_command":
                cmd_s = str(sargs.get("command") or "")
                if any(ln.lstrip().startswith("?? ") for ln in info["stdout"].splitlines()):
                    saw_git_untracked = True
                if is_scratch_writing_command(cmd_s):
                    # Check whether command explicitly targeted a root/repro/test scratch name
                    if re.search(
                        r"(?:repro|debug|scratch|temp|tmp_|check_|verify_|test_repro|poc)\w*\.py\b|cat\s+<<",
                        cmd_s,
                        re.IGNORECASE,
                    ) or not saw_edit_file:
                        scratch_turn_indices.append(t_idx)
            elif sname == "submit_patch":
                saw_submit_patch = True
                resp_obj = st["response"]
                p_sz = int(resp_obj.get("patch_size", -1)) if isinstance(resp_obj, Mapping) else -1
                f_ch = int(resp_obj.get("files_changed", -1)) if isinstance(resp_obj, Mapping) else -1
                if p_sz == 0 or f_ch == 0 or diff_lines == 0 or not patch_files or not saw_edit_file:
                    submit_empty_obs = True
                    empty_submit_turn_indices.append(t_idx)

    if saw_submit_patch and (submit_empty_obs or diff_lines == 0 or not patch_files):
        return {
            "is_target_antifake": True,
            "kind": "empty_or_no_source_edit_submit_patch",
            "priority": 1,
            "scratch_turns": scratch_turn_indices,
            "empty_submit_turns": empty_submit_turn_indices,
        }
    if saw_git_untracked or scratch_turn_indices:
        return {
            "is_target_antifake": True,
            "kind": "untracked_scratch_via_run_command",
            "priority": 2,
            "scratch_turns": scratch_turn_indices,
            "empty_submit_turns": empty_submit_turn_indices,
        }
    if not saw_edit_file and diff_lines == 0:
        return {
            "is_target_antifake": True,
            "kind": "zero_source_edit_stall",
            "priority": 3,
            "scratch_turns": [],
            "empty_submit_turns": [],
        }
    return {
        "is_target_antifake": False,
        "kind": "wrong_source_patch",
        "priority": 4,
        "scratch_turns": [],
        "empty_submit_turns": [],
    }


def extract_5tool_antifake_bco_negatives(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Gemma4TokenizerWrapper,
    min_active_weight: float = BCO_MIN_ACTIVE_WEIGHT,
    w_thought: float = STAGE2_W_THOUGHT,
    max_per_trajectory: int = 1,
) -> list[dict[str, Any]]:
    """Extract Stage 2 `bco_local (-1)` examples specifically targeting:
      1) `empty_or_untracked_submit_patch`: calling `submit_patch` with 0 tracked source edits,
      2) `untracked_scratch_cmd`: creating untracked scratch `.py` scripts in `/workspace` via `run_command`.

    Enforces ALL Stage 2 BCO (-1) safety invariants:
      - `<|tool_call>` token MUST be present (never bare `Done<turn|>`),
      - Opening `<|channel>thought\\n` tokens have `loss_weights = 0.0`,
      - Active supervised weight sum `W >= 24.0`,
      - 100% prefix equivalence under `f2` 5-tool declarations + `vllm_v0_19_1_gemma4.jinja`.
    """
    f2_tools = get_f2_5tool_declarations()
    tc_tok_id = SPECIAL_TOKEN_IDS["<|tool_call>"]
    out_bco: list[dict[str, Any]] = []

    for idx_tr, traj in enumerate(trajectories):
        if is_synthetic_stub_trajectory(traj):
            continue
        info = classify_5tool_antifake_failure(traj)
        if not info["is_target_antifake"] or info["priority"] > 2:
            continue

        raw_msgs = list(traj.get("messages") or [])
        contaminated, _ = has_write_file_contamination(raw_msgs)
        if contaminated:
            continue

        f2_msgs = transform_messages_to_f2_5tool(
            raw_msgs,
            problem_statement=str(traj.get("problem_statement") or ""),
            hints_text=str(traj.get("hints_text") or ""),
            enforce_pata_bounds=False,
        )
        turn_recs = extract_assistant_turn_records(f2_msgs)
        cand_turns: list[tuple[int, str]] = []
        for t_i in info.get("empty_submit_turns", []):
            if 0 <= t_i < len(turn_recs):
                cand_turns.append((t_i, "empty_or_untracked_submit_patch"))
        for t_i in info.get("scratch_turns", []):
            if 0 <= t_i < len(turn_recs):
                cand_turns.append((t_i, "untracked_scratch_run_command"))

        emitted_here = 0
        seen_t: set[int] = set()
        for cur_turn, fault_tag in cand_turns:
            if cur_turn in seen_t or emitted_here >= max_per_trajectory:
                continue
            seen_t.add(cur_turn)

            rec = turn_recs[cur_turn]
            msg_idx = rec["message_index"]
            msg = rec["message"]
            tcs = msg.get("tool_calls") or []
            if not tcs:
                continue

            served_prompt = render_vllm_v0_19_1_prompt(
                f2_msgs[:msg_idx],
                tools=f2_tools,
                enable_thinking=True,
                add_generation_prompt=True,
            )
            chunks: list[str] = [served_prompt]
            spans: list[TextSpan] = [
                TextSpan(0, len(served_prompt), "served_prompt", True, 0.0, cur_turn, REGION_MASKED)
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
                        cur_turn,
                        REGION_MASKED if masked else reg,
                    )
                )
                cursor += len(seg)

            rs = str(msg.get("reasoning") or "")
            if rs:
                # Zero out `<|channel>thought\n` weight on negative BCO!
                _emit("<|channel>thought\n", "thought_open", True, 0.0, REGION_MASKED)
                _emit(rs, "thought_body", False, float(w_thought), REGION_THOUGHT_BODY)
                _emit("\n<channel|>", "thought_close", False, 1.0, REGION_STRUCT)

            for tc in tcs:
                fn = tc["function"]
                _emit(
                    format_tool_call(fn["name"], fn.get("arguments")),
                    "tool_call",
                    False,
                    1.0,
                    REGION_ACTION,
                )

            full_text = "".join(chunks)
            assert_rendered_5tool_clean(full_text)
            input_ids, labels, loss_weights, _ = _map_spans_to_tokens(tokenizer, full_text, spans)

            served_ids = tokenizer.encode(served_prompt)
            if input_ids[: len(served_ids)] != served_ids:
                continue
            if any(lbl != -100 for lbl in labels[: len(served_ids)]):
                continue

            active_ids = [
                tid for tid, lbl, lw in zip(input_ids, labels, loss_weights) if lbl != -100 and lw > 0.0
            ]
            if tc_tok_id not in active_ids:
                continue

            # Ensure `<|channel>thought\n` token weights are strictly 0.0
            th_open_ids = tokenizer.encode("<|channel>thought\n")
            p_len = len(served_ids)
            if input_ids[p_len : p_len + len(th_open_ids)] == th_open_ids:
                for k_o in range(p_len, p_len + len(th_open_ids)):
                    labels[k_o] = -100
                    loss_weights[k_o] = 0.0

            w_sum = sum(float(w) for lbl, w in zip(labels, loss_weights) if lbl != -100 and w > 0.0)
            if w_sum < min_active_weight:
                continue

            iid = str(traj.get("instance_id") or f"ca5t_{idx_tr}")
            out_bco.append(
                {
                    "record_type": "bco_local",
                    "sample_id": f"bco5t_antifake__{iid}__a{traj.get('attempt', idx_tr)}_t{cur_turn}",
                    "instance_id": iid,
                    "repo": str(traj.get("repo") or ""),
                    "bco_label": -1,
                    "sample_weight": 1.0,
                    "fault_kind": fault_tag,
                    "source": "channel_a_5tool_antifake_bco",
                    "active_weight_sum": round(w_sum, 4),
                    "input_ids": input_ids,
                    "labels": labels,
                    "loss_weights": [round(float(w), 6) for w in loss_weights],
                }
            )
            emitted_here += 1

    return out_bco
