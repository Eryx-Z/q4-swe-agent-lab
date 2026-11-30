#!/usr/bin/env python3
"""Exact vLLM v0.19.1 Gemma 4 multi-turn trajectory renderer, SWE-Lego step-error masker,
PATA 3-tier thought weighter, and Stage 1 / Stage 2 token contract builder.

Aligns byte-for-byte with vLLM v0.19.1 (tool_chat_template_gemma4.jinja):
  - <bos><|turn>system\\n<|think|>{system_v2_lora.md + ## Task} (NO extra newline after <|think|>)
  - 6-tool declarations flattened via normalize_schema_dict (no any_of) with dictsort keys
  - Single continuous <|turn>model\\n...<turn|> across tool chains (<tool_call|> directly
    followed by <|tool_response>, NEVER inserting <turn|> or <|turn>user between them)
  - Thought-internalized CONTRACT:/STATE: on the final line of <|channel>thought so tool turns
    keep message.content = None -> 100% verify_prefix_equivalence == True on single-pass packing!
  - Defensive normalization of legacy ADK role == "tool_responses" -> "tool" (with RuntimeWarning)
  - SWE-Lego predicate Step-Level Error Masking (B1-B4 blacklist -> -100, W1-W3 whitelist kept)
  - Region IDs & PATA 4-level priority thought weights:
      * region_id 0: masked (-100, weight 0.0)
      * region_id 1: struct (pure CE weight 1.0, incl. <|channel>thought\\n after <tool_response|>,
                     \\n<channel|>, and <turn|>)
      * region_id 2: thought_body (PATA Tier 1=0.15, Tier 2=0.25, Tier 3=0.40; or explicit float)
      * region_id 3: action (weight 1.0, <|tool_call>...<tool_call|> and final Done.)
  - Breadcrumb-Segment fallback (build_breadcrumb_segment_examples) for legacy visible-content turns.
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from jinja2 import Environment

from q4_swe_lab.data.leakage_guard import extract_patch_files

try:
    from tokenizers import Tokenizer as HFTokenizer
except ImportError:  # pragma: no cover
    HFTokenizer = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(__file__).resolve().parent
C1_SUBMISSION_DIR = (
    REPO_ROOT / "configs" / "harness"
)
C1_SYSTEM_PROMPT_PATH = REPO_ROOT / "configs" / "harness" / "prompts" / "system_5tool_editguard.md"
SYSTEM_V2_LORA_PROMPT_PATH = DATA_DIR / "prompts" / "system_v2_lora.md"
VLLM_V0_19_1_TEMPLATE_PATH = REPO_ROOT / "configs" / "harness" / "templates" / "vllm_v0_19_1_gemma4.jinja"

# Verified against google/gemma-4-31B-it-qat-w4a16-ct tokenizer.json & generation_config.json
SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<pad>": 0,
    "<eos>": 1,
    "<bos>": 2,
    "<unk>": 3,
    "<mask>": 4,
    "<|tool>": 46,
    "<tool|>": 47,
    "<|tool_call>": 48,
    "<tool_call|>": 49,
    "<|tool_response>": 50,
    "<tool_response|>": 51,
    '<|"|>': 52,
    "<|think|>": 98,
    "<|channel>": 100,
    "<channel|>": 101,
    "<|turn>": 105,
    "<turn|>": 106,
}
EOS_TOKEN_IDS: tuple[int, int, int] = (1, 106, 50)
STR_DELIM = '<|"|>'
ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ALLOWED_C1_TOOLS: tuple[str, ...] = (
    "run_command",
    "read_file",
    "edit_file",
    "write_file",
    "get_status",
    "submit_patch",
)
BILLABLE_TOOL_NAMES: frozenset[str] = frozenset(
    {"run_command", "read_file", "edit_file", "write_file"}
)

# Region ID contract (100% aligned with trainer-author g4lora.py / train_stage1_asft.py)
REGION_MASKED = 0
REGION_STRUCT = 1
REGION_THOUGHT_BODY = 2
REGION_ACTION = 3

# Legacy flat constants (preserved for backward compatibility) & v2 PATA tier thought weights
STAGE1_W_THOUGHT = 0.35
STAGE2_W_THOUGHT = 0.20
PATA_TIER_WEIGHTS: dict[int, float] = {
    1: 0.15,  # Mechanical / closing / low-budget <= 4
    2: 0.25,  # Regular search / read / test
    3: 0.40,  # 4 deep cognitive nodes (Turn 1 contract, edit, post-compaction, post-diff audit)
}

_SPAN_KIND_TO_REGION: dict[str, int] = {
    "thought_open": REGION_STRUCT,
    "thought_close": REGION_STRUCT,
    "thought_empty": REGION_STRUCT,
    "final_turn_close": REGION_STRUCT,
    "model_close": REGION_STRUCT,
    "thought_body": REGION_THOUGHT_BODY,
    "tool_call": REGION_ACTION,
    "final_text": REGION_ACTION,
    "breadcrumb": REGION_ACTION,
}

_PYTEST_EXIT_RE = re.compile(r"\bPYTEST_EXIT=(-?\d+)\b")
_WRAPPED_EXIT_RE = re.compile(r"\bEXIT=(-?\d+)\b")
_BUDGET_REMAINING_RE = re.compile(r"\bOnly\s+(\d+)\s+tool\s+call", re.IGNORECASE)
_BENIGN_GREP_DIFF_CMD_RE = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:git\s+grep|grep|egrep|fgrep|rg|diff|git\s+diff\s+--quiet|git\s+diff\s+--exit-code)\b"
)
_SHELL_SYNTAX_STDERR_RE = re.compile(
    r"(?:syntax error|unexpected EOF|command not found|No such file or directory|"
    r"Permission denied|Is a directory|invalid option|unrecognized arguments|"
    r"git grep:.*fatal:|fatal:\s+bad flag|fatal:\s+ambiguous argument)",
    re.IGNORECASE,
)
_INLINE_PY_SYNTAX_ERR_RE = re.compile(
    r'(?:File\s+"<(?:stdin|string)>"[^\n]*\n(?:.*\n){0,4}?\s*(?:SyntaxError|IndentationError|TabError):|'
    r"(?:SyntaxError|IndentationError|TabError):.*<(?:stdin|string)>)",
    re.MULTILINE,
)
_ATOMIC_PY_REPO_EDIT_RE = re.compile(
    r"\bpython3?\b[\s\S]*(?:\.write_text\s*\(|open\s*\([^)]*,\s*['\"][wa]['\"]|\bast\.parse\s*\()",
    re.MULTILINE,
)
_TEST_OR_COMPILE_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|py_compile)\b",
    re.IGNORECASE,
)


def validate_adapter_name(name: str) -> tuple[bool, str | None]:
    """Validate Target Runtime adapter naming rules (rejects 'gemma4' substring bug)."""
    if not name or not ADAPTER_NAME_RE.fullmatch(name):
        return False, f"invalid_adapter_name_pattern:{name!r}"
    if "gemma4" in name.lower():
        return (
            False,
            f"forbidden_gemma4_substring:{name!r} (triggers ADK lite_llm.py role='tool_responses' bug)",
        )
    return True, None


def find_cached_gemma4_tokenizer_json() -> Path | None:
    """Locate cached google/gemma-4-31B-it-qat-w4a16-ct tokenizer.json if present."""
    candidates: list[Path] = []
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for model_dir in (
        "models--google--gemma-4-31B-it-qat-w4a16-ct",
        "models--google--gemma-4-12B-it-qat-w4a16-ct",
        "models--google--gemma-4-E4B-it-qat-w4a16-ct",
    ):
        snap_root = hub / model_dir / "snapshots"
        if snap_root.exists():
            for p in sorted(snap_root.glob("*/tokenizer.json")):
                candidates.append(p)
    local_meta = REPO_ROOT / "configs" / "model_meta" / "tokenizer.json"
    if local_meta.exists():
        candidates.insert(0, local_meta)
    return candidates[0] if candidates else None


_SHARED_HF_TOKENIZERS: dict[str, Any] = {}


class Gemma4TokenizerWrapper:
    """Thin wrapper over real HF tokenizers.Tokenizer with exact offset support & shared vocab cache."""

    def __init__(self, tokenizer_json_path: Path | None = None) -> None:
        if HFTokenizer is None:
            raise RuntimeError("`tokenizers` package is required.")
        path = tokenizer_json_path or find_cached_gemma4_tokenizer_json()
        if path is None or not Path(path).exists():
            raise FileNotFoundError(
                "Gemma 4 tokenizer.json not found in local HuggingFace cache."
            )
        self.path = Path(path).resolve()
        cache_key = str(self.path)
        if cache_key not in _SHARED_HF_TOKENIZERS:
            tok_inst = HFTokenizer.from_file(cache_key)
            _SHARED_HF_TOKENIZERS[cache_key] = tok_inst
            self._tok = tok_inst
            self.verify_special_tokens()
        else:
            self._tok = _SHARED_HF_TOKENIZERS[cache_key]

    def verify_special_tokens(self) -> None:
        """Assert that real tokenizer.json matches verified Gemma 4 special token IDs."""
        for token_str, expected_id in SPECIAL_TOKEN_IDS.items():
            actual_id = self._tok.token_to_id(token_str)
            if actual_id != expected_id:
                raise AssertionError(
                    f"Special token ID mismatch for {token_str!r}: "
                    f"expected {expected_id}, got {actual_id}"
                )

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self._tok.encode(text, add_special_tokens=False)
        return list(enc.ids), [tuple(o) for o in enc.offsets]

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)


def load_c1_system_prompt(
    problem_description: str,
    hints: str | None = None,
    system_md_path: Path = C1_SYSTEM_PROMPT_PATH,
) -> str:
    """Render system prompt markdown with {problem_description} and {hints?}."""
    template = Path(system_md_path).read_text(encoding="utf-8")
    rendered = template.replace("{problem_description}", problem_description.strip())
    hints_clean = (hints or "").strip()
    if hints_clean:
        rendered = rendered.replace("{hints?}", hints_clean)
    else:
        rendered = rendered.replace("\n{hints?}", "").replace("{hints?}", "")
    return rendered.strip()


def load_v2_lora_system_prompt(
    problem_description: str,
    hints: str | None = None,
    system_md_path: Path = SYSTEM_V2_LORA_PROMPT_PATH,
) -> str:
    """Render v2 LoRA system prompt (thought-internalized CONTRACT:/STATE:, dual-mode edit, 4D audit)."""
    return load_c1_system_prompt(
        problem_description=problem_description,
        hints=hints,
        system_md_path=system_md_path,
    )


def normalize_schema_dict(schema: dict[str, Any]) -> dict[str, Any]:
    """Flatten nullable any_of/anyOf branches matching agent_harness._normalize_schema_dict."""
    out = dict(schema)
    for key in ("any_of", "anyOf"):
        any_of = out.get(key)
        if isinstance(any_of, list):
            non_null = [
                b
                for b in any_of
                if isinstance(b, dict) and str(b.get("type", "")).lower() != "null"
            ]
            has_null = any(
                isinstance(b, dict) and str(b.get("type", "")).lower() == "null"
                for b in any_of
            )
            if has_null:
                out["nullable"] = True
            if len(non_null) == 1 and not out.get("type"):
                out.pop(key, None)
                for k, v in non_null[0].items():
                    out.setdefault(k, v)
    if isinstance(out.get("properties"), dict):
        out["properties"] = {
            k: normalize_schema_dict(v) if isinstance(v, dict) else v
            for k, v in out["properties"].items()
        }
    return out


def get_c1_tool_declarations() -> list[dict[str, Any]]:
    """Return exact core_6tool 6-tool OpenAI declarations (normalized, no any_of)."""
    raw_tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": (
                    "Execute a shell command inside the repository sandbox.\n\n"
                    "You can run any shell command (Python scripts, tests, git commands, etc.).\n"
                    "The command runs in the repository workspace. No network access."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": 'Shell command to execute (e.g., "pytest tests/", "python3 script.py").',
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
                    "to a maximum number of lines (default: 150 lines)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {
                            "type": "string",
                            "description": 'Relative path within the workspace directory (e.g., "fastapi/main.py", "pyproject.toml").',
                        },
                        "start_line": {
                            "any_of": [{"type": "integer"}, {"type": "null"}],
                            "description": "Optional starting line number (1-indexed, inclusive).",
                        },
                        "end_line": {
                            "any_of": [{"type": "integer"}, {"type": "null"}],
                            "description": "Optional ending line number (1-indexed, inclusive).",
                        },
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
                    "surrounding context in old_string to ensure an unambiguous match."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {
                            "type": "string",
                            "description": "Relative path to the target file.",
                        },
                        "old_string": {
                            "type": "string",
                            "description": "Text block to replace.",
                        },
                        "new_string": {
                            "type": "string",
                            "description": "Replacement text block.",
                        },
                        "allow_multiple": {
                            "type": "boolean",
                            "description": "Replace all occurrences of old_string if True.",
                        },
                    },
                    "required": ["filepath", "old_string", "new_string"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {
                            "type": "string",
                            "description": "Relative path to the file to create or overwrite.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Full content of the file.",
                        },
                    },
                    "required": ["filepath", "content"],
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
                    "can submit multiple times; only the final submission is evaluated."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
    ]
    for tool in raw_tools:
        tool["function"]["parameters"] = normalize_schema_dict(
            tool["function"]["parameters"]
        )
    return raw_tools


def format_argument(value: Any, *, escape_keys: bool = True) -> str:
    """Exact replica of vLLM v0.19.1 Gemma 4 Jinja format_argument macro."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f"{STR_DELIM}{value}{STR_DELIM}"
    if isinstance(value, dict):
        parts: list[str] = []
        for k in sorted(value.keys()):
            k_str = f"{STR_DELIM}{k}{STR_DELIM}" if escape_keys else str(k)
            parts.append(f"{k_str}:{format_argument(value[k], escape_keys=escape_keys)}")
        return "{" + ",".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(
            format_argument(item, escape_keys=escape_keys) for item in value
        ) + "]"
    if value is None:
        return "null"
    return str(value)


def _format_parameters(properties: dict[str, Any]) -> str:
    standard_keys = {"description", "type", "properties", "required", "nullable"}
    out: list[str] = []
    for key in sorted(properties.keys()):
        if key in standard_keys:
            continue
        val = properties[key]
        fields: list[str] = []
        if val.get("description"):
            fields.append(f"description:{STR_DELIM}{val['description']}{STR_DELIM}")
        if val.get("nullable"):
            fields.append("nullable:true")
        vtype = str(val["type"]).upper()
        if vtype == "STRING" and val.get("enum"):
            fields.append(f"enum:{format_argument(val['enum'], escape_keys=True)}")
        elif vtype == "OBJECT":
            sub_props = (
                val.get("properties") if isinstance(val.get("properties"), dict) else val
            )
            fields.append(f"properties:{{{_format_parameters(sub_props)}}}")
            if val.get("required"):
                req = ",".join(f"{STR_DELIM}{r}{STR_DELIM}" for r in val["required"])
                fields.append(f"required:[{req}]")
        elif vtype == "ARRAY" and isinstance(val.get("items"), dict) and val["items"]:
            item_parts: list[str] = []
            for ik in sorted(val["items"].keys()):
                iv = val["items"][ik]
                if iv is None:
                    continue
                if ik == "properties" and isinstance(iv, dict):
                    item_parts.append(f"properties:{{{_format_parameters(iv)}}}")
                elif ik == "required":
                    req = ",".join(f"{STR_DELIM}{r}{STR_DELIM}" for r in iv)
                    item_parts.append(f"required:[{req}]")
                elif ik == "type":
                    if isinstance(iv, str):
                        item_parts.append(
                            f"type:{format_argument(iv.upper(), escape_keys=True)}"
                        )
                    else:
                        item_parts.append(
                            f"type:{format_argument([str(x).upper() for x in iv], escape_keys=True)}"
                        )
                else:
                    item_parts.append(f"{ik}:{format_argument(iv, escape_keys=True)}")
            fields.append("items:{" + ",".join(item_parts) + "}")
        fields.append(f"type:{STR_DELIM}{vtype}{STR_DELIM}")
        out.append(f"{key}:{{{','.join(fields)}}}")
    return ",".join(out)


def format_function_declaration(tool: dict[str, Any]) -> str:
    """Exact replica of vLLM v0.19.1 format_function_declaration macro."""
    fn = tool["function"]
    parts = [
        f"declaration:{fn['name']}{{description:{STR_DELIM}{fn['description']}{STR_DELIM}"
    ]
    params = fn.get("parameters")
    if params:
        p_parts: list[str] = []
        if params.get("properties"):
            p_parts.append(f"properties:{{{_format_parameters(params['properties'])}}}")
        if params.get("required"):
            req = ",".join(f"{STR_DELIM}{item}{STR_DELIM}" for item in params["required"])
            p_parts.append(f"required:[{req}]")
        if params.get("type"):
            p_parts.append(f"type:{STR_DELIM}{str(params['type']).upper()}{STR_DELIM}")
        parts.append(",parameters:{" + ",".join(p_parts) + "}")
    if "response" in fn:
        resp = fn["response"]
        r_parts: list[str] = []
        if resp.get("description"):
            r_parts.append(f"description:{STR_DELIM}{resp['description']}{STR_DELIM}")
        if str(resp.get("type", "")).upper() == "OBJECT":
            r_parts.append(f"type:{STR_DELIM}OBJECT{STR_DELIM}")
        parts.append(",response:{" + ",".join(r_parts) + "}")
    parts.append("}")
    return "".join(parts)


def format_tool_call(name: str, arguments: dict[str, Any] | str | None) -> str:
    """Format a single Gemma 4 tool call with unquoted dictsort keys & <|"|> strings."""
    if isinstance(arguments, str):
        parsed = json.loads(arguments) if arguments.strip() else {}
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Tool call arguments must deserialize to dict, got {type(parsed)}"
            )
        args_dict = parsed
    elif arguments is None:
        args_dict = {}
    elif isinstance(arguments, dict):
        args_dict = arguments
    else:
        raise TypeError(f"Unsupported arguments type: {type(arguments)}")

    body = ",".join(
        f"{k}:{format_argument(args_dict[k], escape_keys=False)}"
        for k in sorted(args_dict.keys())
    )
    return f"<|tool_call>call:{name}{{{body}}}<tool_call|>"


def format_tool_response(tool_name: str, response: Any) -> str:
    """Format a single Gemma 4 tool response matching vLLM v0.19.1."""
    if isinstance(response, dict):
        body = ",".join(
            f"{k}:{format_argument(response[k], escape_keys=False)}"
            for k in sorted(response.keys())
        )
        return f"<|tool_response>response:{tool_name}{{{body}}}<tool_response|>"
    return (
        f"<|tool_response>response:{tool_name}"
        f"{{value:{format_argument(response, escape_keys=False)}}}<tool_response|>"
    )


def normalize_tool_role_messages(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Defensively normalize legacy ADK role=='tool_responses' to role=='tool' with warning."""
    out: list[dict[str, Any]] = []
    warned = False
    for msg in messages:
        m = dict(msg)
        if m.get("role") == "tool_responses":
            if not warned:
                warnings.warn(
                    "Detected message role='tool_responses' (ADK unhyphenated 'gemma4' alias bug); "
                    "normalizing automatically to role='tool'.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                warned = True
            embedded = m.get("tool_responses")
            if isinstance(embedded, list) and m.get("content") is None:
                for tr in embedded:
                    if isinstance(tr, dict):
                        resp_val = tr.get("response")
                        content_val = (
                            json.dumps(resp_val, ensure_ascii=False)
                            if isinstance(resp_val, dict)
                            else str(resp_val or "")
                        )
                        out.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tr.get("id") or tr.get("tool_call_id") or ""),
                                "name": str(tr.get("name") or "unknown"),
                                "content": content_val,
                            }
                        )
                continue
            m["role"] = "tool"
        out.append(m)
    return out


def _normalize_messages_for_vllm_v0_19_1(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize tool_responses -> tool, reasoning_content -> reasoning, and JSON tool args."""
    role_normed = normalize_tool_role_messages(messages)
    out: list[dict[str, Any]] = []
    for msg in role_normed:
        m = dict(msg)
        if m.get("reasoning") is None and m.get("reasoning_content") is not None:
            m["reasoning"] = m["reasoning_content"]
        if m.get("tool_calls"):
            new_tcs = []
            for tc in m["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except Exception:
                        pass
                tc_copy["function"] = fn
                new_tcs.append(tc_copy)
            m["tool_calls"] = new_tcs
        out.append(m)
    return out


_JINJA_ENV = Environment()
_CACHED_V0_19_1_TEMPLATE = None


def render_vllm_v0_19_1_prompt(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    *,
    enable_thinking: bool = True,
    add_generation_prompt: bool = True,
    bos_token: str = "<bos>",
    template_path: Path = VLLM_V0_19_1_TEMPLATE_PATH,
) -> str:
    """Render exact vLLM v0.19.1 served prompt using tool_chat_template_gemma4.jinja."""
    global _CACHED_V0_19_1_TEMPLATE
    if _CACHED_V0_19_1_TEMPLATE is None or template_path != VLLM_V0_19_1_TEMPLATE_PATH:
        tpl = _JINJA_ENV.from_string(Path(template_path).read_text(encoding="utf-8"))
        if template_path == VLLM_V0_19_1_TEMPLATE_PATH:
            _CACHED_V0_19_1_TEMPLATE = tpl
    else:
        tpl = _CACHED_V0_19_1_TEMPLATE

    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    return tpl.render(
        messages=norm_msgs,
        tools=list(tools) if tools else None,
        bos_token=bos_token,
        enable_thinking=enable_thinking,
        add_generation_prompt=add_generation_prompt,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Tool-response introspection, SWE-Lego B1-B4 / W1-W3 Error Masking & PATA Tiers
# ──────────────────────────────────────────────────────────────────────────────


def _parse_json_obj(raw: Any) -> Any:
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


_UNIFIED_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def count_patch_changed_lines(patch: str) -> int:
    """Count added/deleted lines in a unified diff using hunk-aware parsing.

    Skips file/diff metadata headers (`diff --git`, `index `, `--- `, `+++ `) strictly
    outside hunks (or after a hunk's declared old/new line counts reach zero), while
    accurately counting real source lines inside `@@ ... @@` hunks even when those
    source lines themselves begin with `++`/`--` (e.g. `+++x`, `---x`, `--- heading`).
    Matches `git apply --numstat` semantics on valid unified diffs.
    """
    count = 0
    in_hunk = False
    old_rem = 0
    new_rem = 0
    for line in (patch or "").splitlines():
        if in_hunk:
            if line.startswith(("diff --git ", "index ")):
                in_hunk = False
                continue
            m_hunk = _UNIFIED_HUNK_HEADER_RE.match(line)
            if m_hunk:
                old_rem = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
                new_rem = int(m_hunk.group(4)) if m_hunk.group(4) is not None else 1
                in_hunk = True
                continue
            if old_rem <= 0 and new_rem <= 0 and (
                line.startswith(("--- ", "+++ ")) or not line.startswith(("+", "-", " ", "\\"))
            ):
                in_hunk = False
                continue
            if line.startswith("\\"):
                continue
            if line.startswith("+"):
                count += 1
                new_rem -= 1
            elif line.startswith("-"):
                count += 1
                old_rem -= 1
            elif line.startswith(" ") or line == "":
                old_rem -= 1
                new_rem -= 1
            else:
                in_hunk = False
        else:
            m_hunk = _UNIFIED_HUNK_HEADER_RE.match(line)
            if m_hunk:
                old_rem = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
                new_rem = int(m_hunk.group(4)) if m_hunk.group(4) is not None else 1
                in_hunk = True
    return count


def resolve_trajectory_patch(trajectory: Mapping[str, Any]) -> tuple[str, str | None]:
    """Unify `patch` and `submitted_patch` across Mode A/B/C & legacy schemas.

    Returns:
        `(canonical_patch, conflict_error)`. If both `patch` and `submitted_patch` are
        present (non-None) with differing normalized contents, returns `("", "patch_and_submitted_patch_mismatch")`.
    """
    has_patch = ("patch" in trajectory) and (trajectory.get("patch") is not None)
    has_sub = ("submitted_patch" in trajectory) and (trajectory.get("submitted_patch") is not None)
    p_str = str(trajectory.get("patch") or "")
    s_str = str(trajectory.get("submitted_patch") or "")
    if has_patch and has_sub and p_str.strip() != s_str.strip():
        return "", "patch_and_submitted_patch_mismatch"
    return (p_str if has_patch else s_str), None


def is_synthetic_stub_trajectory(trajectory: Mapping[str, Any]) -> bool:
    """Return True if trajectory (or its metadata/messages) is flagged as a synthetic test stub."""
    if bool(trajectory.get("is_synthetic_stub")):
        return True
    meta = trajectory.get("metadata")
    if isinstance(meta, Mapping) and bool(meta.get("is_synthetic_stub")):
        return True
    for m in trajectory.get("messages") or []:
        if isinstance(m, Mapping) and bool(m.get("is_synthetic_stub")):
            return True
    return False


def unpack_tool_response_fields(resp: Any, command: str = "") -> dict[str, Any]:
    """Extract normalized status, error_type, exit_code, stdout, stderr, pytest_exit, budget_remaining."""
    parsed = _parse_json_obj(resp)
    if not isinstance(parsed, dict):
        raw_str = str(resp or "")
        status = "error" if '"status": "error"' in raw_str else "ok"
        m_py = _PYTEST_EXIT_RE.search(raw_str)
        m_b = _BUDGET_REMAINING_RE.search(raw_str)
        return {
            "status": status,
            "error_type": "",
            "error_message": "",
            "exit_code": None,
            "stdout": raw_str,
            "stderr": "",
            "has_details": False,
            "pytest_exit": int(m_py.group(1)) if m_py else None,
            "budget_remaining": int(m_b.group(1)) if m_b else None,
        }

    status = str(parsed.get("status", "")).lower()
    error_type = str(parsed.get("error_type", ""))
    error_message = str(parsed.get("error_message", ""))
    details = parsed.get("details")
    has_details = isinstance(details, dict)
    det_dict = details if isinstance(details, dict) else {}

    exit_code = (
        parsed.get("exit_code")
        if parsed.get("exit_code") is not None
        else det_dict.get("exit_code")
    )
    if exit_code is not None:
        try:
            exit_code = int(exit_code)
        except Exception:
            exit_code = None

    stdout = str(
        parsed.get("stdout")
        if parsed.get("stdout") is not None
        else det_dict.get("stdout", "")
    )
    stderr = str(
        parsed.get("stderr")
        if parsed.get("stderr") is not None
        else det_dict.get("stderr", "")
    )

    combined_out = f"{stdout}\n{stderr}\n{error_message}"
    pytest_exit: int | None = None
    m_py = _PYTEST_EXIT_RE.search(combined_out)
    if m_py:
        pytest_exit = int(m_py.group(1))
    elif "pytest" in (command or ""):
        m_ex = _WRAPPED_EXIT_RE.search(combined_out)
        if m_ex:
            pytest_exit = int(m_ex.group(1))

    budget_remaining: int | None = None
    bw = parsed.get("budget_warning")
    if isinstance(bw, dict) and bw.get("remaining") is not None:
        try:
            budget_remaining = int(bw["remaining"])
        except Exception:
            budget_remaining = None
    elif bw is not None:
        m_bw = _BUDGET_REMAINING_RE.search(str(bw))
        if m_bw:
            budget_remaining = int(m_bw.group(1))
    if budget_remaining is None and parsed.get("remaining_tool_calls") is not None:
        try:
            budget_remaining = int(parsed["remaining_tool_calls"])
        except Exception:
            budget_remaining = None

    return {
        "status": status,
        "error_type": error_type,
        "error_message": error_message,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "has_details": has_details,
        "pytest_exit": pytest_exit,
        "budget_remaining": budget_remaining,
    }


def is_w1_benign_grep_or_diff(
    tool_name: str,
    arguments: dict[str, Any] | None,
    resp: Any,
) -> bool:
    """W1 whitelist: empty git grep / grep / diff returning POSIX exit_code==1 with stderr==''."""
    if tool_name != "run_command":
        return False
    cmd = str((arguments or {}).get("command") or "").strip()
    if not cmd or not _BENIGN_GREP_DIFF_CMD_RE.search(cmd):
        return False
    if _TEST_OR_COMPILE_CMD_RE.search(cmd) or "python" in cmd:
        return False
    info = unpack_tool_response_fields(resp, command=cmd)
    if info["exit_code"] != 1:
        return False
    if info["stderr"].strip() != "":
        return False
    if _SHELL_SYNTAX_STDERR_RE.search(info["stdout"]) or _SHELL_SYNTAX_STDERR_RE.search(
        info["error_message"]
    ):
        return False
    return True


def is_repo_edit_call(tool_name: str, arguments: dict[str, Any] | None) -> bool:
    """Return True if a tool call modifies repository source files (edit_file/write_file/atomic py)."""
    args = arguments or {}
    if tool_name in ("edit_file", "write_file"):
        return True
    if tool_name == "run_command":
        cmd = str(args.get("command") or "")
        if _ATOMIC_PY_REPO_EDIT_RE.search(cmd):
            # Ignore pure /tmp/ scratch scripts that do not touch workspace files
            non_tmp_writes = not (
                "/tmp/" in cmd
                and cmd.count("/tmp/") >= (cmd.count("open(") + cmd.count("write_text("))
                and "ast.parse" not in cmd
            )
            return non_tmp_writes
    return False


def _is_b3_shell_or_cli_syntax_error(cmd: str, info: dict[str, Any]) -> bool:
    """B3 blacklist: bash syntax/missing command (exit 2/126/127), inline <stdin> SyntaxError, pytest 4/5."""
    exit_code = info["exit_code"]
    pytest_exit = info["pytest_exit"]
    eff_pytest_rc = pytest_exit if pytest_exit is not None else (
        exit_code if "pytest" in cmd else None
    )
    if eff_pytest_rc in (4, 5):
        return True

    combined_err = f"{info['stderr']}\n{info['error_message']}\n{info['stdout']}"
    if _INLINE_PY_SYNTAX_ERR_RE.search(combined_err):
        return True

    if exit_code in (126, 127):
        return True
    if exit_code == 2:
        # Distinguish pytest interrupted/assertion collection vs shell/CLI flag syntax error
        if _SHELL_SYNTAX_STDERR_RE.search(combined_err) or "pytest" not in cmd:
            return True
    if exit_code not in (None, 0) and "git grep:" in combined_err and "fatal:" in combined_err:
        return True
    return False


def extract_assistant_turn_records(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group conversation into structured per-assistant-turn records with paired tool steps."""
    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    records: list[dict[str, Any]] = []
    n = len(norm_msgs)
    i = 0
    asst_idx = 0
    preceding_user_texts: list[str] = []
    min_budget_seen: int | None = None

    while i < n:
        msg = norm_msgs[i]
        role = msg.get("role")
        if role in ("system", "developer"):
            i += 1
            continue
        if role == "user":
            utext = str(msg.get("content") or "")
            preceding_user_texts.append(utext)
            m_ub = _BUDGET_REMAINING_RE.search(utext)
            if m_ub:
                val = int(m_ub.group(1))
                min_budget_seen = val if min_budget_seen is None else min(min_budget_seen, val)
            i += 1
            continue
        if role != "assistant":
            i += 1
            continue

        cur_turn = asst_idx
        asst_idx += 1
        tcs = msg.get("tool_calls") or []
        resp_by_id: dict[str, Any] = {}
        resp_list: list[Any] = []
        j = i + 1
        while j < n and norm_msgs[j].get("role") == "tool":
            tmsg = norm_msgs[j]
            parsed_resp = _parse_json_obj(tmsg.get("content"))
            if tmsg.get("tool_call_id"):
                resp_by_id[str(tmsg["tool_call_id"])] = parsed_resp
            resp_list.append(parsed_resp)
            j += 1

        turn_steps: list[dict[str, Any]] = []
        for idx, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            targs = _parse_json_obj(fn.get("arguments"))
            if not isinstance(targs, dict):
                targs = {}
            tc_id = str(tc.get("id") or "")
            resp = resp_by_id.get(tc_id)
            if resp is None and idx < len(resp_list):
                resp = resp_list[idx]
            cmd_str = str(targs.get("command") or "") if tname == "run_command" else ""
            info = unpack_tool_response_fields(resp, command=cmd_str)
            turn_steps.append(
                {
                    "name": tname,
                    "arguments": targs,
                    "response": resp,
                    "info": info,
                }
            )

        budget_before_turn = min_budget_seen
        for st in turn_steps:
            b_rem = st["info"]["budget_remaining"]
            if b_rem is not None:
                min_budget_seen = (
                    b_rem if min_budget_seen is None else min(min_budget_seen, b_rem)
                )

        records.append(
            {
                "assistant_turn": cur_turn,
                "message_index": i,
                "next_message_index": j,
                "message": msg,
                "reasoning": str(msg.get("reasoning") or ""),
                "content": msg.get("content"),
                "steps": turn_steps,
                "preceding_user_texts": list(preceding_user_texts),
                "budget_remaining_before": budget_before_turn,
            }
        )
        preceding_user_texts.clear()
        i = j

    return records


def identify_masked_error_turns(
    messages: Sequence[dict[str, Any]],
) -> dict[int, str]:
    """SWE-Lego predicate Step-Level Error Masking (B1-B4 blacklist vs W1-W3 whitelist).

    Returns:
        Mapping {assistant_turn_idx: mask_reason} for turns whose assistant tokens
        must be set to labels=-100, loss_weights=0.0, region_ids=0 while keeping
        their text and tool responses in the causal prompt prefix.
    """
    turn_recs = extract_assistant_turn_records(messages)
    masked: dict[int, str] = {}
    has_prior_successful_edit = False
    successful_edit_turns: list[int] = []

    # Pre-scan which turns perform repository edits (for B4 subsequent-fix verification)
    edit_turn_flags: list[bool] = []
    for rec in turn_recs:
        is_ed = any(is_repo_edit_call(st["name"], st["arguments"]) for st in rec["steps"])
        edit_turn_flags.append(is_ed)

    for idx, rec in enumerate(turn_recs):
        t_idx = rec["assistant_turn"]
        steps = rec["steps"]

        turn_direct_error: str | None = None
        turn_applied_edit = False
        turn_post_edit_test_failed = False

        for st in steps:
            name = st["name"]
            args = st["arguments"]
            resp = st["response"]
            info = st["info"]
            status = info["status"]
            err_type = info["error_type"]
            cmd = str(args.get("command") or "") if name == "run_command" else ""

            # W1: Benign empty git grep / grep / diff (exit 1, stderr == "") -> NEVER mask
            if is_w1_benign_grep_or_diff(name, args, resp):
                continue

            # B1: Workspace file manipulation failure
            if name in ("edit_file", "read_file", "write_file"):
                if status == "error" or err_type in {
                    "FileEditError",
                    "FileReadError",
                    "FileWriteError",
                    "ValueError",
                    "TypeError",
                    "AmbiguousMatchError",
                }:
                    turn_direct_error = f"B1_{err_type or name}_error"
                    break
                if name in ("edit_file", "write_file"):
                    turn_applied_edit = True
                continue

            # B2: Framework / Timeout / GitDiffError / unknown-tool ToolErrorPlugin error
            if err_type in ("TimeoutExceeded", "GitDiffError") or name not in ALLOWED_C1_TOOLS:
                turn_direct_error = f"B2_{err_type or 'disallowed_tool'}"
                break
            if status == "error" and not info["has_details"] and name != "run_command":
                turn_direct_error = f"B2_{err_type or 'tool_schema_error'}"
                break
            if (
                name == "run_command"
                and status == "error"
                and not info["has_details"]
                and info["exit_code"] is None
                and err_type not in ("CommandError", "")
            ):
                turn_direct_error = f"B2_{err_type}"
                break

            # B3: Shell / inline script syntax error or pytest exit 4/5
            if name == "run_command":
                if _is_b3_shell_or_cli_syntax_error(cmd, info):
                    turn_direct_error = "B3_shell_or_pytest_cli_error"
                    break

                # Check if command is an atomic Python repo edit that succeeded vs failed
                if is_repo_edit_call(name, args):
                    if status == "error" or info["exit_code"] not in (None, 0):
                        turn_direct_error = "B1_atomic_python_edit_error"
                        break
                    turn_applied_edit = True
                    continue

                # Check test / py_compile failure:
                pytest_rc = info["pytest_exit"]
                cmd_failed = (pytest_rc is not None and pytest_rc != 0) or (
                    pytest_rc is None and info["exit_code"] not in (None, 0)
                )
                if cmd_failed:
                    # W2: Pre-edit reproduction failure (FAIL_BEFORE) -> NEVER mask
                    if not has_prior_successful_edit:
                        continue
                    # W3: Post-edit diagnostic test turn -> NEVER mask the test turn itself,
                    #     but trigger B4 retroactive masking on the preceding bad edit turn
                    #     if a subsequent repair edit follows!
                    if _TEST_OR_COMPILE_CMD_RE.search(cmd) or pytest_rc is not None:
                        turn_post_edit_test_failed = True
                        continue

        if turn_direct_error is not None:
            masked[t_idx] = turn_direct_error
            continue

        if turn_applied_edit:
            has_prior_successful_edit = True
            successful_edit_turns.append(t_idx)

        # B4: Retroactive bad-edit masking when post-edit test fails AND model later fixes & recovers
        if turn_post_edit_test_failed and successful_edit_turns:
            has_subsequent_repair_edit = any(edit_turn_flags[k] for k in range(idx + 1, len(turn_recs)))
            if has_subsequent_repair_edit:
                bad_edit_turn = successful_edit_turns[-1]
                if bad_edit_turn not in masked:
                    masked[bad_edit_turn] = f"B4_retroactive_bad_edit_caught_at_turn_{t_idx}"

    return masked


@dataclass(frozen=True)
class PataTierInfo:
    tier: int
    priority: int
    min_chars: int
    max_chars: int
    thought_weight: float
    reason: str


def _is_git_status_or_diff_only_cmd(cmd: str) -> bool:
    s = (cmd or "").strip()
    if not s:
        return False
    if "git status" not in s and "git diff" not in s:
        return False
    if "pytest" in s or _ATOMIC_PY_REPO_EDIT_RE.search(s):
        return False
    return True


def _is_sequential_read_call(
    curr_steps: Sequence[dict[str, Any]],
    prev_steps: Sequence[dict[str, Any]],
) -> bool:
    """Return True if current turn is a sequential pagination read_file of the previous read_file."""
    if len(curr_steps) != 1 or curr_steps[0]["name"] != "read_file":
        return False
    curr_args = curr_steps[0]["arguments"]
    curr_fp = str(curr_args.get("filepath") or "").removeprefix("/workspace/").removeprefix("./")
    curr_start = curr_args.get("start_line")
    if not curr_fp or curr_start is None:
        return False
    try:
        c_start_int = int(curr_start)
    except Exception:
        return False

    for pst in reversed(prev_steps):
        if pst["name"] != "read_file":
            continue
        p_args = pst["arguments"]
        p_fp = str(p_args.get("filepath") or "").removeprefix("/workspace/").removeprefix("./")
        if p_fp != curr_fp:
            continue
        p_resp = pst["response"]
        p_end = None
        if isinstance(p_resp, dict) and p_resp.get("end_line") is not None:
            try:
                p_end = int(p_resp["end_line"])
            except Exception:
                p_end = None
        if p_end is None and p_args.get("end_line") is not None:
            try:
                p_end = int(p_args["end_line"])
            except Exception:
                p_end = None
        p_start = int(p_args.get("start_line") or 1)
        if p_end is not None and c_start_int > p_start and (p_end - 15) <= c_start_int <= (p_end + 10):
            return True
    return False


def classify_pata_tier_for_turn(
    turn_recs: Sequence[dict[str, Any]],
    turn_idx: int,
    *,
    retained_assistant_turns: int = 0,
    has_for_context_root: bool = False,
) -> PataTierInfo:
    """Deterministic 4-level priority PATA 3-tier classifier for assistant turn `turn_idx`.

    Priority 0: budget_warning remaining <= 4 -> Tier 1 [20, 220], weight 0.15
    Priority 1: Turn 0 contract / edit turn / For context: wakeup turn /
                error recovery or post-git-diff final audit turn -> Tier 3 [700, 2000], weight 0.40
    Priority 2: Tool-less Done. / submit_patch / get_status / initiate git status && git diff /
                sequential pagination read_file -> Tier 1 [20, 280], weight 0.15
    Priority 3: All other regular turns -> Tier 2 [180, 650], weight 0.25
    """
    rec = turn_recs[turn_idx]
    curr_steps = rec["steps"]
    prev_rec = turn_recs[turn_idx - 1] if turn_idx > 0 else None
    prev_steps = prev_rec["steps"] if prev_rec is not None else []

    # ── Priority 0: budget_warning remaining <= 4 ────────────────────────────
    b_rem = rec.get("budget_remaining_before")
    if b_rem is not None and b_rem <= 4:
        return PataTierInfo(
            tier=1,
            priority=0,
            min_chars=20,
            max_chars=220,
            thought_weight=PATA_TIER_WEIGHTS[1],
            reason="p0_budget_warning_le_4",
        )

    # Determine whether any prior turn already applied a repo edit
    has_prior_edit = False
    for k in range(turn_idx):
        if any(is_repo_edit_call(s["name"], s["arguments"]) for s in turn_recs[k]["steps"]):
            has_prior_edit = True
            break

    # Check if current turn is a For context: compaction wakeup turn
    direct_for_context = any(
        "For context:" in ut for ut in rec.get("preceding_user_texts", [])
    )
    sliced_wakeup = (
        has_for_context_root
        and retained_assistant_turns > 0
        and turn_idx == retained_assistant_turns
    )
    is_post_compaction_wakeup = (
        (direct_for_context and retained_assistant_turns == 0)
        or (direct_for_context and turn_idx > 0)
        or sliced_wakeup
    )

    # Check if previous turn was itself a post-compaction wakeup turn
    prev_was_wakeup = False
    if prev_rec is not None:
        p_direct_fc = any(
            "For context:" in ut for ut in prev_rec.get("preceding_user_texts", [])
        )
        p_sliced_wu = (
            has_for_context_root
            and retained_assistant_turns > 0
            and (turn_idx - 1) == retained_assistant_turns
        )
        prev_was_wakeup = (
            (p_direct_fc and retained_assistant_turns == 0)
            or (p_direct_fc and (turn_idx - 1) > 0)
            or p_sliced_wu
        )

    # Check if previous turn had a real tool error (excluding W1 & W2)
    prev_had_error = False
    for pst in prev_steps:
        pname = pst["name"]
        pargs = pst["arguments"]
        presp = pst["response"]
        pinfo = pst["info"]
        if is_w1_benign_grep_or_diff(pname, pargs, presp):
            continue
        pcmd = str(pargs.get("command") or "") if pname == "run_command" else ""
        if pname == "run_command" and not has_prior_edit:
            if not _is_b3_shell_or_cli_syntax_error(pcmd, pinfo) and pinfo["error_type"] not in (
                "TimeoutExceeded",
                "GitDiffError",
            ):
                continue
        if (
            pinfo["status"] == "error"
            or pinfo["exit_code"] not in (None, 0)
            or (pinfo["pytest_exit"] is not None and pinfo["pytest_exit"] != 0)
        ):
            prev_had_error = True
            break

    # Check if previous turn ran `git diff` for final pre-submit audit
    prev_ran_git_diff = any(
        pst["name"] == "run_command"
        and "git diff" in str(pst["arguments"].get("command") or "")
        for pst in prev_steps
    )
    is_post_git_diff_audit = prev_ran_git_diff and not prev_was_wakeup

    is_opening_turn = turn_idx == 0 and not (has_for_context_root and retained_assistant_turns > 0)
    is_edit = any(is_repo_edit_call(st["name"], st["arguments"]) for st in curr_steps)

    # ── Priority 1: 4 Deep Cognitive Nodes -> Tier 3 [700, 2000] ─────────────
    if is_opening_turn:
        return PataTierInfo(
            tier=3,
            priority=1,
            min_chars=700,
            max_chars=2000,
            thought_weight=PATA_TIER_WEIGHTS[3],
            reason="p1_opening_contract_turn",
        )
    if is_post_compaction_wakeup:
        return PataTierInfo(
            tier=3,
            priority=1,
            min_chars=700,
            max_chars=2000,
            thought_weight=PATA_TIER_WEIGHTS[3],
            reason="p1_post_compaction_wakeup",
        )
    if is_edit:
        return PataTierInfo(
            tier=3,
            priority=1,
            min_chars=700,
            max_chars=2000,
            thought_weight=PATA_TIER_WEIGHTS[3],
            reason="p1_edit_turn",
        )
    if prev_had_error:
        return PataTierInfo(
            tier=3,
            priority=1,
            min_chars=700,
            max_chars=2000,
            thought_weight=PATA_TIER_WEIGHTS[3],
            reason="p1_error_recovery_turn",
        )
    if is_post_git_diff_audit:
        return PataTierInfo(
            tier=3,
            priority=1,
            min_chars=700,
            max_chars=2000,
            thought_weight=PATA_TIER_WEIGHTS[3],
            reason="p1_post_git_diff_audit_turn",
        )

    # ── Priority 2: Mechanical / Closing Turns -> Tier 1 [20, 280] ───────────
    curr_names = [st["name"] for st in curr_steps]
    if not curr_steps:
        return PataTierInfo(
            tier=1,
            priority=2,
            min_chars=20,
            max_chars=280,
            thought_weight=PATA_TIER_WEIGHTS[1],
            reason="p2_toolless_done_turn",
        )
    if all(n == "submit_patch" for n in curr_names):
        return PataTierInfo(
            tier=1,
            priority=2,
            min_chars=20,
            max_chars=280,
            thought_weight=PATA_TIER_WEIGHTS[1],
            reason="p2_submit_patch_turn",
        )
    if all(n == "get_status" for n in curr_names):
        return PataTierInfo(
            tier=1,
            priority=2,
            min_chars=20,
            max_chars=280,
            thought_weight=PATA_TIER_WEIGHTS[1],
            reason="p2_get_status_turn",
        )
    if len(curr_steps) == 1 and curr_steps[0]["name"] == "run_command":
        if _is_git_status_or_diff_only_cmd(str(curr_steps[0]["arguments"].get("command") or "")):
            return PataTierInfo(
                tier=1,
                priority=2,
                min_chars=20,
                max_chars=280,
                thought_weight=PATA_TIER_WEIGHTS[1],
                reason="p2_initiate_git_status_diff",
            )
    if _is_sequential_read_call(curr_steps, prev_steps):
        return PataTierInfo(
            tier=1,
            priority=2,
            min_chars=20,
            max_chars=280,
            thought_weight=PATA_TIER_WEIGHTS[1],
            reason="p2_sequential_read_file",
        )

    # ── Priority 3: Regular Locate / Test Turns -> Tier 2 [180, 650] ─────────
    return PataTierInfo(
        tier=2,
        priority=3,
        min_chars=180,
        max_chars=650,
        thought_weight=PATA_TIER_WEIGHTS[2],
        reason="p3_regular_turn",
    )


def classify_curriculum_tier(
    messages: Sequence[dict[str, Any]],
    *,
    patch: str = "",
    mask_until_assistant_turn: int = 0,
    num_tokens: int = 0,
    masked_error_turns: dict[int, str] | None = None,
) -> str:
    """Assign curriculum_tier ('easy' | 'medium' | 'hard') for Stage 1 ASFT scheduler."""
    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    has_compaction = mask_until_assistant_turn > 0 or any(
        m.get("role") == "user" and "For context:" in str(m.get("content") or "")
        for m in norm_msgs
    )
    patch_files = set(extract_patch_files(patch))
    turn_recs = extract_assistant_turn_records(norm_msgs)
    edited_files: set[str] = set(patch_files)
    billable_calls = 0
    for rec in turn_recs:
        for st in rec["steps"]:
            if st["name"] in BILLABLE_TOOL_NAMES:
                billable_calls += 1
            if st["name"] in ("edit_file", "write_file"):
                fp = str(st["arguments"].get("filepath") or "").removeprefix("/workspace/").removeprefix("./")
                if fp:
                    edited_files.add(fp)

    if has_compaction or len(edited_files) >= 2 or billable_calls >= 15 or num_tokens >= 12_000:
        return "hard"

    err_turns = masked_error_turns if masked_error_turns is not None else identify_masked_error_turns(norm_msgs)
    if len(edited_files) <= 1 and len(err_turns) == 0 and billable_calls <= 7 and num_tokens <= 6_000:
        return "easy"
    return "medium"


# ──────────────────────────────────────────────────────────────────────────────
# Core Trajectory Formatter, Token-Span Mapper & Prefix Equivalence Verifier
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class TextSpan:
    start: int
    end: int
    kind: str
    masked: bool
    weight: float
    turn_index: int
    region_id: int = REGION_MASKED


@dataclass
class FormattedExample:
    text: str
    input_ids: list[int]
    labels: list[int]
    loss_weights: list[float]
    region_ids: list[int] = field(default_factory=list)
    curriculum_tier: str = "medium"
    spans: list[TextSpan] = field(default_factory=list)
    assistant_turn_char_starts: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def num_active_tokens(self) -> int:
        return sum(
            1 for lbl, w in zip(self.labels, self.loss_weights) if lbl != -100 and w > 0.0
        )

    @property
    def total_loss_weight(self) -> float:
        return float(
            sum(w for lbl, w in zip(self.labels, self.loss_weights) if lbl != -100 and w > 0.0)
        )

    def to_stage1_record(
        self,
        *,
        sample_id: str,
        instance_id: str,
        task_weight: float = 1.0,
        curriculum_tier: str | None = None,
    ) -> dict[str, Any]:
        """Export exact Stage 1 JSONL dict matching trainer-author contract."""
        tier = curriculum_tier or self.curriculum_tier
        if tier not in ("easy", "medium", "hard"):
            raise ValueError(f"Invalid curriculum_tier={tier!r}")
        if not (
            len(self.input_ids)
            == len(self.labels)
            == len(self.loss_weights)
            == len(self.region_ids)
        ):
            raise AssertionError("Token array length mismatch in FormattedExample")
        return {
            "sample_id": str(sample_id),
            "instance_id": str(instance_id),
            "curriculum_tier": tier,
            "task_weight": float(task_weight),
            "input_ids": list(self.input_ids),
            "labels": list(self.labels),
            "loss_weights": [round(float(w), 6) for w in self.loss_weights],
            "region_ids": list(self.region_ids),
        }


@dataclass
class PrefixEquivalenceReport:
    ok: bool
    num_turns_checked: int
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    per_turn_prompt_lengths: list[int] = field(default_factory=list)


def _strip_thinking_markup(text: str) -> str:
    """Match strip_thinking macro from Gemma 4 template."""
    out = ""
    for part in text.split("<channel|>"):
        if "<|channel>" in part:
            out += part.split("<|channel>")[0]
        else:
            out += part
    return out.strip()


def _map_spans_to_tokens(
    tok: Gemma4TokenizerWrapper,
    full_text: str,
    spans: Sequence[TextSpan],
) -> tuple[list[int], list[int], list[float], list[int]]:
    """Project character-offset TextSpans onto exact token-level labels, loss_weights, region_ids."""
    input_ids, offsets = tok.encode_with_offsets(full_text)
    labels: list[int] = []
    loss_weights: list[float] = []
    region_ids: list[int] = []

    span_idx = 0
    n_spans = len(spans)
    # Priority when a token straddles two unmasked spans: struct (1) > action (3) > thought_body (2)
    region_priority = {REGION_STRUCT: 3, REGION_ACTION: 2, REGION_THOUGHT_BODY: 1, REGION_MASKED: 0}

    for tid, (c_start, c_end) in zip(input_ids, offsets):
        while span_idx < n_spans and spans[span_idx].end <= c_start:
            span_idx += 1
        if span_idx >= n_spans:
            labels.append(-100)
            loss_weights.append(0.0)
            region_ids.append(REGION_MASKED)
            continue

        overlapping: list[TextSpan] = []
        k = span_idx
        while k < n_spans and spans[k].start < max(c_end, c_start + 1):
            if spans[k].end > c_start:
                overlapping.append(spans[k])
            k += 1

        if not overlapping or any(sp.masked for sp in overlapping):
            labels.append(-100)
            loss_weights.append(0.0)
            region_ids.append(REGION_MASKED)
        else:
            weight = max(sp.weight for sp in overlapping)
            best_reg = max(
                (sp.region_id for sp in overlapping),
                key=lambda r: region_priority.get(r, 0),
            )
            labels.append(tid)
            loss_weights.append(float(weight))
            region_ids.append(int(best_reg))

    return input_ids, labels, loss_weights, region_ids


def format_trajectory(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    *,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    enable_thinking: bool = True,
    w_thought: float | None = None,
    mask_until_assistant_turn: int = 0,
    include_trailing_newline: bool = True,
    apply_step_error_masking: bool = True,
    patch: str = "",
    use_served_prompt_for_masked_prefix: bool = False,
) -> FormattedExample:
    """Render a multi-turn trajectory in exact vLLM v0.19.1 format with token-level masks/weights/regions.

    Args:
        messages: OpenAI-format conversation messages (system, user, assistant, tool...).
        tools: Tool declarations (defaults to None; pass get_c1_tool_declarations()).
        tokenizer: Real Gemma4TokenizerWrapper (loads default cached tokenizer if None).
        enable_thinking: Must be True for Gemma 4 thinking trajectories.
        w_thought: If None (v2 default), assigns per-turn PATA weights (0.15 / 0.25 / 0.40);
            if a float (e.g. 0.35 or 0.20), applies that fixed thought weight across active turns.
        mask_until_assistant_turn: Mask all assistant turns with index < this value to -100.
        include_trailing_newline: Append trailing '\\n' after final <turn|> (masked -100).
        apply_step_error_masking: Apply SWE-Lego B1-B4 error masking while preserving W1-W3.
        patch: Optional git diff used to refine curriculum_tier classification.
        use_served_prompt_for_masked_prefix: When mask_until_assistant_turn > 0, render the
            masked prefix directly via render_vllm_v0_19_1_prompt(..., add_generation_prompt=True)
            so compacted/legacy prefixes match v0.19.1 100% token-for-token.
    """
    tok = tokenizer or Gemma4TokenizerWrapper()
    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    tools_list = list(tools) if tools else []

    turn_recs = extract_assistant_turn_records(norm_msgs)
    has_for_context_root = any(
        m.get("role") == "user" and "For context:" in str(m.get("content") or "")
        for m in norm_msgs[:3]
    )
    pata_by_turn: dict[int, PataTierInfo] = {
        idx: classify_pata_tier_for_turn(
            turn_recs,
            idx,
            retained_assistant_turns=mask_until_assistant_turn,
            has_for_context_root=has_for_context_root,
        )
        for idx in range(len(turn_recs))
    }
    masked_error_turns: dict[int, str] = (
        identify_masked_error_turns(norm_msgs) if apply_step_error_masking else {}
    )

    chunks: list[str] = []
    spans: list[TextSpan] = []
    cursor = 0
    assistant_turn_char_starts: list[int] = []

    def emit(
        segment: str,
        *,
        kind: str,
        masked: bool,
        weight: float,
        turn_idx: int,
    ) -> None:
        nonlocal cursor
        if not segment:
            return
        start = cursor
        chunks.append(segment)
        cursor += len(segment)
        reg = REGION_MASKED if masked else _SPAN_KIND_TO_REGION.get(kind, REGION_ACTION)
        spans.append(
            TextSpan(
                start=start,
                end=cursor,
                kind=kind,
                masked=masked,
                weight=0.0 if masked else float(weight),
                turn_index=turn_idx,
                region_id=reg,
            )
        )

    # Fast exact path when masking leading prefix turns via render_vllm_v0_19_1_prompt
    if (
        use_served_prompt_for_masked_prefix
        and mask_until_assistant_turn > 0
        and mask_until_assistant_turn <= len(turn_recs)
    ):
        if mask_until_assistant_turn == len(turn_recs):
            served_all = render_vllm_v0_19_1_prompt(
                norm_msgs,
                tools=tools_list or None,
                enable_thinking=enable_thinking,
                add_generation_prompt=False,
            )
            emit(served_all, kind="served_prompt", masked=True, weight=0.0, turn_idx=-1)
            input_ids, labels, loss_weights, region_ids = _map_spans_to_tokens(
                tok, "".join(chunks), spans
            )
            ctier = classify_curriculum_tier(
                norm_msgs,
                patch=patch,
                mask_until_assistant_turn=mask_until_assistant_turn,
                num_tokens=len(input_ids),
                masked_error_turns=masked_error_turns,
            )
            return FormattedExample(
                text="".join(chunks),
                input_ids=input_ids,
                labels=labels,
                loss_weights=loss_weights,
                region_ids=region_ids,
                curriculum_tier=ctier,
                spans=spans,
                assistant_turn_char_starts=[],
                metadata={
                    "w_thought": w_thought if w_thought is not None else "pata",
                    "mask_until_assistant_turn": mask_until_assistant_turn,
                    "masked_error_turns": masked_error_turns,
                    "num_assistant_turns": len(turn_recs),
                },
            )

        first_active_msg_idx = turn_recs[mask_until_assistant_turn]["message_index"]
        served_prefix = render_vllm_v0_19_1_prompt(
            norm_msgs[:first_active_msg_idx],
            tools=tools_list or None,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        emit(
            served_prefix,
            kind="served_prompt",
            masked=True,
            weight=0.0,
            turn_idx=mask_until_assistant_turn - 1,
        )
        for _ in range(mask_until_assistant_turn):
            assistant_turn_char_starts.append(0)

        loop_msgs = norm_msgs[first_active_msg_idx:]
        assistant_idx = mask_until_assistant_turn
        # served_prefix with add_generation_prompt=True already leaves us inside an open model turn!
        prev_non_tool_role: str | None = "assistant"
        in_open_model_turn = True
        open_model_turn_had_content = False
        i = 0
    else:
        # 1. BOS + System block (vLLM v0.19.1: NO extra newline after <|think|>!)
        emit("<bos>", kind="bos", masked=True, weight=0.0, turn_idx=-1)
        loop_msgs = norm_msgs
        if (
            enable_thinking
            or tools_list
            or (norm_msgs and norm_msgs[0]["role"] in ("system", "developer"))
        ):
            emit(
                "<|turn>system\n",
                kind="system_header",
                masked=True,
                weight=0.0,
                turn_idx=-1,
            )
            if enable_thinking:
                emit("<|think|>", kind="think_flag", masked=True, weight=0.0, turn_idx=-1)
            if norm_msgs and norm_msgs[0]["role"] in ("system", "developer"):
                sys_content = str(norm_msgs[0].get("content") or "").strip()
                emit(sys_content, kind="system_body", masked=True, weight=0.0, turn_idx=-1)
                loop_msgs = norm_msgs[1:]
            for tool in tools_list:
                decl = f"<|tool>{format_function_declaration(tool).strip()}<tool|>"
                emit(decl, kind="tool_declaration", masked=True, weight=0.0, turn_idx=-1)
            emit("<turn|>\n", kind="system_close", masked=True, weight=0.0, turn_idx=-1)

        assistant_idx = 0
        prev_non_tool_role = None
        in_open_model_turn = False
        open_model_turn_had_content = False
        i = 0

    # 2. Messages loop — preserve single continuous <|turn>model\n...<turn|> across tool chains
    n_msgs = len(loop_msgs)
    while i < n_msgs:
        msg = loop_msgs[i]
        role = msg["role"]

        if role == "tool":
            i += 1
            continue

        if role == "user":
            # Exact alignment with vllm_v0_19_1_gemma4.jinja:318-320:
            # When the preceding assistant turn emitted tool_responses (`ns_tr_out.flag == True`)
            # and had NO `content` (`not message.get('content')`), v0.19.1 does NOT emit `<turn|>\n`
            # before `<|turn>user\n`!
            if in_open_model_turn:
                if open_model_turn_had_content:
                    emit(
                        "<turn|>\n",
                        kind="model_close_before_user",
                        masked=True,
                        weight=0.0,
                        turn_idx=assistant_idx - 1,
                    )
                in_open_model_turn = False
                open_model_turn_had_content = False
            user_content = msg.get("content")
            if isinstance(user_content, list):
                user_text = "\n".join(
                    str(p.get("text") or "").strip()
                    for p in user_content
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
            else:
                user_text = str(user_content or "").strip()
            emit(
                f"<|turn>user\n{user_text}<turn|>\n",
                kind="user_turn",
                masked=True,
                weight=0.0,
                turn_idx=-1,
            )
            prev_non_tool_role = "user"
            i += 1
            continue

        if role == "assistant":
            cur_asst = assistant_idx
            assistant_idx += 1
            turn_masked = (cur_asst < mask_until_assistant_turn) or (
                cur_asst in masked_error_turns
            )
            turn_w_thought = (
                float(w_thought)
                if w_thought is not None
                else pata_by_turn[cur_asst].thought_weight
            )

            continue_same_model_turn = (
                prev_non_tool_role == "assistant" and in_open_model_turn
            )
            if not continue_same_model_turn:
                emit(
                    "<|turn>model\n",
                    kind="model_open",
                    masked=True,
                    weight=0.0,
                    turn_idx=cur_asst,
                )
                in_open_model_turn = True

            assistant_turn_char_starts.append(cursor)

            reasoning = msg.get("reasoning")
            if reasoning is not None and str(reasoning) != "":
                emit(
                    "<|channel>thought\n",
                    kind="thought_open",
                    masked=turn_masked,
                    weight=1.0,
                    turn_idx=cur_asst,
                )
                emit(
                    str(reasoning),
                    kind="thought_body",
                    masked=turn_masked,
                    weight=turn_w_thought,
                    turn_idx=cur_asst,
                )
                emit(
                    "\n<channel|>",
                    kind="thought_close",
                    masked=turn_masked,
                    weight=1.0,
                    turn_idx=cur_asst,
                )
            elif enable_thinking and not msg.get("tool_calls") and not msg.get("content"):
                emit(
                    "<|channel>thought\n<channel|>",
                    kind="thought_empty",
                    masked=turn_masked,
                    weight=1.0,
                    turn_idx=cur_asst,
                )

            raw_content = msg.get("content")
            visible_text = ""
            if isinstance(raw_content, str) and raw_content.strip():
                visible_text = _strip_thinking_markup(raw_content)
            elif isinstance(raw_content, list):
                visible_text = _strip_thinking_markup(
                    "".join(
                        str(p.get("text") or "")
                        for p in raw_content
                        if isinstance(p, dict) and p.get("type") == "text"
                    )
                )

            tool_calls = msg.get("tool_calls") or []
            if visible_text:
                kind = "breadcrumb" if tool_calls else "final_text"
                emit(
                    visible_text,
                    kind=kind,
                    masked=turn_masked,
                    weight=1.0,
                    turn_idx=cur_asst,
                )

            if tool_calls:
                for tc in tool_calls:
                    fn = tc["function"]
                    tc_str = format_tool_call(fn["name"], fn.get("arguments"))
                    emit(
                        tc_str,
                        kind="tool_call",
                        masked=turn_masked,
                        weight=1.0,
                        turn_idx=cur_asst,
                    )

                j = i + 1
                saw_tool_resp = False
                while j < n_msgs and loop_msgs[j]["role"] == "tool":
                    tmsg = loop_msgs[j]
                    tname = tmsg.get("name") or "unknown"
                    tc_id = tmsg.get("tool_call_id")
                    for tc in tool_calls:
                        if tc.get("id") and tc.get("id") == tc_id:
                            tname = tc["function"]["name"]
                            break
                    tbody = tmsg.get("content")
                    if isinstance(tbody, list):
                        tbody = "".join(
                            str(p.get("text") or "")
                            for p in tbody
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                    tr_str = format_tool_response(tname, tbody)
                    emit(
                        tr_str,
                        kind="tool_response",
                        masked=True,
                        weight=0.0,
                        turn_idx=cur_asst,
                    )
                    saw_tool_resp = True
                    j += 1

                next_nt_role = loop_msgs[j]["role"] if j < n_msgs else None
                if next_nt_role != "assistant" and not saw_tool_resp:
                    emit(
                        "<turn|>",
                        kind="model_close",
                        masked=turn_masked,
                        weight=1.0,
                        turn_idx=cur_asst,
                    )
                    if include_trailing_newline:
                        emit(
                            "\n",
                            kind="trailing_nl",
                            masked=True,
                            weight=0.0,
                            turn_idx=cur_asst,
                        )
                    in_open_model_turn = False
                    open_model_turn_had_content = False
                elif saw_tool_resp:
                    in_open_model_turn = True
                    open_model_turn_had_content = bool(msg.get("content"))
                prev_non_tool_role = "assistant"
                i = j
                continue
            else:
                emit(
                    "<turn|>",
                    kind="final_turn_close",
                    masked=turn_masked,
                    weight=1.0,
                    turn_idx=cur_asst,
                )
                if include_trailing_newline:
                    emit(
                        "\n",
                        kind="trailing_nl",
                        masked=True,
                        weight=0.0,
                        turn_idx=cur_asst,
                    )
                in_open_model_turn = False
                open_model_turn_had_content = False
                prev_non_tool_role = "assistant"
                i += 1
                continue

        prev_non_tool_role = role
        i += 1

    full_text = "".join(chunks)
    input_ids, labels, loss_weights, region_ids = _map_spans_to_tokens(tok, full_text, spans)
    ctier = classify_curriculum_tier(
        norm_msgs,
        patch=patch,
        mask_until_assistant_turn=mask_until_assistant_turn,
        num_tokens=len(input_ids),
        masked_error_turns=masked_error_turns,
    )

    return FormattedExample(
        text=full_text,
        input_ids=input_ids,
        labels=labels,
        loss_weights=loss_weights,
        region_ids=region_ids,
        curriculum_tier=ctier,
        spans=spans,
        assistant_turn_char_starts=assistant_turn_char_starts,
        metadata={
            "w_thought": w_thought if w_thought is not None else "pata",
            "pata_tiers": {k: v.tier for k, v in pata_by_turn.items()},
            "pata_reasons": {k: v.reason for k, v in pata_by_turn.items()},
            "masked_error_turns": masked_error_turns,
            "mask_until_assistant_turn": mask_until_assistant_turn,
            "num_assistant_turns": assistant_idx,
            "curriculum_tier": ctier,
            "eos_token_ids": list(EOS_TOKEN_IDS),
            "tokenizer_path": str(tok.path),
        },
    )


def verify_prefix_equivalence(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    *,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    enable_thinking: bool = True,
    w_thought: float | None = None,
    start_assistant_turn: int = 0,
    packed_example: FormattedExample | None = None,
) -> PrefixEquivalenceReport:
    """Verify packed_ids[:len_t] == served_prompt_ids_t for every assistant turn t >= start_assistant_turn."""
    tok = tokenizer or Gemma4TokenizerWrapper()
    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    packed = packed_example or format_trajectory(
        norm_msgs,
        tools=tools,
        tokenizer=tok,
        enable_thinking=enable_thinking,
        w_thought=w_thought,
        mask_until_assistant_turn=start_assistant_turn,
        use_served_prompt_for_masked_prefix=(start_assistant_turn > 0),
    )
    packed_ids = packed.input_ids

    mismatches: list[dict[str, Any]] = []
    per_turn_lengths: list[int] = []
    asst_turn = 0
    turns_checked = 0

    for msg_idx, msg in enumerate(norm_msgs):
        if msg.get("role") != "assistant":
            continue
        if asst_turn < start_assistant_turn:
            asst_turn += 1
            continue
        turns_checked += 1
        prefix_messages = list(norm_msgs[:msg_idx])
        served_prompt_text = render_vllm_v0_19_1_prompt(
            prefix_messages,
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        served_ids = tok.encode(served_prompt_text)
        len_t = len(served_ids)
        per_turn_lengths.append(len_t)

        if packed_ids[:len_t] != served_ids:
            first_diff = 0
            limit = min(len(packed_ids), len_t)
            while first_diff < limit and packed_ids[first_diff] == served_ids[first_diff]:
                first_diff += 1
            mismatches.append(
                {
                    "assistant_turn": asst_turn,
                    "message_index": msg_idx,
                    "served_len": len_t,
                    "first_diff_token_index": first_diff,
                    "packed_tail": tok.decode(
                        packed_ids[max(0, first_diff - 4) : first_diff + 12]
                    ),
                    "served_tail": tok.decode(
                        served_ids[max(0, first_diff - 4) : first_diff + 12]
                    ),
                }
            )
        asst_turn += 1

    return PrefixEquivalenceReport(
        ok=(len(mismatches) == 0),
        num_turns_checked=turns_checked,
        mismatches=mismatches,
        per_turn_prompt_lengths=per_turn_lengths,
    )


def build_breadcrumb_segment_examples(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    *,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    enable_thinking: bool = True,
    w_thought: float | None = None,
    start_assistant_turn: int = 0,
    apply_step_error_masking: bool = True,
    patch: str = "",
) -> list[FormattedExample]:
    """Segment legacy trajectories ONLY at visible-content+tool_calls (or mid-trajectory user) boundaries.

    Unlike build_per_turn_step_examples (which explodes a 20-turn trace into 20 examples),
    this packs all contiguous `content=None` tool turns into single causal segments while
    rendering each segment's leading prefix with `render_vllm_v0_19_1_prompt` masked to -100,
    achieving 100% prefix equivalence on every active turn with minimal token overhead.
    """
    tok = tokenizer or Gemma4TokenizerWrapper()
    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    tools_list = list(tools) if tools else []
    turn_recs = extract_assistant_turn_records(norm_msgs)
    if not turn_recs or start_assistant_turn >= len(turn_recs):
        return []

    has_for_context_root = any(
        m.get("role") == "user" and "For context:" in str(m.get("content") or "")
        for m in norm_msgs[:3]
    )
    pata_by_turn: dict[int, PataTierInfo] = {
        idx: classify_pata_tier_for_turn(
            turn_recs,
            idx,
            retained_assistant_turns=start_assistant_turn,
            has_for_context_root=has_for_context_root,
        )
        for idx in range(len(turn_recs))
    }
    masked_error_turns: dict[int, str] = (
        identify_masked_error_turns(norm_msgs) if apply_step_error_masking else {}
    )

    # Identify segment ranges [seg_start, seg_end] (inclusive assistant turn indices)
    segments_turn_ranges: list[tuple[int, int]] = []
    seg_start = start_assistant_turn
    for t_idx in range(start_assistant_turn, len(turn_recs)):
        rec = turn_recs[t_idx]
        msg = rec["message"]
        raw_c = msg.get("content")
        vis = _strip_thinking_markup(raw_c) if isinstance(raw_c, str) and raw_c.strip() else ""
        has_tcs = bool(msg.get("tool_calls"))

        # Check if next turn is preceded by a mid-trajectory user message (which resets last_user_idx)
        next_has_user_nudge = (
            (t_idx + 1 < len(turn_recs))
            and bool(turn_recs[t_idx + 1]["preceding_user_texts"])
        )

        # A turn with visible content + tool_calls causes v0.19.1 reordering AFTER its tool response;
        # so it can be the LAST turn of the current segment, and the next segment starts at t_idx + 1!
        if (vis and has_tcs) or next_has_user_nudge or (t_idx == len(turn_recs) - 1):
            segments_turn_ranges.append((seg_start, t_idx))
            seg_start = t_idx + 1

    examples: list[FormattedExample] = []
    for seg_idx, (s_turn, e_turn) in enumerate(segments_turn_ranges):
        # Fast path: if single segment from turn 0 with no root For context: mismatch
        if s_turn == 0 and e_turn == len(turn_recs) - 1 and len(segments_turn_ranges) == 1:
            ex_single = format_trajectory(
                norm_msgs,
                tools=tools_list or None,
                tokenizer=tok,
                enable_thinking=enable_thinking,
                w_thought=w_thought,
                mask_until_assistant_turn=0,
                apply_step_error_masking=apply_step_error_masking,
                patch=patch,
            )
            ex_single.metadata["mode"] = "breadcrumb_segment"
            ex_single.metadata["segment_index"] = 0
            ex_single.metadata["segment_turn_range"] = [s_turn, e_turn]
            examples.append(ex_single)
            continue

        start_msg_idx = turn_recs[s_turn]["message_index"]
        served_prefix = render_vllm_v0_19_1_prompt(
            norm_msgs[:start_msg_idx],
            tools=tools_list or None,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        chunks: list[str] = [served_prefix]
        spans: list[TextSpan] = [
            TextSpan(
                start=0,
                end=len(served_prefix),
                kind="served_prompt",
                masked=True,
                weight=0.0,
                turn_index=s_turn,
                region_id=REGION_MASKED,
            )
        ]
        cursor = len(served_prefix)
        char_starts: list[int] = []

        def emit_seg(seg_str: str, kind: str, masked: bool, weight: float, t_i: int) -> None:
            nonlocal cursor
            if not seg_str:
                return
            reg = REGION_MASKED if masked else _SPAN_KIND_TO_REGION.get(kind, REGION_ACTION)
            spans.append(
                TextSpan(
                    start=cursor,
                    end=cursor + len(seg_str),
                    kind=kind,
                    masked=masked,
                    weight=0.0 if masked else float(weight),
                    turn_index=t_i,
                    region_id=reg,
                )
            )
            chunks.append(seg_str)
            cursor += len(seg_str)

        for t_i in range(s_turn, e_turn + 1):
            rec = turn_recs[t_i]
            msg = rec["message"]
            t_masked = t_i in masked_error_turns
            t_w_thought = (
                float(w_thought)
                if w_thought is not None
                else pata_by_turn[t_i].thought_weight
            )
            char_starts.append(cursor)

            reasoning = msg.get("reasoning")
            if reasoning is not None and str(reasoning) != "":
                emit_seg("<|channel>thought\n", "thought_open", t_masked, 1.0, t_i)
                emit_seg(str(reasoning), "thought_body", t_masked, t_w_thought, t_i)
                emit_seg("\n<channel|>", "thought_close", t_masked, 1.0, t_i)
            elif enable_thinking and not msg.get("tool_calls") and not msg.get("content"):
                emit_seg("<|channel>thought\n<channel|>", "thought_empty", t_masked, 1.0, t_i)

            raw_c = msg.get("content")
            vis = _strip_thinking_markup(raw_c) if isinstance(raw_c, str) and raw_c.strip() else ""
            tcs = msg.get("tool_calls") or []
            if vis:
                emit_seg(vis, "breadcrumb" if tcs else "final_text", t_masked, 1.0, t_i)

            if tcs:
                for tc in tcs:
                    fn = tc["function"]
                    emit_seg(
                        format_tool_call(fn["name"], fn.get("arguments")),
                        "tool_call",
                        t_masked,
                        1.0,
                        t_i,
                    )
                # Emit inline tool responses ONLY for intermediate turns in this segment
                if t_i < e_turn:
                    for m_k in range(rec["message_index"] + 1, rec["next_message_index"]):
                        tmsg = norm_msgs[m_k]
                        if tmsg.get("role") != "tool":
                            continue
                        tname = tmsg.get("name") or "unknown"
                        tc_id = tmsg.get("tool_call_id")
                        for tc in tcs:
                            if tc.get("id") and tc.get("id") == tc_id:
                                tname = tc["function"]["name"]
                                break
                        tbody = tmsg.get("content")
                        emit_seg(format_tool_response(tname, tbody), "tool_response", True, 0.0, t_i)
            else:
                emit_seg("<turn|>", "final_turn_close", t_masked, 1.0, t_i)
                emit_seg("\n", "trailing_nl", True, 0.0, t_i)

        full_text = "".join(chunks)
        input_ids, labels, loss_weights, region_ids = _map_spans_to_tokens(tok, full_text, spans)
        ctier = classify_curriculum_tier(
            norm_msgs,
            patch=patch,
            mask_until_assistant_turn=s_turn,
            num_tokens=len(input_ids),
            masked_error_turns=masked_error_turns,
        )
        examples.append(
            FormattedExample(
                text=full_text,
                input_ids=input_ids,
                labels=labels,
                loss_weights=loss_weights,
                region_ids=region_ids,
                curriculum_tier=ctier,
                spans=spans,
                assistant_turn_char_starts=char_starts,
                metadata={
                    "mode": "breadcrumb_segment",
                    "segment_index": seg_idx,
                    "segment_turn_range": [s_turn, e_turn],
                    "served_prompt_tokens": len(tok.encode(served_prefix)),
                    "masked_error_turns": masked_error_turns,
                    "w_thought": w_thought if w_thought is not None else "pata",
                },
            )
        )

    return examples


def build_per_turn_step_examples(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    *,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    enable_thinking: bool = True,
    w_thought: float | None = None,
    start_assistant_turn: int = 0,
    apply_step_error_masking: bool = False,
) -> list[FormattedExample]:
    """Build exact per-turn (served_prompt_t + live_completion_t) examples."""
    tok = tokenizer or Gemma4TokenizerWrapper()
    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    turn_recs = extract_assistant_turn_records(norm_msgs)
    masked_error_turns = (
        identify_masked_error_turns(norm_msgs) if apply_step_error_masking else {}
    )
    examples: list[FormattedExample] = []

    for cur_turn, rec in enumerate(turn_recs):
        if cur_turn < start_assistant_turn:
            continue
        msg_idx = rec["message_index"]
        msg = rec["message"]
        pata_info = classify_pata_tier_for_turn(turn_recs, cur_turn)
        turn_w_thought = float(w_thought) if w_thought is not None else pata_info.thought_weight
        t_masked = cur_turn in masked_error_turns

        served_prompt = render_vllm_v0_19_1_prompt(
            norm_msgs[:msg_idx],
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        chunks: list[str] = [served_prompt]
        spans: list[TextSpan] = [
            TextSpan(
                0,
                len(served_prompt),
                "served_prompt",
                True,
                0.0,
                cur_turn,
                REGION_MASKED,
            )
        ]
        cursor = len(served_prompt)

        def emit_active(seg: str, kind: str, weight: float) -> None:
            nonlocal cursor
            if not seg:
                return
            reg = REGION_MASKED if t_masked else _SPAN_KIND_TO_REGION.get(kind, REGION_ACTION)
            chunks.append(seg)
            spans.append(
                TextSpan(
                    cursor,
                    cursor + len(seg),
                    kind,
                    t_masked,
                    0.0 if t_masked else weight,
                    cur_turn,
                    reg,
                )
            )
            cursor += len(seg)

        reasoning = msg.get("reasoning")
        if reasoning:
            emit_active("<|channel>thought\n", "thought_open", 1.0)
            emit_active(str(reasoning), "thought_body", turn_w_thought)
            emit_active("\n<channel|>", "thought_close", 1.0)

        content = msg.get("content")
        visible = (
            _strip_thinking_markup(content)
            if isinstance(content, str) and content.strip()
            else ""
        )
        tool_calls = msg.get("tool_calls") or []
        if visible:
            emit_active(visible, "breadcrumb" if tool_calls else "final_text", 1.0)
        if tool_calls:
            for tc in tool_calls:
                emit_active(
                    format_tool_call(tc["function"]["name"], tc["function"].get("arguments")),
                    "tool_call",
                    1.0,
                )
        else:
            emit_active("<turn|>", "final_turn_close", 1.0)

        full_text = "".join(chunks)
        input_ids, labels, weights, region_ids = _map_spans_to_tokens(tok, full_text, spans)

        examples.append(
            FormattedExample(
                text=full_text,
                input_ids=input_ids,
                labels=labels,
                loss_weights=weights,
                region_ids=region_ids,
                curriculum_tier="medium",
                spans=spans,
                assistant_turn_char_starts=[len(served_prompt)],
                metadata={
                    "mode": "per_turn_step",
                    "assistant_turn": cur_turn,
                    "served_prompt_tokens": len(tok.encode(served_prompt)),
                    "w_thought": turn_w_thought,
                },
            )
        )

    return examples


def assert_example_active_prefix_equivalence(
    example: FormattedExample,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    start_assistant_turn: int = 0,
    end_assistant_turn: int | None = None,
    enable_thinking: bool = True,
) -> None:
    """Hard-assert that EVERY assistant decision turn in `[start_assistant_turn, end_assistant_turn]`
    inside `example.input_ids` matches `vllm_v0_19_1_gemma4.jinja` served prompt token IDs byte-for-byte,
    and that all leading prefix tokens before `start_assistant_turn` are masked (`-100`, `0.0`).
    """
    tok = tokenizer or Gemma4TokenizerWrapper()
    norm_msgs = _normalize_messages_for_vllm_v0_19_1(messages)
    turn_recs = extract_assistant_turn_records(norm_msgs)
    if not turn_recs:
        raise ValueError("No assistant turns in messages for prefix equivalence assertion.")
    last_turn = (len(turn_recs) - 1) if end_assistant_turn is None else int(end_assistant_turn)
    if start_assistant_turn < 0 or last_turn >= len(turn_recs) or start_assistant_turn > last_turn:
        raise ValueError(
            f"Invalid assistant turn range [{start_assistant_turn}, {last_turn}] for {len(turn_recs)} turns."
        )

    for t_i in range(start_assistant_turn, last_turn + 1):
        msg_idx = turn_recs[t_i]["message_index"]
        served_prompt_text = render_vllm_v0_19_1_prompt(
            norm_msgs[:msg_idx],
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        served_ids = tok.encode(served_prompt_text)
        len_t = len(served_ids)
        if len(example.input_ids) <= len_t or example.input_ids[:len_t] != served_ids:
            raise ValueError(
                f"Prefix equivalence violation at assistant turn {t_i} (served_len={len_t}): "
                "formatted sequence diverges from vllm_v0_19_1_gemma4.jinja!"
            )
        if t_i == start_assistant_turn:
            if any(lbl != -100 for lbl in example.labels[:len_t]) or any(
                w != 0.0 for w in example.loss_weights[:len_t]
            ):
                raise ValueError(
                    f"Leading served prefix [:{len_t}] at turn {t_i} contains unmasked tokens!"
                )


def build_stage1_sft_records(
    trajectory: dict[str, Any],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    tokenizer: Gemma4TokenizerWrapper | None = None,
    task_weight: float = 1.0,
    sample_id_prefix: str | None = None,
    allow_synthetic_stub: bool = False,
) -> list[dict[str, Any]]:
    """Convert a trajectory dict into 100% prefix-equivalent Stage 1 JSONL records.

    - Rejects synthetic test stubs (`is_synthetic_stub=True`), conflicting `patch` vs `submitted_patch`,
      and `resolved=True` trajectories with empty (0-line) patches.
    - For v2 trajectories (`content=None` on tool turns): emits 1 packed causal record
      and asserts `verify_prefix_equivalence == True`.
    - For legacy trajectories containing visible breadcrumbs + tool_calls (or mid-turn user nudges):
      falls back to `build_breadcrumb_segment_examples` and hard-asserts 100% prefix equivalence
      on every segment before export.
    """
    if not allow_synthetic_stub and is_synthetic_stub_trajectory(trajectory):
        raise ValueError(
            "Refusing to export Stage 1 training record from synthetic stub trajectory (is_synthetic_stub=True)."
        )

    patch, patch_err = resolve_trajectory_patch(trajectory)
    if patch_err is not None:
        raise ValueError(f"Trajectory patch conflict: {patch_err}")
    if trajectory.get("resolved") is True:
        if (
            not patch.strip()
            or count_patch_changed_lines(patch) <= 0
            or len(extract_patch_files(patch)) == 0
        ):
            raise ValueError(
                "Refusing to export Stage 1 record: resolved=True trajectory has empty/0-line patch."
            )

    tok = tokenizer or Gemma4TokenizerWrapper()
    t_decls = list(tools) if tools is not None else get_c1_tool_declarations()
    msgs = normalize_tool_role_messages(trajectory.get("messages") or [])
    iid = str(trajectory.get("instance_id") or "unknown_instance")
    prefix_id = sample_id_prefix or str(trajectory.get("sample_id") or iid)
    mask_until = int(
        trajectory.get("mask_until_assistant_turn")
        or trajectory.get("retained_assistant_turns")
        or 0
    )
    tier_override = trajectory.get("curriculum_tier")

    ex = format_trajectory(
        msgs,
        tools=t_decls,
        tokenizer=tok,
        w_thought=None,
        mask_until_assistant_turn=mask_until,
        apply_step_error_masking=True,
        patch=patch,
        use_served_prompt_for_masked_prefix=(mask_until > 0),
    )
    peq = verify_prefix_equivalence(
        msgs,
        tools=t_decls,
        tokenizer=tok,
        start_assistant_turn=mask_until,
        packed_example=ex,
    )
    if peq.ok:
        if ex.num_active_tokens == 0:
            return []
        assert_example_active_prefix_equivalence(
            ex,
            msgs,
            tools=t_decls,
            tokenizer=tok,
            start_assistant_turn=mask_until,
        )
        return [
            ex.to_stage1_record(
                sample_id=prefix_id,
                instance_id=iid,
                task_weight=float(trajectory.get("task_weight", task_weight)),
                curriculum_tier=tier_override if tier_override in ("easy", "medium", "hard") else None,
            )
        ]

    # Fallback for legacy visible-breadcrumb / user-nudge trajectories: segment at boundaries & assert 100% equivalence
    segs = build_breadcrumb_segment_examples(
        msgs,
        tools=t_decls,
        tokenizer=tok,
        w_thought=None,
        start_assistant_turn=mask_until,
        apply_step_error_masking=True,
        patch=patch,
    )
    for seg in segs:
        s_turn, e_turn = seg.metadata["segment_turn_range"]
        assert_example_active_prefix_equivalence(
            seg,
            msgs,
            tools=t_decls,
            tokenizer=tok,
            start_assistant_turn=s_turn,
            end_assistant_turn=e_turn,
        )

    active_segs = [s for s in segs if s.num_active_tokens > 0]
    if not active_segs:
        return []
    per_seg_w = float(trajectory.get("task_weight", task_weight)) / len(active_segs)
    return [
        seg.to_stage1_record(
            sample_id=f"{prefix_id}__seg{idx}",
            instance_id=iid,
            task_weight=per_seg_w,
            curriculum_tier=tier_override if tier_override in ("easy", "medium", "hard") else None,
        )
        for idx, seg in enumerate(active_segs)
    ]
