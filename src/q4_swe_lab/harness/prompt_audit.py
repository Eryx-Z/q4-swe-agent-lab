#!/usr/bin/env python3
"""Standalone Inference-Time Harness Auditor & Orthogonal Ablation Validator.

Verifies declarative 5-tool SWE agent harness configurations without external runtime
dependencies:
  1. Minimal 5-tool action-space contract (`run_command`, `read_file`, `edit_file`,
     `get_status`, `submit_patch`; zero `write_file` or noisy graph tools).
  2. Prompt template integrity: strictly `{problem_description}` and `{hints?}` state
     placeholders (preventing missing-key `KeyError` crashes), pinned at prompt tail
     for maximum vLLM Automatic Prefix Caching (APC) hit rates.
  3. Anti-regression guardrails: EditGuard fallback rule, protected-test prohibition,
     workspace scratch hygiene, and prompt byte budget verification.
  4. Sampling parameter bounds (`temperature`, `top_p`, `top_k`, `thinking_budget`,
     `max_output_tokens`, `include_thoughts=True`) and orthogonal ablation parity
     checks across paired temperature/thinking-budget arms.
  5. Automated secret-pattern hygiene scan across all config & prompt assets.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

MINIMAL_FIVE_TOOLS: tuple[str, ...] = (
    "run_command",
    "read_file",
    "edit_file",
    "get_status",
    "submit_patch",
)

PLACEHOLDER_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\??\}")

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("google_key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("privkey", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
    ("gh_pat", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
)


class _IncludeLoader(yaml.SafeLoader):
    """YAML loader supporting declarative `!include relative/path` tags safely."""


def _construct_include(loader: _IncludeLoader, node: yaml.Node) -> Any:
    rel = loader.construct_scalar(node)
    base_dir = Path(loader.name).resolve().parent
    target = (base_dir / rel).resolve()
    if not str(target).startswith(str(base_dir)):
        raise ValueError(f"Path traversal forbidden in !include: {rel!r}")
    if target.suffix in (".md", ".txt"):
        return target.read_text(encoding="utf-8")
    if target.suffix in (".yaml", ".yml"):
        with target.open("r", encoding="utf-8") as f:
            return yaml.load(f, Loader=_IncludeLoader)
    raise ValueError(f"Unsupported !include extension: {target.suffix}")


_IncludeLoader.add_constructor("!include", _construct_include)


@dataclass(frozen=True)
class HarnessAuditReport:
    """Result of auditing a declarative 5-tool SWE agent harness configuration."""

    passed: bool
    tools: tuple[str, ...]
    prompt_bytes: int
    placeholders: tuple[str, ...]
    sampling: dict[str, Any]
    budget: dict[str, Any]
    errors: tuple[str, ...] = field(default_factory=tuple)


def load_declarative_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file with safe relative `!include` resolution."""
    p = Path(path).resolve()
    with p.open("r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=_IncludeLoader)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(data).__name__}")
    return data


def audit_prompt_text(
    prompt_text: str,
    *,
    max_bytes: int = 8192,
    require_editguard: bool = True,
    require_test_protection: bool = True,
) -> list[str]:
    """Validate system prompt placeholders, APC prefix layout, and behavioral guards."""
    errors: list[str] = []
    encoded = prompt_text.encode("utf-8")
    if len(encoded) > max_bytes:
        errors.append(f"prompt_bytes={len(encoded)} exceeds max_bytes={max_bytes}")

    placeholders = sorted(set(PLACEHOLDER_RE.findall(prompt_text)))
    if placeholders != ["{hints?}", "{problem_description}"]:
        errors.append(f"unexpected placeholders={placeholders}; expected ['{{hints?}}', '{{problem_description}}']")

    tail_lines = [ln.strip() for ln in prompt_text.strip().splitlines()[-3:]]
    if not (tail_lines and tail_lines[-1] == "{hints?}" and "{problem_description}" in tail_lines):
        errors.append("dynamic placeholders must be pinned at the prompt tail for prefix-cache stability")

    if require_editguard and "python3 - <<'PY'" not in prompt_text:
        errors.append("missing EditGuard atomic python3 fallback instruction")

    if require_test_protection and "tests/" not in prompt_text:
        errors.append("missing protected test-directory prohibition")

    if "submit_patch" not in prompt_text:
        errors.append("missing submit_patch workflow directive")

    return errors


def audit_sampling_config(cfg: Mapping[str, Any]) -> list[str]:
    """Validate Gemma 4 W4A16-CT inference sampling and thinking configuration."""
    errors: list[str] = []
    temp = cfg.get("temperature")
    if temp is None or not (0.0 <= float(temp) <= 2.0):
        errors.append(f"temperature out of [0, 2]: {temp!r}")

    top_p = cfg.get("top_p")
    if top_p is None or not (0.0 < float(top_p) <= 1.0):
        errors.append(f"top_p out of (0, 1]: {top_p!r}")

    top_k = cfg.get("top_k")
    if top_k is not None and int(top_k) < 1:
        errors.append(f"top_k must be >= 1: {top_k!r}")

    max_out = int(cfg.get("max_output_tokens", 0))
    if not (256 <= max_out <= 32768):
        errors.append(f"max_output_tokens out of [256, 32768]: {max_out}")

    th = cfg.get("thinking_config") or {}
    if not isinstance(th, Mapping):
        errors.append("thinking_config must be a mapping")
    else:
        if th.get("include_thoughts") is not True:
            errors.append("thinking_config.include_thoughts must be True to preserve reasoning continuity")
        tb = int(th.get("thinking_budget", -1))
        if not (0 <= tb <= max_out):
            errors.append(f"thinking_budget={tb} must satisfy 0 <= tb <= max_output_tokens={max_out}")

    return errors


def audit_harness_bundle(
    agent_yaml: str | Path,
    eval_budget_yaml: str | Path,
    *,
    max_prompt_bytes: int = 8192,
) -> HarnessAuditReport:
    """Run full static verification on an agent YAML + evaluation budget YAML pair."""
    agent_cfg = load_declarative_yaml(agent_yaml)
    budget_raw = load_declarative_yaml(eval_budget_yaml)
    budget = dict(budget_raw.get("evaluation") or budget_raw)

    errors: list[str] = []
    tools = tuple(str(t) for t in (agent_cfg.get("tools") or []))
    if tools != MINIMAL_FIVE_TOOLS:
        errors.append(f"tools={tools} != required minimal 5-tool set {MINIMAL_FIVE_TOOLS}")

    instruction = str(agent_cfg.get("instruction") or "")
    errors.extend(audit_prompt_text(instruction, max_bytes=max_prompt_bytes))

    sampling = dict(agent_cfg.get("generate_content_config") or {})
    errors.extend(audit_sampling_config(sampling))

    if int(budget.get("max_tool_calls", 0)) <= 0:
        errors.append("evaluation.max_tool_calls must be positive")
    if float(budget.get("max_time_minutes", 0.0)) <= 0.0:
        errors.append("evaluation.max_time_minutes must be positive")
    if int(budget.get("timeout_seconds", 0)) <= 0:
        errors.append("evaluation.timeout_seconds must be positive")

    return HarnessAuditReport(
        passed=(len(errors) == 0),
        tools=tools,
        prompt_bytes=len(instruction.encode("utf-8")),
        placeholders=tuple(sorted(set(PLACEHOLDER_RE.findall(instruction)))),
        sampling=sampling,
        budget=budget,
        errors=tuple(errors),
    )


def verify_orthogonal_sampling_ablation(
    sampling_paths: Sequence[str | Path],
    varying_key: str = "temperature",
) -> dict[str, Any]:
    """Assert that a set of sampling YAML arms differ ONLY along `varying_key`."""
    if len(sampling_paths) < 2:
        raise ValueError("Need at least 2 sampling configs to verify orthogonality")

    loaded = [(Path(p).name, load_declarative_yaml(p)) for p in sampling_paths]
    ref_name, ref_cfg = loaded[0]
    ref_rest = {k: v for k, v in ref_cfg.items() if k != varying_key}
    values: dict[str, Any] = {ref_name: ref_cfg.get(varying_key)}

    for name, cfg in loaded[1:]:
        rest = {k: v for k, v in cfg.items() if k != varying_key}
        if rest != ref_rest:
            raise AssertionError(
                f"Orthogonality violated between {ref_name} and {name}: {rest} != {ref_rest}"
            )
        values[name] = cfg.get(varying_key)

    if len(set(values.values())) != len(values):
        raise AssertionError(f"Duplicate values for varying_key={varying_key!r}: {values}")

    return {"orthogonal": True, "varying_key": varying_key, "values": values}


def scan_directory_for_secrets(root: str | Path) -> list[tuple[str, str]]:
    """Scan all text files under `root` for accidental credential leaks."""
    base = Path(root).resolve()
    hits: list[tuple[str, str]] = []
    for fp in sorted(base.rglob("*")):
        if not fp.is_file() or ".git" in fp.parts or "__pycache__" in fp.parts:
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for pat_name, rx in SECRET_PATTERNS:
            if rx.search(txt):
                hits.append((str(fp.relative_to(base)), pat_name))
    return hits


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
