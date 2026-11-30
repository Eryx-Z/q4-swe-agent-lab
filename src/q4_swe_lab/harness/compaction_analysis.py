#!/usr/bin/env python3
"""Context-Compaction & Latency-Budget Modeling Utilities for SWE Agents.

Models two dominant inference-time bottlenecks observed on quantized 31B SWE agents:
  1. Lossy Token-Threshold Compaction (e.g., threshold=14,336 tokens):
     Quantifies how frequently trajectories cross the compaction cliff and what fraction
     of tool-call outputs are dropped when summarizers only retain text/thought parts.
  2. Latency-Constrained Solve Rate Under Adapter Decode Tax:
     Projects per-task wall-clock duration from reference hardware to multi-GPU deployment
     budgets accounting for rank-dependent Punica LoRA decode overhead (`r=0: 1.00x`,
     `r=8: 1.06x`, `r=16: 1.11x`, `r=32: 1.20x`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

DEFAULT_COMPACTION_THRESHOLD_TOKENS = 14_336
DEFAULT_MAX_CONTEXT_TOKENS = 32_768
LORA_DECODE_TAX: Mapping[int, float] = {
    0: 1.00,
    8: 1.06,
    16: 1.11,
    32: 1.20,
}


@dataclass(frozen=True)
class TrajectoryMetrics:
    """Per-task execution telemetry for latency and compaction analysis."""

    task_id: str
    resolved: bool
    duration_s: float
    completion_tokens: int
    max_prompt_tokens: int
    tool_calls: int
    edit_calls: int = 0
    edit_errors: int = 0
    empty_patch: bool = False
    timed_out: bool = False


@dataclass(frozen=True)
class LatencyProjectionSummary:
    """Aggregated solve-rate and latency summary under a target wall-clock cap."""

    n_tasks: int
    raw_solved: int
    capped_solved: int
    capped_timeouts: int
    compaction_triggered: int
    context_overflows: int
    edit_error_rate: float
    mean_completion_tokens: float
    mean_projected_duration_s: float
    projected_batch_hours: float


def project_task_duration_s(
    duration_s: float,
    *,
    lora_rank: int = 0,
    hw_scale: float = 1.20,
    decode_fraction: float = 0.85,
) -> float:
    """Project task duration under a target deployment hardware scale and LoRA decode tax.

    Follows the empirical decomposition:
        t_proj = duration_s * hw_scale * ((1 - decode_fraction) + decode_fraction * rank_tax)
    """
    if lora_rank not in LORA_DECODE_TAX:
        raise ValueError(f"Unsupported lora_rank={lora_rank}; expected one of {sorted(LORA_DECODE_TAX)}")
    if duration_s < 0.0:
        raise ValueError(f"duration_s must be non-negative, got {duration_s}")
    rank_tax = LORA_DECODE_TAX[lora_rank]
    return float(duration_s) * float(hw_scale) * ((1.0 - decode_fraction) + decode_fraction * rank_tax)


def summarize_latency_constrained_eval(
    records: Sequence[TrajectoryMetrics],
    *,
    lora_rank: int = 0,
    hw_scale: float = 1.20,
    per_task_cap_s: float = 420.0,
    batch_tasks: int = 120,
    concurrency: int = 4,
    compaction_threshold_tokens: int = DEFAULT_COMPACTION_THRESHOLD_TOKENS,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> LatencyProjectionSummary:
    """Compute raw vs. wall-clock-capped solve rate, compaction rate, and batch runtime."""
    n = len(records)
    if n == 0:
        raise ValueError("records must be non-empty")

    raw_solved = 0
    capped_solved = 0
    capped_timeouts = 0
    compaction_triggered = 0
    context_overflows = 0
    total_edit_calls = 0
    total_edit_errors = 0
    total_comp_tok = 0
    total_proj_s = 0.0

    for rec in records:
        proj_s = project_task_duration_s(rec.duration_s, lora_rank=lora_rank, hw_scale=hw_scale)
        effective_s = min(proj_s, per_task_cap_s)
        total_proj_s += effective_s
        total_comp_tok += rec.completion_tokens
        total_edit_calls += rec.edit_calls
        total_edit_errors += rec.edit_errors
        if rec.max_prompt_tokens >= compaction_threshold_tokens:
            compaction_triggered += 1
        if rec.max_prompt_tokens > max_context_tokens:
            context_overflows += 1
        if rec.resolved:
            raw_solved += 1
            if proj_s <= per_task_cap_s and not rec.timed_out:
                capped_solved += 1
        if rec.timed_out or proj_s > per_task_cap_s:
            capped_timeouts += 1

    mean_proj_s = total_proj_s / n
    batch_hours = (mean_proj_s * batch_tasks) / (3600.0 * max(1, concurrency))
    edit_err_rate = (total_edit_errors / total_edit_calls) if total_edit_calls > 0 else 0.0

    return LatencyProjectionSummary(
        n_tasks=n,
        raw_solved=raw_solved,
        capped_solved=capped_solved,
        capped_timeouts=capped_timeouts,
        compaction_triggered=compaction_triggered,
        context_overflows=context_overflows,
        edit_error_rate=round(edit_err_rate, 6),
        mean_completion_tokens=round(total_comp_tok / n, 2),
        mean_projected_duration_s=round(mean_proj_s, 2),
        projected_batch_hours=round(batch_hours, 4),
    )
