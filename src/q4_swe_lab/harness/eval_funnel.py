#!/usr/bin/env python3
"""4-Rung 110-Task-Eval Validation Funnel & 60-Task Exact Paired McNemar Arbiter.

Rung 0: Zero-sandbox offline KL band filter (Delta_KL in [0.08, 0.25] nats/tok -> top-2 lambdas).
Rung 1: dev10 coordinate search (30 evals T in {0.2, 0.6, 1.0} @ lambda_1 + 20 evals lambda_2 & Soup @ T* = 50).
Rung 2: val20 early-stopping gate (prefix-10 net losses >= 3 triggers immediate abort; 20 evals max).
Rung 3: 60-task zero-leakage pool (val20 + Ext-40: 25 OOD + 15 zero-overlap REM) exact binomial
        two-sided & one-sided McNemar test + Punica LoRA decode-tax (1.11x r=16 / 1.06x r=8)
        120-task deployment wall-clock projection + Go/No-Go & Final 2-Slot strategy arbiter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# 4xL4 TP=4 Punica LoRA decode tax multipliers (conservative empirical upper bounds)
LORA_TAX_BY_RANK: dict[int, float] = {
    0: 1.00,
    8: 1.06,
    16: 1.11,
    32: 1.20,
}

DEPLOYMENT_TIMEOUT_HOURS = 12.0
DEFAULT_KL_BAND: tuple[float, float] = (0.08, 0.25)
DEFAULT_KL_TARGET: float = 0.15


@dataclass(frozen=True)
class Rung0Result:
    """Offline KL pre-screening result across WiSE-FT relaxation candidates."""

    kl_by_lambda: dict[str, float]
    band_low: float
    band_high: float
    in_band_lambdas: list[float]
    selected_lambdas: list[float]
    passed: bool


@dataclass(frozen=True)
class Rung1CandidateSummary:
    adapter_id: str
    temperature: float
    n_tasks: int
    resolved_count: int
    mean_duration_s: float
    mean_output_tokens: float


@dataclass(frozen=True)
class Rung1Result:
    """dev10 50-task-eval coordinate optimization result."""

    locked_temperature: float
    winner_adapter_id: str
    total_task_evals: int
    candidates: list[Rung1CandidateSummary]


@dataclass(frozen=True)
class Rung2Result:
    """val20 early-stopping gate result."""

    evaluated_tasks: int
    early_stopped: bool
    prefix10_lora_wins: int
    prefix10_lora_losses: int
    prefix10_net_gain: int
    total_lora_wins: int
    total_lora_losses: int
    total_net_gain: int
    passed: bool
    reason: str


@dataclass(frozen=True)
class McNemarStats:
    """Exact paired 2x2 contingency table and exact binomial McNemar p-values."""

    n_tasks: int
    a_both_pass: int
    b_lora_only: int
    c_base_only: int
    d_both_fail: int
    n_discordant: int
    net_wins: int
    base_pass_rate: float
    lora_pass_rate: float
    delta_pass_rate: float
    p_one_sided_greater: float
    p_two_sided_exact: float


REQUIRED_60TASK_STRATA: dict[str, int] = {
    "val20": 20,
    "ood25": 25,
    "rem15": 15,
}
FORBIDDEN_BASE_ADAPTER_NAMES: frozenset[str] = frozenset(
    {
        "",
        "base",
        "none",
        "null",
        "baseline",
        "gemma-4-31b-it-qat-w4a16-ct",
        "google/gemma-4-31b-it-qat-w4a16-ct",
    }
)


@dataclass(frozen=True)
class WallClockProjection:
    """120-task 4xL4 wall-clock extrapolation with Punica LoRA rank tax."""

    rank: int
    lora_tax_multiplier: float
    base_120_hours: float
    token_or_time_ratio: float | None
    decode_fraction: float
    projected_120_hours: float | None
    margin_to_12h_cliff_hours: float | None
    max_allowed_hours: float
    within_budget: bool
    metrics_complete: bool = True
    metric_source: str = "output_tokens"


@dataclass(frozen=True)
class Rung3Decision:
    """Final 60-task gate & Target Runtime submission Go/No-Go verdict."""

    mcnemar_all60: McNemarStats
    mcnemar_ood: McNemarStats | None
    wallclock: WallClockProjection
    go: bool
    recommended_slot_strategy: str
    reasons: list[str]
    production_go: bool = False
    adapter_id: str | None = None
    manifest_sha256: str | None = None
    stratum_counts: dict[str, int] = field(default_factory=dict)


def get_lora_tax_multiplier(rank: int) -> float:
    """Return Punica decode overhead multiplier for a given LoRA rank."""
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}")
    if rank in LORA_TAX_BY_RANK:
        return LORA_TAX_BY_RANK[rank]
    # Linear interpolation/extrapolation from r=0 (1.00), r=8 (1.06), r=16 (1.11)
    return round(1.0 + 0.006875 * float(rank), 4)


def compute_softcap_kl_from_logits(
    base_logits: Sequence[Sequence[float]],
    cand_logits: Sequence[Sequence[float]],
    *,
    softcap: float = 30.0,
) -> float:
    """Pure-Python exact softcapped forward KL D_KL(pi_0 || pi_cand) on sample rows."""
    if len(base_logits) != len(cand_logits) or not base_logits:
        raise ValueError("base_logits and cand_logits must be non-empty with equal length")

    def _softcap_logprobs(row: Sequence[float]) -> list[float]:
        capped = [math.tanh(float(x) / softcap) * softcap for x in row]
        m = max(capped)
        exps = [math.exp(z - m) for z in capped]
        lse = m + math.log(sum(exps))
        return [z - lse for z in capped]

    total_kl = 0.0
    for rb, rc in zip(base_logits, cand_logits):
        lpb = _softcap_logprobs(rb)
        lpc = _softcap_logprobs(rc)
        row_kl = 0.0
        for lb, lc in zip(lpb, lpc):
            if lb > -80.0:
                pb = math.exp(lb)
                row_kl += pb * (lb - lc)
        total_kl += max(0.0, row_kl)
    return total_kl / len(base_logits)


def evaluate_rung0_offline_kl(
    kl_by_lambda: Mapping[float, float],
    *,
    band: tuple[float, float] = DEFAULT_KL_BAND,
    target_kl: float = DEFAULT_KL_TARGET,
    max_keep: int = 2,
) -> Rung0Result:
    """Rung 0: Select up to `max_keep` WiSE-FT lambdas inside [0.08, 0.25] nats/tok."""
    if not kl_by_lambda:
        raise ValueError("kl_by_lambda must be non-empty")
    low, high = float(band[0]), float(band[1])
    if low <= 0.0 or low >= high:
        raise ValueError(f"Invalid KL band: {band}")

    clean: list[tuple[float, float]] = []
    for lam, kl_val in kl_by_lambda.items():
        lf = float(lam)
        kf = float(kl_val)
        if not (0.0 < lf <= 1.0):
            raise ValueError(f"WiSE-FT lambda must be in (0, 1], got {lf}")
        if not math.isfinite(kf) or kf < 0.0:
            raise ValueError(f"Invalid KL value {kf} for lambda={lf}")
        clean.append((lf, kf))

    clean.sort(key=lambda x: x[0])
    in_band = [lf for lf, kf in clean if low <= kf <= high]
    ranked_in_band = sorted(in_band, key=lambda lf: (abs( dict(clean)[lf] - target_kl ), -lf))
    if ranked_in_band:
        selected = ranked_in_band[:max_keep]
        passed = True
    else:
        # Fallback: pick closest to band while marking passed=False to warn operator
        fallback = sorted(
            clean,
            key=lambda kv: min(abs(kv[1] - low), abs(kv[1] - high)),
        )
        selected = [kv[0] for kv in fallback[:max_keep]]
        passed = False

    return Rung0Result(
        kl_by_lambda={f"{lf:.4g}": round(kf, 6) for lf, kf in clean},
        band_low=low,
        band_high=high,
        in_band_lambdas=in_band,
        selected_lambdas=selected,
        passed=passed,
    )


def _extract_output_tokens(row: Mapping[str, Any]) -> float:
    """Extract output/completion token count across OpenAI, ATIF-v1.7, and swe_harness schemas."""
    for key in ("completion_tokens", "total_completion_tokens", "output_tokens"):
        val = row.get(key)
        if val is not None:
            return float(val)
    fm = row.get("final_metrics")
    if isinstance(fm, Mapping):
        for key in ("total_completion_tokens", "completion_tokens", "output_tokens"):
            val = fm.get(key)
            if val is not None:
                return float(val)
    return 0.0


def _summarize_eval_rows(
    adapter_id: str,
    temperature: float,
    rows: Sequence[Mapping[str, Any]],
) -> Rung1CandidateSummary:
    if not rows:
        raise ValueError(f"Empty evaluation rows for ({adapter_id}, T={temperature})")
    resolved = sum(1 for r in rows if bool(r.get("resolved")))
    mean_dur = sum(float(r.get("duration_seconds", 0.0)) for r in rows) / len(rows)
    mean_tok = sum(_extract_output_tokens(r) for r in rows) / len(rows)
    return Rung1CandidateSummary(
        adapter_id=adapter_id,
        temperature=float(temperature),
        n_tasks=len(rows),
        resolved_count=resolved,
        mean_duration_s=round(mean_dur, 3),
        mean_output_tokens=round(mean_tok, 2),
    )


def evaluate_rung1_dev10(
    *,
    temp_sweep_at_lambda1: Mapping[float, Sequence[Mapping[str, Any]]],
    lambda1_adapter_id: str,
    adapter_sweep_at_t_star: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Rung1Result:
    """Rung 1: dev10 coordinate search (30 task-evals lock T* + 20 task-evals lock Adapter* = 50)."""
    if not temp_sweep_at_lambda1:
        raise ValueError("temp_sweep_at_lambda1 must be non-empty")

    step1_summaries: list[Rung1CandidateSummary] = []
    for temp, rows in sorted(temp_sweep_at_lambda1.items(), key=lambda kv: float(kv[0])):
        step1_summaries.append(_summarize_eval_rows(lambda1_adapter_id, float(temp), rows))

    # Lock T*: maximize resolved_count, break ties by lower mean_output_tokens, lower mean_duration_s, lower T
    best_t_cand = max(
        step1_summaries,
        key=lambda c: (c.resolved_count, -c.mean_output_tokens, -c.mean_duration_s, -c.temperature),
    )
    t_star = best_t_cand.temperature

    all_summaries = list(step1_summaries)
    contenders_at_t_star = [best_t_cand]
    for ad_id, rows in sorted(adapter_sweep_at_t_star.items()):
        if ad_id == lambda1_adapter_id:
            continue
        s = _summarize_eval_rows(ad_id, t_star, rows)
        all_summaries.append(s)
        contenders_at_t_star.append(s)

    winner = max(
        contenders_at_t_star,
        key=lambda c: (c.resolved_count, -c.mean_output_tokens, -c.mean_duration_s, c.adapter_id),
    )
    total_evals = sum(c.n_tasks for c in all_summaries)
    return Rung1Result(
        locked_temperature=t_star,
        winner_adapter_id=winner.adapter_id,
        total_task_evals=total_evals,
        candidates=all_summaries,
    )


def evaluate_rung2_val20(
    base_val20: Sequence[Mapping[str, Any]],
    lora_val20: Sequence[Mapping[str, Any]],
    *,
    early_stop_prefix_n: int = 10,
    early_stop_max_net_loss: int = 3,
    min_full_net_gain: int = 0,
) -> Rung2Result:
    """Rung 2: val20 paired gate with prefix-10 early-stopping if net losses >= 3."""
    base_by_id = {str(r["instance_id"]): bool(r["resolved"]) for r in base_val20}
    if not lora_val20:
        raise ValueError("lora_val20 must be non-empty")

    p10_wins = 0
    p10_losses = 0
    tot_wins = 0
    tot_losses = 0
    evaluated = 0
    early_stopped = False

    for idx, row in enumerate(lora_val20):
        iid = str(row["instance_id"])
        if iid not in base_by_id:
            raise ValueError(f"val20 instance_id {iid!r} missing from cached Base results")
        b_pass = base_by_id[iid]
        l_pass = bool(row["resolved"])
        evaluated += 1
        if l_pass and not b_pass:
            tot_wins += 1
            if idx < early_stop_prefix_n:
                p10_wins += 1
        elif b_pass and not l_pass:
            tot_losses += 1
            if idx < early_stop_prefix_n:
                p10_losses += 1

        if evaluated == early_stop_prefix_n:
            net_loss_10 = p10_losses - p10_wins
            if net_loss_10 >= early_stop_max_net_loss:
                early_stopped = True
                break

    p10_net = p10_wins - p10_losses
    tot_net = tot_wins - tot_losses
    if early_stopped:
        return Rung2Result(
            evaluated_tasks=evaluated,
            early_stopped=True,
            prefix10_lora_wins=p10_wins,
            prefix10_lora_losses=p10_losses,
            prefix10_net_gain=p10_net,
            total_lora_wins=tot_wins,
            total_lora_losses=tot_losses,
            total_net_gain=tot_net,
            passed=False,
            reason=(
                f"early_stop_prefix_{early_stop_prefix_n}: net_loss={p10_losses - p10_wins} "
                f">= {early_stop_max_net_loss}"
            ),
        )

    passed = tot_net >= min_full_net_gain
    reason = (
        f"val20_passed: net_gain={tot_net:+d} (>= {min_full_net_gain:+d})"
        if passed
        else f"val20_rejected: net_gain={tot_net:+d} (< {min_full_net_gain:+d})"
    )
    return Rung2Result(
        evaluated_tasks=evaluated,
        early_stopped=False,
        prefix10_lora_wins=p10_wins,
        prefix10_lora_losses=p10_losses,
        prefix10_net_gain=p10_net,
        total_lora_wins=tot_wins,
        total_lora_losses=tot_losses,
        total_net_gain=tot_net,
        passed=passed,
        reason=reason,
    )


def exact_mcnemar_test(
    base_outcomes: Sequence[bool],
    lora_outcomes: Sequence[bool],
) -> McNemarStats:
    """Compute exact binomial paired McNemar test (both one-sided H1: LoRA > Base and two-sided).

    Uses Python's arbitrary-precision exact integer combinatorics sum(comb(n, k)) / 2**n,
    guaranteeing zero intermediate overflow and exact IEEE-754 float64 p-values for all n >= 0,
    including degenerate b + c == 0 and symmetric b == c cases.
    """
    if len(base_outcomes) != len(lora_outcomes) or not base_outcomes:
        raise ValueError(
            f"Paired outcomes must be non-empty and equal length: "
            f"{len(base_outcomes)} vs {len(lora_outcomes)}"
        )

    n_tasks = len(base_outcomes)
    a = b = c = d = 0
    for yb, yl in zip(base_outcomes, lora_outcomes):
        bb, bl = bool(yb), bool(yl)
        if bb and bl:
            a += 1
        elif (not bb) and bl:
            b += 1
        elif bb and (not bl):
            c += 1
        else:
            d += 1

    n_disc = b + c
    if n_disc == 0:
        p_one = 1.0
        p_two = 1.0
    else:
        denom = 1 << n_disc
        # One-sided exact p-value for H1: P(LoRA win | discordant) > 0.5 => P(X >= b | n_disc, 0.5)
        upper_tail_num = sum(math.comb(n_disc, k) for k in range(b, n_disc + 1))
        p_one = min(1.0, max(0.0, upper_tail_num / denom))

        # Two-sided exact binomial p-value at p=0.5 (symmetric distribution)
        if b == c:
            p_two = 1.0
        else:
            m = min(b, c)
            tail_num = sum(math.comb(n_disc, k) for k in range(0, m + 1))
            p_two = min(1.0, max(0.0, (2 * tail_num) / denom))

    base_rate = (a + c) / n_tasks
    lora_rate = (a + b) / n_tasks
    return McNemarStats(
        n_tasks=n_tasks,
        a_both_pass=a,
        b_lora_only=b,
        c_base_only=c,
        d_both_fail=d,
        n_discordant=n_disc,
        net_wins=b - c,
        base_pass_rate=round(base_rate, 6),
        lora_pass_rate=round(lora_rate, 6),
        delta_pass_rate=round(lora_rate - base_rate, 6),
        p_one_sided_greater=p_one,
        p_two_sided_exact=p_two,
    )


def _canonical_stratum(raw_split: Any) -> str | None:
    s = str(raw_split or "").strip().lower()
    if s in ("val20", "val"):
        return "val20"
    if s in ("ood", "ood25", "swe_bench_live", "swebench_live", "swe_rebench"):
        return "ood25"
    if s in ("rem", "rem15", "eval_pool_zero_overlap", "zero_overlap"):
        return "rem15"
    return None


def _extract_positive_finite_output_tokens(row: Mapping[str, Any]) -> tuple[float | None, bool]:
    """Return `(positive_finite_tokens_or_None, saw_invalid_value)`."""
    candidates: list[Any] = []
    for key in ("completion_tokens", "total_completion_tokens", "output_tokens"):
        if key in row and row[key] is not None:
            candidates.append(row[key])
    fm = row.get("final_metrics")
    if isinstance(fm, Mapping):
        for key in ("total_completion_tokens", "completion_tokens", "output_tokens"):
            if key in fm and fm[key] is not None:
                candidates.append(fm[key])
    if not candidates:
        return None, False
    raw = candidates[0]
    if isinstance(raw, bool):
        return None, True
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, True
    if not math.isfinite(val) or val <= 0.0:
        return None, True
    return val, False


def _extract_positive_finite_duration(row: Mapping[str, Any]) -> tuple[float | None, bool]:
    """Return `(positive_finite_duration_s_or_None, saw_invalid_value)`."""
    raw = row.get("duration_seconds")
    if raw is None and isinstance(row.get("final_metrics"), Mapping):
        raw = row["final_metrics"].get("duration_seconds")
    if raw is None:
        return None, False
    if isinstance(raw, bool):
        return None, True
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, True
    if not math.isfinite(val) or val <= 0.0:
        return None, True
    return val, False


def _extract_row_adapter_id(row: Mapping[str, Any]) -> str:
    for key in ("adapter_id", "lora_adapter", "adapter_name", "model_alias", "model"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def canonical_manifest_sha256(entries: Sequence[Mapping[str, Any]]) -> str:
    """Compute deterministic SHA-256 over canonical `(instance_id, split)` 60-task manifest."""
    normalized = sorted(
        (
            {
                "instance_id": str(e["instance_id"]),
                "split": _canonical_stratum(e.get("split")) or str(e.get("split") or ""),
            }
            for e in entries
        ),
        key=lambda x: x["instance_id"],
    )
    blob = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_manifest_entries(manifest_src: Sequence[Mapping[str, Any]] | str | Path) -> list[dict[str, Any]]:
    if isinstance(manifest_src, (str, Path)):
        p = Path(manifest_src)
        txt = p.read_text(encoding="utf-8").strip()
        if not txt:
            return []
        if txt.startswith("[") or txt.startswith("{"):
            parsed = json.loads(txt)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("tasks"), list):
                return [dict(x) for x in parsed["tasks"]]
            if isinstance(parsed, list):
                return [dict(x) for x in parsed]
        return [json.loads(ln) for ln in txt.splitlines() if ln.strip()]
    return [dict(x) for x in manifest_src]


def project_120_task_wallclock(
    *,
    rank: int,
    base_120_hours: float = 10.8,
    mean_base_output_tokens: float | None = None,
    mean_lora_output_tokens: float | None = None,
    direct_duration_ratio: float | None = None,
    decode_fraction: float = 1.0,
    max_allowed_hours: float = 10.0,
    timing_already_includes_lora_tax: bool = False,
    metric_source: str = "output_tokens",
) -> WallClockProjection:
    """Extrapolate 120-task 4xL4 runtime factoring in PATA token ratio & Punica rank tax.

    Strictly rejects missing, NaN/Inf, or <=0 timing/token inputs (never silently defaults to 0.0h or 1.0x).
    """
    if not math.isfinite(base_120_hours) or base_120_hours <= 0.0:
        raise ValueError(f"base_120_hours must be finite and > 0, got {base_120_hours}")
    if not math.isfinite(decode_fraction) or not (0.0 < decode_fraction <= 1.0):
        raise ValueError(f"decode_fraction must be in (0, 1], got {decode_fraction}")
    if not math.isfinite(max_allowed_hours) or max_allowed_hours <= 0.0:
        raise ValueError(f"max_allowed_hours must be finite and > 0, got {max_allowed_hours}")

    if direct_duration_ratio is not None:
        ratio = float(direct_duration_ratio)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(f"direct_duration_ratio must be finite and > 0, got {direct_duration_ratio}")
        eff_source = metric_source if metric_source != "output_tokens" else "duration_seconds"
    elif mean_base_output_tokens is not None and mean_lora_output_tokens is not None:
        mb = float(mean_base_output_tokens)
        ml = float(mean_lora_output_tokens)
        if not (math.isfinite(mb) and math.isfinite(ml)) or mb <= 0.0 or ml <= 0.0:
            raise ValueError(
                f"Token counts for wall-clock ratio must be finite and > 0, got base={mb}, lora={ml}"
            )
        ratio = ml / mb
        eff_source = metric_source
    else:
        raise ValueError(
            "project_120_task_wallclock requires explicit finite >0 (mean_base_output_tokens, "
            "mean_lora_output_tokens) or finite >0 direct_duration_ratio; refusing silent fallback."
        )

    tax = get_lora_tax_multiplier(rank)
    eff_tax = 1.0 if timing_already_includes_lora_tax else tax
    multiplier = (1.0 - decode_fraction) + decode_fraction * ratio * eff_tax
    proj_hours = float(base_120_hours) * multiplier
    margin = DEPLOYMENT_TIMEOUT_HOURS - proj_hours

    return WallClockProjection(
        rank=int(rank),
        lora_tax_multiplier=tax,
        base_120_hours=round(float(base_120_hours), 4),
        token_or_time_ratio=round(ratio, 6),
        decode_fraction=round(float(decode_fraction), 4),
        projected_120_hours=round(proj_hours, 4),
        margin_to_12h_cliff_hours=round(margin, 4),
        max_allowed_hours=round(float(max_allowed_hours), 4),
        within_budget=proj_hours <= float(max_allowed_hours),
        metrics_complete=True,
        metric_source=eff_source,
    )


def evaluate_rung3_60task_gate(
    base_rows: Sequence[Mapping[str, Any]],
    lora_rows: Sequence[Mapping[str, Any]],
    *,
    rank: int = 16,
    base_120_hours: float = 10.8,
    max_allowed_hours: float = 10.0,
    decode_fraction: float = 1.0,
    duration_includes_lora_tax: bool = True,
    min_net_wins: int = 4,
    max_p_one_sided: float = 0.05,
    forbid_train_instance_ids: set[str] | None = None,
    expected_adapter_id: str | None = None,
    require_adapter_id: bool = True,
    frozen_manifest: Sequence[Mapping[str, Any]] | str | Path | None = None,
    expected_manifest_sha256: str | None = None,
    allow_partial_smoke: bool = False,
) -> Rung3Decision:
    """Rung 3: 60-task zero-leakage paired McNemar gate + 120-task wall-clock Go/No-Go arbiter.

    Production defaults (`allow_partial_smoke=False`) strictly enforce:
      1. Exact 60 paired tasks stratified into `20 val20 + 25 ood25 + 15 rem15` (plus optional
         frozen manifest IDs/splits/SHA-256 verification).
      2. Verified consistent non-base candidate `adapter_id` across all `lora_rows`.
      3. Statistical significance (`p_one_sided <= 0.05` and `net_wins >= 4` by default) and
         non-negative OOD net wins (`ood_net_wins >= 0`).
      4. Complete, finite, strictly positive (`> 0`) same-caliber `output_tokens` or
         `duration_seconds` on EVERY paired task (never defaults missing timing to `0.0h`!).
    """
    base_map: dict[str, Mapping[str, Any]] = {}
    for r in base_rows:
        iid = str(r["instance_id"])
        if iid in base_map:
            raise ValueError(f"Duplicate instance_id {iid!r} in base_rows")
        base_map[iid] = r

    lora_map: dict[str, Mapping[str, Any]] = {}
    for r in lora_rows:
        iid = str(r["instance_id"])
        if iid in lora_map:
            raise ValueError(f"Duplicate instance_id {iid!r} in lora_rows")
        lora_map[iid] = r

    if set(base_map.keys()) != set(lora_map.keys()):
        only_b = sorted(set(base_map) - set(lora_map))[:5]
        only_l = sorted(set(lora_map) - set(base_map))[:5]
        raise ValueError(
            f"Paired 60-task pool mismatch: only_in_base={only_b}, only_in_lora={only_l}"
        )

    if forbid_train_instance_ids:
        leaked = sorted(set(base_map.keys()) & set(forbid_train_instance_ids))
        if leaked:
            raise ValueError(f"LeakageGuard violation in evaluation pool: {leaked[:5]}")

    ordered_ids = sorted(base_map.keys())
    yb_all = [bool(base_map[i]["resolved"]) for i in ordered_ids]
    yl_all = [bool(lora_map[i]["resolved"]) for i in ordered_ids]
    mcnemar_60 = exact_mcnemar_test(yb_all, yl_all)

    reasons: list[str] = []

    # 1) Stratum resolution & frozen 60-task manifest verification
    stratum_counts: dict[str, int] = {"val20": 0, "ood25": 0, "rem15": 0, "unknown": 0}
    task_strata: dict[str, str | None] = {}
    split_mismatches: list[str] = []
    for i in ordered_ids:
        sb_raw = base_map[i].get("split")
        sl_raw = lora_map[i].get("split")
        sb = _canonical_stratum(sb_raw) if sb_raw is not None else None
        sl = _canonical_stratum(sl_raw) if sl_raw is not None else None
        if sb_raw is not None and sl_raw is not None and sb != sl:
            split_mismatches.append(i)
        canon = sb if sb is not None else sl
        task_strata[i] = canon
        if canon is None:
            stratum_counts["unknown"] += 1
        else:
            stratum_counts[canon] += 1

    if split_mismatches:
        reasons.append(f"split_mismatch_between_base_and_lora: {split_mismatches[:5]}")

    manifest_sha: str | None = None
    if frozen_manifest is not None:
        m_entries = _load_manifest_entries(frozen_manifest)
        manifest_sha = canonical_manifest_sha256(m_entries)
        if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
            reasons.append(
                f"manifest_sha256_mismatch: got {manifest_sha[:12]}, expected {expected_manifest_sha256[:12]}"
            )
        m_by_id = {str(e["instance_id"]): _canonical_stratum(e.get("split")) for e in m_entries}
        if set(m_by_id.keys()) != set(ordered_ids):
            reasons.append(
                f"manifest_id_mismatch: eval_n={len(ordered_ids)}, manifest_n={len(m_by_id)}"
            )
        else:
            bad_m_splits = [
                i for i in ordered_ids if m_by_id[i] is None or (task_strata[i] not in (None, m_by_id[i]))
            ]
            if bad_m_splits:
                reasons.append(f"manifest_split_mismatch: {bad_m_splits[:5]}")
            for i in ordered_ids:
                if task_strata[i] is None and m_by_id[i] is not None:
                    stratum_counts["unknown"] -= 1
                    stratum_counts[m_by_id[i]] += 1  # type: ignore[index]
                    task_strata[i] = m_by_id[i]
    elif expected_manifest_sha256 is not None:
        manifest_sha = canonical_manifest_sha256(
            [{"instance_id": i, "split": task_strata[i] or ""} for i in ordered_ids]
        )
        if manifest_sha != expected_manifest_sha256:
            reasons.append(
                f"manifest_sha256_mismatch: got {manifest_sha[:12]}, expected {expected_manifest_sha256[:12]}"
            )

    if not allow_partial_smoke:
        if len(ordered_ids) != 60:
            reasons.append(f"pool_size_violation: n_tasks={len(ordered_ids)} != required 60")
        if (
            stratum_counts["val20"] != REQUIRED_60TASK_STRATA["val20"]
            or stratum_counts["ood25"] != REQUIRED_60TASK_STRATA["ood25"]
            or stratum_counts["rem15"] != REQUIRED_60TASK_STRATA["rem15"]
            or stratum_counts["unknown"] != 0
        ):
            reasons.append(
                f"stratification_violation: got val20={stratum_counts['val20']}, "
                f"ood25={stratum_counts['ood25']}, rem15={stratum_counts['rem15']}, "
                f"unknown={stratum_counts['unknown']} (required 20/25/15/0)"
            )

    # 2) Candidate adapter identity verification
    lora_adapters = [_extract_row_adapter_id(lora_map[i]) for i in ordered_ids]
    base_adapters = {a for a in (_extract_row_adapter_id(base_map[i]) for i in ordered_ids) if a}
    unique_lora_adapters = sorted({a for a in lora_adapters if a})
    resolved_adapter_id: str | None = unique_lora_adapters[0] if len(unique_lora_adapters) == 1 else None

    if (require_adapter_id and not allow_partial_smoke) or (expected_adapter_id is not None):
        if any(not a for a in lora_adapters):
            reasons.append("missing_candidate_adapter_id: every lora_rows item must record adapter_id")
        elif len(unique_lora_adapters) != 1:
            reasons.append(f"inconsistent_candidate_adapter_ids: {unique_lora_adapters}")
        else:
            cand_ad = unique_lora_adapters[0]
            if cand_ad.lower() in FORBIDDEN_BASE_ADAPTER_NAMES or cand_ad in base_adapters:
                reasons.append(f"invalid_candidate_adapter_id: {cand_ad!r} is base/empty")
            if "gemma4" in cand_ad.lower():
                reasons.append(f"forbidden_gemma4_substring_in_adapter_id: {cand_ad!r}")
            if expected_adapter_id is not None and cand_ad != expected_adapter_id:
                reasons.append(
                    f"adapter_id_mismatch: got {cand_ad!r}, expected {expected_adapter_id!r}"
                )

    ood_ids = [i for i in ordered_ids if task_strata[i] == "ood25"]
    mcnemar_ood = (
        exact_mcnemar_test(
            [bool(base_map[i]["resolved"]) for i in ood_ids],
            [bool(lora_map[i]["resolved"]) for i in ood_ids],
        )
        if ood_ids
        else None
    )

    # 3) Strict per-task finite > 0 same-caliber timing/token verification (ZERO 0.0h fallback!)
    b_tok_res = [_extract_positive_finite_output_tokens(base_map[i]) for i in ordered_ids]
    l_tok_res = [_extract_positive_finite_output_tokens(lora_map[i]) for i in ordered_ids]
    b_dur_res = [_extract_positive_finite_duration(base_map[i]) for i in ordered_ids]
    l_dur_res = [_extract_positive_finite_duration(lora_map[i]) for i in ordered_ids]

    any_corrupt_value = (
        any(bad for _, bad in b_tok_res)
        or any(bad for _, bad in l_tok_res)
        or any(bad for _, bad in b_dur_res)
        or any(bad for _, bad in l_dur_res)
    )
    all_toks_present = all(v is not None for v, _ in b_tok_res) and all(v is not None for v, _ in l_tok_res)
    all_durs_present = all(v is not None for v, _ in b_dur_res) and all(v is not None for v, _ in l_dur_res)

    if any_corrupt_value or (not all_toks_present and not all_durs_present):
        wc = WallClockProjection(
            rank=int(rank),
            lora_tax_multiplier=get_lora_tax_multiplier(rank),
            base_120_hours=round(float(base_120_hours), 4),
            token_or_time_ratio=None,
            decode_fraction=round(float(decode_fraction), 4),
            projected_120_hours=None,
            margin_to_12h_cliff_hours=None,
            max_allowed_hours=round(float(max_allowed_hours), 4),
            within_budget=False,
            metrics_complete=False,
            metric_source="missing_or_invalid",
        )
        reasons.append(
            "missing_or_nonpositive_metrics: every paired task in both base and lora must carry "
            "finite >0 matched output_tokens or duration_seconds (refusing 0.0h fallback)"
        )
    elif all_toks_present:
        b_tok_vals = [float(v) for v, _ in b_tok_res if v is not None]
        l_tok_vals = [float(v) for v, _ in l_tok_res if v is not None]
        wc = project_120_task_wallclock(
            rank=rank,
            base_120_hours=base_120_hours,
            mean_base_output_tokens=sum(b_tok_vals) / len(b_tok_vals),
            mean_lora_output_tokens=sum(l_tok_vals) / len(l_tok_vals),
            decode_fraction=decode_fraction,
            max_allowed_hours=max_allowed_hours,
            timing_already_includes_lora_tax=False,
            metric_source="output_tokens",
        )
    else:
        b_dur_vals = [float(v) for v, _ in b_dur_res if v is not None]
        l_dur_vals = [float(v) for v, _ in l_dur_res if v is not None]
        wc = project_120_task_wallclock(
            rank=rank,
            base_120_hours=base_120_hours,
            direct_duration_ratio=sum(l_dur_vals) / sum(b_dur_vals),
            decode_fraction=decode_fraction,
            max_allowed_hours=max_allowed_hours,
            timing_already_includes_lora_tax=bool(duration_includes_lora_tax),
            metric_source="duration_seconds",
        )

    # 4) Statistical significance, net-wins, wall-clock & OOD non-regression gates
    if mcnemar_60.net_wins < min_net_wins:
        reasons.append(f"net_wins={mcnemar_60.net_wins:+d} < min_net_wins={min_net_wins:+d}")
    if mcnemar_60.p_one_sided_greater > max_p_one_sided:
        reasons.append(
            f"p_one_sided={mcnemar_60.p_one_sided_greater:.4f} > max_p_one_sided={max_p_one_sided:.4f}"
        )
    if wc.metrics_complete and not wc.within_budget:
        reasons.append(
            f"projected_120_hours={wc.projected_120_hours:.2f}h > max_allowed={wc.max_allowed_hours:.2f}h"
        )
    if not allow_partial_smoke:
        if mcnemar_ood is None or mcnemar_ood.n_tasks != REQUIRED_60TASK_STRATA["ood25"]:
            reasons.append("missing_ood25_stratum: full 25-task OOD subset required for Go")
        elif mcnemar_ood.net_wins < 0:
            reasons.append(f"ood_regression: net_wins={mcnemar_ood.net_wins:+d} < 0 on OOD25 subset")
    elif mcnemar_ood is not None and mcnemar_ood.net_wins < 0:
        reasons.append(f"ood_regression: net_wins={mcnemar_ood.net_wins:+d} < 0 on OOD subset")

    go = len(reasons) == 0
    production_go = bool(go and not allow_partial_smoke)
    if allow_partial_smoke:
        reasons.append("partial_smoke_only: production_go=False")

    if not go:
        slot_strategy = "stay_base_no_lora"
    elif not production_go:
        slot_strategy = "smoke_only_no_eval_runtime_submit"
    elif (
        mcnemar_60.net_wins >= max(5, min_net_wins)
        and wc.projected_120_hours is not None
        and wc.projected_120_hours < 10.5
        and mcnemar_ood is not None
        and mcnemar_ood.net_wins >= 0
    ):
        slot_strategy = "dual_lora_emax"
        reasons.append("strong_margin_and_safe_wallclock: allocate both Final 2 Slots to LoRA")
    else:
        slot_strategy = "hedged_1_lora_1_base"
        reasons.append("moderate_margin: hedge Slot 1 best LoRA + Slot 2 best training-free Base")

    return Rung3Decision(
        mcnemar_all60=mcnemar_60,
        mcnemar_ood=mcnemar_ood,
        wallclock=wc,
        go=go,
        recommended_slot_strategy=slot_strategy,
        reasons=reasons,
        production_go=production_go,
        adapter_id=resolved_adapter_id,
        manifest_sha256=manifest_sha,
        stratum_counts=stratum_counts,
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="4-Rung Validation Funnel & 60-Task McNemar Gate.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p3 = sub.add_parser("rung3", help="Run Rung 3 60-task paired McNemar & 120-task wall-clock gate")
    p3.add_argument("--base-jsonl", type=Path, required=True)
    p3.add_argument("--lora-jsonl", type=Path, required=True)
    p3.add_argument("--rank", type=int, default=16)
    p3.add_argument("--base-120-hours", type=float, default=10.8)
    p3.add_argument("--max-hours", type=float, default=10.0)
    p3.add_argument("--decode-fraction", type=float, default=1.0)
    p3.add_argument(
        "--duration-excludes-lora-tax",
        action="store_true",
        help="Set only when lora duration_seconds was simulated without Punica LoRA overhead.",
    )
    p3.add_argument("--min-net-wins", type=int, default=4)
    p3.add_argument("--max-p-one-sided", type=float, default=0.05)
    p3.add_argument("--expected-adapter-id", type=str, default=None)
    p3.add_argument("--manifest", type=Path, default=None, help="Frozen 60-task manifest JSON/JSONL")
    p3.add_argument("--expected-manifest-sha256", type=str, default=None)
    p3.add_argument(
        "--allow-partial-smoke",
        action="store_true",
        help="Allow <60 smoke evaluation while forcing production_go=False.",
    )
    p3.add_argument("--out", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "rung3":
        dec = evaluate_rung3_60task_gate(
            _load_jsonl(args.base_jsonl),
            _load_jsonl(args.lora_jsonl),
            rank=args.rank,
            base_120_hours=args.base_120_hours,
            max_allowed_hours=args.max_hours,
            decode_fraction=args.decode_fraction,
            duration_includes_lora_tax=not args.duration_excludes_lora_tax,
            min_net_wins=args.min_net_wins,
            max_p_one_sided=args.max_p_one_sided,
            expected_adapter_id=args.expected_adapter_id,
            frozen_manifest=args.manifest,
            expected_manifest_sha256=args.expected_manifest_sha256,
            allow_partial_smoke=bool(args.allow_partial_smoke),
        )
        payload = asdict(dec)
        text = json.dumps(payload, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if dec.production_go else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
