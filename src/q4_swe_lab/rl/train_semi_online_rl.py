#!/usr/bin/env python3
"""Single-GPU 96GB Semi-Online RL Trainer (Dr.GRPO Clip-Higher & GSPO) for Gemma 4 31B W4A16-CT LoRA.

Hardened against all P0–P2 audit findings:
  * Strict `CLI > --config > built-in defaults` two-pass config precedence (resolved config persisted).
  * Strict rank/alpha validation on loaded `init_adapter` & `ref_adapter`; `.clone()` CPU swap safety.
  * TIS (`tis_mode="enabled"` on `behavior_logprobs`, fail-closed on low coverage) strictly separated
    from T=0 engine replay drift diagnostic (`engine_replay_logprobs`, token-level global median,
    reporting `NOT_SCORED` rather than fake `0.0` when unscored).
  * Step-0 check verifies per-token `max_abs_token_log_ratio`, explicit finiteness, and near-zero KL
    when `policy == ref`; post-update evaluation audits the FINAL updated weights for KL & clip_frac!
  * Accurate multi-epoch LR step planning (`ppo_epochs * ceil(N / grad_accum)`), per-class BCO EMA
    initialization, and finite check on BCO loss.
  * Exports BF16 PEFT under `step_dir/export/<adapter_name>/` so `COMMITTED.json` &
    `verify_committed_snapshot` SHA-256 verify BOTH FP32 `ckpt/` AND BF16 `export/`!
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gzip
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

RL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
REMOTE_DIR = Path(__file__).resolve().parents[1] / "training"
for _p in ():
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from q4_swe_lab.training import packed_int4_lora as g4lora
from q4_swe_lab.rl.reward_and_data import (  # noqa: E402
    assert_neg_thought_trigger_masked,
    compute_action_advantage_mass,
    compute_logprob_drift_and_tis,
    get_thought_open_token_ids,
    load_rl_config,
    sha256_int_list,
)
from q4_swe_lab.training.stage1_asft import (  # noqa: E402
    JsonlLogger,
    _atomic_write_bytes,
    build_loraplus_optimizer,
    cosine_lr_multiplier,
    set_optimizer_lr_scale,
    sha256_file,
    verify_committed_snapshot,
    write_committed_manifest,
)
from q4_swe_lab.training.stage2_mpo import (  # noqa: E402
    compute_bco_local_loss,
    resolve_stage1_lora_path,
)

STAGE_RL_NAME = "semi_online_rl"
ROLLBACK_EXIT_CODE = 42


class PerClassBcoEmaTracker:
    """Independent per-class EMA midpoint tracker (never initializes second class from 0)."""

    def __init__(self, momentum: float = 0.9, clamp_abs: float = 0.5):
        self.momentum = float(momentum)
        self.clamp_abs = float(clamp_abs)
        self.ema_pos: float | None = None
        self.ema_neg: float | None = None

    @property
    def mu(self) -> float:
        p = self.ema_pos if self.ema_pos is not None else 0.0
        n = self.ema_neg if self.ema_neg is not None else 0.0
        if self.ema_pos is None and self.ema_neg is None:
            return 0.0
        if self.ema_pos is None:
            return max(-self.clamp_abs, min(self.clamp_abs, n))
        if self.ema_neg is None:
            return max(-self.clamp_abs, min(self.clamp_abs, p))
        return max(-self.clamp_abs, min(self.clamp_abs, 0.5 * (p + n)))

    def update_pos(self, delta: float) -> float:
        if not math.isfinite(delta):
            return self.mu
        self.ema_pos = delta if self.ema_pos is None else (self.momentum * self.ema_pos + (1.0 - self.momentum) * delta)
        return self.mu

    def update_neg(self, delta: float) -> float:
        if not math.isfinite(delta):
            return self.mu
        self.ema_neg = delta if self.ema_neg is None else (self.momentum * self.ema_neg + (1.0 - self.momentum) * delta)
        return self.mu


@dataclasses.dataclass
class RlTrajRecord:
    traj_id: str
    task_id: str
    group_id: str
    advantage: float
    reward_total: float
    is_forked: bool
    shared_prefix_len: int
    shared_prefix_sha256: str
    thought_tokens: int
    input_ids: list[int]
    labels: list[int]
    region_ids: list[int]
    loss_mask: list[float]
    kl_mask: list[float]
    behavior_logprobs: list[float] | None
    engine_replay_logprobs: list[float] | None
    resolved: bool | None = None
    # Populated on CPU during precomputation
    old_logp_train: torch.Tensor | None = None
    tis_weights: torch.Tensor | None = None
    ref_top_ids: torch.Tensor | None = None
    ref_top_logp: torch.Tensor | None = None
    ref_tail_logp: torch.Tensor | None = None


@dataclasses.dataclass
class RlBcoRecord:
    sample_id: str
    bco_label: int
    sample_weight: float
    input_ids: list[int]
    labels: list[int]
    loss_weights: list[float]
    ref_logp_sum: float | None = None


def _parse_opt_lp_list(raw: Any, seq_len: int) -> list[float] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != seq_len:
        raise ValueError(f"logprob list length {len(raw) if isinstance(raw, list) else type(raw)} != {seq_len}")
    return [float("nan") if x is None else float(x) for x in raw]


def load_rl_batch_jsonl(
    path: str | Path,
    *,
    max_seq_len: int = 24576,
    allow_truncate: bool = False,
    thought_open_ids: Sequence[int] | None = None,
    turn_close_id: int = 106,
    eos_id: int = 1,
    skip_bco: bool = False,
    require_mixed_pass_groups: bool = False,
    expected_algo: str | None = None,
) -> tuple[list[RlTrajRecord], list[RlBcoRecord]]:
    """Load `rl_traj` and optional `bco_local` records with unconditional protocol-close,
    label-equality, prefix-hash, decoupled non-empty `kl_mask`, negative-thought, algo-consistency,
    and strict boolean verdict/mixed-group safety assertions."""
    p = Path(path)
    opener = gzip.open if p.name.endswith(".gz") else open
    rl_recs: list[RlTrajRecord] = []
    bco_recs: list[RlBcoRecord] = []
    exp_algo_norm = str(expected_algo or "").strip().lower() or None

    with opener(p, "rt", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            d = json.loads(raw)
            rtype = str(d.get("record_type") or ("bco_local" if "bco_label" in d else "rl_traj"))
            if rtype == "bco_local":
                if skip_bco:
                    continue
                ids = [int(x) for x in d["input_ids"]]
                lbl = [int(x) for x in d["labels"]]
                lw = [float(x) for x in d["loss_weights"]]
                if not (len(ids) == len(lbl) == len(lw)):
                    raise ValueError(f"bco line {line_no}: length mismatch")
                if len(ids) > max_seq_len:
                    if not allow_truncate:
                        raise ValueError(f"bco line {line_no}: len {len(ids)} > max_seq_len={max_seq_len}")
                    ids, lbl, lw = ids[:max_seq_len], lbl[:max_seq_len], lw[:max_seq_len]
                bco_label = int(d["bco_label"])
                if bco_label not in (-1, 1):
                    raise ValueError(f"bco line {line_no}: invalid bco_label={bco_label}")
                bco_sw = float(d.get("sample_weight", 1.0))
                if not math.isfinite(bco_sw) or bco_sw <= 0.0:
                    raise ValueError(f"bco line {line_no}: invalid sample_weight={bco_sw}")
                bco_n_act = sum(1 for l, w in zip(lbl[1:], lw[1:]) if l != -100 and w > 0.0)
                if bco_n_act == 0:
                    raise ValueError(f"bco line {line_no} ({d.get('sample_id')}): zero active tokens after causal shift")
                assert_neg_thought_trigger_masked(
                    {
                        "traj_id": d.get("sample_id"),
                        "advantage": -1.0 if bco_label == -1 else 1.0,
                        "input_ids": ids,
                        "labels": lbl,
                        "loss_mask": lw,
                    },
                    thought_open_ids=thought_open_ids,
                    turn_close_id=turn_close_id,
                    eos_id=eos_id,
                )
                bco_recs.append(
                    RlBcoRecord(
                        sample_id=str(d.get("sample_id") or f"bco_{line_no}"),
                        bco_label=bco_label,
                        sample_weight=float(d.get("sample_weight", 1.0)),
                        input_ids=ids,
                        labels=lbl,
                        loss_weights=lw,
                    )
                )
                continue

            ids = [int(x) for x in d["input_ids"]]
            lbl = [int(x) for x in d["labels"]]
            reg = [int(x) for x in d["region_ids"]]
            msk = [float(x) for x in d.get("loss_mask", d.get("loss_weights"))]
            if not (len(ids) == len(lbl) == len(reg) == len(msk)):
                raise ValueError(f"rl line {line_no}: sequence field length mismatch")
            raw_kl_msk = d.get("kl_mask")
            if raw_kl_msk is not None:
                kl_msk = [float(x) for x in raw_kl_msk]
                if len(kl_msk) != len(ids):
                    raise ValueError(f"rl line {line_no}: kl_mask length {len(kl_msk)} != {len(ids)}")
            else:
                kl_msk = [1.0 if (lbl[i] != -100 and msk[i] > 0.0 and reg[i] > 0) else 0.0 for i in range(len(ids))]
            beh_lp = _parse_opt_lp_list(d.get("behavior_logprobs"), len(ids))
            rep_lp = _parse_opt_lp_list(d.get("engine_replay_logprobs"), len(ids))

            if len(ids) > max_seq_len:
                if not allow_truncate:
                    raise ValueError(
                        f"rl line {line_no} ({d.get('traj_id')}): len {len(ids)} > max_seq_len={max_seq_len}"
                    )
                ids, lbl, reg, msk = ids[:max_seq_len], lbl[:max_seq_len], reg[:max_seq_len], msk[:max_seq_len]
                kl_msk = kl_msk[:max_seq_len]
                beh_lp = beh_lp[:max_seq_len] if beh_lp is not None else None
                rep_lp = rep_lp[:max_seq_len] if rep_lp is not None else None
            if len(ids) < 2:
                raise ValueError(f"rl line {line_no}: sequence length < 2")

            adv = float(d["advantage"])
            if not math.isfinite(adv):
                raise ValueError(f"rl line {line_no}: non-finite advantage={adv}")

            rec_algo = d.get("algo")
            if exp_algo_norm is not None:
                if rec_algo is not None and str(rec_algo).strip():
                    rec_algo_norm = str(rec_algo).strip().lower()
                    if rec_algo_norm != exp_algo_norm:
                        raise ValueError(
                            f"rl line {line_no} ({d.get('traj_id')}): batch algo={rec_algo_norm!r} "
                            f"!= trainer --algo={exp_algo_norm!r} (refusing mismatched mask/cap training!)"
                        )
                elif require_mixed_pass_groups:
                    raise ValueError(
                        f"rl line {line_no} ({d.get('traj_id')}): missing/empty batch algo under "
                        f"require_mixed_pass_groups=True (expected --algo={exp_algo_norm!r})"
                    )

            # Strict boolean verdict extraction (never coerce strings like "false" via bool()!)
            has_top_res = ("resolved" in d) and (d["resolved"] is not None)
            top_res_val: bool | None = None
            if has_top_res:
                if not isinstance(d["resolved"], bool):
                    raise ValueError(
                        f"rl line {line_no} ({d.get('traj_id')}): non-boolean resolved={d['resolved']!r} "
                        f"(type={type(d['resolved']).__name__})"
                    )
                top_res_val = d["resolved"]

            af_obj = d.get("audit_flags")
            has_af_pyt = isinstance(af_obj, Mapping) and ("pytest_pass" in af_obj) and (af_obj["pytest_pass"] is not None)
            af_pyt_val: bool | None = None
            if has_af_pyt:
                if not isinstance(af_obj["pytest_pass"], bool):
                    raise ValueError(
                        f"rl line {line_no} ({d.get('traj_id')}): non-boolean audit_flags.pytest_pass="
                        f"{af_obj['pytest_pass']!r} (type={type(af_obj['pytest_pass']).__name__})"
                    )
                af_pyt_val = af_obj["pytest_pass"]

            if top_res_val is not None and af_pyt_val is not None and top_res_val != af_pyt_val:
                raise ValueError(
                    f"rl line {line_no} ({d.get('traj_id')}): conflicting verdicts resolved={top_res_val} "
                    f"!= audit_flags.pytest_pass={af_pyt_val}"
                )
            resolved_val: bool | None = top_res_val if top_res_val is not None else af_pyt_val

            raw_gid = d.get("group_id")
            if require_mixed_pass_groups and not isinstance(raw_gid, str):
                raise ValueError(
                    f"rl line {line_no} ({d.get('traj_id')}): non-string group_id={raw_gid!r} "
                    f"(type={type(raw_gid).__name__}) rejected under require_mixed_pass_groups=True"
                )
            gid_str = raw_gid.strip() if isinstance(raw_gid, str) else str(raw_gid or "").strip()
            if require_mixed_pass_groups:
                if not gid_str:
                    raise ValueError(
                        f"rl line {line_no} ({d.get('traj_id')}): empty group_id rejected under require_mixed_pass_groups=True"
                    )
                if resolved_val is None:
                    raise ValueError(
                        f"rl line {line_no} ({d.get('traj_id')}): missing boolean resolved/pytest_pass verdict "
                        f"under require_mixed_pass_groups=True"
                    )
                if resolved_val is False and adv >= 0.0:
                    raise ValueError(
                        f"rl line {line_no} ({d.get('traj_id')}): failed trajectory (resolved=False) "
                        f"has non-negative advantage={adv} under require_mixed_pass_groups=True"
                    )

            for pos_k, kv in enumerate(kl_msk):
                if not math.isfinite(kv) or kv < 0.0:
                    raise ValueError(f"rl line {line_no} ({d.get('traj_id')}): invalid kl_mask={kv} at pos={pos_k}")
            kl_msk_f32_t = torch.tensor(kl_msk, dtype=torch.float32)
            if not bool(torch.isfinite(kl_msk_f32_t).all()):
                raise ValueError(f"rl line {line_no} ({d.get('traj_id')}): kl_mask overflowed/non-finite in FP32")
            kl_msk_f32 = kl_msk_f32_t.tolist()
            n_kl_shifted = sum(1 for l, km, r in zip(lbl[1:], kl_msk_f32[1:], reg[1:]) if l != -100 and km > 0.0 and r > 0)
            if n_kl_shifted == 0:
                raise ValueError(
                    f"rl line {line_no} ({d.get('traj_id')}): zero active FP32 kl_mask tokens after causal shift "
                    f"(refusing silent KL gate disablement or subnormal FP32 underflow!)"
                )
            msk_f32 = torch.tensor(msk, dtype=torch.float32).tolist()
            n_act_shifted = sum(
                1 for l, w, km, r in zip(lbl[1:], msk_f32[1:], kl_msk_f32[1:], reg[1:])
                if l != -100 and (w > 0.0 or km > 0.0) and r > 0
            )
            if n_act_shifted == 0:
                raise ValueError(
                    f"rl line {line_no} ({d.get('traj_id')}): zero active tokens after causal shift (label/mask/region)"
                )

            # Always run protocol-close, label==input_id, finite-mask, and (when available) thought-open checks!
            assert_neg_thought_trigger_masked(
                {
                    "traj_id": d.get("traj_id"),
                    "advantage": adv,
                    "input_ids": ids,
                    "labels": lbl,
                    "loss_mask": msk,
                },
                thought_open_ids=thought_open_ids,
                turn_close_id=turn_close_id,
                eos_id=eos_id,
            )
            assert_neg_thought_trigger_masked(
                {
                    "traj_id": f"{d.get('traj_id')}:kl_mask",
                    "advantage": adv,
                    "input_ids": ids,
                    "labels": lbl,
                    "loss_mask": kl_msk,
                },
                thought_open_ids=thought_open_ids,
                turn_close_id=turn_close_id,
                eos_id=eos_id,
            )

            is_forked_rec = bool(d.get("is_forked", False))
            k_pre = int(d.get("shared_prefix_len", 0))
            pre_sha = str(d.get("shared_prefix_sha256") or "")
            if is_forked_rec and (k_pre <= 0 or not pre_sha):
                raise AssertionError(
                    f"{d.get('traj_id')}: forked record missing mandatory shared_prefix_len ({k_pre}) or shared_prefix_sha256"
                )
            if k_pre > 0:
                if not pre_sha:
                    raise AssertionError(f"{d.get('traj_id')}: shared_prefix_len={k_pre} requires shared_prefix_sha256")
                if k_pre >= len(ids):
                    raise AssertionError(f"{d.get('traj_id')}: shared_prefix_len={k_pre} >= len={len(ids)}")
                if any(lbl[i] != -100 or msk[i] > 0.0 or kl_msk[i] > 0.0 for i in range(k_pre)):
                    raise AssertionError(f"{d.get('traj_id')}: unmasked token inside shared_prefix_len={k_pre}")
                if sha256_int_list(ids[:k_pre]) != pre_sha:
                    raise AssertionError(f"{d.get('traj_id')}: shared_prefix_sha256 mismatch!")

            rl_recs.append(
                RlTrajRecord(
                    traj_id=str(d.get("traj_id") or f"traj_{line_no}"),
                    task_id=str(d.get("task_id") or ""),
                    group_id=str(d.get("group_id") or ""),
                    advantage=adv,
                    reward_total=float(d.get("reward_total", 0.0)),
                    is_forked=bool(d.get("is_forked", False)),
                    shared_prefix_len=k_pre,
                    shared_prefix_sha256=pre_sha,
                    thought_tokens=int(d.get("thought_tokens", 0)),
                    input_ids=ids,
                    labels=lbl,
                    region_ids=reg,
                    loss_mask=msk,
                    kl_mask=kl_msk,
                    behavior_logprobs=beh_lp,
                    engine_replay_logprobs=rep_lp,
                    resolved=resolved_val,
                )
            )
    if require_mixed_pass_groups and rl_recs:
        by_group: dict[str, list[RlTrajRecord]] = {}
        for r in rl_recs:
            gid_k = str(r.group_id or "").strip()
            if not gid_k:
                raise ValueError(f"{r.traj_id}: empty group_id under require_mixed_pass_groups=True")
            by_group.setdefault(gid_k, []).append(r)
        for gid, grp in by_group.items():
            res_vals = [r.resolved for r in grp]
            if any(not isinstance(v, bool) for v in res_vals):
                raise ValueError(f"group {gid}: missing/non-bool resolved labels under require_mixed_pass_groups=True")
            n_pass = sum(1 for v in res_vals if v is True)
            n_fail = sum(1 for v in res_vals if v is False)
            if n_pass == 0 or n_fail == 0:
                raise ValueError(
                    f"group {gid}: non-mixed group (passes={n_pass}, fails={n_fail}) rejected under require_mixed_pass_groups=True"
                )
    if bco_recs:
        if len(bco_recs) % 2 != 0:
            raise ValueError(f"bco_local records must be balanced (-1, +1) pairs, got odd count={len(bco_recs)}")
        for pi in range(0, len(bco_recs), 2):
            if {bco_recs[pi].bco_label, bco_recs[pi + 1].bco_label} != {-1, 1}:
                raise ValueError(
                    f"bco_local pair {pi // 2} is same-polarity ({bco_recs[pi].bco_label}, {bco_recs[pi + 1].bco_label})"
                )
    return rl_recs, bco_recs


@torch.no_grad()
def precompute_old_and_ref_caches(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    wrapped: Mapping[str, g4lora.LoRALinear],
    rl_recs: Sequence[RlTrajRecord],
    bco_recs: Sequence[RlBcoRecord],
    *,
    device: torch.device,
    ref_mode: str = "init_lora",
    ref_adapter_path: str | None = None,
    init_adapter_path: str | None = None,
    tis_mode: str = "disabled",
    softcap: float = g4lora.DEFAULT_SOFTCAP,
    top_k: int = 32,
    ce_chunk: int = 512,
    tis_min: float = 0.5,
    tis_max: float = 2.0,
) -> dict[str, Any]:
    """Zero-extra-VRAM precomputation of `pi_ref` Top-K+Tail, `old_logp_train`,
    optional TIS weights (strictly from `behavior_logprobs`), and true token-level replay drift."""
    is_base_zero_init = (
        ref_mode == "base"
        and init_adapter_path is None
        and all(float(m.lora_B.detach().abs().max().item()) == 0.0 for m in wrapped.values())
    )
    same_init_and_ref = (
        (
            ref_mode == "init_lora"
            and ref_adapter_path is not None
            and init_adapter_path is not None
            and os.path.abspath(ref_adapter_path) == os.path.abspath(init_adapter_path)
        )
        or is_base_zero_init
    )
    use_tis = (str(tis_mode).strip().lower() == "enabled")

    was_training = lm.training
    lm.train(False)
    policy_sd_backup: dict[str, torch.Tensor] | None = None

    total_active_tokens = 0
    beh_compared_tokens = 0
    rep_compared_tokens = 0
    all_beh_token_diffs: list[float] = []
    all_rep_token_diffs: list[float] = []
    per_traj_rep_medians: list[float] = []

    def _finish_old_record(
        rec: RlTrajRecord,
        b_idx: torch.Tensor,
        pos_idx: torch.Tensor,
        act_y: torch.Tensor,
        old_lp: torch.Tensor,
    ) -> None:
        nonlocal total_active_tokens, beh_compared_tokens, rep_compared_tokens
        rec.old_logp_train = old_lp.cpu()
        old_list = rec.old_logp_train.tolist()
        total_active_tokens += int(act_y.numel())

        # 1) Behavior TIS weights (ONLY from verified `behavior_logprobs` when tis_mode=="enabled")
        if use_tis and rec.behavior_logprobs is not None:
            beh_t = torch.tensor([rec.behavior_logprobs], dtype=torch.float32, device=device)[:, 1:][b_idx, pos_idx]
            tis_list, b_diffs, b_st = compute_logprob_drift_and_tis(
                old_list, beh_t.cpu().tolist(), compute_tis=True, tis_min=tis_min, tis_max=tis_max
            )
            rec.tis_weights = torch.tensor(tis_list, dtype=torch.float32)
            beh_compared_tokens += int(b_st["n_compared"])
            all_beh_token_diffs.extend(b_diffs)
        else:
            rec.tis_weights = torch.ones((len(old_list),), dtype=torch.float32)

        # 2) Engine Replay Drift Diagnostic (strictly diagnostic, NEVER touches tis_weights!)
        if rec.engine_replay_logprobs is not None:
            rep_t = torch.tensor([rec.engine_replay_logprobs], dtype=torch.float32, device=device)[:, 1:][b_idx, pos_idx]
            _, r_diffs, r_st = compute_logprob_drift_and_tis(
                old_list, rep_t.cpu().tolist(), compute_tis=False
            )
            rep_compared_tokens += int(r_st["n_compared"])
            all_rep_token_diffs.extend(r_diffs)
            if r_st["median_abs_drift"] is not None:
                per_traj_rep_medians.append(float(r_st["median_abs_drift"]))

    try:
        if ref_mode == "init_lora" and not same_init_and_ref:
            if not ref_adapter_path:
                raise ValueError("ref_mode='init_lora' requires --ref-adapter or --init-adapter")
            # Explicit `.clone()` prevents CPU FP32 view aliasing!
            policy_sd_backup = {k: v.clone() for k, v in g4lora.lora_state_dict(wrapped, dtype=torch.float32).items()}
            ref_sf, _, _ = resolve_stage1_lora_path(ref_adapter_path)
            g4lora.load_lora_state_dict(wrapped, ref_sf, strict=True)

        use_base_ref = (ref_mode == "base")
        for rec in rl_recs:
            ids_t = torch.tensor([rec.input_ids], dtype=torch.long, device=device)
            lbl_t = torch.tensor([rec.labels], dtype=torch.long, device=device)
            msk_t = torch.tensor([rec.loss_mask], dtype=torch.float32, device=device)
            kl_msk_t = torch.tensor([rec.kl_mask], dtype=torch.float32, device=device)
            reg_t = torch.tensor([rec.region_ids], dtype=torch.long, device=device)

            b_idx, pos_idx, act_y, _, _ = g4lora.extract_active_positions(
                lbl_t, loss_weights=msk_t, region_ids=reg_t, kl_mask=kl_msk_t
            )
            act_h_ref = g4lora.forward_active_hidden(
                lm, ids_t, lbl_t, loss_weights=msk_t, region_ids=reg_t, kl_mask=kl_msk_t, disable_lora=use_base_ref
            )
            t_ids, t_lp, tail_lp = g4lora.precompute_active_ref_topk_with_tail(
                act_h_ref, w_logits, softcap=softcap, top_k=top_k, chunk=ce_chunk
            )
            rec.ref_top_ids = t_ids.cpu()
            rec.ref_top_logp = t_lp.cpu()
            rec.ref_tail_logp = tail_lp.cpu() if tail_lp is not None else None

            if same_init_and_ref:
                old_lp = g4lora.precompute_active_policy_logprobs(
                    act_h_ref, w_logits, act_y, softcap=softcap, chunk=ce_chunk
                )
                _finish_old_record(rec, b_idx, pos_idx, act_y, old_lp)
            del act_h_ref

        for brec in bco_recs:
            ids_t = torch.tensor([brec.input_ids], dtype=torch.long, device=device)
            lbl_t = torch.tensor([brec.labels], dtype=torch.long, device=device)
            lw_t = torch.tensor([brec.loss_weights], dtype=torch.float32, device=device)
            ctx = g4lora.lora_disabled(lm) if use_base_ref else contextlib.nullcontext()
            with ctx:
                h_b = lm(
                    input_ids=ids_t,
                    attention_mask={"full_attention": None, "sliding_attention": None},
                    use_cache=False,
                ).last_hidden_state
                lp_sum, _, _ = g4lora.selective_weighted_logprobs(
                    h_b, w_logits, lbl_t, loss_weights=lw_t, softcap=softcap, chunk=ce_chunk
                )
                brec.ref_logp_sum = float(lp_sum.item())
                del h_b

        if policy_sd_backup is not None:
            g4lora.load_lora_state_dict(wrapped, policy_sd_backup, strict=True)
            policy_sd_backup = None

        if not same_init_and_ref:
            for rec in rl_recs:
                ids_t = torch.tensor([rec.input_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([rec.labels], dtype=torch.long, device=device)
                msk_t = torch.tensor([rec.loss_mask], dtype=torch.float32, device=device)
                kl_msk_t = torch.tensor([rec.kl_mask], dtype=torch.float32, device=device)
                reg_t = torch.tensor([rec.region_ids], dtype=torch.long, device=device)

                b_idx, pos_idx, act_y, _, _ = g4lora.extract_active_positions(
                    lbl_t, loss_weights=msk_t, region_ids=reg_t, kl_mask=kl_msk_t
                )
                act_h_old = g4lora.forward_active_hidden(
                    lm, ids_t, lbl_t, loss_weights=msk_t, region_ids=reg_t, kl_mask=kl_msk_t, disable_lora=False
                )
                old_lp = g4lora.precompute_active_policy_logprobs(
                    act_h_old, w_logits, act_y, softcap=softcap, chunk=ce_chunk
                )
                _finish_old_record(rec, b_idx, pos_idx, act_y, old_lp)
                del act_h_old
    finally:
        if policy_sd_backup is not None:
            g4lora.load_lora_state_dict(wrapped, policy_sd_backup, strict=True)
        lm.train(was_training)

    beh_cov = round(beh_compared_tokens / float(max(total_active_tokens, 1)), 4)
    rep_cov = round(rep_compared_tokens / float(max(total_active_tokens, 1)), 4)
    return {
        "reused_single_pass": bool(same_init_and_ref),
        "tis_status": "ENABLED" if use_tis else "DISABLED",
        "n_rl_records": len(rl_recs),
        "n_bco_records": len(bco_recs),
        "total_active_tokens": int(total_active_tokens),
        "behavior_logprob_coverage": beh_cov,
        "behavior_token_median_drift": round(float(statistics.median(all_beh_token_diffs)), 6) if all_beh_token_diffs else None,
        "replay_drift_status": "SCORED" if all_rep_token_diffs else "NOT_SCORED",
        "replay_logprob_coverage": rep_cov,
        "token_median_abs_engine_drift": round(float(statistics.median(all_rep_token_diffs)), 6) if all_rep_token_diffs else None,
        "traj_median_abs_engine_drift": round(float(statistics.median(per_traj_rep_medians)), 6) if per_traj_rep_medians else None,
        "max_record_median_drift": round(max(per_traj_rep_medians), 6) if per_traj_rep_medians else None,
    }


@torch.no_grad()
def evaluate_rl_policy_snapshot(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    rl_recs: Sequence[RlTrajRecord],
    *,
    device: torch.device,
    algo: str,
    softcap: float,
    ce_chunk: int,
    max_records: int | None = None,
    train_mode: bool = False,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    eps_seq_low: float = 0.0004,
    eps_seq_high: float = 0.0004,
    beta_struct: float = 0.02,
    beta_thought: float = 0.06,
    beta_action: float = 0.02,
    l_norm: float = 4096.0,
    w_min_gspo: float = 64.0,
    tis_min: float = 0.5,
    tis_max: float = 2.0,
) -> dict[str, Any]:
    """Evaluate exact per-token log-ratio, finiteness, token-weighted KL, and clip_frac
    on current weights (used BOTH for Step-0 identity check in training mode AND post-update audit!)."""
    was_training = lm.training
    lm.train(bool(train_mode))
    max_ratio_err = 0.0
    max_tok_lr = 0.0
    max_kl = 0.0
    worst_traj = ""
    nonfinite_count = 0

    total_act_tokens = 0
    total_pg_tokens = 0
    total_pg_seqs = 0
    total_oob_clips = 0.0
    total_act_clips = 0.0
    total_w_sum = 0.0
    total_kl_w_sum = 0.0
    total_kl_weighted = 0.0
    total_pg_kl_weighted = 0.0
    ratios: list[float] = []
    subset = rl_recs if max_records is None else rl_recs[: max(1, int(max_records))]

    try:
        for rec in subset:
            ids_t = torch.tensor([rec.input_ids], dtype=torch.long, device=device)
            lbl_t = torch.tensor([rec.labels], dtype=torch.long, device=device)
            msk_t = torch.tensor([rec.loss_mask], dtype=torch.float32, device=device)
            kl_msk_t = torch.tensor([rec.kl_mask], dtype=torch.float32, device=device)
            reg_t = torch.tensor([rec.region_ids], dtype=torch.long, device=device)
            h_out = lm(
                input_ids=ids_t,
                attention_mask={"full_attention": None, "sliding_attention": None},
                use_cache=False,
            ).last_hidden_state
            loss_t, m = g4lora.selective_rl_loss(
                h_out,
                w_logits,
                lbl_t,
                msk_t,
                reg_t,
                rec.old_logp_train,
                rec.advantage,
                algo=algo,
                kl_mask=kl_msk_t,
                tis_weights=rec.tis_weights,
                ref_top_ids=rec.ref_top_ids,
                ref_top_logp=rec.ref_top_logp,
                ref_tail_logp=rec.ref_tail_logp,
                softcap=softcap,
                eps_low=eps_low,
                eps_high=eps_high,
                eps_seq_low=eps_seq_low,
                eps_seq_high=eps_seq_high,
                beta_struct=beta_struct,
                beta_thought=beta_thought,
                beta_action=beta_action,
                l_norm=l_norm,
                w_min_gspo=w_min_gspo,
                tis_min=tis_min,
                tis_max=tis_max,
                chunk=ce_chunk,
            )
            del h_out
            r_err = float(m["max_abs_ratio_minus_1"])
            t_lr = float(m["max_abs_token_log_ratio"])
            m_kl = float(m.get("fixed_mask_kl", m["mean_kl"]))
            pg_kl = float(m.get("pg_weighted_kl", m_kl))
            if not (math.isfinite(float(loss_t.item())) and math.isfinite(r_err) and math.isfinite(t_lr) and math.isfinite(m_kl)):
                nonfinite_count += 1
                continue
            if r_err >= max_ratio_err:
                max_ratio_err = r_err
                worst_traj = rec.traj_id
            max_tok_lr = max(max_tok_lr, t_lr)
            max_kl = max(max_kl, m_kl)

            n_act = int(m["n_active"])
            n_pg = int(m.get("n_pg_active", n_act))
            w_s = float(m["weight_sum"])
            pg_seq = int(m.get("pg_seq_count", 1 if w_s > 0.0 else 0))
            kl_w_s = float(m.get("kl_weight_sum", w_s))
            total_act_tokens += n_act
            total_pg_tokens += n_pg
            total_pg_seqs += pg_seq
            total_w_sum += w_s
            total_kl_w_sum += kl_w_s
            total_kl_weighted += m_kl * kl_w_s
            total_pg_kl_weighted += pg_kl * w_s
            total_oob_clips += float(m["clip_count"])
            total_act_clips += float(m["active_clip_count"])
            if (algo in ("drgrpo", "cispo") and n_pg > 0) or (algo == "gspo" and pg_seq > 0):
                ratios.append(float(m["mean_ratio"]))
    finally:
        lm.train(was_training)

    denom_clip = float(max(total_pg_tokens, 1)) if algo in ("drgrpo", "cispo") else float(max(total_pg_seqs, 1))
    fixed_kl_agg = round(total_kl_weighted / float(max(total_kl_w_sum, 1e-8)), 6)
    pg_kl_agg = round(total_pg_kl_weighted / float(max(total_w_sum, 1e-8)), 6)
    return {
        "checked_records": len(subset),
        "total_records": len(rl_recs),
        "nonfinite_count": int(nonfinite_count),
        "max_abs_ratio_minus_1": max_ratio_err,
        "max_abs_token_log_ratio": max_tok_lr,
        "max_record_mean_kl": max_kl,
        "weighted_mean_kl": fixed_kl_agg,
        "fixed_mask_kl": fixed_kl_agg,
        "pg_weighted_kl": pg_kl_agg,
        "pg_active_tokens": int(total_pg_tokens),
        "pg_active_seqs": int(total_pg_seqs),
        "oob_clip_frac": round(total_oob_clips / denom_clip, 6),
        "active_clip_frac": round(total_act_clips / denom_clip, 6),
        "mean_ratio": round(sum(ratios) / float(max(len(ratios), 1)), 6) if ratios else 1.0,
        "worst_traj_id": worst_traj,
    }


def evaluate_circuit_breakers(
    *,
    step0_info: Mapping[str, Any],
    precompute_info: Mapping[str, Any],
    train_summary: Mapping[str, Any],
    post_update_info: Mapping[str, Any] | None,
    rollout_summary: Mapping[str, Any] | None,
    baseline_thought_tokens: float,
    cb_cfg: Mapping[str, Any],
    tis_mode: str = "disabled",
    min_tis_coverage: float = 0.80,
    require_replay_drift: bool = False,
    min_replay_coverage: float = 0.80,
) -> dict[str, Any]:
    """Evaluate all automated RL circuit breakers (pre-update AND post-update final weights!)."""
    breaches: list[str] = []
    warnings_list: list[str] = []

    if int(step0_info.get("nonfinite_count", 0)) > 0:
        breaches.append(f"step0_nonfinite_count={step0_info['nonfinite_count']}")

    step0_err = float(step0_info.get("max_abs_ratio_minus_1", 0.0))
    step0_tok_lr = float(step0_info.get("max_abs_token_log_ratio", 0.0))
    step0_abort = float(cb_cfg.get("step0_max_ratio_err_abort", 1e-3))
    step0_tok_abort = float(cb_cfg.get("step0_max_token_log_ratio_abort", 1e-3))
    step0_healthy = float(cb_cfg.get("step0_max_ratio_err_healthy", 1e-4))
    if not math.isfinite(step0_err) or step0_err > step0_abort:
        breaches.append(f"step0_ratio_err {step0_err:.6g} > {step0_abort:.6g}")
    elif step0_err > step0_healthy:
        warnings_list.append(f"step0_ratio_err {step0_err:.6g} > healthy {step0_healthy:.6g}")
    if not math.isfinite(step0_tok_lr) or step0_tok_lr > step0_tok_abort:
        breaches.append(f"step0_token_log_ratio {step0_tok_lr:.6g} > {step0_tok_abort:.6g}")

    if bool(precompute_info.get("reused_single_pass")):
        s0_kl = float(step0_info.get("max_record_mean_kl", 0.0))
        max_s0_kl = float(cb_cfg.get("step0_max_same_ref_kl", 1e-4))
        if not math.isfinite(s0_kl) or s0_kl > max_s0_kl:
            breaches.append(f"step0_same_ref_kl {s0_kl:.6g} > {max_s0_kl:.6g}")

    # TIS coverage gate (fail-closed when tis_mode == "enabled")
    if str(tis_mode).lower() == "enabled":
        beh_cov = float(precompute_info.get("behavior_logprob_coverage", 0.0))
        if beh_cov < float(min_tis_coverage):
            breaches.append(f"tis_behavior_coverage {beh_cov:.4f} < {min_tis_coverage:.4f}")

    # Engine replay drift diagnostic gate
    rep_cov = float(precompute_info.get("replay_logprob_coverage", 0.0))
    med_drift = precompute_info.get("token_median_abs_engine_drift")
    max_drift = float(cb_cfg.get("max_median_engine_drift_nats", 0.15))
    if require_replay_drift and rep_cov < float(min_replay_coverage):
        breaches.append(f"replay_drift_coverage {rep_cov:.4f} < {min_replay_coverage:.4f}")
    if med_drift is not None and float(med_drift) > max_drift:
        breaches.append(f"token_median_engine_drift {float(med_drift):.4f} > {max_drift:.4f} nats")

    # Clip fraction & KL: enforce on BOTH train mean, per-step peak, AND post-update final weights!
    train_clip = float(train_summary.get("mean_clip_frac", 0.0))
    step_max_clip = float(train_summary.get("max_step_clip_frac", 0.0))
    post_clip = float(post_update_info.get("oob_clip_frac", 0.0)) if post_update_info else 0.0
    eff_clip = max(train_clip, post_clip)
    max_clip = float(cb_cfg.get("max_clip_frac", 0.30))
    max_step_clip = float(cb_cfg.get("max_step_clip_frac", 0.45))
    if eff_clip > max_clip:
        breaches.append(f"clip_frac {eff_clip:.4f} (train={train_clip:.4f}, post={post_clip:.4f}) > {max_clip:.4f}")
    if step_max_clip > max_step_clip:
        breaches.append(f"max_step_clip_frac {step_max_clip:.4f} > {max_step_clip:.4f}")

    train_kl = float(train_summary.get("mean_kl", 0.0))
    step_max_kl = float(train_summary.get("max_step_kl", 0.0))
    post_kl = float(post_update_info.get("weighted_mean_kl", 0.0)) if post_update_info else 0.0
    eff_kl = max(train_kl, post_kl)
    max_kl = float(cb_cfg.get("max_mean_kl", 0.10))
    max_step_kl = float(cb_cfg.get("max_step_kl", 0.15))
    if eff_kl > max_kl:
        breaches.append(f"mean_kl {eff_kl:.4f} (train={train_kl:.4f}, post={post_kl:.4f}) > {max_kl:.4f}")
    if step_max_kl > max_step_kl:
        breaches.append(f"max_step_kl {step_max_kl:.4f} > {max_step_kl:.4f}")

    nan_cnt = int(train_summary.get("nan_or_inf_count", 0)) + (
        int(post_update_info.get("nonfinite_count", 0)) if post_update_info else 0
    )
    if nan_cnt > 0:
        breaches.append(f"nan_or_inf_count={nan_cnt}")

    if rollout_summary is not None:
        eff_ratio = float(
            rollout_summary.get("mixed_pass_group_ratio", rollout_summary.get("effective_group_ratio", 1.0))
        )
        min_eff = float(cb_cfg.get("min_effective_group_ratio", 0.15))
        if eff_ratio < min_eff:
            breaches.append(f"mixed_pass_or_effective_group_ratio {eff_ratio:.4f} < {min_eff:.4f}")

        if baseline_thought_tokens > 0.0 and "mean_thought_tokens" in rollout_summary:
            cur_th = float(rollout_summary["mean_thought_tokens"])
            rel_delta = (cur_th - baseline_thought_tokens) / baseline_thought_tokens
            max_drop = float(cb_cfg.get("max_thought_len_drop_frac", 0.35))
            max_surge = float(cb_cfg.get("max_thought_len_surge_frac", 0.50))
            if rel_delta < -max_drop:
                breaches.append(f"mean_thought_tokens dropped {rel_delta:.1%} (< -{max_drop:.0%})")
            elif rel_delta > max_surge:
                breaches.append(f"mean_thought_tokens surged {rel_delta:+.1%} (> +{max_surge:.0%})")

    return {
        "status": "ROLLBACK_TRIGGERED" if breaches else "PASS",
        "passed": len(breaches) == 0,
        "breaches": breaches,
        "warnings": warnings_list,
        "observed": {
            "step0_max_ratio_err": step0_err,
            "step0_max_token_log_ratio": step0_tok_lr,
            "tis_status": precompute_info.get("tis_status", "DISABLED"),
            "replay_drift_status": precompute_info.get("replay_drift_status", "NOT_SCORED"),
            "token_median_abs_engine_drift": med_drift,
            "train_mean_clip_frac": train_clip,
            "post_update_oob_clip_frac": post_clip,
            "train_mean_kl": train_kl,
            "post_update_weighted_mean_kl": post_kl,
            "nan_or_inf_count": nan_cnt,
        },
    }


def export_rl_iteration_artifacts(
    wrapped: Mapping[str, g4lora.LoRALinear],
    *,
    out_dir: Path,
    adapter_name: str,
    base_model: str,
    run_id: str,
    iter_idx: int,
    report: Mapping[str, Any],
    input_batch_sha256: str | None = None,
) -> dict[str, Any]:
    """Export FP32 master under `ckpt/` AND BF16 PEFT under `export/<adapter_name>/` so
    `train_stage1_asft.write_committed_manifest` + `verify_committed_snapshot` SHA-256 verify BOTH!"""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    step_tag = f"iter_{iter_idx:03d}"
    step_dir = out_dir / step_tag
    ckpt_dir = step_dir / "ckpt"
    export_dir = step_dir / "export"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    bf16_dir = export_dir / adapter_name
    g4lora.export_peft_bf16(wrapped, out_dir=str(bf16_dir), base_model=base_model, wise_ft_lambda=1.0)

    fp32_sd = g4lora.lora_state_dict(wrapped, dtype=torch.float32)
    fp32_path = ckpt_dir / "adapter_fp32.safetensors"
    save_file(fp32_sd, str(fp32_path), metadata={"format": "pt"})

    first_mod = next(iter(wrapped.values()))
    state_payload = {
        "stage": STAGE_RL_NAME,
        "run_id": run_id,
        "global_step": int(iter_idx),
        "iter_idx": int(iter_idx),
        "r": int(first_mod.r),
        "lora_alpha": int(round(first_mod.scaling * first_mod.r)),
        "adapter_name": adapter_name,
        "input_batch_sha256": str(input_batch_sha256) if input_batch_sha256 else None,
        "report": dict(report),
    }
    _atomic_write_bytes(str(ckpt_dir / "trainer_state.json"), json.dumps(state_payload, indent=2).encode("utf-8"))
    manifest = write_committed_manifest(str(step_dir), run_id=run_id, step_tag=step_tag)
    if input_batch_sha256:
        manifest["input_batch_sha256"] = str(input_batch_sha256)
        _atomic_write_bytes(str(step_dir / "COMMITTED.json"), (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    verified = verify_committed_snapshot(str(step_dir))
    if verified is None:
        raise RuntimeError(f"COMMITTED.json verification failed on {step_dir}")

    rel_bf16 = f"export/{adapter_name}/adapter_model.safetensors"
    if rel_bf16 not in (manifest.get("files") or {}):
        raise RuntimeError(f"COMMITTED.json missing expected BF16 entry {rel_bf16}")

    bf16_sf = bf16_dir / "adapter_model.safetensors"
    bf16_cfg = bf16_dir / "adapter_config.json"
    return {
        "step_dir": str(step_dir),
        "bf16_adapter_dir": str(bf16_dir),
        "bf16_safetensors_sha256": sha256_file(str(bf16_sf)),
        "bf16_config_sha256": sha256_file(str(bf16_cfg)),
        "fp32_safetensors_sha256": sha256_file(str(fp32_path)),
        "input_batch_sha256": str(input_batch_sha256) if input_batch_sha256 else None,
        "committed_json": str(step_dir / "COMMITTED.json"),
        "committed_file_count": len(manifest["files"]),
    }


def _validate_input_adapter_metadata(
    adapter_path: str,
    *,
    expected_r: int,
    expected_alpha: int,
    expected_base_model: str | None = None,
) -> None:
    """Validate PEFT `adapter_config.json` strictly (never silently guess missing alpha or ignore PEFT mismatch)."""
    p = Path(adapter_path)
    cfg_p = (p / "adapter_config.json") if p.is_dir() else (p.parent / "adapter_config.json")
    if not cfg_p.is_file():
        raise ValueError(f"Missing adapter_config.json for input adapter {adapter_path} (refusing silent alpha inference)")
    meta = json.loads(cfg_p.read_text(encoding="utf-8"))
    if int(meta.get("r", -1)) != int(expected_r) or int(meta.get("lora_alpha", -1)) != int(expected_alpha):
        raise ValueError(
            f"adapter_config.json mismatch at {cfg_p}: (r={meta.get('r')}, alpha={meta.get('lora_alpha')}) "
            f"!= expected (r={expected_r}, alpha={expected_alpha})"
        )
    if str(meta.get("peft_type", "LORA")).upper() != "LORA":
        raise ValueError(f"Unsupported peft_type in {cfg_p}: {meta.get('peft_type')!r}")
    if bool(meta.get("use_rslora", False)):
        raise ValueError(f"Unsupported use_rslora=True in {cfg_p}")
    if bool(meta.get("use_dora", False)):
        raise ValueError(f"Unsupported use_dora=True in {cfg_p}")
    bm = str(meta.get("base_model_name_or_path") or "").strip()
    if expected_base_model and "tiny" not in expected_base_model.lower():
        if not bm:
            raise ValueError(f"Missing base_model_name_or_path in {cfg_p}")
        if "tiny" not in bm.lower() and bm != expected_base_model:
            raise ValueError(f"base_model_name_or_path mismatch in {cfg_p}: got {bm!r} != expected {expected_base_model!r}")


def _compute_lora_weight_delta_metrics(
    init_sd: Mapping[str, torch.Tensor],
    final_sd: Mapping[str, torch.Tensor],
    *,
    scaling: float = 1.0,
) -> dict[str, float | None]:
    """Compute exact LoRA weight movement:
      - `abs_weight_delta_frob`: unscaled `||BA_1 - BA_0||_F` on FP32 masters
      - `effective_abs_weight_delta_frob`: scaled `(alpha / r) * ||BA_1 - BA_0||_F` (actual delta-W magnitude!)
      - `relative_weight_delta`: `||BA_1 - BA_0||_F / ||BA_0||_F`, or `None` when `init_sq < 1e-12` (zero-init LoRA!)
      - `lora_a_mean_cos_sim`: mean cosine similarity of `lora_A` factors
    """
    delta_sq = 0.0
    init_sq = 0.0
    a_cos_vals: list[float] = []
    for k_a in sorted(init_sd.keys()):
        if not k_a.endswith(".lora_A.weight"):
            continue
        k_b = k_a[: -len(".lora_A.weight")] + ".lora_B.weight"
        if k_b not in init_sd or k_a not in final_sd or k_b not in final_sd:
            continue
        a0, b0 = init_sd[k_a].float(), init_sd[k_b].float()
        a1, b1 = final_sd[k_a].float(), final_sd[k_b].float()
        dw0 = b0 @ a0
        dw1 = b1 @ a1
        delta_sq += float(torch.sum((dw1 - dw0) ** 2).item())
        init_sq += float(torch.sum(dw0 ** 2).item())
        na = float(a0.norm().item() * a1.norm().item())
        if na > 1e-12:
            a_cos_vals.append(float(torch.sum(a0 * a1).item()) / na)
    abs_delta = math.sqrt(delta_sq)
    eff_abs_delta = float(scaling) * abs_delta
    rel_delta: float | None = round(abs_delta / math.sqrt(init_sq), 6) if init_sq >= 1e-12 else None
    mean_a_cos = sum(a_cos_vals) / float(max(len(a_cos_vals), 1))
    return {
        "abs_weight_delta_frob": round(abs_delta, 6),
        "effective_abs_weight_delta_frob": round(eff_abs_delta, 6),
        "relative_weight_delta": rel_delta,
        "lora_a_mean_cos_sim": round(mean_a_cos, 6),
    }


def run_rl_training(args: argparse.Namespace) -> int:
    cfg = load_rl_config(args.config)
    cb_cfg = dict(cfg.get("circuit_breakers") or {})
    if args.max_engine_drift is not None:
        cb_cfg["max_median_engine_drift_nats"] = float(args.max_engine_drift)
    if args.max_clip_frac is not None:
        cb_cfg["max_clip_frac"] = float(args.max_clip_frac)
    if args.max_mean_kl is not None:
        cb_cfg["max_mean_kl"] = float(args.max_mean_kl)

    if float(args.dropout) != 0.0:
        raise ValueError(f"RL training requires dropout=0.0 for Step-0 ratio==1 identity (got {args.dropout})")
    if int(args.iter_idx) >= 2 and not str(args.init_adapter or "").strip():
        raise ValueError(
            f"FAIL-CLOSED lineage violation: iter_idx={args.iter_idx} >= 2 requires a verified parent --init-adapter "
            f"(refusing silent reset to fresh zero-init LoRA!)"
        )
    if str(args.init_mode) == "base":
        if str(args.ref_mode) != "base":
            raise ValueError(
                f"Incompatible RL config: init_mode='base' requires ref_mode='base' (got ref_mode={args.ref_mode!r})"
            )
        if int(args.iter_idx) == 1 and str(args.init_adapter or "").strip():
            raise ValueError(
                f"Incompatible RL config: init_mode='base' at iter_idx=1 requires empty --init-adapter "
                f"(got {args.init_adapter!r})"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(str(out_dir / f"rl_train_iter_{args.iter_idx}.jsonl"))

    try:
        thought_open_ids: list[int] | None = None
        if args.thought_open_ids:
            thought_open_ids = [int(x) for x in args.thought_open_ids.split(",") if x.strip()]
        elif not args.skip_tokenizer_thought_ids:
            thought_open_ids = get_thought_open_token_ids()

        input_batch_sha256 = sha256_file(str(args.batch_jsonl)) if os.path.isfile(str(args.batch_jsonl)) else None
        rl_recs, bco_recs = load_rl_batch_jsonl(
            args.batch_jsonl,
            max_seq_len=int(args.max_seq_len),
            allow_truncate=bool(args.allow_truncate),
            thought_open_ids=thought_open_ids,
            turn_close_id=int(args.turn_close_id),
            eos_id=int(args.eos_id),
            skip_bco=(float(args.bco_local_weight) <= 0.0),
            require_mixed_pass_groups=bool(getattr(args, "require_mixed_pass_groups", True)),
            expected_algo=str(args.algo),
        )
        if not rl_recs:
            empty_cb = {
                "status": "ROLLBACK_TRIGGERED",
                "passed": False,
                "breaches": ["empty_rl_batch:0_admissible_trajectories"],
                "warnings": [],
                "observed": {},
            }
            (out_dir / f"iter_{args.iter_idx}_circuit_breaker_report.json").write_text(
                json.dumps(empty_cb, indent=2) + "\n", encoding="utf-8"
            )
            logger("empty_batch_abort", **empty_cb)
            return ROLLBACK_EXIT_CODE

        rollout_summary: dict[str, Any] | None = None
        if args.rollout_summary and os.path.isfile(args.rollout_summary):
            rollout_summary = json.loads(Path(args.rollout_summary).read_text(encoding="utf-8"))
            sum_algo = str((rollout_summary or {}).get("algo") or "").strip().lower()
            if sum_algo and sum_algo != str(args.algo).strip().lower():
                raise ValueError(
                    f"rollout_summary algo={sum_algo!r} != trainer --algo={str(args.algo).strip().lower()!r}"
                )

        device = torch.device(args.device)
        random.seed(int(args.seed) + int(args.iter_idx))
        torch.manual_seed(int(args.seed) + int(args.iter_idx))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.seed) + int(args.iter_idx))

        g4lora.install_qchunk_attention()
        model, lm, w_logits, model_info = g4lora.load_packed_model(args.model_dir, device=str(device))
        wrapped = g4lora.attach_lora(
            model,
            r=int(args.r),
            alpha=int(args.lora_alpha),
            dropout=0.0,
            init_mode="orthogonal",
        )
        if not wrapped:
            raise RuntimeError("No LoRA target modules attached")

        init_sf_path: str | None = None
        if args.init_adapter:
            _validate_input_adapter_metadata(
                args.init_adapter,
                expected_r=int(args.r),
                expected_alpha=int(args.lora_alpha),
                expected_base_model=str(args.base_model_id),
            )
            init_sf_path, r_in, a_in = resolve_stage1_lora_path(args.init_adapter)
            if r_in != int(args.r) or a_in != int(args.lora_alpha):
                raise ValueError(
                    f"init_adapter (r={r_in}, alpha={a_in}) != expected (r={args.r}, alpha={args.lora_alpha})"
                )
            g4lora.load_lora_state_dict(wrapped, init_sf_path, strict=True)

        ref_adapter_resolved = args.ref_adapter or args.init_adapter
        if args.ref_mode == "init_lora" and ref_adapter_resolved:
            _validate_input_adapter_metadata(
                ref_adapter_resolved,
                expected_r=int(args.r),
                expected_alpha=int(args.lora_alpha),
                expected_base_model=str(args.base_model_id),
            )
            ref_sf_path, r_rf, a_rf = resolve_stage1_lora_path(ref_adapter_resolved)
            if r_rf != int(args.r) or a_rf != int(args.lora_alpha):
                raise ValueError(
                    f"ref_adapter (r={r_rf}, alpha={a_rf}) != expected (r={args.r}, alpha={args.lora_alpha})"
                )
        else:
            ref_sf_path = None

        init_lora_sd = g4lora.lora_state_dict(wrapped, dtype=torch.float32)

        if args.grad_checkpointing and hasattr(lm, "gradient_checkpointing_enable"):
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        t_pre0 = time.time()
        precompute_info = precompute_old_and_ref_caches(
            lm,
            w_logits,
            wrapped,
            rl_recs,
            bco_recs,
            device=device,
            ref_mode=str(args.ref_mode),
            ref_adapter_path=ref_sf_path,
            init_adapter_path=init_sf_path,
            tis_mode=str(args.tis_mode),
            softcap=float(args.softcap),
            top_k=int(args.top_k),
            ce_chunk=int(args.ce_chunk),
            tis_min=float(args.tis_min),
            tis_max=float(args.tis_max),
        )
        precompute_info["elapsed_s"] = round(time.time() - t_pre0, 2)
        logger("precompute_done", **precompute_info)

        step0_info = evaluate_rl_policy_snapshot(
            lm,
            w_logits,
            rl_recs,
            device=device,
            algo=str(args.algo),
            softcap=float(args.softcap),
            ce_chunk=int(args.ce_chunk),
            max_records=int(args.step0_max_records) if int(args.step0_max_records) > 0 else None,
            train_mode=True,
            eps_low=float(args.eps_low),
            eps_high=float(args.eps_high),
            eps_seq_low=float(args.eps_seq_low),
            eps_seq_high=float(args.eps_seq_high),
            beta_struct=float(args.beta_struct),
            beta_thought=float(args.beta_thought),
            beta_action=float(args.beta_action),
            l_norm=float(args.l_norm),
            w_min_gspo=float(args.w_min_gspo),
            tis_min=float(args.tis_min),
            tis_max=float(args.tis_max),
        )
        logger("step0_identity", **step0_info)

        pre_cb = evaluate_circuit_breakers(
            step0_info=step0_info,
            precompute_info=precompute_info,
            train_summary={"mean_clip_frac": 0.0, "mean_kl": 0.0, "nan_or_inf_count": 0},
            post_update_info=None,
            rollout_summary=rollout_summary,
            baseline_thought_tokens=float(args.baseline_thought_tokens),
            cb_cfg=cb_cfg,
            tis_mode=str(args.tis_mode),
            min_tis_coverage=float(args.min_tis_coverage),
            require_replay_drift=bool(args.require_replay_drift),
            min_replay_coverage=float(args.min_replay_coverage),
        )
        if not pre_cb["passed"] and (
            step0_info["max_abs_ratio_minus_1"] > float(cb_cfg.get("step0_max_ratio_err_abort", 1e-3))
            or step0_info["max_abs_token_log_ratio"] > float(cb_cfg.get("step0_max_token_log_ratio_abort", 1e-3))
            or args.abort_on_precheck_breach
        ):
            cb_path = out_dir / f"iter_{args.iter_idx}_circuit_breaker_report.json"
            cb_path.write_text(json.dumps(pre_cb, indent=2) + "\n", encoding="utf-8")
            logger("precheck_abort", **pre_cb)
            return ROLLBACK_EXIT_CODE

        opt = build_loraplus_optimizer(wrapped, lr_a=float(args.lr_a), lr_b=float(args.lr_b))
        bco_tracker = PerClassBcoEmaTracker(momentum=float(args.bco_ema_momentum))

        grad_accum = max(1, int(args.grad_accum))
        ppo_epochs = max(1, int(args.ppo_epochs))
        steps_per_epoch = max(1, math.ceil(len(rl_recs) / float(grad_accum)))
        total_opt_steps = ppo_epochs * steps_per_epoch

        lm.train(True)
        opt.zero_grad(set_to_none=True)

        opt_step = 0
        micro_in_accum = 0
        nan_or_inf_count = 0
        pg_losses: list[float] = []
        kl_losses: list[float] = []
        total_train_act_tokens = 0
        total_train_pg_tokens = 0
        total_train_pg_seqs = 0
        total_train_oob_clips = 0.0
        total_train_act_clips = 0.0
        total_train_w_sum = 0.0
        total_train_kl_w_sum = 0.0
        total_train_kl_weighted = 0.0
        total_train_pg_kl_weighted = 0.0
        step_act_tokens = 0
        step_pg_tokens = 0
        step_pg_seqs = 0
        step_oob_clips = 0.0
        step_w_sum = 0.0
        step_kl_w_sum = 0.0
        step_kl_weighted = 0.0
        step_records = 0
        max_step_kl = 0.0
        max_step_clip_frac = 0.0
        ratios: list[float] = []
        grad_norms: list[float] = []
        bco_pairs_total = len(bco_recs) // 2
        bco_max_passes = max(0, int(args.bco_max_passes))
        bco_pairs_consumed = 0
        t_tr0 = time.time()

        for ep in range(ppo_epochs):
            order = list(range(len(rl_recs)))
            random.Random(int(args.seed) + 1009 * int(args.iter_idx) + ep).shuffle(order)
            ep_bco_pair_idx = 0
            ep_bco_pair_limit = bco_pairs_total * bco_max_passes

            for idx_in_ep, rec_idx in enumerate(order):
                rec = rl_recs[rec_idx]
                ids_t = torch.tensor([rec.input_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([rec.labels], dtype=torch.long, device=device)
                msk_t = torch.tensor([rec.loss_mask], dtype=torch.float32, device=device)
                kl_msk_t = torch.tensor([rec.kl_mask], dtype=torch.float32, device=device)
                reg_t = torch.tensor([rec.region_ids], dtype=torch.long, device=device)

                h_out = lm(
                    input_ids=ids_t,
                    attention_mask={"full_attention": None, "sliding_attention": None},
                    use_cache=False,
                ).last_hidden_state

                loss_rl, metrics = g4lora.selective_rl_loss(
                    h_out,
                    w_logits,
                    lbl_t,
                    msk_t,
                    reg_t,
                    rec.old_logp_train,
                    rec.advantage,
                    algo=str(args.algo),
                    kl_mask=kl_msk_t,
                    tis_weights=rec.tis_weights,
                    ref_top_ids=rec.ref_top_ids,
                    ref_top_logp=rec.ref_top_logp,
                    ref_tail_logp=rec.ref_tail_logp,
                    softcap=float(args.softcap),
                    eps_low=float(args.eps_low),
                    eps_high=float(args.eps_high),
                    eps_seq_low=float(args.eps_seq_low),
                    eps_seq_high=float(args.eps_seq_high),
                    beta_struct=float(args.beta_struct),
                    beta_thought=float(args.beta_thought),
                    beta_action=float(args.beta_action),
                    l_norm=float(args.l_norm),
                    w_min_gspo=float(args.w_min_gspo),
                    tis_min=float(args.tis_min),
                    tis_max=float(args.tis_max),
                    chunk=int(args.ce_chunk),
                )
                del h_out

                if not torch.isfinite(loss_rl):
                    nan_or_inf_count += 1
                    opt.zero_grad(set_to_none=True)
                    micro_in_accum = 0
                    step_act_tokens = 0
                    step_pg_tokens = 0
                    step_pg_seqs = 0
                    step_oob_clips = 0.0
                    step_w_sum = 0.0
                    step_kl_w_sum = 0.0
                    step_kl_weighted = 0.0
                    step_records = 0
                    continue

                rem_in_ep = len(order) - idx_in_ep
                eff_accum = min(grad_accum, micro_in_accum + rem_in_ep)
                (loss_rl / float(max(eff_accum, 1))).backward()

                # Balanced paired BCO auxiliary loss capped at `bco_max_passes` per epoch (no single-polarity window!)
                if bco_pairs_total > 0 and float(args.bco_local_weight) > 0.0 and ep_bco_pair_idx < ep_bco_pair_limit:
                    p_slot = ep_bco_pair_idx % bco_pairs_total
                    ep_bco_pair_idx += 1
                    bco_pairs_consumed += 1
                    for brec in (bco_recs[p_slot * 2], bco_recs[p_slot * 2 + 1]):
                        b_ids = torch.tensor([brec.input_ids], dtype=torch.long, device=device)
                        b_lbl = torch.tensor([brec.labels], dtype=torch.long, device=device)
                        b_lw = torch.tensor([brec.loss_weights], dtype=torch.float32, device=device)
                        h_b = lm(
                            input_ids=b_ids,
                            attention_mask={"full_attention": None, "sliding_attention": None},
                            use_cache=False,
                        ).last_hidden_state
                        pol_sum, w_sum_t, _ = g4lora.selective_weighted_logprobs(
                            h_b, w_logits, b_lbl, loss_weights=b_lw, softcap=float(args.softcap), chunk=int(args.ce_chunk)
                        )
                        del h_b
                        bco_loss, bco_m = compute_bco_local_loss(
                            pol_sum,
                            float(brec.ref_logp_sum or 0.0),
                            float(w_sum_t.item()),
                            brec.bco_label,
                            mu_ema=bco_tracker.mu,
                            beta=float(args.bco_beta),
                            w_min_bco=float(args.bco_w_min),
                            lambda_bco=float(args.bco_local_weight),
                            neg_aversion=float(args.bco_neg_aversion),
                        )
                        if torch.isfinite(bco_loss):
                            delta_bco = float(bco_m["delta_bco"])
                            if brec.bco_label == 1:
                                bco_tracker.update_pos(delta_bco)
                            else:
                                bco_tracker.update_neg(delta_bco)
                            # Divide by 2 because both neg & pos of the balanced pair step together
                            (bco_loss * float(brec.sample_weight) / float(max(eff_accum * 2, 1))).backward()
                        else:
                            nan_or_inf_count += 1

                pg_losses.append(float(metrics["pg_loss"]))
                kl_losses.append(float(metrics["kl_loss"]))
                n_act = int(metrics["n_active"])
                n_pg = int(metrics.get("n_pg_active", n_act))
                w_s = float(metrics["weight_sum"])
                pg_seq = int(metrics.get("pg_seq_count", 1 if w_s > 0.0 else 0))
                kl_w_s = float(metrics.get("kl_weight_sum", w_s))
                m_fixed_kl = float(metrics.get("fixed_mask_kl", metrics["mean_kl"]))
                m_pg_kl = float(metrics.get("pg_weighted_kl", m_fixed_kl))
                total_train_act_tokens += n_act
                total_train_pg_tokens += n_pg
                total_train_pg_seqs += pg_seq
                total_train_oob_clips += float(metrics["clip_count"])
                total_train_act_clips += float(metrics["active_clip_count"])
                total_train_w_sum += w_s
                total_train_kl_w_sum += kl_w_s
                total_train_kl_weighted += m_fixed_kl * kl_w_s
                total_train_pg_kl_weighted += m_pg_kl * w_s
                step_act_tokens += n_act
                step_pg_tokens += n_pg
                step_pg_seqs += pg_seq
                step_oob_clips += float(metrics["clip_count"])
                step_w_sum += w_s
                step_kl_w_sum += kl_w_s
                step_kl_weighted += m_fixed_kl * kl_w_s
                step_records += 1
                if (str(args.algo) in ("drgrpo", "cispo") and n_pg > 0) or (str(args.algo) == "gspo" and pg_seq > 0):
                    ratios.append(float(metrics["mean_ratio"]))
                micro_in_accum += 1

                is_last_in_ep = (idx_in_ep == len(order) - 1)
                if micro_in_accum >= grad_accum or is_last_in_ep:
                    # Apply Gram regularization ONCE per optimizer step (mathematically identical, avoids grad_accum× overhead!)
                    if float(args.gram_reg) > 0.0:
                        g_loss = g4lora.lora_gram_reg_loss(wrapped, scale=float(args.gram_reg))
                        if torch.isfinite(g_loss):
                            g_loss.backward()
                        else:
                            nan_or_inf_count += 1
                    lr_mult = cosine_lr_multiplier(
                        opt_step,
                        total_opt_steps,
                        warmup_ratio=float(args.warmup_ratio),
                        min_lr_ratio=float(args.min_lr_ratio),
                    )
                    set_optimizer_lr_scale(opt, lr_mult)
                    params = [p for m in wrapped.values() for p in (m.lora_A, m.lora_B)]
                    gnorm = float(torch.nn.utils.clip_grad_norm_(params, float(args.max_grad_norm)).item())
                    s_kl = step_kl_weighted / float(max(step_kl_w_sum, 1e-8))
                    s_denom = float(max(step_pg_tokens, 1)) if str(args.algo) in ("drgrpo", "cispo") else float(max(step_pg_seqs, 1))
                    s_clip = step_oob_clips / s_denom
                    max_step_kl = max(max_step_kl, s_kl)
                    max_step_clip_frac = max(max_step_clip_frac, s_clip)
                    if not math.isfinite(gnorm):
                        nan_or_inf_count += 1
                        opt.zero_grad(set_to_none=True)
                    else:
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        grad_norms.append(gnorm)
                        opt_step += 1
                        logger(
                            "opt_step",
                            epoch=ep,
                            step=opt_step,
                            planned_steps=total_opt_steps,
                            lr_mult=round(lr_mult, 4),
                            grad_norm=round(gnorm, 5),
                            pg_loss=round(pg_losses[-1], 6),
                            mean_kl=round(s_kl, 6),
                            clip_frac=round(s_clip, 4),
                        )
                    micro_in_accum = 0
                    step_act_tokens = 0
                    step_pg_tokens = 0
                    step_pg_seqs = 0
                    step_oob_clips = 0.0
                    step_w_sum = 0.0
                    step_kl_w_sum = 0.0
                    step_kl_weighted = 0.0
                    step_records = 0

        for m in wrapped.values():
            if not (torch.isfinite(m.lora_A).all() and torch.isfinite(m.lora_B).all()):
                nan_or_inf_count += 1

        # Post-update evaluation on FINAL updated weights (audits even 1-step updates!)
        post_update_info = evaluate_rl_policy_snapshot(
            lm,
            w_logits,
            rl_recs,
            device=device,
            algo=str(args.algo),
            softcap=float(args.softcap),
            ce_chunk=int(args.ce_chunk),
            max_records=None,
            eps_low=float(args.eps_low),
            eps_high=float(args.eps_high),
            eps_seq_low=float(args.eps_seq_low),
            eps_seq_high=float(args.eps_seq_high),
            beta_struct=float(args.beta_struct),
            beta_thought=float(args.beta_thought),
            beta_action=float(args.beta_action),
            l_norm=float(args.l_norm),
            w_min_gspo=float(args.w_min_gspo),
            tis_min=float(args.tis_min),
            tis_max=float(args.tis_max),
        )
        logger("post_update_eval", **post_update_info)

        final_lora_sd = g4lora.lora_state_dict(wrapped, dtype=torch.float32)
        lora_scaling = float(args.lora_alpha) / float(args.r)
        weight_delta_metrics = _compute_lora_weight_delta_metrics(init_lora_sd, final_lora_sd, scaling=lora_scaling)
        act_mass_pos, act_mass_neg = compute_action_advantage_mass(
            [
                {
                    "advantage": r.advantage,
                    "labels": r.labels,
                    "loss_mask": r.loss_mask,
                    "region_ids": r.region_ids,
                }
                for r in rl_recs
            ]
        )

        clip_denom = float(max(total_train_pg_tokens, 1)) if str(args.algo) in ("drgrpo", "cispo") else float(max(total_train_pg_seqs, 1))
        mean_fixed_kl = round(total_train_kl_weighted / float(max(total_train_kl_w_sum, 1e-8)), 6)
        mean_pg_kl = round(total_train_pg_kl_weighted / float(max(total_train_w_sum, 1e-8)), 6)
        train_summary = {
            "algo": str(args.algo),
            "init_mode": str(args.init_mode),
            "ref_mode": str(args.ref_mode),
            "tis_mode": str(args.tis_mode),
            "iter_idx": int(args.iter_idx),
            "input_batch_sha256": input_batch_sha256,
            "ppo_epochs": int(ppo_epochs),
            "planned_opt_steps": int(total_opt_steps),
            "opt_steps": int(opt_step),
            "n_rl_records": len(rl_recs),
            "n_bco_records": len(bco_recs),
            "bco_pairs_consumed": int(bco_pairs_consumed),
            "pg_active_tokens": int(total_train_pg_tokens),
            "pg_active_seqs": int(total_train_pg_seqs),
            "action_adv_mass_pos": act_mass_pos,
            "action_adv_mass_neg": act_mass_neg,
            "mean_pg_loss": round(sum(pg_losses) / float(max(len(pg_losses), 1)), 6),
            "mean_kl_loss": round(sum(kl_losses) / float(max(len(kl_losses), 1)), 6),
            "mean_kl": mean_fixed_kl,
            "fixed_mask_kl": mean_fixed_kl,
            "pg_weighted_kl": mean_pg_kl,
            "max_step_kl": round(max_step_kl, 6),
            "mean_clip_frac": round(total_train_oob_clips / clip_denom, 6),
            "max_step_clip_frac": round(max_step_clip_frac, 6),
            "mean_active_clip_frac": round(total_train_act_clips / clip_denom, 6),
            "mean_ratio": round(sum(ratios) / float(max(len(ratios), 1)), 6) if ratios else 1.0,
            "mean_grad_norm": round(sum(grad_norms) / float(max(len(grad_norms), 1)), 6),
            "abs_weight_delta_frob": weight_delta_metrics["abs_weight_delta_frob"],
            "effective_abs_weight_delta_frob": weight_delta_metrics["effective_abs_weight_delta_frob"],
            "relative_weight_delta": weight_delta_metrics["relative_weight_delta"],
            "lora_a_mean_cos_sim": weight_delta_metrics["lora_a_mean_cos_sim"],
            "nan_or_inf_count": int(nan_or_inf_count),
            "train_elapsed_s": round(time.time() - t_tr0, 2),
        }

        cb_report = evaluate_circuit_breakers(
            step0_info=step0_info,
            precompute_info=precompute_info,
            train_summary=train_summary,
            post_update_info=post_update_info,
            rollout_summary=rollout_summary,
            baseline_thought_tokens=float(args.baseline_thought_tokens),
            cb_cfg=cb_cfg,
            tis_mode=str(args.tis_mode),
            min_tis_coverage=float(args.min_tis_coverage),
            require_replay_drift=bool(args.require_replay_drift),
            min_replay_coverage=float(args.min_replay_coverage),
        )
        cb_path = out_dir / f"iter_{args.iter_idx}_circuit_breaker_report.json"
        cb_path.write_text(json.dumps(cb_report, indent=2) + "\n", encoding="utf-8")

        export_info: dict[str, Any] | None = None
        if cb_report["passed"]:
            adapter_name = f"{args.adapter_name_prefix}_i{int(args.iter_idx):02d}"
            export_info = export_rl_iteration_artifacts(
                wrapped,
                out_dir=out_dir,
                adapter_name=adapter_name,
                base_model=str(args.base_model_id),
                run_id=str(args.run_id),
                iter_idx=int(args.iter_idx),
                input_batch_sha256=input_batch_sha256,
                report={
                    "resolved_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "model_info": model_info,
                    "precompute_info": precompute_info,
                    "step0_info": step0_info,
                    "train_summary": train_summary,
                    "post_update_info": post_update_info,
                    "circuit_breaker": cb_report,
                },
            )

        final_report = {
            "status": cb_report["status"],
            "iter_idx": int(args.iter_idx),
            "algo": str(args.algo),
            "ref_mode": str(args.ref_mode),
            "tis_mode": str(args.tis_mode),
            "input_batch_sha256": input_batch_sha256,
            "precompute_info": precompute_info,
            "step0_info": step0_info,
            "train_summary": train_summary,
            "post_update_info": post_update_info,
            "circuit_breaker": cb_report,
            "export_info": export_info,
        }
        rep_path = out_dir / f"iter_{args.iter_idx}_rl_report.json"
        rep_path.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
        logger("iter_train_done", status=cb_report["status"], export_info=export_info)
        print(json.dumps(final_report, indent=2), flush=True)
        return 0 if cb_report["passed"] else ROLLBACK_EXIT_CODE
    finally:
        logger.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Two-pass parser enforcing strict `CLI > --config > built-in defaults` precedence."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(RL_DIR / "rl_config.json"))
    pre.add_argument("--preset", choices=["phase0_smoke", "phase1_main", "phase1_iter2_tuned"], default="")
    pre_args, _ = pre.parse_known_args(argv)
    cfg = load_rl_config(pre_args.config)
    preset_cfg = (cfg.get("presets") or {}).get(pre_args.preset) or {}
    def_ppo_epochs = int(preset_cfg.get("ppo_epochs", cfg["ppo_epochs"]))
    def_grad_accum = int(preset_cfg.get("grad_accum", cfg["grad_accum"]))
    def_lr_a = float(preset_cfg.get("lr_a", cfg["lr_a"]))
    def_lr_b = float(preset_cfg.get("lr_b", cfg["lr_b"]))
    def_adapter_prefix = str(preset_cfg.get("adapter_name_prefix", cfg["adapter_name_prefix"]))
    def_run_id = str(preset_cfg.get("run_id", cfg["run_id"]))
    def_bco_weight = float(preset_cfg.get("bco_local_weight", cfg.get("bco_local_weight", 0.0)))
    def_req_replay = bool(cfg.get("require_replay_drift", cfg.get("replay_drift_diagnostic", False)))
    def_init_mode = str(preset_cfg.get("init_mode", cfg.get("init_mode", "warm_start")))
    def_ref_mode = str(preset_cfg.get("ref_mode", cfg.get("ref_mode", "init_lora")))
    def_req_mixed = bool(preset_cfg.get("require_mixed_pass_groups", cfg.get("require_mixed_pass_groups", True)))

    p = argparse.ArgumentParser(description="Semi-Online Dr.GRPO / GSPO / CISPO Trainer for Gemma 4 31B W4A16-CT LoRA")
    p.add_argument("--config", default=pre_args.config)
    p.add_argument("--preset", choices=["", "phase0_smoke", "phase1_main", "phase1_iter2_tuned"], default=pre_args.preset)
    p.add_argument("--model-dir", default="")
    p.add_argument("--base-model-id", default=str(cfg["model_id"]))
    p.add_argument("--init-mode", choices=["warm_start", "base"], default=def_init_mode)
    p.add_argument("--init-adapter", default="")
    p.add_argument("--ref-adapter", default="")
    p.add_argument("--ref-mode", choices=["init_lora", "base"], default=None)
    p.add_argument("--batch-jsonl", default="")
    p.add_argument("--rollout-summary", default="")
    p.add_argument("--out-dir", default=str(RL_DIR / "dry_out"))
    p.add_argument("--run-id", default=def_run_id)
    p.add_argument("--adapter-name-prefix", default=def_adapter_prefix)
    p.add_argument("--iter-idx", type=int, default=1)
    p.add_argument("--algo", choices=["drgrpo", "gspo", "cispo"], default=str(cfg["algo"]))
    p.add_argument("--r", type=int, default=int(cfg["r"]))
    p.add_argument("--lora-alpha", type=int, default=int(cfg["lora_alpha"]))
    p.add_argument("--dropout", type=float, default=float(cfg["dropout"]))
    p.add_argument("--max-seq-len", type=int, default=int(cfg["max_seq_len"]))
    p.add_argument("--allow-truncate", action="store_true", default=bool(cfg["allow_truncate"]))
    p.add_argument("--softcap", type=float, default=float(cfg["softcap"]))
    p.add_argument("--ce-chunk", type=int, default=int(cfg["ce_chunk"]))
    p.add_argument("--top-k", type=int, default=int(cfg["top_k"]))
    p.add_argument("--eps-low", type=float, default=float(cfg["eps_low"]))
    p.add_argument("--eps-high", type=float, default=float(cfg["eps_high"]))
    p.add_argument("--eps-seq-low", type=float, default=float(cfg["eps_seq_low"]))
    p.add_argument("--eps-seq-high", type=float, default=float(cfg["eps_seq_high"]))
    p.add_argument("--beta-struct", type=float, default=float(cfg["beta_struct"]))
    p.add_argument("--beta-thought", type=float, default=float(cfg["beta_thought"]))
    p.add_argument("--beta-action", type=float, default=float(cfg["beta_action"]))
    p.add_argument("--l-norm", type=float, default=float(cfg["l_norm"]))
    p.add_argument("--w-min-gspo", type=float, default=float(cfg["w_min_gspo"]))
    p.add_argument("--tis-mode", choices=["disabled", "enabled"], default=str(cfg.get("tis_mode", "disabled")))
    p.add_argument("--tis-min", type=float, default=float(cfg["tis_min"]))
    p.add_argument("--tis-max", type=float, default=float(cfg["tis_max"]))
    p.add_argument("--min-tis-coverage", type=float, default=float(cfg.get("min_tis_coverage", 0.80)))
    p.add_argument("--require-replay-drift", dest="require_replay_drift", action="store_true", default=def_req_replay)
    p.add_argument("--no-require-replay-drift", dest="require_replay_drift", action="store_false")
    p.add_argument("--require-mixed-pass-groups", dest="require_mixed_pass_groups", action="store_true", default=def_req_mixed)
    p.add_argument("--no-require-mixed-pass-groups", dest="require_mixed_pass_groups", action="store_false")
    p.add_argument("--min-replay-coverage", type=float, default=float(cfg.get("min_replay_coverage", 0.80)))
    p.add_argument("--bco-local-weight", type=float, default=def_bco_weight)
    p.add_argument("--bco-beta", type=float, default=float(cfg["bco_beta"]))
    p.add_argument("--bco-w-min", type=float, default=float(cfg["bco_w_min"]))
    p.add_argument("--bco-neg-aversion", type=float, default=float(cfg["bco_neg_aversion"]))
    p.add_argument("--bco-ema-momentum", type=float, default=float(cfg["bco_ema_momentum"]))
    p.add_argument("--bco-max-passes", type=int, default=int(cfg.get("bco_max_passes", 1)))
    p.add_argument("--ppo-epochs", type=int, default=def_ppo_epochs)
    p.add_argument("--grad-accum", type=int, default=def_grad_accum)
    p.add_argument("--lr-a", type=float, default=def_lr_a)
    p.add_argument("--lr-b", type=float, default=def_lr_b)
    p.add_argument("--warmup-ratio", type=float, default=float(cfg["warmup_ratio"]))
    p.add_argument("--min-lr-ratio", type=float, default=float(cfg["min_lr_ratio"]))
    p.add_argument("--gram-reg", type=float, default=float(cfg["gram_reg"]))
    p.add_argument("--max-grad-norm", type=float, default=float(cfg["max_grad_norm"]))
    p.add_argument("--step0-max-records", type=int, default=0)  # 0 == check ALL records!
    p.add_argument("--baseline-thought-tokens", type=float, default=0.0)
    p.add_argument("--max-engine-drift", type=float, default=None)
    p.add_argument("--max-clip-frac", type=float, default=None)
    p.add_argument("--max-mean-kl", type=float, default=None)
    p.add_argument("--abort-on-precheck-breach", action="store_true", default=True)
    p.add_argument("--no-abort-on-precheck-breach", dest="abort_on_precheck_breach", action="store_false")
    p.add_argument("--thought-open-ids", default="")
    p.add_argument("--skip-tokenizer-thought-ids", action="store_true")
    p.add_argument("--turn-close-id", type=int, default=106)
    p.add_argument("--eos-id", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--seed", type=int, default=int(cfg["seed"]))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.ref_mode is None:
        args.ref_mode = "base" if args.init_mode == "base" else def_ref_mode
    if args.init_mode == "base" and args.ref_mode != "base":
        p.error(f"--init-mode base is incompatible with --ref-mode {args.ref_mode} (must use --ref-mode base)")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        cfg = load_rl_config(args.config)
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "stage": STAGE_RL_NAME,
                    "config_path": str(args.config),
                    "algo": args.algo,
                    "init_mode": args.init_mode,
                    "ref_mode": args.ref_mode,
                    "tis_mode": args.tis_mode,
                    "require_mixed_pass_groups": bool(args.require_mixed_pass_groups),
                    "init_adapter_default": cfg["init_adapter_name"] if args.init_mode == "warm_start" else cfg["served_base_model"],
                    "r": args.r,
                    "lora_alpha": args.lora_alpha,
                    "dropout": args.dropout,
                    "eps_low": args.eps_low,
                    "eps_high": args.eps_high,
                    "eps_seq_low": args.eps_seq_low,
                    "eps_seq_high": args.eps_seq_high,
                    "beta_thought": args.beta_thought,
                    "beta_action": args.beta_action,
                    "l_norm": args.l_norm,
                    "lr_a": args.lr_a,
                    "lr_b": args.lr_b,
                    "ppo_epochs": args.ppo_epochs,
                    "bco_local_weight": args.bco_local_weight,
                },
                indent=2,
            )
        )
        return 0
    if not args.model_dir or not args.batch_jsonl:
        raise SystemExit("--model-dir and --batch-jsonl are required unless --dry-run is set")
    return run_rl_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
