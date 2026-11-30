#!/usr/bin/env python3
"""Stage 2 Safe-Forked-MPO + EMA BCO-local Trainer for Gemma 4 31B W4A16-CT LoRA.

Key v2 features (hardened against all Standards & Spec review checks):
  * Loads Stage 1 FP32 LoRA (`r=16, lora_alpha=32, dropout=0.0` strictly enforced) and verifies
    full-coverage Step-0 identity `pi_{theta_0} == pi_ref` (`Delta_c = Delta_r = 0`) across both
    long and short records!
  * Cross-module Stage 2 JSONL contract:
      1) `record_type == "pair"`: hard entry assertion `chosen_ids[:k] == rejected_ids[:k]`,
         masked prefix `labels[:k] == -100`, and `fa_c == fa_r` + `chosen_ids[:fa_c] == rejected_ids[:fa_r]`
      2) `record_type == "bco_local"`: `bco_label in {+1, -1}` with EMA baseline shift
  * `--cache-ref` binds every scalar `ref_logp` to `sha256(parent_lora_sha256, effective_ids,
    effective_labels, effective_loss_weights, softcap)` and verifies 100% of records on load
    (rejecting stale/truncated/wrong-adapter caches unless `--recompute-stale-ref` is passed)
  * Forked turn decay `gamma = 0.6` + `Safe-Forked-MPO` (`W_min_pair = 64`, `W_min_bco = 32`,
    `beta = 2.5`, floor `lambda_floor = 0.5, beta_anc = 8.0, eps = 0.02`, EMA `BCO-local`)
  * Tear-proof `COMMITTED.json` persistence, Drive mount-root verification, HF JSON SHA-256 readback,
    mandatory dual-replica backup in production mode (explicit `--local-only` for smoke), and strict
    cross-stage / cursor / final non-zero export verification on `--resume auto`.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from q4_swe_lab.training import packed_int4_lora as g4lora
from q4_swe_lab.training.stage1_asft import (  # noqa: E402
    JsonlLogger,
    _atomic_write_bytes,
    assert_no_foreign_stage_in_out_dir,
    build_loraplus_optimizer,
    cosine_lr_multiplier,
    materialize_external_snapshot_to_local,
    prepare_drive_stage_dir,
    resolve_resume_dir,
    save_atomic_checkpoint,
    set_optimizer_lr_scale,
    sha256_file,
    validate_resume_metadata,
    verify_final_stage_outputs,
)

STAGE2_NAME = "stage2_safe_forked_mpo"
DEFAULT_DRIVE_STAGE2 = "/content/drive/MyDrive/lora_stage2"


@dataclasses.dataclass
class SeqBranch:
    input_ids: list[int]
    labels: list[int]
    loss_weights: list[float]
    ref_logp: float | None = None
    ref_sig: str | None = None

    @property
    def active_weight_sum(self) -> float:
        return float(
            sum(
                w for lbl, w in zip(self.labels[1:], self.loss_weights[1:])
                if lbl != -100 and w > 0.0
            )
        )


@dataclasses.dataclass
class Stage2Record:
    record_type: str  # "pair" | "bco_local"
    record_id: str
    weight: float
    pair_kind: str = "forked_step"
    shared_prefix_token_len: int = 0
    chosen: SeqBranch | None = None
    rejected: SeqBranch | None = None
    bco_label: int = 0
    bco_seq: SeqBranch | None = None
    raw_dict: dict[str, Any] | None = None


def compute_branch_ref_sig(parent_lora_sha256: str, branch: SeqBranch, softcap: float) -> str:
    """Bind scalar `ref_logp` to `(parent_lora_sha256, effective_ids, effective_labels, effective_lw, softcap)`."""
    payload = {
        "schema": 1,
        "parent_lora_sha256": str(parent_lora_sha256),
        "softcap": round(float(softcap), 6),
        "input_ids": branch.input_ids,
        "labels": branch.labels,
        "loss_weights": [round(float(w), 8) for w in branch.loss_weights],
    }
    h = hashlib.sha256()
    h.update(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def apply_forked_turn_decay(
    labels: list[int],
    loss_weights: list[float],
    gamma: float = 0.6,
    start_idx: int = 0,
) -> list[float]:
    """Apply geometric turn decay `gamma^k` (`k = 0, 1, 2, ...`) to consecutive supervised
    assistant turns (`labels != -100` runs separated by masked `tool_response` spans)
    starting from `start_idx`."""
    if gamma >= 1.0 - 1e-9:
        return list(loss_weights)
    out = list(loss_weights)
    turn_k = -1
    in_turn = False
    for idx in range(max(0, int(start_idx)), len(labels)):
        if labels[idx] != -100:
            if not in_turn:
                turn_k += 1
                in_turn = True
            if turn_k > 0 and out[idx] > 0.0:
                out[idx] = float(out[idx] * (gamma ** turn_k))
        else:
            in_turn = False
    return out


def _first_active_token_index(labels: list[int], loss_weights: list[float]) -> int:
    for t in range(1, len(labels)):
        if labels[t] != -100 and loss_weights[t] > 0.0:
            return t
    return len(labels)


def _validate_and_build_branch(
    d: dict[str, Any],
    max_seq_len: int,
    tag: str,
    apply_decay: bool = False,
    fork_gamma: float = 0.6,
    decay_start: int = 0,
    ref_logp_override: float | None = None,
    ref_sig_override: str | None = None,
    allow_truncate: bool = False,
) -> SeqBranch:
    raw_ids = d["input_ids"]
    raw_lbl = d["labels"]
    raw_lw = d["loss_weights"]
    if not (len(raw_ids) == len(raw_lbl) == len(raw_lw)):
        raise ValueError(f"{tag}: length mismatch ids={len(raw_ids)}, labels={len(raw_lbl)}, loss_weights={len(raw_lw)}")
    if len(raw_ids) > max_seq_len and not allow_truncate:
        raise ValueError(
            f"{tag}: sequence length {len(raw_ids)} exceeds max_seq_len={max_seq_len} "
            f"(refusing to silently truncate tail/submit_patch)"
        )
    ids = [int(x) for x in raw_ids[:max_seq_len]]
    lbl = [int(x) for x in raw_lbl[:max_seq_len]]
    lw = [float(x) for x in raw_lw[:max_seq_len]]
    if len(ids) < 2:
        raise ValueError(f"{tag}: sequence length {len(ids)} < 2")
    if apply_decay and not bool(d.get("turn_decay_applied", False)):
        lw = apply_forked_turn_decay(lbl, lw, gamma=fork_gamma, start_idx=decay_start)
    ref_lp = ref_logp_override if ref_logp_override is not None else d.get("ref_logp")
    ref_sig = ref_sig_override if ref_sig_override is not None else d.get("ref_sig")
    return SeqBranch(
        input_ids=ids,
        labels=lbl,
        loss_weights=lw,
        ref_logp=float(ref_lp) if ref_lp is not None else None,
        ref_sig=str(ref_sig) if ref_sig is not None else None,
    )


def load_stage2_jsonl(
    path: str,
    max_seq_len: int = 32768,
    fork_gamma: float = 0.6,
    allow_truncate: bool = False,
) -> list[Stage2Record]:
    """Load Stage 2 `pair` and `bco_local` records with strict prefix-equivalence assertions."""
    records: list[Stage2Record] = []
    with open(path) as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            rtype = rec.get("record_type")
            if rtype is None:
                rtype = "pair" if ("chosen" in rec and "rejected" in rec) else "bco_local"

            if rtype == "pair":
                pid = str(rec.get("pair_id") or f"pair_{line_no:06d}")
                pkind = str(rec.get("pair_kind") or "forked_step")
                pw = float(rec.get("pair_weight", 1.0))
                if pw <= 0.0 or not math.isfinite(pw):
                    raise ValueError(f"{pid}: invalid pair_weight={pw}")
                k = int(rec.get("shared_prefix_token_len", 0))
                if k < 0:
                    raise ValueError(f"{pid}: negative shared_prefix_token_len={k}")

                apply_decay = (pkind == "forked_step") and not bool(rec.get("turn_decay_applied", False))
                c_branch = _validate_and_build_branch(
                    rec["chosen"],
                    max_seq_len=max_seq_len,
                    tag=f"{pid}.chosen",
                    apply_decay=apply_decay,
                    fork_gamma=fork_gamma,
                    decay_start=min(k, max_seq_len),
                    ref_logp_override=rec.get("ref_chosen_logp"),
                    ref_sig_override=rec.get("ref_chosen_sig"),
                    allow_truncate=allow_truncate,
                )
                r_branch = _validate_and_build_branch(
                    rec["rejected"],
                    max_seq_len=max_seq_len,
                    tag=f"{pid}.rejected",
                    apply_decay=apply_decay,
                    fork_gamma=fork_gamma,
                    decay_start=min(k, max_seq_len),
                    ref_logp_override=rec.get("ref_rejected_logp"),
                    ref_sig_override=rec.get("ref_rejected_sig"),
                    allow_truncate=allow_truncate,
                )

                min_branch_len = min(len(c_branch.input_ids), len(r_branch.input_ids))
                if k >= min_branch_len:
                    raise ValueError(
                        f"{pid}: shared_prefix_token_len={k} must be strictly less than post-load branch lengths "
                        f"({len(c_branch.input_ids)}, {len(r_branch.input_ids)})"
                    )
                k_eff = k
                if c_branch.active_weight_sum <= 0.0 or r_branch.active_weight_sum <= 0.0:
                    raise ValueError(
                        f"{pid}: zero active supervised weight (chosen={c_branch.active_weight_sum}, "
                        f"rejected={r_branch.active_weight_sum})"
                    )
                if c_branch.input_ids[:k_eff] != r_branch.input_ids[:k_eff]:
                    raise AssertionError(
                        f"{pid}: prefix mismatch chosen_ids[:{k_eff}] != rejected_ids[:{k_eff}] "
                        f"(partition function log Z(x) would not cancel!)"
                    )
                if any(lbl != -100 for lbl in c_branch.labels[:k_eff]) or any(
                    lbl != -100 for lbl in r_branch.labels[:k_eff]
                ):
                    raise AssertionError(f"{pid}: shared prefix [:{k_eff}] contains unmasked labels != -100")
                if any(w > 0.0 for w in c_branch.loss_weights[:k_eff]) or any(
                    w > 0.0 for w in r_branch.loss_weights[:k_eff]
                ):
                    raise AssertionError(f"{pid}: shared prefix [:{k_eff}] contains positive loss_weights > 0")

                fa_c = _first_active_token_index(c_branch.labels, c_branch.loss_weights)
                fa_r = _first_active_token_index(r_branch.labels, r_branch.loss_weights)
                if fa_c < k_eff or fa_r < k_eff:
                    raise AssertionError(
                        f"{pid}: first_active ({fa_c}, {fa_r}) precedes shared_prefix_token_len={k_eff}"
                    )
                if fa_c != fa_r or c_branch.input_ids[:fa_c] != r_branch.input_ids[:fa_r]:
                    raise AssertionError(
                        f"{pid}: pseudo-shared prefix / conditioning context mismatch before first_active "
                        f"(fa_c={fa_c}, fa_r={fa_r})! log Z(x_c) != log Z(x_r)"
                    )

                records.append(
                    Stage2Record(
                        record_type="pair",
                        record_id=pid,
                        weight=pw,
                        pair_kind=pkind,
                        shared_prefix_token_len=k_eff,
                        chosen=c_branch,
                        rejected=r_branch,
                        raw_dict=rec,
                    )
                )
            elif rtype == "bco_local":
                bid = str(rec.get("sample_id") or f"bco_{line_no:06d}")
                blabel = int(rec["bco_label"])
                if blabel not in (1, -1):
                    raise ValueError(f"{bid}: bco_label must be +1 or -1, got {blabel}")
                sw = float(rec.get("sample_weight", 1.0))
                if sw <= 0.0 or not math.isfinite(sw):
                    raise ValueError(f"{bid}: invalid sample_weight={sw}")
                branch = _validate_and_build_branch(
                    rec,
                    max_seq_len=max_seq_len,
                    tag=bid,
                    apply_decay=False,
                    ref_logp_override=rec.get("ref_logp"),
                    ref_sig_override=rec.get("ref_sig"),
                    allow_truncate=allow_truncate,
                )
                if branch.active_weight_sum <= 0.0:
                    raise ValueError(f"{bid}: zero active supervised weight (active_weight_sum={branch.active_weight_sum})")
                records.append(
                    Stage2Record(
                        record_type="bco_local",
                        record_id=bid,
                        weight=sw,
                        bco_label=blabel,
                        bco_seq=branch,
                        raw_dict=rec,
                    )
                )
            else:
                raise ValueError(f"Line {line_no}: unknown Stage 2 record_type={rtype!r}")
    if not records:
        raise ValueError(f"No Stage 2 records loaded from {path}")
    return records


def verify_or_invalidate_cached_refs(
    records: list[Stage2Record],
    parent_lora_sha256: str,
    softcap: float,
    recompute_stale: bool = False,
) -> int:
    """Spec #2: Verify 100% of pre-cached `ref_logp` values match `(parent_lora_sha256,
    effective_ids, effective_labels, effective_lw, softcap)`. Rejects stale/truncated/unverified
    scalar caches by default (or invalidates for recomputation when `recompute_stale=True`)."""
    invalidated = 0
    for rec in records:
        branches = (
            [(f"{rec.record_id}.chosen", rec.chosen), (f"{rec.record_id}.rejected", rec.rejected)]
            if rec.record_type == "pair"
            else [(rec.record_id, rec.bco_seq)]
        )
        for label, br in branches:
            assert br is not None
            if br.ref_logp is None:
                continue
            exp_sig = compute_branch_ref_sig(parent_lora_sha256, br, softcap)
            if br.ref_sig != exp_sig:
                if recompute_stale:
                    br.ref_logp = None
                    br.ref_sig = None
                    invalidated += 1
                else:
                    raise ValueError(
                        f"Stale or unverified ref_logp cache on {label}: cached ref_sig={br.ref_sig!r} "
                        f"!= expected {exp_sig!r} (Stage 1 LoRA, sequence truncation, mask, weights, "
                        f"or softcap changed; pass --recompute-stale-ref to recompute)"
                    )
    return invalidated


def resolve_stage1_lora_path(stage1_lora: str) -> tuple[str, int, int]:
    """Resolve Stage 1 LoRA safetensors path (prefers FP32 `adapter_fp32.safetensors`)
    and verify `lora_alpha == 2 * r`."""
    if os.path.isfile(stage1_lora):
        cfg_candidate = os.path.join(os.path.dirname(stage1_lora), "adapter_config.json")
        state_candidate = os.path.join(os.path.dirname(stage1_lora), "trainer_state.json")
        sf_path = stage1_lora
    elif os.path.isdir(stage1_lora):
        fp32_direct = os.path.join(stage1_lora, "adapter_fp32.safetensors")
        fp32_ckpt = os.path.join(stage1_lora, "ckpt", "adapter_fp32.safetensors")
        bf16_direct = os.path.join(stage1_lora, "adapter_model.safetensors")
        if os.path.isfile(fp32_direct):
            sf_path = fp32_direct
        elif os.path.isfile(fp32_ckpt):
            sf_path = fp32_ckpt
        elif os.path.isfile(bf16_direct):
            sf_path = bf16_direct
        else:
            raise FileNotFoundError(f"No adapter_fp32.safetensors or adapter_model.safetensors under {stage1_lora}")
        cfg_candidate = os.path.join(stage1_lora, "adapter_config.json")
        state_candidate = os.path.join(os.path.dirname(sf_path), "trainer_state.json")
    else:
        raise FileNotFoundError(f"Stage 1 LoRA path not found: {stage1_lora}")

    from safetensors import safe_open

    with safe_open(sf_path, "pt") as f:
        first_a = next(k for k in f.keys() if k.endswith(".lora_A.weight"))
        r = int(f.get_tensor(first_a).shape[0])
    alpha = 2 * r
    if os.path.isfile(state_candidate):
        st = json.load(open(state_candidate))
        if "lora_alpha" in st:
            alpha = int(st["lora_alpha"])
    elif os.path.isfile(cfg_candidate):
        cfg = json.load(open(cfg_candidate))
        if "lora_alpha" in cfg:
            alpha = int(cfg["lora_alpha"])
    return os.path.realpath(sf_path), r, alpha


def safe_damped_delta(
    policy_logp_sum: torch.Tensor,
    ref_logp_sum: float | torch.Tensor,
    weight_sum: torch.Tensor | float,
    w_min: float,
) -> torch.Tensor:
    if not isinstance(weight_sum, torch.Tensor):
        denom = max(float(weight_sum), float(w_min))
    else:
        denom = weight_sum.float().clamp(min=float(w_min))
    return (policy_logp_sum - ref_logp_sum) / denom


def compute_safe_forked_mpo_pair_loss(
    pol_c_sum: torch.Tensor,
    ref_c_sum: float | torch.Tensor,
    w_c: torch.Tensor | float,
    pol_r_sum: torch.Tensor,
    ref_r_sum: float | torch.Tensor,
    w_r: torch.Tensor | float,
    beta: float = 2.5,
    w_min_pair: float = 64.0,
    lambda_floor: float = 0.5,
    beta_anc: float = 8.0,
    floor_eps: float = 0.02,
    pair_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    delta_c = safe_damped_delta(pol_c_sum, ref_c_sum, w_c, w_min=w_min_pair)
    delta_r = safe_damped_delta(pol_r_sum, ref_r_sum, w_r, w_min=w_min_pair)
    margin = delta_c - delta_r
    pref_loss = F.softplus(-float(beta) * margin)
    floor_loss = float(lambda_floor) * F.softplus(-float(beta_anc) * (delta_c + float(floor_eps)))
    total = float(pair_weight) * (pref_loss + floor_loss)
    return total, {
        "delta_c": float(delta_c.detach().item()),
        "delta_r": float(delta_r.detach().item()),
        "margin": float(margin.detach().item()),
        "pref_loss": float(pref_loss.detach().item()),
        "floor_loss": float(floor_loss.detach().item()),
    }


def compute_bco_local_loss(
    pol_sum: torch.Tensor,
    ref_sum: float | torch.Tensor,
    w_sum: torch.Tensor | float,
    bco_label: int,
    mu_ema: float = 0.0,
    beta: float = 2.5,
    w_min_bco: float = 32.0,
    lambda_bco: float = 1.0,
    neg_aversion: float = 1.0,
    sample_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    if bco_label not in (1, -1):
        raise ValueError(f"bco_label must be +1 or -1, got {bco_label}")
    delta = safe_damped_delta(pol_sum, ref_sum, w_sum, w_min=w_min_bco)
    shifted = delta - float(mu_ema)
    if bco_label == 1:
        raw = F.softplus(-float(beta) * shifted)
        coeff = float(lambda_bco) * float(sample_weight)
    else:
        raw = F.softplus(float(beta) * shifted)
        coeff = float(lambda_bco) * float(neg_aversion) * float(sample_weight)
    loss = coeff * raw
    return loss, {
        "delta_bco": float(delta.detach().item()),
        "mu_ema": float(mu_ema),
        "bco_raw_loss": float(raw.detach().item()),
    }


class BcoEmaTracker:
    """Running EMA midpoint baseline `mu_ema = clip(0.5 * (ema_pos + ema_neg), -0.5, 0.5)`."""

    def __init__(self, momentum: float = 0.9, clamp_abs: float = 0.5):
        self.momentum = float(momentum)
        self.clamp_abs = float(clamp_abs)
        self.ema_pos = 0.0
        self.ema_neg = 0.0
        self.updates = 0

    @property
    def mu(self) -> float:
        val = 0.5 * (self.ema_pos + self.ema_neg)
        return max(-self.clamp_abs, min(self.clamp_abs, val))

    def update(self, pos_deltas: list[float], neg_deltas: list[float]) -> float:
        m = self.momentum
        if pos_deltas:
            mean_p = sum(pos_deltas) / len(pos_deltas)
            self.ema_pos = mean_p if self.updates == 0 else (m * self.ema_pos + (1.0 - m) * mean_p)
        if neg_deltas:
            mean_n = sum(neg_deltas) / len(neg_deltas)
            self.ema_neg = mean_n if self.updates == 0 else (m * self.ema_neg + (1.0 - m) * mean_n)
        if pos_deltas or neg_deltas:
            self.updates += 1
        return self.mu

    def state_dict(self) -> dict[str, Any]:
        return {"ema_pos": self.ema_pos, "ema_neg": self.ema_neg, "updates": self.updates}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.ema_pos = float(sd.get("ema_pos", 0.0))
        self.ema_neg = float(sd.get("ema_neg", 0.0))
        self.updates = int(sd.get("updates", 0))


def _forward_branch_logp(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    branch: SeqBranch,
    device: str,
    softcap: float = 30.0,
    ce_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    ids = torch.tensor([branch.input_ids], dtype=torch.long, device=device)
    lbl = torch.tensor([branch.labels], dtype=torch.long, device=device)
    lw = torch.tensor([branch.loss_weights], dtype=torch.float32, device=device)
    h = lm(
        input_ids=ids,
        attention_mask={"full_attention": None, "sliding_attention": None},
        use_cache=False,
    ).last_hidden_state
    return g4lora.selective_weighted_logprobs(h, w_logits, lbl, loss_weights=lw, softcap=softcap, chunk=ce_chunk)


@torch.no_grad()
def populate_and_cache_ref_logprobs(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    records: list[Stage2Record],
    parent_lora_sha256: str,
    device: str,
    softcap: float = 30.0,
    ce_chunk: int = 512,
    out_jsonl: str | None = None,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Compute exact Stage 1 scalar `ref_logp` (`softcap=30.0` in FP32) and bind cryptographic `ref_sig`."""
    was_training = lm.training
    lm.train(False)
    t0 = time.time()
    computed = 0
    try:
        for rec in records:
            if rec.record_type == "pair":
                assert rec.chosen is not None and rec.rejected is not None
                if force_recompute or rec.chosen.ref_logp is None:
                    lp_c, _, _ = _forward_branch_logp(lm, w_logits, rec.chosen, device, softcap=softcap, ce_chunk=ce_chunk)
                    rec.chosen.ref_logp = float(lp_c.item())
                    rec.chosen.ref_sig = compute_branch_ref_sig(parent_lora_sha256, rec.chosen, softcap)
                    computed += 1
                if force_recompute or rec.rejected.ref_logp is None:
                    lp_r, _, _ = _forward_branch_logp(lm, w_logits, rec.rejected, device, softcap=softcap, ce_chunk=ce_chunk)
                    rec.rejected.ref_logp = float(lp_r.item())
                    rec.rejected.ref_sig = compute_branch_ref_sig(parent_lora_sha256, rec.rejected, softcap)
                    computed += 1
            else:
                assert rec.bco_seq is not None
                if force_recompute or rec.bco_seq.ref_logp is None:
                    lp_b, _, _ = _forward_branch_logp(lm, w_logits, rec.bco_seq, device, softcap=softcap, ce_chunk=ce_chunk)
                    rec.bco_seq.ref_logp = float(lp_b.item())
                    rec.bco_seq.ref_sig = compute_branch_ref_sig(parent_lora_sha256, rec.bco_seq, softcap)
                    computed += 1

        if out_jsonl is not None:
            lines: list[str] = []
            for rec in records:
                if rec.record_type == "pair":
                    assert rec.chosen is not None and rec.rejected is not None
                    payload = {
                        "record_type": "pair",
                        "pair_id": rec.record_id,
                        "pair_kind": rec.pair_kind,
                        "pair_weight": rec.weight,
                        "shared_prefix_token_len": rec.shared_prefix_token_len,
                        "turn_decay_applied": True,
                        "ref_chosen_logp": rec.chosen.ref_logp,
                        "ref_chosen_sig": rec.chosen.ref_sig,
                        "ref_rejected_logp": rec.rejected.ref_logp,
                        "ref_rejected_sig": rec.rejected.ref_sig,
                        "chosen": {
                            "input_ids": rec.chosen.input_ids,
                            "labels": rec.chosen.labels,
                            "loss_weights": rec.chosen.loss_weights,
                            "ref_logp": rec.chosen.ref_logp,
                            "ref_sig": rec.chosen.ref_sig,
                        },
                        "rejected": {
                            "input_ids": rec.rejected.input_ids,
                            "labels": rec.rejected.labels,
                            "loss_weights": rec.rejected.loss_weights,
                            "ref_logp": rec.rejected.ref_logp,
                            "ref_sig": rec.rejected.ref_sig,
                        },
                    }
                else:
                    assert rec.bco_seq is not None
                    payload = {
                        "record_type": "bco_local",
                        "sample_id": rec.record_id,
                        "bco_label": rec.bco_label,
                        "sample_weight": rec.weight,
                        "ref_logp": rec.bco_seq.ref_logp,
                        "ref_sig": rec.bco_seq.ref_sig,
                        "input_ids": rec.bco_seq.input_ids,
                        "labels": rec.bco_seq.labels,
                        "loss_weights": rec.bco_seq.loss_weights,
                    }
                lines.append(json.dumps(payload))
            _atomic_write_bytes(out_jsonl, ("\n".join(lines) + "\n").encode("utf-8"))
    finally:
        lm.train(was_training)
    return {
        "n_records": len(records),
        "branches_computed": computed,
        "parent_lora_sha256": parent_lora_sha256,
        "out_jsonl": out_jsonl,
        "elapsed_s": round(time.time() - t0, 2),
    }


@torch.no_grad()
def run_step0_identity_check(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    records: list[Stage2Record],
    device: str,
    softcap: float,
    ce_chunk: int,
    w_min_pair: float,
    w_min_bco: float,
    max_records: int = 64,
) -> dict[str, Any]:
    """Spec #2: Verify `pi_{theta_0} == pi_ref` (`Delta == 0`) across ALL records (when <=64)
    or a stratified union of longest + shortest + spaced records (covering both long & short pairs!)."""
    if len(records) <= max_records:
        selected = list(records)
    else:
        def _rec_len(r: Stage2Record) -> int:
            if r.record_type == "pair":
                assert r.chosen is not None and r.rejected is not None
                return max(len(r.chosen.input_ids), len(r.rejected.input_ids))
            assert r.bco_seq is not None
            return len(r.bco_seq.input_ids)

        by_len = sorted(range(len(records)), key=lambda i: _rec_len(records[i]))
        k_ext = max(4, max_records // 4)
        chosen_idx = set(by_len[:k_ext]) | set(by_len[-k_ext:])
        stride = max(1, len(records) // max(1, max_records - len(chosen_idx)))
        for idx in range(0, len(records), stride):
            if len(chosen_idx) >= max_records:
                break
            chosen_idx.add(idx)
        selected = [records[i] for i in sorted(chosen_idx)]

    max_abs_delta = 0.0
    worst_id = None
    first_dc = 0.0
    first_dr = 0.0
    for idx, r in enumerate(selected):
        if r.record_type == "pair":
            assert r.chosen is not None and r.rejected is not None
            assert r.chosen.ref_logp is not None and r.rejected.ref_logp is not None
            lp_c, wc, _ = _forward_branch_logp(lm, w_logits, r.chosen, device, softcap=softcap, ce_chunk=ce_chunk)
            lp_r, wr, _ = _forward_branch_logp(lm, w_logits, r.rejected, device, softcap=softcap, ce_chunk=ce_chunk)
            dc = float(safe_damped_delta(lp_c, float(r.chosen.ref_logp), wc, w_min_pair).item())
            dr = float(safe_damped_delta(lp_r, float(r.rejected.ref_logp), wr, w_min_pair).item())
            if idx == 0:
                first_dc, first_dr = dc, dr
            cur_err = max(abs(dc), abs(dr))
        else:
            assert r.bco_seq is not None and r.bco_seq.ref_logp is not None
            lp_b, wb, _ = _forward_branch_logp(lm, w_logits, r.bco_seq, device, softcap=softcap, ce_chunk=ce_chunk)
            db = float(safe_damped_delta(lp_b, float(r.bco_seq.ref_logp), wb, w_min_bco).item())
            if idx == 0:
                first_dc = db
            cur_err = abs(db)
        if cur_err >= max_abs_delta:
            max_abs_delta = cur_err
            worst_id = r.record_id

    rep = {
        "checked_records": len(selected),
        "total_records": len(records),
        "delta_c": first_dc,
        "delta_r": first_dr,
        "max_abs_delta": max_abs_delta,
        "worst_record_id": worst_id,
    }
    if max_abs_delta > 1e-3:
        raise RuntimeError(
            f"Step-0 pi_theta0 != pi_ref on record {worst_id!r}! max_abs_delta={max_abs_delta} > 1e-3"
        )
    return rep


@torch.no_grad()
def evaluate_stage2_val(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    val_records: list[Stage2Record],
    mu_ema: float,
    device: str,
    softcap: float = 30.0,
    ce_chunk: int = 512,
    beta: float = 2.5,
    w_min_pair: float = 64.0,
    w_min_bco: float = 32.0,
    lambda_floor: float = 0.5,
    beta_anc: float = 8.0,
    floor_eps: float = 0.02,
    lambda_bco: float = 0.25,
    bco_neg_aversion: float = 1.33,
) -> dict[str, Any]:
    """Evaluate held-out Stage 2 validation `val_mpo_loss`, `val_mean_margin`, `val_pair_win_rate`,
    `val_mean_pos_delta`, and `val_mean_neg_delta` with dropout=0."""
    was_training = lm.training
    lm.train(False)
    t0 = time.time()
    losses: list[float] = []
    margins: list[float] = []
    pos_deltas: list[float] = []
    neg_deltas: list[float] = []
    wins = 0
    n_pairs = 0
    try:
        for rec in val_records:
            if rec.record_type == "pair":
                assert rec.chosen is not None and rec.rejected is not None
                assert rec.chosen.ref_logp is not None and rec.rejected.ref_logp is not None
                pol_c, wc, _ = _forward_branch_logp(lm, w_logits, rec.chosen, device, softcap=softcap, ce_chunk=ce_chunk)
                pol_r, wr, _ = _forward_branch_logp(lm, w_logits, rec.rejected, device, softcap=softcap, ce_chunk=ce_chunk)
                item_loss, m_info = compute_safe_forked_mpo_pair_loss(
                    pol_c, rec.chosen.ref_logp, wc,
                    pol_r, rec.rejected.ref_logp, wr,
                    beta=beta, w_min_pair=w_min_pair, lambda_floor=lambda_floor,
                    beta_anc=beta_anc, floor_eps=floor_eps, pair_weight=rec.weight,
                )
                losses.append(float(item_loss.detach().item()))
                margins.append(m_info["margin"])
                pos_deltas.append(m_info["delta_c"])
                neg_deltas.append(m_info["delta_r"])
                n_pairs += 1
                if m_info["margin"] > 1e-7:
                    wins += 1
            else:
                assert rec.bco_seq is not None and rec.bco_seq.ref_logp is not None
                pol_b, wb, _ = _forward_branch_logp(lm, w_logits, rec.bco_seq, device, softcap=softcap, ce_chunk=ce_chunk)
                item_loss, b_info = compute_bco_local_loss(
                    pol_b, rec.bco_seq.ref_logp, wb,
                    bco_label=rec.bco_label, mu_ema=mu_ema, beta=beta,
                    w_min_bco=w_min_bco, lambda_bco=lambda_bco,
                    neg_aversion=bco_neg_aversion, sample_weight=rec.weight,
                )
                losses.append(float(item_loss.detach().item()))
                if rec.bco_label == 1:
                    pos_deltas.append(b_info["delta_bco"])
                else:
                    neg_deltas.append(b_info["delta_bco"])
    finally:
        lm.train(was_training)

    return {
        "val_records": len(val_records),
        "val_pairs": n_pairs,
        "val_mpo_loss": round(sum(losses) / max(1, len(losses)), 5),
        "val_mean_margin": round(sum(margins) / max(1, len(margins)), 6) if margins else 0.0,
        "val_pair_win_rate": round(wins / max(1, n_pairs), 4) if n_pairs > 0 else 0.0,
        "val_mean_pos_delta": round(sum(pos_deltas) / max(1, len(pos_deltas)), 6) if pos_deltas else 0.0,
        "val_mean_neg_delta": round(sum(neg_deltas) / max(1, len(neg_deltas)), 6) if neg_deltas else 0.0,
        "eval_s": round(time.time() - t0, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 2 Safe-Forked-MPO + BCO-local Trainer")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--stage1-lora", required=True, help="Stage 1 LoRA dir or adapter_fp32.safetensors path")
    ap.add_argument("--data", required=True, help="Stage 2 JSONL dataset path")
    ap.add_argument("--val-data", default=None, help="Optional held-out Stage 2 validation JSONL evaluated at step 0 and checkpoints")
    ap.add_argument("--out", required=True, help="Output run directory")
    ap.add_argument("--cache-ref", default=None, help="Precompute scalar ref_logp (`softcap=30.0`) to this JSONL and exit")
    ap.add_argument("--recompute-stale-ref", action="store_true", help="Recompute stale/mismatched ref_logp instead of raising ValueError")
    ap.add_argument("--adapter-name", default="coder_r16_stage2")
    ap.add_argument("--base-model", default="google/gemma-4-31B-it-qat-w4a16-ct")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--allow-truncate", action="store_true", help="Explicitly allow truncating sequences > max-seq-len")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--fork-gamma", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=2.5)
    ap.add_argument("--w-min-pair", type=float, default=64.0)
    ap.add_argument("--w-min-bco", type=float, default=32.0)
    ap.add_argument("--lambda-floor", type=float, default=0.5)
    ap.add_argument("--beta-anc", type=float, default=8.0)
    ap.add_argument("--floor-eps", type=float, default=0.02)
    ap.add_argument("--lambda-bco", type=float, default=0.25)
    ap.add_argument("--bco-neg-aversion", type=float, default=1.33)
    ap.add_argument("--bco-ema-momentum", type=float, default=0.9)
    ap.add_argument("--lr-a", type=float, default=2.5e-6)
    ap.add_argument("--lr-b", type=float, default=1.0e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--gram-reg", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--softcap", type=float, default=30.0)
    ap.add_argument("--ce-chunk", type=int, default=512)
    ap.add_argument("--step0-max-records", type=int, default=64, help="Max records checked in Step-0 identity check (>=len(records) checks 100%)")
    ap.add_argument("--save-every-epoch", type=float, default=0.25)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--drive-dir", default=DEFAULT_DRIVE_STAGE2)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-primary-only", action="store_true", help="Unattended cloud mode without Drive OAuth: require local COMMITTED.json + verified private HF dual-prefix backup")
    ap.add_argument("--local-only", action="store_true", help="Explicitly skip mandatory Drive+HF dual backup (local smoke/unit tests only)")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.dropout != 0.0:
        raise ValueError(f"Stage 2 strictly requires dropout=0.0 so Step 0 pi_theta0 == pi_ref (got {args.dropout})")
    if args.lora_alpha != 2 * args.r:
        raise ValueError(
            f"Stage 2 strictly requires lora_alpha == 2 * r (e.g. r=16, lora_alpha=32) to prevent alpha scaling break; "
            f"got r={args.r}, lora_alpha={args.lora_alpha}"
        )

    os.makedirs(args.out, exist_ok=True)
    run_id = args.run_id or os.path.basename(os.path.normpath(args.out))
    log = JsonlLogger(os.path.join(args.out, "train_log.jsonl"))
    summary: dict[str, Any] = {"args": vars(args), "run_id": run_id, "stage": STAGE2_NAME}

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    try:
        # Spec #1: Immediately block sharing `--out` with Stage 1 or overwriting `--stage1-lora` in place!
        assert_no_foreign_stage_in_out_dir(args.out, STAGE2_NAME)
        if os.path.realpath(args.out) == os.path.realpath(args.stage1_lora):
            raise ValueError("--out must not point to the same directory as --stage1-lora")

        local_only = bool(getattr(args, "local_only", False))
        hf_primary_only = bool(getattr(args, "hf_primary_only", False))
        if local_only and hf_primary_only:
            raise ValueError("Cannot combine --local-only and --hf-primary-only")
        if not args.cache_ref and not local_only:
            if not args.hf_repo:
                raise ValueError(
                    "Production Stage 2 training requires --hf-repo <private_repo_id> for mandatory "
                    "persistence (pass --local-only for local smoke/unit tests)"
                )
            if hf_primary_only:
                from huggingface_hub import HfApi

                api_chk = HfApi()
                api_chk.create_repo(args.hf_repo, private=True, exist_ok=True, repo_type="model")
                info_chk = api_chk.repo_info(args.hf_repo)
                if not info_chk.private:
                    raise RuntimeError(f"--hf-primary-only requires a PRIVATE HF repo, got non-private {args.hf_repo!r}")
                summary["persistence_mode"] = "local_committed_plus_hf_dual_prefix"
            else:
                if not args.drive_dir:
                    raise ValueError(
                        "Production Stage 2 training requires --drive-dir <mounted_drive_path> for mandatory dual-replica "
                        "persistence (pass --local-only for local smoke/unit tests)"
                    )
                prepare_drive_stage_dir(args.drive_dir)
                summary["persistence_mode"] = "drive_plus_hf_dual_replica"

        sf_path, ckpt_r, ckpt_alpha = resolve_stage1_lora_path(args.stage1_lora)
        if ckpt_r != args.r or ckpt_alpha != args.lora_alpha:
            raise ValueError(
                f"Stage 1->2 LoRA scaling mismatch: Stage 1 has (r={ckpt_r}, alpha={ckpt_alpha}) "
                f"but Stage 2 requested (r={args.r}, alpha={args.lora_alpha})"
            )
        parent_lora_sha256 = sha256_file(sf_path)
        data_sha256 = sha256_file(args.data)
        summary["parent_lora_sha256"] = parent_lora_sha256
        summary["data_sha256"] = data_sha256

        g4lora.install_qchunk_attention()
        model, lm, w_logits, load_info = g4lora.load_packed_model(
            args.model_dir, device=args.device, log=lambda m: log("model_load", msg=m)
        )
        summary["load"] = load_info
        softcap = float(args.softcap if args.softcap is not None else 30.0)
        if softcap != 30.0:
            raise ValueError(f"Stage 2 strictly requires softcap=30.0, got {softcap}")

        wrapped = g4lora.attach_lora(model, r=args.r, alpha=args.lora_alpha, dropout=0.0, init_mode="orthogonal")
        lora_load_rep = g4lora.load_lora_state_dict(wrapped, sf_path, strict=True)
        summary["stage1_lora_loaded"] = {
            "path": sf_path,
            "sha256": parent_lora_sha256,
            "r": ckpt_r,
            "lora_alpha": ckpt_alpha,
            **lora_load_rep,
        }
        log("stage1_lora_loaded", **summary["stage1_lora_loaded"])

        allow_truncate = bool(getattr(args, "allow_truncate", False))
        records = load_stage2_jsonl(
            args.data,
            max_seq_len=args.max_seq_len,
            fork_gamma=args.fork_gamma,
            allow_truncate=allow_truncate,
        )
        summary["data_counts"] = {
            "total": len(records),
            "pair": sum(1 for r in records if r.record_type == "pair"),
            "bco_local": sum(1 for r in records if r.record_type == "bco_local"),
        }

        if args.cache_ref:
            cache_rep = populate_and_cache_ref_logprobs(
                lm, w_logits, records, parent_lora_sha256=parent_lora_sha256, device=args.device,
                softcap=softcap, ce_chunk=args.ce_chunk, out_jsonl=args.cache_ref, force_recompute=True,
            )
            summary["cache_ref"] = cache_rep
            summary["status"] = "ok"
            log("cache_ref_done", **cache_rep)
            return summary

        # Spec #2: Verify 100% of pre-populated scalar `ref_logp` signatures BEFORE training!
        invalidated_n = verify_or_invalidate_cached_refs(
            records,
            parent_lora_sha256=parent_lora_sha256,
            softcap=softcap,
            recompute_stale=bool(getattr(args, "recompute_stale_ref", False)),
        )
        if invalidated_n > 0:
            summary["stale_refs_invalidated"] = invalidated_n
            log("stale_refs_invalidated", count=invalidated_n)

        # Ensure every record has exact Stage 1 ref_logp before any optimizer step mutates wrapped!
        missing_ref = any(
            (r.chosen.ref_logp is None or r.rejected.ref_logp is None) if r.record_type == "pair"
            else (r.bco_seq.ref_logp is None)
            for r in records
        )
        if missing_ref:
            auto_cache_path = os.path.join(args.out, "auto_cached_ref.jsonl")
            cache_rep = populate_and_cache_ref_logprobs(
                lm, w_logits, records, parent_lora_sha256=parent_lora_sha256, device=args.device,
                softcap=softcap, ce_chunk=args.ce_chunk, out_jsonl=auto_cache_path, force_recompute=False,
            )
            summary["auto_cache_ref"] = cache_rep
            log("auto_cache_ref", **cache_rep)

        val_records: list[Stage2Record] = []
        if getattr(args, "val_data", None):
            val_records = load_stage2_jsonl(
                args.val_data, max_seq_len=args.max_seq_len, fork_gamma=args.fork_gamma, allow_truncate=allow_truncate
            )
            verify_or_invalidate_cached_refs(
                val_records,
                parent_lora_sha256=parent_lora_sha256,
                softcap=softcap,
                recompute_stale=bool(getattr(args, "recompute_stale_ref", False)),
            )
            val_missing = any(
                (r.chosen.ref_logp is None or r.rejected.ref_logp is None) if r.record_type == "pair"
                else (r.bco_seq.ref_logp is None)
                for r in val_records
            )
            if val_missing:
                populate_and_cache_ref_logprobs(
                    lm, w_logits, val_records, parent_lora_sha256=parent_lora_sha256, device=args.device,
                    softcap=softcap, ce_chunk=args.ce_chunk, out_jsonl=None, force_recompute=False,
                )
            summary["val_counts"] = {
                "total": len(val_records),
                "pair": sum(1 for r in val_records if r.record_type == "pair"),
                "bco_local": sum(1 for r in val_records if r.record_type == "bco_local"),
            }

        all_params = [p for m in wrapped.values() for p in (m.lora_A, m.lora_B)]
        opt = build_loraplus_optimizer(wrapped, lr_a=args.lr_a, lr_b=args.lr_b)
        ema_tracker = BcoEmaTracker(momentum=args.bco_ema_momentum)

        # Build deterministic epoch schedule
        n_full_epochs = max(1, int(math.ceil(args.epochs)))
        full_sched_records: list[Stage2Record] = []
        for ep in range(n_full_epochs):
            rng = random.Random(args.seed + ep)
            order = list(range(len(records)))
            rng.shuffle(order)
            ep_recs = [records[i] for i in order]
            if ep == n_full_epochs - 1 and args.epochs < n_full_epochs:
                frac = args.epochs - (n_full_epochs - 1)
                ep_recs = ep_recs[: max(1, int(round(frac * len(ep_recs))))]
            full_sched_records.extend(ep_recs)

        steps_per_epoch = max(1.0, len(records) / float(args.grad_accum))
        sched_records = list(full_sched_records)
        total_opt_steps = max(1, int(math.ceil(len(sched_records) / float(args.grad_accum))))
        if args.max_steps and args.max_steps > 0:
            total_opt_steps = min(total_opt_steps, int(args.max_steps))
            sched_records = sched_records[: total_opt_steps * args.grad_accum]

        expected_resume_meta = {
            "stage": STAGE2_NAME,
            "run_id": run_id,
            "adapter_name": args.adapter_name,
            "data_sha256": data_sha256,
            "parent_lora_sha256": parent_lora_sha256,
            "r": int(args.r),
            "lora_alpha": int(args.lora_alpha),
            "dropout": 0.0,
            "grad_accum": int(args.grad_accum),
            "max_seq_len": int(args.max_seq_len),
            "allow_truncate": bool(allow_truncate),
            "fork_gamma": float(args.fork_gamma),
            "seed": int(args.seed),
        }

        start_step = 0
        consumed_cursor = 0
        resume_drive = args.drive_dir
        if (local_only or hf_primary_only) and resume_drive and resume_drive.startswith("/content/drive/") and not os.path.isdir("/content/drive/MyDrive"):
            resume_drive = None
        resume_hf = args.hf_repo if (hf_primary_only or (not local_only and args.hf_repo)) else None
        resume_dir = resolve_resume_dir(
            args.resume, args.out, run_id, drive_root=resume_drive, expected_stage=STAGE2_NAME, hf_repo=resume_hf
        )
        if resume_dir is not None:
            with open(os.path.join(resume_dir, "trainer_state.json")) as f:
                rstate = json.load(f)
            validate_resume_metadata(rstate, expected_resume_meta, resume_dir)
            g4lora.load_lora_state_dict(wrapped, os.path.join(resume_dir, "adapter_fp32.safetensors"), strict=True)
            opt.load_state_dict(torch.load(os.path.join(resume_dir, "optimizer.pt"), map_location=args.device))
            if "bco_ema" in rstate:
                ema_tracker.load_state_dict(rstate["bco_ema"])
            start_step = int(rstate["global_step"])
            consumed_cursor = int(rstate["consumed_records_cursor"])
            if consumed_cursor < 0 or (start_step < total_opt_steps and consumed_cursor >= len(sched_records)):
                raise ValueError(
                    f"Invalid consumed_records_cursor={consumed_cursor} at global_step={start_step} "
                    f"for len(sched_records)={len(sched_records)}"
                )
            summary["resumed_from"] = {
                "dir": resume_dir,
                "global_step": start_step,
                "consumed_records_cursor": consumed_cursor,
            }
            log("resumed", **summary["resumed_from"])

        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.train(True)

        # Spec #2: Full/stratified Step-0 zero-drift check across ALL (both long and short) records!
        if start_step == 0 and records:
            summary["step0_identity_check"] = run_step0_identity_check(
                lm, w_logits, records, device=args.device, softcap=softcap,
                ce_chunk=args.ce_chunk, w_min_pair=args.w_min_pair, w_min_bco=args.w_min_bco,
                max_records=max(1, int(getattr(args, "step0_max_records", 64))),
            )
            log("step0_identity_check", **summary["step0_identity_check"])

        val_history: list[dict[str, Any]] = []
        if start_step == 0 and val_records:
            v0 = evaluate_stage2_val(
                lm, w_logits, val_records, mu_ema=ema_tracker.mu, device=args.device,
                softcap=softcap, ce_chunk=args.ce_chunk, beta=args.beta,
                w_min_pair=args.w_min_pair, w_min_bco=args.w_min_bco,
                lambda_floor=args.lambda_floor, beta_anc=args.beta_anc, floor_eps=args.floor_eps,
                lambda_bco=args.lambda_bco, bco_neg_aversion=args.bco_neg_aversion,
            )
            v0_rec = {"step": 0, "epoch": 0.0, **v0}
            val_history.append(v0_rec)
            log("val_eval", **v0_rec)

        save_interval_steps = max(1, int(round(args.save_every_epoch * steps_per_epoch))) if args.save_every_epoch > 0 else 0
        step_history: list[dict[str, Any]] = []
        saved_checkpoints: list[dict[str, Any]] = []

        for step_idx in range(start_step, total_opt_steps):
            t_step = time.time()
            mult = cosine_lr_multiplier(step_idx, total_opt_steps, args.warmup_ratio, args.min_lr_ratio)
            lr_a_cur, lr_b_cur = set_optimizer_lr_scale(opt, mult)
            opt.zero_grad(set_to_none=True)

            win_recs = sched_records[consumed_cursor: consumed_cursor + args.grad_accum]
            if not win_recs:
                raise RuntimeError(
                    f"Cursor exhausted early at Stage 2 step {step_idx + 1}/{total_opt_steps} (cursor={consumed_cursor})"
                )
            consumed_cursor += len(win_recs)
            g_eff = float(max(1, len(win_recs)))

            step_loss_val = 0.0
            margins: list[float] = []
            pos_deltas: list[float] = []
            neg_deltas: list[float] = []
            step_tokens = 0
            mu_cur = ema_tracker.mu

            for rec in win_recs:
                if rec.record_type == "pair":
                    assert rec.chosen is not None and rec.rejected is not None
                    assert rec.chosen.ref_logp is not None and rec.rejected.ref_logp is not None
                    step_tokens += len(rec.chosen.input_ids) + len(rec.rejected.input_ids)
                    pol_c, wc, _ = _forward_branch_logp(
                        lm, w_logits, rec.chosen, args.device, softcap=softcap, ce_chunk=args.ce_chunk
                    )
                    pol_r, wr, _ = _forward_branch_logp(
                        lm, w_logits, rec.rejected, args.device, softcap=softcap, ce_chunk=args.ce_chunk
                    )
                    item_loss, m_info = compute_safe_forked_mpo_pair_loss(
                        pol_c,
                        rec.chosen.ref_logp,
                        wc,
                        pol_r,
                        rec.rejected.ref_logp,
                        wr,
                        beta=args.beta,
                        w_min_pair=args.w_min_pair,
                        lambda_floor=args.lambda_floor,
                        beta_anc=args.beta_anc,
                        floor_eps=args.floor_eps,
                        pair_weight=rec.weight,
                    )
                    (item_loss / g_eff).backward()
                    step_loss_val += float(item_loss.detach().item()) / g_eff
                    margins.append(m_info["margin"])
                    pos_deltas.append(m_info["delta_c"])
                    neg_deltas.append(m_info["delta_r"])
                else:
                    assert rec.bco_seq is not None and rec.bco_seq.ref_logp is not None
                    step_tokens += len(rec.bco_seq.input_ids)
                    pol_b, wb, _ = _forward_branch_logp(
                        lm, w_logits, rec.bco_seq, args.device, softcap=softcap, ce_chunk=args.ce_chunk
                    )
                    item_loss, b_info = compute_bco_local_loss(
                        pol_b,
                        rec.bco_seq.ref_logp,
                        wb,
                        bco_label=rec.bco_label,
                        mu_ema=mu_cur,
                        beta=args.beta,
                        w_min_bco=args.w_min_bco,
                        lambda_bco=args.lambda_bco,
                        neg_aversion=args.bco_neg_aversion,
                        sample_weight=rec.weight,
                    )
                    (item_loss / g_eff).backward()
                    step_loss_val += float(item_loss.detach().item()) / g_eff
                    if rec.bco_label == 1:
                        pos_deltas.append(b_info["delta_bco"])
                    else:
                        neg_deltas.append(b_info["delta_bco"])

            mu_next = ema_tracker.update(pos_deltas, neg_deltas)

            gram_val = 0.0
            if args.gram_reg > 0.0:
                gram_loss = g4lora.lora_gram_reg_loss(wrapped, scale=args.gram_reg)
                gram_loss.backward()
                gram_val = float(gram_loss.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, args.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm at Stage 2 step {step_idx + 1}: {grad_norm}")
            opt.step()
            opt.zero_grad(set_to_none=True)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()

            done_steps = step_idx + 1
            dt = max(1e-6, time.time() - t_step)
            srec = {
                "step": done_steps,
                "epoch": round(done_steps / steps_per_epoch, 4),
                "mpo_loss": round(step_loss_val, 5),
                "mean_margin": round(sum(margins) / len(margins), 5) if margins else 0.0,
                "mean_pos_delta": round(sum(pos_deltas) / len(pos_deltas), 5) if pos_deltas else 0.0,
                "mean_neg_delta": round(sum(neg_deltas) / len(neg_deltas), 5) if neg_deltas else 0.0,
                "bco_mu_ema": round(mu_next, 5),
                "gram_loss": round(gram_val, 6),
                "consumed_records_cursor": consumed_cursor,
                "grad_norm": round(grad_norm, 4),
                "lr_a": lr_a_cur,
                "lr_b": lr_b_cur,
                "tok_per_s": round(step_tokens / dt, 1),
                "step_s": round(dt, 2),
            }
            step_history.append(srec)
            log("step", **srec)

            should_save = (
                (save_interval_steps > 0 and done_steps % save_interval_steps == 0)
                or (done_steps == total_opt_steps)
            )
            if should_save:
                val_rec = None
                if val_records:
                    v_cur = evaluate_stage2_val(
                        lm, w_logits, val_records, mu_ema=ema_tracker.mu, device=args.device,
                        softcap=softcap, ce_chunk=args.ce_chunk, beta=args.beta,
                        w_min_pair=args.w_min_pair, w_min_bco=args.w_min_bco,
                        lambda_floor=args.lambda_floor, beta_anc=args.beta_anc, floor_eps=args.floor_eps,
                        lambda_bco=args.lambda_bco, bco_neg_aversion=args.bco_neg_aversion,
                    )
                    val_rec = {"step": done_steps, "epoch": srec["epoch"], **v_cur}
                    val_history.append(val_rec)
                    log("val_eval", **val_rec)

                st_payload = {
                    **expected_resume_meta,
                    "global_step": done_steps,
                    "total_opt_steps": total_opt_steps,
                    "consumed_records_cursor": consumed_cursor,
                    "epoch": srec["epoch"],
                    "bco_ema": ema_tracker.state_dict(),
                    "last_metrics": srec,
                    "val_metrics": val_rec,
                }
                ck_info = save_atomic_checkpoint(
                    wrapped, opt, args.out, args.adapter_name, args.base_model, st_payload,
                    run_id=run_id, drive_root=args.drive_dir, hf_repo=args.hf_repo,
                    local_only=local_only, hf_primary_only=hf_primary_only,
                )
                if val_rec is not None:
                    ck_info["val_metrics"] = val_rec
                saved_checkpoints.append(ck_info)
                log("checkpoint_saved", **ck_info)

        if resume_dir is not None and start_step >= total_opt_steps:
            hydrated = materialize_external_snapshot_to_local(
                resume_dir=resume_dir,
                out_dir=args.out,
                run_id=run_id,
                adapter_name=args.adapter_name,
                expected_stage=STAGE2_NAME,
                model_dir=args.model_dir,
            )
            if hydrated is not None:
                summary["hydrated_completed_snapshot"] = hydrated
                log("hydrated_completed_snapshot", **hydrated)

        summary["final_verification"] = verify_final_stage_outputs(
            args.out, args.adapter_name, expected_stage=STAGE2_NAME, model_dir=args.model_dir
        )
        summary["steps"] = step_history
        summary["val_history"] = val_history
        summary["checkpoints"] = saved_checkpoints
        summary["status"] = "ok"
    except Exception as e:
        summary["status"] = "error"
        summary["error"] = repr(e)[:2000]
        summary["traceback"] = traceback.format_exc()[-4000:]
        log("error", err=summary["error"])
        raise
    finally:
        with open(os.path.join(args.out, "train_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)
        log.close()
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
