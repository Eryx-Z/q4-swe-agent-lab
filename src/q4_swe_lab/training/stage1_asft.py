#!/usr/bin/env python3
"""Stage 1 Regional ASFT (Anchored SFT) Trainer for Gemma 4 31B W4A16-CT LoRA.

Key v2 features (hardened against all Standards & Spec review checks):
  * Cross-module Stage 1 JSONL contract (`region_ids`: 0=masked, 1=struct, 2=thought_body, 3=action;
    `curriculum_tier`: easy|medium|hard; `task_weight`; optional cached `ref_top32_ids`/`ref_top32_logp`
    aligned on untruncated active indices before any `--allow-truncate` slicing)
  * Optimizer-step-accurate curriculum packing: front 20% of packed bins / optimizer steps dedicated to
    `easy` warmup + back 80% `medium/hard` (+ surplus `easy`) stratified uniform interleaving
  * FFD `doc_ids` + reset logical `position_ids` sequence packing (zero cross-sample attention/label bleed)
  * Selective Checkpointed Softcap=30.0 Regional ASFT (online `LoRALinear.enabled=False` `no_grad` base
    reference or offline `--cache-ref` Top-32 logprobs)
  * Global grad-accum window effective weight denominator `max(W_step, 0.5 * G * W_bar)`
  * Temperature-controlled LoRA+ (`lr_A=1e-5, lr_B=4e-5`, `weight_decay=0.0` + scale-invariant Gram decay)
  * Tear-proof atomic persistence: immutable `step_XXXXXX/` + fsynced `COMMITTED.json` SHA-256 manifest +
    atomic `latest_pointer.json` (zero per-file `latest/ckpt` overwrite), Drive mount-root verification,
    HF JSON SHA-256 readback, mandatory dual-backup in production mode (explicit `--local-only` for smoke),
    and strict stage/config/cursor/final-export verification on `--resume auto`.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

HERE_TRAINING = os.path.dirname(os.path.abspath(__file__))

from q4_swe_lab.training import packed_int4_lora as g4lora
from q4_swe_lab.training import validate_adapter as val_mod

STAGE1_NAME = "stage1_asft"
DEFAULT_DRIVE_STAGE1 = "/content/drive/MyDrive/lora_stage1"


@dataclasses.dataclass
class Stage1Sample:
    sample_id: str
    instance_id: str
    curriculum_tier: str
    task_weight: float
    input_ids: list[int]
    labels: list[int]
    loss_weights: list[float]
    region_ids: list[int]
    ref_top32_ids: list[list[int]] | None = None
    ref_top32_logp: list[list[float]] | None = None

    @property
    def seq_len(self) -> int:
        return len(self.input_ids)

    @property
    def active_indices(self) -> list[int]:
        return [
            t for t in range(max(0, len(self.input_ids) - 1))
            if self.labels[t + 1] != -100 and self.loss_weights[t + 1] > 0.0 and self.region_ids[t + 1] > 0
        ]

    @property
    def effective_weight_sum(self) -> float:
        return float(sum(self.loss_weights[t + 1] * self.task_weight for t in self.active_indices))


@dataclasses.dataclass
class PackedBin:
    sample_ids: list[str]
    input_ids: list[int]
    labels: list[int]
    loss_weights: list[float]
    region_ids: list[int]
    doc_ids: list[int]
    position_ids: list[int]
    active_weight_sum: float
    ref_top32_ids: torch.Tensor | None = None
    ref_top32_logp: torch.Tensor | None = None


class JsonlLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "a", buffering=1)

    def __call__(self, event: str, **kv: Any) -> None:
        rec = {"t": round(time.time(), 2), "event": event, **kv}
        line = json.dumps(rec, default=str)
        print(line, flush=True)
        self.f.write(line + "\n")

    def close(self) -> None:
        self.f.close()


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _fsync_dir(dir_path: str) -> None:
    try:
        fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(dst_path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dst_path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, dst_path)
    _fsync_dir(parent)


def _atomic_copy_file(src_path: str, dst_path: str, chunk: int = 1 << 22) -> None:
    parent = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dst_path}.tmp.{os.getpid()}"
    with open(src_path, "rb") as src_f, open(tmp_path, "wb") as dst_f:
        while True:
            buf = src_f.read(chunk)
            if not buf:
                break
            dst_f.write(buf)
        dst_f.flush()
        os.fsync(dst_f.fileno())
    os.replace(tmp_path, dst_path)
    _fsync_dir(parent)


def _atomic_symlink_dir(target_rel: str, link_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(link_path))
    os.makedirs(parent, exist_ok=True)
    if os.path.exists(link_path) and not os.path.islink(link_path):
        shutil.rmtree(link_path)
    tmp_link = f"{link_path}.tmp.{os.getpid()}"
    if os.path.lexists(tmp_link):
        os.unlink(tmp_link)
    os.symlink(target_rel, tmp_link)
    os.replace(tmp_link, link_path)
    _fsync_dir(parent)


def _align_sample_ref_topk(
    raw_ids: list[list[int]] | None,
    raw_logp: list[list[float]] | None,
    orig_seq_len: int,
    orig_active_pos: list[int],
    sample_id: str,
) -> tuple[list[list[int]] | None, list[list[float]] | None]:
    """Align `ref_top32_ids/logp` against UNTRUNCATED `orig_seq_len` and `orig_active_pos`."""
    if raw_ids is None or raw_logp is None:
        return None, None
    if len(raw_ids) != len(raw_logp):
        raise ValueError(f"{sample_id}: ref_top32_ids len {len(raw_ids)} != ref_top32_logp len {len(raw_logp)}")
    n_act = len(orig_active_pos)
    if len(raw_ids) == n_act:
        return raw_ids, raw_logp
    if len(raw_ids) == orig_seq_len:
        return [raw_ids[t + 1] for t in orig_active_pos], [raw_logp[t + 1] for t in orig_active_pos]
    if len(raw_ids) == max(0, orig_seq_len - 1):
        return [raw_ids[t] for t in orig_active_pos], [raw_logp[t] for t in orig_active_pos]
    raise ValueError(
        f"{sample_id}: ref_top32 len {len(raw_ids)} matches neither orig_n_active={n_act}, "
        f"orig_seq_len={orig_seq_len}, nor orig_seq_len-1"
    )


def load_stage1_jsonl(
    path: str,
    max_seq_len: int = 32768,
    allow_truncate: bool = False,
) -> list[Stage1Sample]:
    samples: list[Stage1Sample] = []
    with open(path) as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            sid = str(rec.get("sample_id") or f"s_{line_no:06d}")
            iid = str(rec.get("instance_id") or sid)
            tier = str(rec.get("curriculum_tier") or "medium").lower()
            if tier not in ("easy", "medium", "hard"):
                raise ValueError(f"{sid} (line {line_no}): invalid curriculum_tier={tier!r}")
            task_w = float(rec.get("task_weight", 1.0))
            if task_w <= 0.0 or not math.isfinite(task_w):
                raise ValueError(f"{sid}: invalid task_weight={task_w}")

            raw_ids = rec["input_ids"]
            raw_lbl = rec["labels"]
            raw_lw = rec["loss_weights"]
            raw_rg = rec.get("region_ids")
            raw_L = len(raw_ids)
            if not (raw_L == len(raw_lbl) == len(raw_lw) and (raw_rg is None or raw_L == len(raw_rg))):
                raise ValueError(
                    f"{sid}: length mismatch input_ids={raw_L}, labels={len(raw_lbl)}, "
                    f"loss_weights={len(raw_lw)}, region_ids={len(raw_rg) if raw_rg is not None else None}"
                )
            if raw_L > max_seq_len and not allow_truncate:
                raise ValueError(
                    f"{sid}: sequence length {raw_L} exceeds max_seq_len={max_seq_len} "
                    f"(refusing to silently truncate tail/submit_patch)"
                )

            if raw_rg is not None:
                full_rg = [int(x) for x in raw_rg]
            else:
                full_rg = [
                    0 if int(lbl) == -100 or float(lw) <= 0.0 else (2 if float(lw) < 0.99 else 3)
                    for lbl, lw in zip(raw_lbl, raw_lw)
                ]
            for r in full_rg:
                if r not in (0, 1, 2, 3):
                    raise ValueError(f"{sid}: invalid region_id {r} (expected 0..3)")

            # Spec #2: Align ref_top32 against UNTRUNCATED active positions FIRST, then slice < L - 1!
            orig_active_pos = [
                t for t in range(max(0, raw_L - 1))
                if int(raw_lbl[t + 1]) != -100 and float(raw_lw[t + 1]) > 0.0 and full_rg[t + 1] > 0
            ]
            orig_aligned_ids, orig_aligned_lp = _align_sample_ref_topk(
                rec.get("ref_top32_ids"),
                rec.get("ref_top32_logp"),
                raw_L,
                orig_active_pos,
                sid,
            )

            input_ids = [int(x) for x in raw_ids[:max_seq_len]]
            labels = [int(x) for x in raw_lbl[:max_seq_len]]
            loss_weights = [float(x) for x in raw_lw[:max_seq_len]]
            region_ids = full_rg[:max_seq_len]
            L = len(input_ids)
            if L < 2:
                raise ValueError(f"{sid}: sequence length {L} < 2")

            tmp = Stage1Sample(
                sample_id=sid,
                instance_id=iid,
                curriculum_tier=tier,
                task_weight=task_w,
                input_ids=input_ids,
                labels=labels,
                loss_weights=loss_weights,
                region_ids=region_ids,
            )
            if tmp.effective_weight_sum <= 0.0:
                raise ValueError(
                    f"{sid}: zero effective supervised weight after loading (effective_weight_sum={tmp.effective_weight_sum})"
                )
            if orig_aligned_ids is not None and orig_aligned_lp is not None:
                keep_rows = [k for k, t in enumerate(orig_active_pos) if t < L - 1]
                tmp.ref_top32_ids = [orig_aligned_ids[k] for k in keep_rows]
                tmp.ref_top32_logp = [[float(v) for v in orig_aligned_lp[k]] for k in keep_rows]
                if len(tmp.ref_top32_ids) != len(tmp.active_indices):
                    raise RuntimeError(
                        f"{sid}: internal ref_top32 alignment mismatch {len(tmp.ref_top32_ids)} != {len(tmp.active_indices)}"
                    )
            samples.append(tmp)
    if not samples:
        raise ValueError(f"No Stage 1 samples loaded from {path}")
    return samples


def _stratified_interleave(buckets: list[list[Any]], rng: random.Random) -> list[Any]:
    keyed: list[tuple[float, int, Any]] = []
    for b_idx, bucket in enumerate(buckets):
        m = len(bucket)
        if m == 0:
            continue
        phase = rng.uniform(0.15, 0.85)
        for pos, item in enumerate(bucket):
            u = (pos + phase) / float(m)
            keyed.append((u, b_idx, item))
    keyed.sort(key=lambda t: (t[0], t[1]))
    return [item for _, _, item in keyed]


def build_curriculum_order(
    samples: list[Stage1Sample],
    seed: int = 42,
    warmup_easy_frac: float = 0.20,
) -> list[int]:
    """Sample-level permutation helper: front 20% `easy` + back 80% stratified uniform interleaving."""
    n = len(samples)
    if n == 0:
        return []
    rng = random.Random(seed)
    easy = [i for i, s in enumerate(samples) if s.curriculum_tier == "easy"]
    medium = [i for i, s in enumerate(samples) if s.curriculum_tier == "medium"]
    hard = [i for i, s in enumerate(samples) if s.curriculum_tier == "hard"]
    rng.shuffle(easy)
    rng.shuffle(medium)
    rng.shuffle(hard)

    n_warmup = min(n, max(0, int(round(warmup_easy_frac * n))))
    warmup_indices = easy[:n_warmup]
    rem_easy = easy[n_warmup:]

    if len(warmup_indices) < n_warmup and medium:
        need = n_warmup - len(warmup_indices)
        med_by_len = sorted(medium, key=lambda idx: samples[idx].seq_len)
        take = set(med_by_len[:need])
        warmup_indices.extend(med_by_len[:need])
        medium = [idx for idx in medium if idx not in take]

    tail_indices = _stratified_interleave([rem_easy, medium, hard], rng)
    order = warmup_indices + tail_indices
    assert len(order) == n and len(set(order)) == n
    return order


def _merge_samples_into_bin(bin_samples: list[Stage1Sample]) -> PackedBin:
    sample_ids: list[str] = []
    input_ids: list[int] = []
    labels: list[int] = []
    loss_weights: list[float] = []
    region_ids: list[int] = []
    doc_ids: list[int] = []
    position_ids: list[int] = []
    active_w_sum = 0.0

    all_have_ref = all(s.ref_top32_ids is not None and s.ref_top32_logp is not None for s in bin_samples)
    ref_ids_parts: list[torch.Tensor] = []
    ref_lp_parts: list[torch.Tensor] = []

    for doc_idx, s in enumerate(bin_samples):
        L = s.seq_len
        sample_ids.append(s.sample_id)
        input_ids.extend(s.input_ids)
        doc_labels = [-100] + list(s.labels[1:])
        doc_weights = [0.0] + [float(w * s.task_weight) for w in s.loss_weights[1:]]
        doc_regions = [0] + [
            int(r) if (lbl != -100 and w > 0.0) else 0
            for lbl, w, r in zip(s.labels[1:], s.loss_weights[1:], s.region_ids[1:])
        ]
        labels.extend(doc_labels)
        loss_weights.extend(doc_weights)
        region_ids.extend(doc_regions)
        doc_ids.extend([doc_idx] * L)
        position_ids.extend(range(L))
        active_w_sum += sum(
            w for lbl, w, r in zip(doc_labels[1:], doc_weights[1:], doc_regions[1:])
            if lbl != -100 and w > 0.0 and r > 0
        )
        if all_have_ref:
            assert s.ref_top32_ids is not None and s.ref_top32_logp is not None
            if len(s.ref_top32_ids) > 0:
                ref_ids_parts.append(torch.tensor(s.ref_top32_ids, dtype=torch.int32))
                ref_lp_parts.append(torch.tensor(s.ref_top32_logp, dtype=torch.float32))

    ref_ids_t = None
    ref_lp_t = None
    if all_have_ref:
        if ref_ids_parts:
            ref_ids_t = torch.cat(ref_ids_parts, dim=0)
            ref_lp_t = torch.cat(ref_lp_parts, dim=0)
        else:
            ref_ids_t = torch.empty((0, 32), dtype=torch.int32)
            ref_lp_t = torch.empty((0, 32), dtype=torch.float32)

    return PackedBin(
        sample_ids=sample_ids,
        input_ids=input_ids,
        labels=labels,
        loss_weights=loss_weights,
        region_ids=region_ids,
        doc_ids=doc_ids,
        position_ids=position_ids,
        active_weight_sum=float(active_w_sum),
        ref_top32_ids=ref_ids_t,
        ref_top32_logp=ref_lp_t,
    )


def ffd_pack_samples(samples: list[Stage1Sample], max_seq_len: int = 32768) -> list[PackedBin]:
    """First-Fit Decreasing (FFD) bin packing with exact `doc_ids` & reset `position_ids`."""
    if not samples:
        return []
    indexed = sorted(enumerate(samples), key=lambda p: (-p[1].seq_len, p[0]))
    bins_raw: list[list[Stage1Sample]] = []
    bin_rem: list[int] = []
    for _, s in indexed:
        if s.seq_len > max_seq_len:
            raise ValueError(f"Sample {s.sample_id} seq_len={s.seq_len} exceeds max_seq_len={max_seq_len}")
        placed = False
        for bi in range(len(bins_raw)):
            if bin_rem[bi] >= s.seq_len:
                bins_raw[bi].append(s)
                bin_rem[bi] -= s.seq_len
                placed = True
                break
        if not placed:
            bins_raw.append([s])
            bin_rem.append(max_seq_len - s.seq_len)
    return [_merge_samples_into_bin(b) for b in bins_raw]


def _pack_spread_min_bins(
    samples: list[Stage1Sample],
    target_bins: int,
    max_seq_len: int,
) -> list[PackedBin]:
    """Pack `samples` into at least `min(len(samples), target_bins)` pure-tier bins (`<= max_seq_len`)
    without duplicating any sample, preventing short `easy` warmup samples from collapsing into 1 step."""
    if not samples:
        return []
    k = min(len(samples), max(1, int(target_bins)))
    indexed = sorted(enumerate(samples), key=lambda p: (-p[1].seq_len, p[0]))
    for _, s in indexed:
        if s.seq_len > max_seq_len:
            raise ValueError(f"Sample {s.sample_id} seq_len={s.seq_len} exceeds max_seq_len={max_seq_len}")
    bins_raw: list[list[Stage1Sample]] = [[indexed[i][1]] for i in range(k)]
    bin_rem: list[int] = [max_seq_len - indexed[i][1].seq_len for i in range(k)]
    for _, s in indexed[k:]:
        # Place into the bin with the largest remaining capacity that fits `s`.
        best_bi = -1
        best_rem = -1
        for bi in range(len(bins_raw)):
            if bin_rem[bi] >= s.seq_len and bin_rem[bi] > best_rem:
                best_rem = bin_rem[bi]
                best_bi = bi
        if best_bi >= 0:
            bins_raw[best_bi].append(s)
            bin_rem[best_bi] -= s.seq_len
        else:
            bins_raw.append([s])
            bin_rem.append(max_seq_len - s.seq_len)
    return [_merge_samples_into_bin(b) for b in bins_raw]


def pack_epoch_with_curriculum(
    samples: list[Stage1Sample],
    max_seq_len: int = 32768,
    seed: int = 42,
    warmup_easy_frac: float = 0.20,
    pack_window: int = 64,
    grad_accum: int = 1,
) -> list[PackedBin]:
    """Spec #8: Pack per tier FIRST and allocate curriculum in units of final packed bins / optimizer steps
    so the front `warmup_easy_frac` (20%) of optimizer steps are genuinely pure `easy` warmup."""
    if not samples:
        return []
    rng = random.Random(seed)
    easy = [s for s in samples if s.curriculum_tier == "easy"]
    medium = [s for s in samples if s.curriculum_tier == "medium"]
    hard = [s for s in samples if s.curriculum_tier == "hard"]
    rng.shuffle(easy)
    rng.shuffle(medium)
    rng.shuffle(hard)

    win = max(1, int(pack_window))
    med_bins: list[PackedBin] = []
    for i in range(0, len(medium), win):
        med_bins.extend(ffd_pack_samples(medium[i:i + win], max_seq_len=max_seq_len))
    hard_bins: list[PackedBin] = []
    for i in range(0, len(hard), win):
        hard_bins.extend(ffd_pack_samples(hard[i:i + win], max_seq_len=max_seq_len))

    easy_ffd_bins: list[PackedBin] = []
    for i in range(0, len(easy), win):
        easy_ffd_bins.extend(ffd_pack_samples(easy[i:i + win], max_seq_len=max_seq_len))

    if warmup_easy_frac <= 0.0:
        return _stratified_interleave([easy_ffd_bins, med_bins, hard_bins], rng)

    g = max(1, int(grad_accum))
    n_other = len(med_bins) + len(hard_bins)
    total_if_ffd = len(easy_ffd_bins) + n_other
    steps_if_ffd = max(1, int(math.ceil(total_if_ffd / float(g))))
    warm_steps_ffd = int(round(warmup_easy_frac * steps_if_ffd))
    warm_bins_ffd = min(total_if_ffd, warm_steps_ffd * g)

    if len(easy_ffd_bins) >= warm_bins_ffd and warm_bins_ffd > 0:
        warmup_bins = easy_ffd_bins[:warm_bins_ffd]
        rem_easy_bins = easy_ffd_bins[warm_bins_ffd:]
    elif easy:
        if n_other == 0:
            warmup_bins = easy_ffd_bins
            rem_easy_bins = []
        else:
            ratio = warmup_easy_frac / max(1e-6, 1.0 - warmup_easy_frac)
            desired_warm_steps = max(1, int(round(ratio * (n_other / float(g)))))
            desired_warm_bins = desired_warm_steps * g
            warmup_bins = _pack_spread_min_bins(easy, target_bins=desired_warm_bins, max_seq_len=max_seq_len)
            if len(warmup_bins) > desired_warm_bins:
                rem_easy_bins = warmup_bins[desired_warm_bins:]
                warmup_bins = warmup_bins[:desired_warm_bins]
            else:
                rem_easy_bins = []
    else:
        # No easy samples in dataset: backfill warmup steps from shortest medium bins.
        rem_easy_bins = []
        med_by_len = sorted(range(len(med_bins)), key=lambda bi: len(med_bins[bi].input_ids))
        take = set(med_by_len[:warm_bins_ffd])
        warmup_bins = [med_bins[bi] for bi in med_by_len[:warm_bins_ffd]]
        med_bins = [med_bins[bi] for bi in range(len(med_bins)) if bi not in take]

    tail_bins = _stratified_interleave([rem_easy_bins, med_bins, hard_bins], rng)
    return warmup_bins + tail_bins


def compute_global_step_denom(window_weights: list[float], w_bar: float, grad_accum_expected: int | None = None) -> float:
    """Global grad-accum window effective weight denominator `max(W_step, 0.5 * G * W_bar)`."""
    g_eff = grad_accum_expected if grad_accum_expected is not None else len(window_weights)
    w_step = float(sum(window_weights))
    floor_val = 0.5 * float(max(1, g_eff)) * float(max(w_bar, 1e-6))
    return max(w_step, floor_val, 1e-6)


def build_loraplus_optimizer(
    wrapped: dict[str, g4lora.LoRALinear],
    lr_a: float = 1e-5,
    lr_b: float = 4e-5,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Temperature-controlled LoRA+ AdamW (`weight_decay=0.0`, paired with Gram trace decay)."""
    params_a = [m.lora_A for m in wrapped.values()]
    params_b = [m.lora_B for m in wrapped.values()]
    assert all(p.dtype == torch.float32 and p.requires_grad for p in params_a + params_b)
    return torch.optim.AdamW(
        [
            {"params": params_a, "lr": float(lr_a), "initial_lr": float(lr_a), "group_name": "lora_A"},
            {"params": params_b, "lr": float(lr_b), "initial_lr": float(lr_b), "group_name": "lora_B"},
        ],
        betas=betas,
        eps=eps,
        weight_decay=0.0,
    )


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_ratio: float = 0.08,
    min_lr_ratio: float = 0.10,
) -> float:
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(warmup_ratio * total_steps))) if warmup_ratio > 0 else 0
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
    return float(min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))


def set_optimizer_lr_scale(opt: torch.optim.Optimizer, mult: float) -> tuple[float, float]:
    lrs = []
    for g in opt.param_groups:
        g["lr"] = float(g["initial_lr"]) * float(mult)
        lrs.append(g["lr"])
    return (lrs[0], lrs[1]) if len(lrs) >= 2 else (lrs[0], lrs[0])


@torch.no_grad()
def run_init_loss_sentinel(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    bins: list[PackedBin],
    device: str,
    softcap: float = 30.0,
    ce_chunk: int = 512,
    max_bins: int = 8,
    sentinel_min: float = 0.30,
    sentinel_max: float = 2.50,
    strict: bool = False,
) -> dict[str, Any]:
    """Evaluate initial weighted softcap NLL (`nats/tok`) before Step 1 to catch template/mask bugs."""
    was_training = lm.training
    lm.train(False)
    total_nll = 0.0
    total_w = 0.0
    total_active = 0
    checked = 0
    try:
        for b in bins[:max(1, max_bins)]:
            ids = torch.tensor([b.input_ids], dtype=torch.long, device=device)
            lbl = torch.tensor([b.labels], dtype=torch.long, device=device)
            lw = torch.tensor([b.loss_weights], dtype=torch.float32, device=device)
            di = torch.tensor([b.doc_ids], dtype=torch.long, device=device)
            pi = torch.tensor([b.position_ids], dtype=torch.long, device=device)
            h = lm(
                input_ids=ids,
                attention_mask={"full_attention": None, "sliding_attention": None},
                position_ids=pi,
                doc_ids=di,
                use_cache=False,
            ).last_hidden_state
            logp_sum, w_sum, n_act = g4lora.selective_weighted_logprobs(
                h, w_logits, lbl, loss_weights=lw, softcap=softcap, chunk=ce_chunk, doc_ids=di
            )
            total_nll += float((-logp_sum).item())
            total_w += float(w_sum.item())
            total_active += int(n_act)
            checked += 1
    finally:
        lm.train(was_training)

    init_nll = total_nll / max(total_w, 1e-6) if total_w > 0 else 0.0
    finite_ok = math.isfinite(init_nll) and (init_nll >= 0.0)
    in_band = finite_ok and (sentinel_min <= init_nll <= sentinel_max)
    rep = {
        "checked_bins": checked,
        "active_tokens": total_active,
        "weight_sum": round(total_w, 3),
        "init_nll_per_tok": round(init_nll, 5),
        "expected_band": [sentinel_min, sentinel_max],
        "in_expected_band": bool(in_band),
        "finite_ok": bool(finite_ok),
    }
    if not finite_ok:
        raise RuntimeError(f"Init Loss Sentinel failed (non-finite NLL): {rep}")
    if strict and total_w > 0 and not in_band:
        raise RuntimeError(f"Init Loss Sentinel out of expected range [{sentinel_min}, {sentinel_max}]: {rep}")
    return rep


# ----------------------------------------------------------------------------
# Tear-proof atomic persistence & versioned snapshot verification (Standards #2 & #3)
# ----------------------------------------------------------------------------
def prepare_drive_stage_dir(drive_root: str) -> str:
    """Verify the real mount root exists & is writable FIRST, then create the stage directory.

    Fixes Standards #2: when `/content/drive/MyDrive` (or a test `<tmp>/MyDrive` mount root)
    is mounted/present and `lora_stage1` does not yet exist, creates `lora_stage1` instead of
    silently misclassifying as `skipped_unmounted`."""
    if not drive_root:
        raise ValueError("drive_root is empty")
    norm = os.path.abspath(drive_root)
    if norm == "/content/drive" or norm.startswith("/content/drive/"):
        colab_mount = "/content/drive/MyDrive"
        if not (os.path.isdir(colab_mount) and os.access(colab_mount, os.W_OK)):
            raise RuntimeError(
                f"checkpoint storage mount point {colab_mount!r} is not mounted/writable (needed for {drive_root!r})"
            )
        os.makedirs(norm, exist_ok=True)
        return norm

    if os.path.isdir(norm):
        if not os.access(norm, os.W_OK):
            raise RuntimeError(f"Drive directory {norm!r} is not writable")
        return norm

    # Check mount-point ancestor (e.g. `<tmp>/MyDrive` when `drive_root=<tmp>/MyDrive/lora_stage1`),
    # while rejecting bare OS roots (`/`, `/tmp`, `/var/tmp`, `/home`, `/content`) as unmounted.
    parent = os.path.dirname(norm)
    if (
        parent
        and parent not in ("/", "/tmp", "/var/tmp", "/home", "/content")
        and os.path.isdir(parent)
        and os.access(parent, os.W_OK)
    ):
        os.makedirs(norm, exist_ok=True)
        return norm
    raise RuntimeError(f"Drive mount root {parent!r} does not exist for drive_dir={drive_root!r}")


def build_committed_manifest(
    step_dir: str,
    run_id: str,
    step_tag: str,
) -> dict[str, Any]:
    files_meta: dict[str, dict[str, Any]] = {}
    for sub in ("ckpt", "export"):
        root = os.path.join(step_dir, sub)
        if not os.path.isdir(root):
            continue
        for r, _, fs in os.walk(root, followlinks=True):
            for fn in sorted(fs):
                if ".tmp" in fn or fn == "COMMITTED.json":
                    continue
                p = os.path.join(r, fn)
                rel = f"{sub}/{os.path.relpath(p, root)}"
                files_meta[rel] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    if not files_meta:
        raise RuntimeError(f"Cannot commit empty snapshot directory: {step_dir}")

    global_step = 0
    stage = None
    st_file = os.path.join(step_dir, "ckpt", "trainer_state.json")
    if os.path.isfile(st_file):
        with open(st_file) as f:
            st = json.load(f)
        global_step = int(st.get("global_step", 0))
        stage = st.get("stage")

    return {
        "schema_version": 1,
        "run_id": run_id,
        "step_tag": step_tag,
        "global_step": global_step,
        "stage": stage,
        "committed_at": round(time.time(), 3),
        "files": files_meta,
    }


def write_committed_manifest(step_dir: str, run_id: str, step_tag: str) -> dict[str, Any]:
    manifest = build_committed_manifest(step_dir, run_id=run_id, step_tag=step_tag)
    data = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(os.path.join(step_dir, "COMMITTED.json"), data)
    return manifest


def verify_committed_snapshot(step_dir: str) -> dict[str, Any] | None:
    """Verify every file listed in `step_dir/COMMITTED.json` matches exact byte size, SHA-256,
    and same-generation `global_step` in `ckpt/trainer_state.json`. Returns None if incomplete/torn."""
    manifest_path = os.path.join(step_dir, "COMMITTED.json")
    if not os.path.isfile(manifest_path):
        return None
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
        files = manifest.get("files")
        if not isinstance(files, dict) or not files or "ckpt/trainer_state.json" not in files:
            return None
        for rel, meta in files.items():
            p = os.path.join(step_dir, rel)
            if not os.path.isfile(p):
                return None
            if os.path.getsize(p) != int(meta["bytes"]):
                return None
            if sha256_file(p) != str(meta["sha256"]):
                return None
        with open(os.path.join(step_dir, "ckpt", "trainer_state.json")) as f:
            st = json.load(f)
        if int(st.get("global_step", -1)) != int(manifest.get("global_step", -2)):
            return None
        return manifest
    except Exception:
        return None


def _write_latest_pointer(root_dir: str, run_id: str, step_tag: str, committed_path: str, global_step: int) -> str:
    ptr = {
        "schema_version": 1,
        "run_id": run_id,
        "step_tag": step_tag,
        "global_step": int(global_step),
        "ckpt_rel": f"{step_tag}/ckpt",
        "export_rel": f"{step_tag}/export",
        "committed_sha256": sha256_file(committed_path),
    }
    ptr_bytes = json.dumps(ptr, indent=2, sort_keys=True).encode("utf-8")
    ptr_path = os.path.join(root_dir, "latest_pointer.json")
    _atomic_write_bytes(ptr_path, ptr_bytes)
    # Also write single pointer file under `latest/pointer.json` (never raw mutable weights/optimizer!)
    _atomic_write_bytes(os.path.join(root_dir, "latest", "pointer.json"), ptr_bytes)
    return ptr_path


def persist_artifacts(
    out_dir: str,
    run_id: str,
    step_tag: str,
    drive_root: str | None = None,
    hf_repo: str | None = None,
    *,
    strict: bool = False,
    source_step_dir: str | None = None,
    hf_dual_prefix: bool = False,
    require_drive: bool | None = None,
) -> dict[str, Any]:
    """Tear-proof persistence to checkpoint storage + private Hugging Face repo:
      1. Writes immutable `<drive_root>/<run_id>/<step_tag>/` with fsynced files;
      2. Atomically commits `COMMITTED.json` (full `(bytes, sha256)` manifest);
      3. Atomically switches `latest_pointer.json` / `latest/pointer.json` (zero per-file overwrite!);
      4. Uploads to private HF repo and verifies both remote byte sizes AND `.json` SHA-256 readback."""
    res: dict[str, Any] = {"run_id": run_id, "step_tag": step_tag}
    base_src = source_step_dir if (source_step_dir and os.path.isdir(source_step_dir)) else out_dir
    src_roots = {"ckpt": os.path.join(base_src, "ckpt"), "export": os.path.join(base_src, "export")}
    local: dict[str, dict[str, Any]] = {}
    for tag, root in src_roots.items():
        if not os.path.isdir(root):
            continue
        for r, _, fs in os.walk(root, followlinks=True):
            for fn in sorted(fs):
                if ".tmp" in fn or fn == "COMMITTED.json":
                    continue
                p = os.path.join(r, fn)
                rel = os.path.relpath(p, root)
                local[f"{tag}/{rel}"] = {"path": p, "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    if not local:
        raise RuntimeError(f"No checkpoint/export files found under {src_roots}")
    res["local_total_bytes"] = sum(v["bytes"] for v in local.values())

    global_step = 0
    stage = None
    if "ckpt/trainer_state.json" in local:
        with open(local["ckpt/trainer_state.json"]["path"]) as f:
            st = json.load(f)
        global_step = int(st.get("global_step", 0))
        stage = st.get("stage")

    req_drv = (strict and not hf_dual_prefix) if require_drive is None else bool(require_drive)

    # ---------------- checkpoint storage ----------------
    if drive_root:
        try:
            drv_stage_root = prepare_drive_stage_dir(drive_root)
            t0 = time.time()
            run_root = os.path.join(drv_stage_root, run_id)
            dst_step = os.path.join(run_root, step_tag)
            os.makedirs(dst_step, exist_ok=True)
            for rel, v in local.items():
                _atomic_copy_file(v["path"], os.path.join(dst_step, rel))
            bad = [rel for rel, v in local.items() if sha256_file(os.path.join(dst_step, rel)) != v["sha256"]]
            if bad:
                raise RuntimeError(f"Drive step readback sha256 mismatch: {bad}")
            manifest = write_committed_manifest(dst_step, run_id=run_id, step_tag=step_tag)
            committed_p = os.path.join(dst_step, "COMMITTED.json")
            _write_latest_pointer(run_root, run_id, step_tag, committed_p, manifest["global_step"])
            os.sync()
            dt = round(time.time() - t0, 2)
            res["drive"] = {
                "status": "ok",
                "dir": dst_step,
                "latest_pointer": os.path.join(run_root, "latest_pointer.json"),
                "write_s": dt,
            }
        except Exception as e:
            res["drive"] = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:400]}"}
    elif req_drv:
        res["drive"] = {"status": "missing_config", "error": "Production mode requires --drive-dir"}
    elif hf_dual_prefix:
        res["drive"] = {"status": "skipped_hf_primary_only"}

    # ---------------- Private Hugging Face Repo ----------------
    if hf_repo:
        try:
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi()
            api.create_repo(hf_repo, private=True, exist_ok=True, repo_type="model")
            info = api.repo_info(hf_repo)
            if not info.private:
                raise RuntimeError(f"HF repo {hf_repo} is NOT private; refusing to upload")
            t0 = time.time()
            hf_prefixes = [run_id]
            if hf_dual_prefix:
                hf_prefixes.append(f"backups/{run_id}")

            with tempfile.TemporaryDirectory(prefix="hf_stage_") as hf_tmp:
                step_bundle = os.path.join(hf_tmp, step_tag)
                for rel, v in local.items():
                    dst = os.path.join(step_bundle, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(v["path"], dst)
                manifest_hf = write_committed_manifest(step_bundle, run_id=run_id, step_tag=step_tag)
                committed_hf_p = os.path.join(step_bundle, "COMMITTED.json")
                committed_hf_sha = sha256_file(committed_hf_p)
                ptr_p = _write_latest_pointer(hf_tmp, run_id, step_tag, committed_hf_p, manifest_hf["global_step"])

                for pfx in hf_prefixes:
                    api.upload_folder(
                        folder_path=step_bundle,
                        path_in_repo=f"{pfx}/{step_tag}",
                        repo_id=hf_repo,
                        commit_message=f"{pfx} {step_tag} ({stage or 'lora'})",
                    )
                    api.upload_file(
                        path_or_fileobj=ptr_p,
                        path_in_repo=f"{pfx}/latest_pointer.json",
                        repo_id=hf_repo,
                        commit_message=f"{pfx} pointer -> {step_tag}",
                    )

            dt = round(time.time() - t0, 2)
            size_bad: list[str] = []
            json_targets = {rel: v["sha256"] for rel, v in local.items() if rel.endswith(".json")}
            json_targets["COMMITTED.json"] = committed_hf_sha
            rb_ok: dict[str, bool] = {}

            for pfx in hf_prefixes:
                remote_sizes: dict[str, int] = {}
                for e in api.list_repo_tree(hf_repo, path_in_repo=f"{pfx}/{step_tag}", recursive=True):
                    if hasattr(e, "size") and e.size is not None and not getattr(e, "tree_id", None):
                        prefix_str = f"{pfx}/{step_tag}/"
                        if e.path.startswith(prefix_str):
                            remote_sizes[e.path[len(prefix_str):]] = int(e.size)
                for rel, v in local.items():
                    if remote_sizes.get(rel) != v["bytes"]:
                        size_bad.append(f"{pfx}:{rel}")

                # Canary `persist.py:96-103` parity: read back all `.json` files and verify exact SHA-256!
                with tempfile.TemporaryDirectory(prefix="hf_rb_") as rb_dir:
                    for rel, exp_sha in json_targets.items():
                        dl_p = hf_hub_download(
                            hf_repo, f"{pfx}/{step_tag}/{rel}", local_dir=rb_dir, force_download=True
                        )
                        rb_ok[f"{pfx}:{rel}"] = (sha256_file(dl_p) == exp_sha)

            all_ok = (not size_bad) and bool(rb_ok) and all(rb_ok.values())
            res["hf"] = {
                "status": "ok" if all_ok else "mismatch",
                "repo": hf_repo,
                "private": True,
                "prefixes": hf_prefixes,
                "upload_s": dt,
                "size_mismatch": size_bad,
                "json_readback_ok": rb_ok,
            }
        except Exception as e:
            res["hf"] = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:400]}"}
    elif strict:
        res["hf"] = {"status": "missing_config", "error": "Production mode requires --hf-repo"}

    if strict:
        drv_st = res.get("drive", {}).get("status")
        hf_st = res.get("hf", {}).get("status")
        drv_needed = req_drv or bool(drive_root)
        if (drv_needed and drv_st != "ok") or hf_st != "ok":
            raise RuntimeError(
                f"Mandatory persistence failed at {step_tag}: drive={res.get('drive')}, hf={res.get('hf')}"
            )
    return res


def save_atomic_checkpoint(
    wrapped: dict[str, g4lora.LoRALinear],
    opt: torch.optim.Optimizer,
    out_dir: str,
    adapter_name: str,
    base_model: str,
    state: dict[str, Any],
    run_id: str,
    drive_root: str | None = None,
    hf_repo: str | None = None,
    *,
    local_only: bool = False,
    hf_primary_only: bool = False,
) -> dict[str, Any]:
    from safetensors.torch import load_file, save_file

    t0 = time.time()
    step = int(state["global_step"])
    step_tag = f"step_{step:06d}"
    ck_root = os.path.join(out_dir, "checkpoints")
    step_dir = os.path.join(ck_root, step_tag)
    step_ckpt = os.path.join(step_dir, "ckpt")
    step_exp = os.path.join(step_dir, "export", adapter_name)
    os.makedirs(step_ckpt, exist_ok=True)
    os.makedirs(os.path.dirname(step_exp), exist_ok=True)

    sd_fp32 = g4lora.lora_state_dict(wrapped)
    expected_tensors = 2 * len(wrapped)
    first_m = next(iter(wrapped.values()))
    ck_cfg = g4lora.adapter_config_template(
        base_model, r=int(first_m.r), alpha=int(round(first_m.scaling * first_m.r))
    )

    # 1) Write immutable `checkpoints/step_XXXXXX/ckpt/`
    fp32_path = os.path.join(step_ckpt, "adapter_fp32.safetensors")
    fp32_tmp = f"{fp32_path}.tmp.{os.getpid()}"
    save_file(sd_fp32, fp32_tmp, metadata={"format": "pt"})
    with open(fp32_tmp, "rb") as _f:
        os.fsync(_f.fileno())
    os.replace(fp32_tmp, fp32_path)

    _atomic_write_bytes(os.path.join(step_ckpt, "adapter_config.json"), json.dumps(ck_cfg, indent=2).encode("utf-8"))

    opt_path = os.path.join(step_ckpt, "optimizer.pt")
    opt_tmp = f"{opt_path}.tmp.{os.getpid()}"
    torch.save(opt.state_dict(), opt_tmp)
    with open(opt_tmp, "rb") as _f:
        os.fsync(_f.fileno())
    os.replace(opt_tmp, opt_path)

    _atomic_write_bytes(os.path.join(step_ckpt, "trainer_state.json"), json.dumps(state, indent=2).encode("utf-8"))
    _fsync_dir(step_ckpt)

    reloaded = load_file(fp32_path, device="cpu")
    assert len(reloaded) == expected_tensors and all(v.dtype == torch.float32 for v in reloaded.values())
    del reloaded

    # 2) Write immutable `checkpoints/step_XXXXXX/export/<adapter_name>/`
    exp_tmp = f"{step_exp}.tmp.{os.getpid()}"
    if os.path.exists(exp_tmp):
        shutil.rmtree(exp_tmp, ignore_errors=True)
    sd_bf16 = g4lora.export_peft_bf16(wrapped, exp_tmp, base_model=base_model)
    for fn in ("adapter_model.safetensors", "adapter_config.json"):
        with open(os.path.join(exp_tmp, fn), "rb") as _f:
            os.fsync(_f.fileno())
    if os.path.exists(step_exp):
        shutil.rmtree(step_exp)
    os.replace(exp_tmp, step_exp)
    _fsync_dir(os.path.dirname(step_exp))

    # 3) Seal local `step_dir` with `COMMITTED.json`, then atomically flip symlinks & `latest_pointer.json`
    manifest = write_committed_manifest(step_dir, run_id=run_id, step_tag=step_tag)
    if verify_committed_snapshot(step_dir) is None:
        raise RuntimeError(f"Local snapshot verification failed immediately after commit: {step_dir}")
    _write_latest_pointer(ck_root, run_id, step_tag, os.path.join(step_dir, "COMMITTED.json"), manifest["global_step"])
    _atomic_symlink_dir(os.path.join("checkpoints", step_tag, "ckpt"), os.path.join(out_dir, "ckpt"))
    _atomic_symlink_dir(
        os.path.join("..", "checkpoints", step_tag, "export", adapter_name),
        os.path.join(out_dir, "export", adapter_name),
    )

    # 4) Remote persistence
    eff_drive = drive_root
    eff_hf = hf_repo
    if local_only:
        # In explicit `--local-only` smoke mode, skip default unmounted remote GPU `/content/drive/...` path,
        # while still honoring any explicitly mounted/created local test drive directory or hf_repo.
        if eff_drive and (eff_drive == DEFAULT_DRIVE_STAGE1 or eff_drive.startswith("/content/drive/")):
            if not os.path.isdir("/content/drive/MyDrive"):
                eff_drive = None
        if eff_drive or eff_hf:
            persist_info = persist_artifacts(
                out_dir, run_id, step_tag, drive_root=eff_drive, hf_repo=eff_hf, strict=False, source_step_dir=step_dir
            )
            if eff_drive and persist_info.get("drive", {}).get("status") != "ok":
                raise RuntimeError(f"Explicit --drive-dir failed even in --local-only mode: {persist_info['drive']}")
            if eff_hf and persist_info.get("hf", {}).get("status") != "ok":
                raise RuntimeError(f"Explicit --hf-repo failed even in --local-only mode: {persist_info['hf']}")
        else:
            persist_info = {"mode": "local_only", "run_id": run_id, "step_tag": step_tag}
    elif hf_primary_only:
        if eff_drive and (eff_drive == DEFAULT_DRIVE_STAGE1 or eff_drive.startswith("/content/drive/")):
            if not (os.path.isdir("/content/drive/MyDrive") and os.access("/content/drive/MyDrive", os.W_OK)):
                eff_drive = None
        persist_info = persist_artifacts(
            out_dir,
            run_id,
            step_tag,
            drive_root=eff_drive,
            hf_repo=eff_hf,
            strict=True,
            source_step_dir=step_dir,
            hf_dual_prefix=True,
            require_drive=False,
        )
    else:
        persist_info = persist_artifacts(
            out_dir, run_id, step_tag, drive_root=eff_drive, hf_repo=eff_hf, strict=True, source_step_dir=step_dir
        )

    nz_b = sum(1 for k, v in sd_bf16.items() if k.endswith("lora_B.weight") and bool(v.ne(0).any()))
    return {
        "global_step": step,
        "step_tag": step_tag,
        "n_tensors": len(sd_bf16),
        "nonzero_lora_B": nz_b,
        "save_s": round(time.time() - t0, 2),
        "persist": persist_info,
    }


def _collect_verified_step_dirs(root_dir: str) -> list[tuple[int, str, dict[str, Any]]]:
    """Scan `latest_pointer.json` and all `step_*` subdirectories under `root_dir`,
    returning ONLY snapshots that pass full `verify_committed_snapshot` SHA-256 checks."""
    if not root_dir or not os.path.isdir(root_dir):
        return []
    seen_real: set[str] = set()
    candidates: list[str] = []
    ptr_file = os.path.join(root_dir, "latest_pointer.json")
    if os.path.isfile(ptr_file):
        try:
            ptr = json.load(open(ptr_file))
            st_tag = ptr.get("step_tag")
            if st_tag:
                candidates.append(os.path.join(root_dir, str(st_tag)))
        except Exception:
            pass
    for name in sorted(os.listdir(root_dir), reverse=True):
        if name.startswith("step_"):
            candidates.append(os.path.join(root_dir, name))

    verified: list[tuple[int, str, dict[str, Any]]] = []
    for step_dir in candidates:
        if not os.path.isdir(step_dir):
            continue
        rp = os.path.realpath(step_dir)
        if rp in seen_real:
            continue
        seen_real.add(rp)
        manifest = verify_committed_snapshot(step_dir)
        if manifest is not None:
            verified.append((int(manifest["global_step"]), step_dir, manifest))
    return verified


def assert_no_foreign_stage_in_out_dir(out_dir: str, expected_stage: str) -> None:
    """Spec #1: Reject sharing `--out` across Stage 1 and Stage 2."""
    if not os.path.isdir(out_dir):
        return
    state_files: list[str] = []
    ck_st = os.path.join(out_dir, "ckpt", "trainer_state.json")
    if os.path.isfile(ck_st):
        state_files.append(ck_st)
    ck_root = os.path.join(out_dir, "checkpoints")
    if os.path.isdir(ck_root):
        for name in sorted(os.listdir(ck_root)):
            p = os.path.join(ck_root, name, "ckpt", "trainer_state.json")
            if os.path.isfile(p):
                state_files.append(p)
    for st_p in state_files:
        try:
            st = json.load(open(st_p))
        except Exception:
            continue
        found_stage = st.get("stage")
        if found_stage is not None and found_stage != expected_stage:
            raise ValueError(
                f"Foreign checkpoint stage in --out ({st_p}): found stage={found_stage!r}, "
                f"expected {expected_stage!r} (Stage 1 and Stage 2 must not share --out)"
            )


def _collect_verified_hf_step_dirs(
    hf_repo: str,
    run_id: str,
    cache_root: str,
    min_step_exclusive: int = 0,
) -> list[tuple[int, str, dict[str, Any]]]:
    """Discover and pull the latest verified `COMMITTED.json` snapshot from private HF (`{run_id}/step_*`
    or `backups/{run_id}/step_*`) when remote has a newer step than local/Drive."""
    if not hf_repo:
        return []
    try:
        from huggingface_hub import HfApi, snapshot_download
    except Exception:
        return []

    api = HfApi()
    try:
        info = api.repo_info(hf_repo)
    except Exception:
        return []
    if not getattr(info, "private", False):
        raise RuntimeError(f"HF resume refused: repo {hf_repo!r} is NOT private")

    candidates: list[tuple[int, str, str]] = []  # (step_num, prefix, step_tag)
    for pfx in (run_id, f"backups/{run_id}"):
        try:
            entries = list(api.list_repo_tree(hf_repo, path_in_repo=pfx, recursive=False))
        except Exception:
            continue
        for e in entries:
            epath = getattr(e, "path", "") or ""
            base = os.path.basename(epath.rstrip("/"))
            if base.startswith("step_"):
                try:
                    s_num = int(base.split("_", 1)[1])
                except ValueError:
                    continue
                if s_num > min_step_exclusive:
                    candidates.append((s_num, pfx, base))

    if not candidates:
        return []

    # Sort descending by step_num, preferring primary `run_id` over `backups/{run_id}` on tie
    candidates.sort(key=lambda item: (item[0], 1 if item[1] == run_id else 0), reverse=True)
    os.makedirs(cache_root, exist_ok=True)

    for s_num, pfx, step_tag in candidates:
        dl_base = os.path.join(cache_root, pfx.replace("/", "__"))
        os.makedirs(dl_base, exist_ok=True)
        try:
            snapshot_download(
                hf_repo,
                local_dir=dl_base,
                allow_patterns=[f"{pfx}/{step_tag}/**", f"{pfx}/{step_tag}/*"],
            )
        except Exception:
            continue
        step_dir = os.path.join(dl_base, pfx, step_tag)
        manifest = verify_committed_snapshot(step_dir)
        if manifest is not None:
            return [(int(manifest["global_step"]), step_dir, manifest)]
    return []


def resolve_resume_dir(
    resume_arg: str | None,
    out_dir: str,
    run_id: str,
    drive_root: str | None = None,
    expected_stage: str | None = None,
    hf_repo: str | None = None,
) -> str | None:
    """Scan all local, Drive, and (when configured) private HF `step_*` snapshots and return the
    latest `ckpt/` directory whose parent `step_*` passes full `COMMITTED.json` SHA-256 verification."""
    if expected_stage is not None:
        assert_no_foreign_stage_in_out_dir(out_dir, expected_stage)

    if not resume_arg or resume_arg.lower() == "none":
        return None

    if resume_arg.lower() != "auto":
        # Accept either `<step_dir>` or `<step_dir>/ckpt`
        if os.path.isfile(os.path.join(resume_arg, "COMMITTED.json")):
            step_dir = resume_arg
            ckpt_dir = os.path.join(resume_arg, "ckpt")
        else:
            ckpt_dir = resume_arg
            step_dir = os.path.dirname(os.path.abspath(resume_arg))
        if not os.path.isfile(os.path.join(ckpt_dir, "trainer_state.json")):
            raise FileNotFoundError(f"Resume checkpoint missing trainer_state.json: {resume_arg}")
        if os.path.isfile(os.path.join(step_dir, "COMMITTED.json")):
            if verify_committed_snapshot(step_dir) is None:
                raise RuntimeError(f"Explicit resume checkpoint failed COMMITTED.json integrity check: {step_dir}")
        if expected_stage is not None:
            st = json.load(open(os.path.join(ckpt_dir, "trainer_state.json")))
            if st.get("stage") != expected_stage:
                raise ValueError(
                    f"Resume checkpoint stage mismatch at {ckpt_dir}: found {st.get('stage')!r}, expected {expected_stage!r}"
                )
        return ckpt_dir

    # Auto mode: scan local `<out_dir>/checkpoints/step_*`, Drive `<drive_root>/<run_id>/step_*`,
    # and (if `hf_repo` is set and has a newer step) private HF `<hf_repo>:<run_id>/step_*`!
    pool: list[tuple[int, int, str, dict[str, Any]]] = []
    for gstep, sdir, man in _collect_verified_step_dirs(os.path.join(out_dir, "checkpoints")):
        pool.append((gstep, 2, sdir, man))  # priority=2 prefers local over Drive/HF on tie
    if drive_root:
        drv_run_root = os.path.join(os.path.abspath(drive_root), run_id)
        for gstep, sdir, man in _collect_verified_step_dirs(drv_run_root):
            pool.append((gstep, 1, sdir, man))
    if hf_repo:
        max_local_drv = max((item[0] for item in pool), default=0)
        hf_cache_dir = os.path.join(os.path.abspath(out_dir), "_hf_resume_cache")
        for gstep, sdir, man in _collect_verified_hf_step_dirs(
            hf_repo, run_id, hf_cache_dir, min_step_exclusive=max_local_drv
        ):
            pool.append((gstep, 0, sdir, man))

    if not pool:
        return None

    pool.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_step, _, best_sdir, best_man = pool[0]
    if expected_stage is not None and best_man.get("stage") is not None and best_man.get("stage") != expected_stage:
        raise ValueError(
            f"Auto-resume snapshot {best_sdir} (step {best_step}) has stage={best_man.get('stage')!r}, "
            f"expected {expected_stage!r}"
        )
    return os.path.join(best_sdir, "ckpt")


LEGACY_RESUME_DEFAULTS: dict[str, float] = {
    "region_weight_struct": 1.0,
    "region_weight_thought": 1.0,
    "region_weight_action": 1.0,
}


def validate_resume_metadata(
    rstate: dict[str, Any],
    expected: dict[str, Any],
    resume_dir: str,
) -> None:
    """Spec #1 & R9: Enforce exact match of stage, run_id, dataset/parent hashes, region weights,
    and schedule/packing config. Legacy checkpoints missing `region_weight_*` keys are explicitly
    normalized to `1.0` before comparison so weighted->default and default->weighted drift BOTH fail."""
    for key, exp_val in expected.items():
        if key not in rstate:
            if key in LEGACY_RESUME_DEFAULTS:
                got_val: Any = LEGACY_RESUME_DEFAULTS[key]
            else:
                raise ValueError(f"Resume checkpoint {resume_dir} missing required metadata key {key!r}")
        else:
            got_val = rstate[key]
        if isinstance(exp_val, float):
            if abs(float(got_val) - exp_val) > 1e-9:
                raise ValueError(f"Resume config mismatch on {key!r} at {resume_dir}: ckpt={got_val!r} != current={exp_val!r}")
        else:
            if got_val != exp_val:
                raise ValueError(f"Resume config mismatch on {key!r} at {resume_dir}: ckpt={got_val!r} != current={exp_val!r}")


def materialize_external_snapshot_to_local(
    resume_dir: str,
    out_dir: str,
    run_id: str,
    adapter_name: str,
    expected_stage: str,
    model_dir: str,
) -> dict[str, Any] | None:
    """Spec #1 cross-VM fix: when resuming an already-completed run (`start_step >= total_opt_steps`)
    from an external directory (e.g. checkpoint storage `<drive_dir>/<run_id>/step_XXXXXX/ckpt`) into an
    empty or unpopulated local `out_dir`, strictly verify `verify_committed_snapshot(src_step_dir)`
    and `validate_adapter(src_export_dir, allow_zero_b=False)` FIRST, then atomically hydrate
    `out_dir/checkpoints/<step_tag>` and `out_dir/{ckpt,export/<adapter_name>}` symlinks."""
    src_ckpt_abs = os.path.abspath(resume_dir)
    src_step_dir = os.path.dirname(src_ckpt_abs)
    step_tag = os.path.basename(src_step_dir)
    ck_root = os.path.join(os.path.abspath(out_dir), "checkpoints")
    local_step_dir = os.path.join(ck_root, step_tag)

    # If `resume_dir` is already local to `out_dir/checkpoints/<step_tag>`, do not overwrite or
    # mask broken local symlinks — let `verify_final_stage_outputs` validate local state directly.
    if os.path.realpath(src_step_dir) == os.path.realpath(local_step_dir):
        return None
    if (
        step_tag.startswith("step_")
        and verify_committed_snapshot(local_step_dir) is not None
        and os.path.isfile(os.path.join(out_dir, "export", adapter_name, "adapter_model.safetensors"))
        and os.path.isfile(os.path.join(out_dir, "ckpt", "trainer_state.json"))
    ):
        return None

    src_manifest = verify_committed_snapshot(src_step_dir)
    if src_manifest is None:
        raise RuntimeError(
            f"Completed external resume source lacks a verified COMMITTED.json snapshot: {src_step_dir}"
        )
    if src_manifest.get("stage") != expected_stage:
        raise RuntimeError(
            f"Completed external resume snapshot {src_step_dir} has stage={src_manifest.get('stage')!r} != {expected_stage!r}"
        )
    if not step_tag.startswith("step_"):
        step_tag = str(src_manifest.get("step_tag") or f"step_{int(src_manifest['global_step']):06d}")
        local_step_dir = os.path.join(ck_root, step_tag)

    src_exp_dir = os.path.join(src_step_dir, "export", adapter_name)
    if not os.path.isfile(os.path.join(src_exp_dir, "adapter_model.safetensors")):
        raise RuntimeError(
            f"Completed external resume snapshot missing exported adapter safetensors at {src_exp_dir}"
        )
    cfg_path = os.path.join(model_dir, "config.json")
    v_rep = val_mod.validate_adapter(
        src_exp_dir,
        model_config=cfg_path if os.path.isfile(cfg_path) else None,
        allow_zero_b=False,
    )
    if not v_rep.get("PASS"):
        raise RuntimeError(
            f"Completed external resume export at {src_exp_dir} failed validate_adapter (non-zero Gate-1/2): {v_rep}"
        )

    if os.path.exists(local_step_dir) and verify_committed_snapshot(local_step_dir) is None:
        shutil.rmtree(local_step_dir, ignore_errors=True)
    os.makedirs(local_step_dir, exist_ok=True)

    for rel, meta in src_manifest["files"].items():
        src_f = os.path.join(src_step_dir, rel)
        dst_f = os.path.join(local_step_dir, rel)
        _atomic_copy_file(src_f, dst_f)
        if sha256_file(dst_f) != str(meta["sha256"]):
            raise RuntimeError(f"Hydrated local file SHA-256 mismatch on {rel}")

    _atomic_copy_file(
        os.path.join(src_step_dir, "COMMITTED.json"),
        os.path.join(local_step_dir, "COMMITTED.json"),
    )
    if verify_committed_snapshot(local_step_dir) is None:
        raise RuntimeError(f"Hydrated local snapshot failed COMMITTED.json verification: {local_step_dir}")

    _write_latest_pointer(
        ck_root,
        run_id,
        step_tag,
        os.path.join(local_step_dir, "COMMITTED.json"),
        int(src_manifest["global_step"]),
    )
    _atomic_symlink_dir(os.path.join("checkpoints", step_tag, "ckpt"), os.path.join(out_dir, "ckpt"))
    _atomic_symlink_dir(
        os.path.join("..", "checkpoints", step_tag, "export", adapter_name),
        os.path.join(out_dir, "export", adapter_name),
    )
    return {
        "hydrated_from": src_step_dir,
        "local_step_dir": local_step_dir,
        "step_tag": step_tag,
        "global_step": int(src_manifest["global_step"]),
        "nonzero_lora_B": v_rep["nonzero_lora_B"],
    }


def verify_final_stage_outputs(
    out_dir: str,
    adapter_name: str,
    expected_stage: str,
    model_dir: str,
) -> dict[str, Any]:
    """Spec #1 & #9: Before returning `status='ok'`, verify a committed snapshot for `expected_stage`
    and a valid non-zero exported BF16 adapter exist on disk."""
    verified = _collect_verified_step_dirs(os.path.join(out_dir, "checkpoints"))
    if not verified:
        raise RuntimeError(f"No verified COMMITTED.json snapshot found under {out_dir}/checkpoints")
    verified.sort(key=lambda item: item[0], reverse=True)
    latest_step, latest_sdir, latest_man = verified[0]
    if latest_man.get("stage") != expected_stage:
        raise RuntimeError(
            f"Latest committed snapshot {latest_sdir} has stage={latest_man.get('stage')!r} != {expected_stage!r}"
        )
    exp_dir = os.path.join(out_dir, "export", adapter_name)
    if not os.path.isfile(os.path.join(exp_dir, "adapter_model.safetensors")):
        raise RuntimeError(f"Missing final exported adapter safetensors at {exp_dir}")
    cfg_path = os.path.join(model_dir, "config.json")
    v_rep = val_mod.validate_adapter(
        exp_dir,
        model_config=cfg_path if os.path.isfile(cfg_path) else None,
        allow_zero_b=False,
    )
    if not v_rep.get("PASS"):
        raise RuntimeError(f"Final exported adapter failed validate_adapter (non-zero Gate-1/2): {v_rep}")
    return {"verified_step": latest_step, "step_dir": latest_sdir, "nonzero_lora_B": v_rep["nonzero_lora_B"]}


@torch.no_grad()
def cache_stage1_ref_topk(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    samples: list[Stage1Sample],
    out_jsonl: str,
    device: str,
    softcap: float = 30.0,
    top_k: int = 32,
    ce_chunk: int = 512,
) -> dict[str, Any]:
    """Offline single-pass precomputation of Top-32 base logprobs (`softcap=30.0`) into JSONL."""
    was_training = lm.training
    lm.train(False)
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    tmp_path = f"{out_jsonl}.tmp.{os.getpid()}"
    n_tokens_cached = 0
    t0 = time.time()
    try:
        with g4lora.lora_disabled(lm), open(tmp_path, "w") as out_f:
            for s in samples:
                ids = torch.tensor([s.input_ids], dtype=torch.long, device=device)
                lbl = torch.tensor([s.labels], dtype=torch.long, device=device)
                lw = torch.tensor([s.loss_weights], dtype=torch.float32, device=device)
                rg = torch.tensor([s.region_ids], dtype=torch.long, device=device)
                b_idx, pos_idx, act_y, _, _ = g4lora.extract_active_positions(lbl, lw, rg)
                if act_y.numel() > 0:
                    h = lm(
                        input_ids=ids,
                        attention_mask={"full_attention": None, "sliding_attention": None},
                        use_cache=False,
                    ).last_hidden_state
                    act_h = h[:, :-1, :][b_idx, pos_idx]
                    top_ids, top_lp = g4lora.precompute_active_ref_topk(
                        act_h, w_logits, softcap=softcap, top_k=top_k, chunk=ce_chunk
                    )
                    ref_ids_list = top_ids.cpu().tolist()
                    ref_lp_list = [[round(float(v), 6) for v in row] for row in top_lp.cpu().tolist()]
                    n_tokens_cached += int(act_y.numel())
                else:
                    ref_ids_list, ref_lp_list = [], []

                rec = {
                    "sample_id": s.sample_id,
                    "instance_id": s.instance_id,
                    "curriculum_tier": s.curriculum_tier,
                    "task_weight": s.task_weight,
                    "input_ids": s.input_ids,
                    "labels": s.labels,
                    "loss_weights": s.loss_weights,
                    "region_ids": s.region_ids,
                    "ref_top32_ids": ref_ids_list,
                    "ref_top32_logp": ref_lp_list,
                }
                out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(tmp_path, out_jsonl)
    finally:
        lm.train(was_training)
    return {
        "cached_samples": len(samples),
        "cached_active_tokens": n_tokens_cached,
        "out_jsonl": out_jsonl,
        "elapsed_s": round(time.time() - t0, 2),
    }


@torch.no_grad()
def evaluate_stage1_val(
    lm: torch.nn.Module,
    w_logits: torch.Tensor,
    val_bins: list[PackedBin],
    device: str,
    softcap: float = 30.0,
    top_k: int = 32,
    beta_thought: float = 0.12,
    beta_action: float = 0.06,
    ce_chunk: int = 512,
    disable_kl: bool = False,
    region_weight_struct: float = 1.0,
    region_weight_thought: float = 1.0,
    region_weight_action: float = 1.0,
) -> dict[str, Any]:
    """Evaluate held-out Stage 1 validation `val_ce_loss` (pure weighted softcap NLL/tok),
    `val_asft_loss`, and `val_kl_div` (forward Top-K+tail KL/tok vs base pi_0) with dropout=0."""
    was_training = lm.training
    lm.train(False)
    t0 = time.time()
    tot_asft = 0.0
    tot_nll = 0.0
    tot_kl = 0.0
    tot_w = 0.0
    tot_w_r23 = 0.0
    tot_active = 0
    try:
        for b in val_bins:
            ids = torch.tensor([b.input_ids], dtype=torch.long, device=device)
            lbl = torch.tensor([b.labels], dtype=torch.long, device=device)
            lw = torch.tensor([b.loss_weights], dtype=torch.float32, device=device)
            rg = torch.tensor([b.region_ids], dtype=torch.long, device=device)
            di = torch.tensor([b.doc_ids], dtype=torch.long, device=device)
            pi = torch.tensor([b.position_ids], dtype=torch.long, device=device)

            h_ref_act = None
            ref_ids = b.ref_top32_ids
            ref_lp = b.ref_top32_logp
            if not disable_kl and (ref_ids is None or ref_lp is None):
                h_ref_act = g4lora.forward_base_active_hidden(
                    lm, ids, lbl, loss_weights=lw, region_ids=rg, position_ids=pi, doc_ids=di
                )

            h = lm(
                input_ids=ids,
                attention_mask={"full_attention": None, "sliding_attention": None},
                position_ids=pi,
                doc_ids=di,
                use_cache=False,
            ).last_hidden_state

            raw_loss_sum, w_sum_t, m_stats = g4lora.selective_asft_loss(
                h,
                w_logits,
                lbl,
                loss_weights=lw,
                region_ids=rg,
                doc_ids=di,
                h_ref_active=None if disable_kl else h_ref_act,
                ref_top_ids=None if disable_kl else ref_ids,
                ref_top_logp=None if disable_kl else ref_lp,
                softcap=softcap,
                top_k=top_k,
                beta_thought=0.0 if disable_kl else beta_thought,
                beta_action=0.0 if disable_kl else beta_action,
                chunk=ce_chunk,
                region_weight_struct=region_weight_struct,
                region_weight_thought=region_weight_thought,
                region_weight_action=region_weight_action,
            )
            tot_asft += float(raw_loss_sum.detach().item())
            tot_nll += float(m_stats["nll_sum"])
            tot_kl += float(m_stats["kl_sum"])
            tot_w += float(w_sum_t.detach().item())
            tot_w_r23 += float(
                sum(
                    w for l_v, w, r_v, d_prev, d_cur in zip(
                        b.labels[1:], b.loss_weights[1:], b.region_ids[1:], b.doc_ids[:-1], b.doc_ids[1:]
                    )
                    if d_prev == d_cur and l_v != -100 and w > 0.0 and r_v in (2, 3)
                )
            )
            tot_active += int(m_stats["n_active"])
    finally:
        lm.train(was_training)

    denom_w = max(tot_w, 1e-6)
    denom_r23 = max(tot_w_r23, 1e-6)
    return {
        "val_bins": len(val_bins),
        "val_active_tokens": tot_active,
        "val_weight_sum": round(tot_w, 2),
        "val_ce_loss": round(tot_nll / denom_w, 5),
        "val_asft_loss": round(tot_asft / denom_w, 5),
        "val_kl_div": round(tot_kl / denom_w, 6),
        "val_kl_div_r23": round(tot_kl / denom_r23, 6),
        "eval_s": round(time.time() - t0, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 1 Regional ASFT + LoRA+ Trainer")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", required=True, help="Stage 1 JSONL dataset path")
    ap.add_argument("--val-data", default=None, help="Optional held-out Stage 1 validation JSONL evaluated at step 0 and every checkpoint")
    ap.add_argument("--out", required=True, help="Output run directory")
    ap.add_argument("--cache-ref", default=None, help="Precompute Top-32 base logprobs to this JSONL and exit")
    ap.add_argument("--adapter-name", default="coder_r16_stage1")
    ap.add_argument("--base-model", default="google/gemma-4-31B-it-qat-w4a16-ct")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = full epochs)")
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--allow-truncate", action="store_true", help="Explicitly allow truncating sequences > max-seq-len")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--pack-window", type=int, default=64)
    ap.add_argument("--warmup-easy-frac", type=float, default=0.20)
    ap.add_argument("--lr-a", type=float, default=1e-5)
    ap.add_argument("--lr-b", type=float, default=4e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.08)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--gram-reg", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--beta-thought", type=float, default=0.12)
    ap.add_argument("--beta-action", type=float, default=0.06)
    ap.add_argument("--region-weight-struct", type=float, default=1.0, help="Regional CE multiplier for region_id==1 (struct)")
    ap.add_argument("--region-weight-thought", type=float, default=1.0, help="Regional CE multiplier for region_id==2 (thought_body; KL stays un-attenuated)")
    ap.add_argument("--region-weight-action", type=float, default=1.0, help="Regional CE multiplier for region_id==3 (action; KL stays un-attenuated)")
    ap.add_argument("--top-k-kl", type=int, default=32)
    ap.add_argument("--softcap", type=float, default=30.0)
    ap.add_argument("--ce-chunk", type=int, default=512)
    ap.add_argument("--disable-kl", action="store_true", help="Disable forward KL (ablation only)")
    ap.add_argument("--save-every-epoch", type=float, default=0.25)
    ap.add_argument("--resume", default="auto", help="'auto', 'none', or explicit checkpoint directory")
    ap.add_argument("--drive-dir", default=DEFAULT_DRIVE_STAGE1)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-primary-only", action="store_true", help="Unattended fallback when Drive OAuth is unavailable: require local COMMITTED.json + verified private HF dual-prefix backup")
    ap.add_argument("--local-only", action="store_true", help="Explicitly skip mandatory Drive+HF dual backup (local smoke/unit tests only)")
    ap.add_argument("--skip-init-sentinel", action="store_true")
    ap.add_argument("--strict-sentinel", action="store_true")
    ap.add_argument("--sentinel-min", type=float, default=0.30)
    ap.add_argument("--sentinel-max", type=float, default=2.50)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    os.makedirs(args.out, exist_ok=True)
    run_id = args.run_id or os.path.basename(os.path.normpath(args.out))
    log = JsonlLogger(os.path.join(args.out, "train_log.jsonl"))
    summary: dict[str, Any] = {"args": vars(args), "run_id": run_id, "stage": STAGE1_NAME}

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    try:
        assert_no_foreign_stage_in_out_dir(args.out, STAGE1_NAME)
        local_only = bool(getattr(args, "local_only", False))
        hf_primary_only = bool(getattr(args, "hf_primary_only", False))
        if local_only and hf_primary_only:
            raise ValueError("Cannot combine --local-only and --hf-primary-only")
        if not args.cache_ref and not local_only:
            if not args.hf_repo:
                raise ValueError(
                    "Production Stage 1 training requires --hf-repo <private_repo_id> for mandatory "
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
                        "Production Stage 1 training requires --drive-dir <mounted_drive_path> for mandatory dual-replica "
                        "persistence (pass --local-only for local smoke/unit tests)"
                    )
                prepare_drive_stage_dir(args.drive_dir)
                summary["persistence_mode"] = "drive_plus_hf_dual_replica"

        data_sha256 = sha256_file(args.data)
        summary["data_sha256"] = data_sha256

        g4lora.install_qchunk_attention()
        model, lm, w_logits, load_info = g4lora.load_packed_model(
            args.model_dir, device=args.device, log=lambda m: log("model_load", msg=m)
        )
        summary["load"] = load_info
        softcap = float(args.softcap if args.softcap is not None else (load_info.get("softcap") or 30.0))

        allow_truncate = bool(getattr(args, "allow_truncate", False))
        samples = load_stage1_jsonl(args.data, max_seq_len=args.max_seq_len, allow_truncate=allow_truncate)
        summary["n_samples"] = len(samples)
        summary["tier_counts"] = {
            t: sum(1 for s in samples if s.curriculum_tier == t) for t in ("easy", "medium", "hard")
        }

        if args.cache_ref:
            cache_rep = cache_stage1_ref_topk(
                lm, w_logits, samples, out_jsonl=args.cache_ref, device=args.device,
                softcap=softcap, top_k=args.top_k_kl, ce_chunk=args.ce_chunk,
            )
            summary["cache_ref"] = cache_rep
            summary["status"] = "ok"
            log("cache_ref_done", **cache_rep)
            return summary

        val_bins: list[PackedBin] = []
        if getattr(args, "val_data", None):
            val_samples = load_stage1_jsonl(args.val_data, max_seq_len=args.max_seq_len, allow_truncate=allow_truncate)
            val_bins = ffd_pack_samples(val_samples, max_seq_len=args.max_seq_len)
            summary["n_val_samples"] = len(val_samples)
            summary["n_val_bins"] = len(val_bins)

        wrapped = g4lora.attach_lora(
            model, r=args.r, alpha=args.lora_alpha, dropout=args.dropout, init_mode="orthogonal"
        )
        all_params = [p for m in wrapped.values() for p in (m.lora_A, m.lora_B)]
        opt = build_loraplus_optimizer(wrapped, lr_a=args.lr_a, lr_b=args.lr_b)

        # Build deterministic epoch schedule of packed bins (step-level 20% easy warmup)
        n_full_epochs = max(1, int(math.ceil(args.epochs)))
        full_epoch_bins: list[PackedBin] = []
        first_ep_len = 1
        for ep in range(n_full_epochs):
            ep_packed = pack_epoch_with_curriculum(
                samples,
                max_seq_len=args.max_seq_len,
                seed=args.seed + ep,
                warmup_easy_frac=args.warmup_easy_frac,
                pack_window=args.pack_window,
                grad_accum=args.grad_accum,
            )
            if ep == 0:
                first_ep_len = len(ep_packed)
            if ep == n_full_epochs - 1 and args.epochs < n_full_epochs:
                frac = args.epochs - (n_full_epochs - 1)
                keep = max(1, int(round(frac * len(ep_packed))))
                ep_packed = ep_packed[:keep]
            full_epoch_bins.extend(ep_packed)

        steps_per_epoch = max(1.0, float(first_ep_len) / float(args.grad_accum))
        epoch_bins = list(full_epoch_bins)
        total_opt_steps = max(1, int(math.ceil(len(epoch_bins) / float(args.grad_accum))))
        if args.max_steps and args.max_steps > 0:
            total_opt_steps = min(total_opt_steps, int(args.max_steps))
            epoch_bins = epoch_bins[: total_opt_steps * args.grad_accum]

        w_bar = sum(b.active_weight_sum for b in epoch_bins) / float(max(1, len(epoch_bins)))
        summary["schedule"] = {
            "packed_bins": len(epoch_bins),
            "grad_accum": args.grad_accum,
            "total_opt_steps": total_opt_steps,
            "steps_per_epoch": round(steps_per_epoch, 2),
            "w_bar": round(w_bar, 2),
        }
        log("schedule", **summary["schedule"])

        expected_resume_meta: dict[str, Any] = {
            "stage": STAGE1_NAME,
            "run_id": run_id,
            "adapter_name": args.adapter_name,
            "data_sha256": data_sha256,
            "r": int(args.r),
            "lora_alpha": int(args.lora_alpha),
            "dropout": float(args.dropout),
            "grad_accum": int(args.grad_accum),
            "max_seq_len": int(args.max_seq_len),
            "allow_truncate": bool(allow_truncate),
            "pack_window": int(args.pack_window),
            "warmup_easy_frac": float(args.warmup_easy_frac),
            "seed": int(args.seed),
        }
        rw_struct = float(getattr(args, "region_weight_struct", 1.0))
        rw_thought = float(getattr(args, "region_weight_thought", 1.0))
        rw_action = float(getattr(args, "region_weight_action", 1.0))
        for rw_name, rw_val in (
            ("region_weight_struct", rw_struct),
            ("region_weight_thought", rw_thought),
            ("region_weight_action", rw_action),
        ):
            if not math.isfinite(rw_val) or rw_val < 0.0:
                raise ValueError(f"{rw_name} must be finite and >= 0.0, got {rw_val}")
        if max(rw_struct, rw_thought, rw_action) <= 0.0:
            raise ValueError("At least one of region_weight_{struct,thought,action} must be > 0.0")
        summary["region_weights"] = {
            "struct": rw_struct,
            "thought": rw_thought,
            "action": rw_action,
        }
        # R9: Always persist & compare ALL region_weight_* keys (even when (1.0, 1.0, 1.0)) so
        # resuming a weighted checkpoint (e.g. thought=0.35) under default (1.0, 1.0, 1.0) fails closed!
        expected_resume_meta["region_weight_struct"] = rw_struct
        expected_resume_meta["region_weight_thought"] = rw_thought
        expected_resume_meta["region_weight_action"] = rw_action

        start_step = 0
        consumed_cursor = 0
        resume_drive = args.drive_dir
        if (local_only or hf_primary_only) and resume_drive and resume_drive.startswith("/content/drive/") and not os.path.isdir("/content/drive/MyDrive"):
            resume_drive = None
        resume_hf = args.hf_repo if (hf_primary_only or (not local_only and args.hf_repo)) else None
        resume_dir = resolve_resume_dir(
            args.resume, args.out, run_id, drive_root=resume_drive, expected_stage=STAGE1_NAME, hf_repo=resume_hf
        )
        if resume_dir is not None:
            with open(os.path.join(resume_dir, "trainer_state.json")) as f:
                rstate = json.load(f)
            validate_resume_metadata(rstate, expected_resume_meta, resume_dir)
            g4lora.load_lora_state_dict(wrapped, os.path.join(resume_dir, "adapter_fp32.safetensors"), strict=True)
            opt.load_state_dict(torch.load(os.path.join(resume_dir, "optimizer.pt"), map_location=args.device))
            start_step = int(rstate["global_step"])
            consumed_cursor = int(rstate["consumed_bins_cursor"])
            if consumed_cursor < 0 or (start_step < total_opt_steps and consumed_cursor >= len(epoch_bins)):
                raise ValueError(
                    f"Invalid consumed_bins_cursor={consumed_cursor} at global_step={start_step} "
                    f"for len(epoch_bins)={len(epoch_bins)}"
                )
            summary["resumed_from"] = {
                "dir": resume_dir,
                "global_step": start_step,
                "consumed_bins_cursor": consumed_cursor,
            }
            log("resumed", **summary["resumed_from"])

        if start_step == 0 and not args.skip_init_sentinel:
            sentinel = run_init_loss_sentinel(
                lm, w_logits, epoch_bins, device=args.device, softcap=softcap, ce_chunk=args.ce_chunk,
                sentinel_min=args.sentinel_min, sentinel_max=args.sentinel_max, strict=args.strict_sentinel,
            )
            summary["init_loss_sentinel"] = sentinel
            log("init_loss_sentinel", **sentinel)

        val_history: list[dict[str, Any]] = []
        if start_step == 0 and val_bins:
            v0 = evaluate_stage1_val(
                lm, w_logits, val_bins, device=args.device, softcap=softcap, top_k=args.top_k_kl,
                beta_thought=args.beta_thought, beta_action=args.beta_action,
                ce_chunk=args.ce_chunk, disable_kl=args.disable_kl,
                region_weight_struct=rw_struct, region_weight_thought=rw_thought, region_weight_action=rw_action,
            )
            v0_rec = {"step": 0, "epoch": 0.0, **v0}
            val_history.append(v0_rec)
            log("val_eval", **v0_rec)

        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.train(True)

        save_interval_steps = max(1, int(round(args.save_every_epoch * steps_per_epoch))) if args.save_every_epoch > 0 else 0
        step_history: list[dict[str, Any]] = []
        saved_checkpoints: list[dict[str, Any]] = []

        for step_idx in range(start_step, total_opt_steps):
            t_step = time.time()
            mult = cosine_lr_multiplier(step_idx, total_opt_steps, args.warmup_ratio, args.min_lr_ratio)
            lr_a_cur, lr_b_cur = set_optimizer_lr_scale(opt, mult)
            opt.zero_grad(set_to_none=True)

            win_bins = epoch_bins[consumed_cursor: consumed_cursor + args.grad_accum]
            if not win_bins:
                raise RuntimeError(
                    f"Cursor exhausted early at step {step_idx + 1}/{total_opt_steps} (cursor={consumed_cursor})"
                )
            consumed_cursor += len(win_bins)
            denom = compute_global_step_denom([b.active_weight_sum for b in win_bins], w_bar=w_bar)

            step_loss_sum = 0.0
            step_nll_sum = 0.0
            step_kl_sum = 0.0
            step_w_sum = 0.0
            step_active = 0
            step_seq_tokens = 0

            for b in win_bins:
                ids = torch.tensor([b.input_ids], dtype=torch.long, device=args.device)
                lbl = torch.tensor([b.labels], dtype=torch.long, device=args.device)
                lw = torch.tensor([b.loss_weights], dtype=torch.float32, device=args.device)
                rg = torch.tensor([b.region_ids], dtype=torch.long, device=args.device)
                di = torch.tensor([b.doc_ids], dtype=torch.long, device=args.device)
                pi = torch.tensor([b.position_ids], dtype=torch.long, device=args.device)
                step_seq_tokens += int(ids.shape[1])

                h_ref_act = None
                ref_ids = b.ref_top32_ids
                ref_lp = b.ref_top32_logp
                if not args.disable_kl and (ref_ids is None or ref_lp is None):
                    h_ref_act = g4lora.forward_base_active_hidden(
                        lm, ids, lbl, loss_weights=lw, region_ids=rg, position_ids=pi, doc_ids=di
                    )

                h = lm(
                    input_ids=ids,
                    attention_mask={"full_attention": None, "sliding_attention": None},
                    position_ids=pi,
                    doc_ids=di,
                    use_cache=False,
                ).last_hidden_state

                raw_loss_sum, w_sum_t, m_stats = g4lora.selective_asft_loss(
                    h,
                    w_logits,
                    lbl,
                    loss_weights=lw,
                    region_ids=rg,
                    doc_ids=di,
                    h_ref_active=None if args.disable_kl else h_ref_act,
                    ref_top_ids=None if args.disable_kl else ref_ids,
                    ref_top_logp=None if args.disable_kl else ref_lp,
                    softcap=softcap,
                    top_k=args.top_k_kl,
                    beta_thought=0.0 if args.disable_kl else args.beta_thought,
                    beta_action=0.0 if args.disable_kl else args.beta_action,
                    chunk=args.ce_chunk,
                    region_weight_struct=rw_struct,
                    region_weight_thought=rw_thought,
                    region_weight_action=rw_action,
                )
                micro_loss = raw_loss_sum / denom
                micro_loss.backward()

                step_loss_sum += float(raw_loss_sum.detach().item())
                step_nll_sum += float(m_stats["nll_sum"])
                step_kl_sum += float(m_stats["kl_sum"])
                step_w_sum += float(w_sum_t.detach().item())
                step_active += int(m_stats["n_active"])

            gram_val = 0.0
            if args.gram_reg > 0.0:
                gram_loss = g4lora.lora_gram_reg_loss(wrapped, scale=args.gram_reg)
                gram_loss.backward()
                gram_val = float(gram_loss.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, args.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm at step {step_idx + 1}: {grad_norm}")
            opt.step()
            opt.zero_grad(set_to_none=True)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()

            done_steps = step_idx + 1
            dt = max(1e-6, time.time() - t_step)
            srec = {
                "step": done_steps,
                "epoch": round(done_steps / steps_per_epoch, 4),
                "asft_loss": round(step_loss_sum / denom, 5),
                "nll_per_tok": round(step_nll_sum / max(step_w_sum, 1e-6), 5),
                "kl_per_tok": round(step_kl_sum / max(step_w_sum, 1e-6), 5),
                "gram_loss": round(gram_val, 6),
                "w_step": round(step_w_sum, 2),
                "denom": round(denom, 2),
                "active_tokens": step_active,
                "consumed_bins_cursor": consumed_cursor,
                "grad_norm": round(grad_norm, 4),
                "lr_a": lr_a_cur,
                "lr_b": lr_b_cur,
                "tok_per_s": round(step_seq_tokens / dt, 1),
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
                if val_bins:
                    v_cur = evaluate_stage1_val(
                        lm, w_logits, val_bins, device=args.device, softcap=softcap, top_k=args.top_k_kl,
                        beta_thought=args.beta_thought, beta_action=args.beta_action,
                        ce_chunk=args.ce_chunk, disable_kl=args.disable_kl,
                        region_weight_struct=rw_struct, region_weight_thought=rw_thought, region_weight_action=rw_action,
                    )
                    val_rec = {"step": done_steps, "epoch": srec["epoch"], **v_cur}
                    val_history.append(val_rec)
                    log("val_eval", **val_rec)

                st_payload = {
                    **expected_resume_meta,
                    "global_step": done_steps,
                    "total_opt_steps": total_opt_steps,
                    "consumed_bins_cursor": consumed_cursor,
                    "epoch": srec["epoch"],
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
                expected_stage=STAGE1_NAME,
                model_dir=args.model_dir,
            )
            if hydrated is not None:
                summary["hydrated_completed_snapshot"] = hydrated
                log("hydrated_completed_snapshot", **hydrated)

        summary["final_verification"] = verify_final_stage_outputs(
            args.out, args.adapter_name, expected_stage=STAGE1_NAME, model_dir=args.model_dir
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
