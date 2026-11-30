#!/usr/bin/env python3
"""Zero-cost CPU post-training LoRA alchemy engine (FP64 block thin-QR + small-core SVD).

Implements:
  1. Checkpoint Soup: weighted fusion sum_k w_k * s_k * B_k @ A_k across K checkpoints.
  2. ExPO Preference Extrapolation: (1 - alpha) * dW_SFT + alpha * dW_DPO, supporting
     alpha > 1.0 (where 1 - alpha < 0) by absorbing signed scalars strictly into B_tilde
     without cross-term artifacts or NaN square roots of negative numbers.
  3. WiSE-FT Global Relaxation: lambda_wise in (0, 1].
  4. One-shot multi-rank BF16 PEFT export (r=16/alpha=32, r=8/alpha=16 with optional
     singular-value soft-threshold denoising, and zero-truncation r=32/alpha=64) with
     use_rslora=False, balanced Frobenius norms via sqrt(Sigma_{:r} / s_out), per-layer
     and global spectral energy retention JSON reporting, and strict "gemma4"-free naming.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import struct
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal, Mapping, Sequence

import torch

_ST_READ_DTYPE = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
}
_ST_WRITE_DTYPE = {
    torch.bfloat16: ("BF16", 2),
    torch.float16: ("F16", 2),
    torch.float32: ("F32", 4),
    torch.float64: ("F64", 8),
}


def _read_safetensors_header(f: BinaryIO) -> tuple[dict[str, Any], int]:
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(hdr_len).decode("utf-8"))
    return header, 8 + hdr_len


def _read_safetensors_tensor(
    f: BinaryIO,
    data_base: int,
    meta: Mapping[str, Any],
) -> torch.Tensor:
    dt = _ST_READ_DTYPE.get(str(meta["dtype"]))
    if dt is None:
        raise ValueError(f"Unsupported safetensors dtype: {meta['dtype']!r}")
    shp = [int(d) for d in meta["shape"]]
    s_off, e_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    nbytes = e_off - s_off
    f.seek(data_base + s_off)
    if nbytes == 0:
        return torch.empty(shp, dtype=dt)
    raw = bytearray(f.read(nbytes))
    if len(raw) != nbytes:
        raise IOError(f"Truncated safetensors tensor: expected {nbytes}B, got {len(raw)}B")
    return torch.frombuffer(raw, dtype=dt).view(shp).clone()

DEFAULT_BASE_MODEL = "google/gemma-4-31B-it-qat-w4a16-ct"

TARGET_REGEX = (
    r"(?:^|.*\.)(?:model\.language_model|language_model\.model)\.layers\."
    r"(?:\d+\.(?:self_attn\.(?:q_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
    r"|(?!5\.|11\.|17\.|23\.|29\.|35\.|41\.|47\.|53\.|59\.)\d+\.self_attn\.(?:k_proj|v_proj))$"
)
EXPORT_KEY_RE = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\."
    r"(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj\.lora_([AB])\.weight$"
)
ADAPTER_DIR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
GLOBAL_LAYERS_31B = frozenset({5, 11, 17, 23, 29, 35, 41, 47, 53, 59})
STANDARD_EXPORT_RANKS: tuple[int, ...] = (16, 8, 32)


@dataclass(frozen=True)
class LoadedLoRA:
    """Metadata and lazy safetensors handle path for a single LoRA checkpoint."""

    source_path: str
    safetensors_path: str
    r: int
    lora_alpha: float
    use_rslora: bool
    scaling: float
    base_model: str
    # module_prefix -> (raw_B_key, raw_A_key, d_out, d_in)
    module_index: OrderedDict[str, tuple[str, str, int, int]]

    def get_module_ba(self, mod: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Stream a single module's (lora_B, lora_A) tensors on demand without mmap RSS bloat."""
        b_key, a_key, _d_out, _d_in = self.module_index[mod]
        with open(self.safetensors_path, "rb") as f:
            hdr, data_base = _read_safetensors_header(f)
            tb = _read_safetensors_tensor(f, data_base, hdr[b_key])
            ta = _read_safetensors_tensor(f, data_base, hdr[a_key])
        return tb, ta


def validate_adapter_dir_name(out_dir: str | Path) -> str:
    """Validate exported adapter directory basename (rejects 'gemma4' ADK bug)."""
    norm = os.path.normpath(str(out_dir))
    name = os.path.basename(norm)
    if not name or not ADAPTER_DIR_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid adapter directory name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]*$"
        )
    if "gemma4" in name.lower():
        raise ValueError(
            f"Forbidden substring 'gemma4' in adapter directory name {name!r} "
            "(triggers ADK lite_llm.py role='tool_responses' bug)."
        )
    return name


def adapter_config_template(
    base_model: str = DEFAULT_BASE_MODEL,
    r: int = 16,
    lora_alpha: int | None = None,
) -> dict[str, Any]:
    """Build strict vLLM v0.19.1 compatible PEFT adapter_config.json dictionary."""
    if r <= 0:
        raise ValueError(f"Rank r must be positive, got {r}")
    alpha = int(2 * r if lora_alpha is None else lora_alpha)
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": int(r),
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "modules_to_save": None,
        "target_modules": TARGET_REGEX,
    }


def _canonicalize_module_prefix(raw_key: str) -> tuple[str, str]:
    """Return (canonical_peft_module_prefix, 'A' | 'B') for a LoRA weight tensor key."""
    if raw_key.endswith(".lora_A.weight"):
        mod = raw_key[: -len(".lora_A.weight")]
        ab = "A"
    elif raw_key.endswith(".lora_B.weight"):
        mod = raw_key[: -len(".lora_B.weight")]
        ab = "B"
    elif raw_key.endswith(".lora_A"):
        mod = raw_key[: -len(".lora_A")]
        ab = "A"
    elif raw_key.endswith(".lora_B"):
        mod = raw_key[: -len(".lora_B")]
        ab = "B"
    else:
        raise ValueError(f"Unrecognized LoRA tensor key: {raw_key!r}")

    if not mod.startswith("base_model.model."):
        if mod.startswith("model.language_model."):
            mod = f"base_model.model.{mod}"
        elif mod.startswith("language_model.model."):
            rest = mod[len("language_model.model.") :]
            mod = f"base_model.model.model.language_model.{rest}"
        else:
            mod = f"base_model.model.{mod}"
    return mod, ab


def _extract_layer_index(module_prefix: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", module_prefix)
    return int(m.group(1)) if m else None


def check_peft_export_keys(
    keys: Sequence[str],
    global_layers: frozenset[int] = GLOBAL_LAYERS_31B,
    num_layers: int | None = None,
) -> dict[str, Any]:
    """Validate PEFT export tensor keys against Gemma 4 language_model rules."""
    bad: list[str] = []
    kv_on_global: list[str] = []
    layers_seen: set[int] = set()
    for k in keys:
        m = EXPORT_KEY_RE.match(k)
        if not m:
            bad.append(k)
            continue
        layer, blk, proj = int(m.group(1)), m.group(2), m.group(3)
        if (blk == "mlp") != (proj in ("gate", "up", "down")):
            bad.append(k)
        if proj in ("k", "v") and layer in global_layers:
            kv_on_global.append(k)
        layers_seen.add(layer)

    inferred_layers = num_layers if num_layers is not None else (max(layers_seen) + 1 if layers_seen else 0)
    expected = sum(2 * (5 if i in global_layers else 7) for i in range(inferred_layers))
    return {
        "n_keys": len(keys),
        "expected": expected,
        "n_bad": len(bad),
        "bad_keys": bad[:10],
        "kv_on_global": kv_on_global[:10],
        "layers_present": len(layers_seen),
    }


def load_lora_checkpoint(
    path: str | Path,
    *,
    override_r: int | None = None,
    override_alpha: float | None = None,
    override_use_rslora: bool | None = None,
    default_base_model: str = DEFAULT_BASE_MODEL,
) -> LoadedLoRA:
    """Load an FP32 or BF16 LoRA checkpoint directory or .safetensors file."""
    p = Path(path)
    if p.is_dir():
        fp32_path = p / "adapter_fp32.safetensors"
        st_path = fp32_path if fp32_path.is_file() else (p / "adapter_model.safetensors")
        cfg_path = p / "adapter_config.json"
    else:
        st_path = p
        cfg_path = p.parent / "adapter_config.json"

    if not st_path.is_file():
        raise FileNotFoundError(f"LoRA safetensors not found at {st_path}")

    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    a_meta: dict[str, tuple[str, tuple[int, ...]]] = {}
    b_meta: dict[str, tuple[str, tuple[int, ...]]] = {}
    with open(st_path, "rb") as sf_f:
        hdr, data_base = _read_safetensors_header(sf_f)
        for k in sorted(k for k in hdr.keys() if k != "__metadata__"):
            meta = hdr[k]
            t = _read_safetensors_tensor(sf_f, data_base, meta)
            if not torch.isfinite(t.float()).all():
                raise ValueError(f"Non-finite values detected in {st_path} key {k!r}")
            shp = tuple(int(d) for d in meta["shape"])
            del t
            mod, ab = _canonicalize_module_prefix(k)
            if ab == "A":
                a_meta[mod] = (k, shp)
            else:
                b_meta[mod] = (k, shp)

    if not a_meta or set(a_meta.keys()) != set(b_meta.keys()):
        missing_a = sorted(set(b_meta) - set(a_meta))[:5]
        missing_b = sorted(set(a_meta) - set(b_meta))[:5]
        raise ValueError(
            f"Mismatched lora_A/lora_B keys in {st_path}: missing_A={missing_a}, missing_B={missing_b}"
        )

    module_index: OrderedDict[str, tuple[str, str, int, int]] = OrderedDict()
    ranks_found: set[int] = set()
    for mod in sorted(a_meta.keys()):
        a_key, a_shape = a_meta[mod]
        b_key, b_shape = b_meta[mod]
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != b_shape[1]:
            raise ValueError(f"Invalid LoRA shapes for {mod}: A={a_shape}, B={b_shape}")
        ranks_found.add(a_shape[0])
        module_index[mod] = (b_key, a_key, b_shape[0], a_shape[1])

    if len(ranks_found) != 1:
        raise ValueError(f"Heterogeneous ranks not supported in {st_path}: {sorted(ranks_found)}")

    inferred_r = next(iter(ranks_found))
    r = int(override_r if override_r is not None else cfg.get("r", inferred_r))
    if r != inferred_r:
        raise ValueError(f"Config rank r={r} != tensor rank {inferred_r} in {st_path}")

    alpha = float(
        override_alpha
        if override_alpha is not None
        else cfg.get("lora_alpha", 2.0 * r)
    )
    use_rslora = bool(
        override_use_rslora
        if override_use_rslora is not None
        else cfg.get("use_rslora", False)
    )
    scaling = (alpha / math.sqrt(r)) if use_rslora else (alpha / r)
    base_model = str(cfg.get("base_model_name_or_path") or default_base_model)

    return LoadedLoRA(
        source_path=str(p),
        safetensors_path=str(st_path),
        r=r,
        lora_alpha=alpha,
        use_rslora=use_rslora,
        scaling=scaling,
        base_model=base_model,
        module_index=module_index,
    )


def qr_svd_decompose_fp64(
    blocks: Sequence[tuple[torch.Tensor, torch.Tensor, float]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP64 O(d * R^2) thin-QR + small-core SVD for sum_k c_k * B_k @ A_k.

    Args:
        blocks: Sequence of (B_k [d_out, r_k], A_k [r_k, d_in], signed_coeff_k) tuples.
                Note: signed_coeff_k may be negative (e.g. ExPO 1 - alpha < 0 when alpha > 1).
                The signed scalar is multiplied strictly into B_k, avoiding cross terms and
                avoiding square roots of negative numbers.

    Returns:
        (U_full [d_out, K_eff], S [K_eff], Vh_full [K_eff, d_in]) in torch.float64 with S >= 0.
    """
    if not blocks:
        raise ValueError("blocks must be non-empty")

    b_parts: list[torch.Tensor] = []
    a_parts: list[torch.Tensor] = []
    for b_k, a_k, coeff in blocks:
        b64 = b_k.to(dtype=torch.float64, device="cpu") * float(coeff)
        a64 = a_k.to(dtype=torch.float64, device="cpu")
        b_parts.append(b64)
        a_parts.append(a64)

    b_tilde = torch.cat(b_parts, dim=1)  # [d_out, R]
    a_tilde = torch.cat(a_parts, dim=0)  # [R, d_in]

    # Thin QR decompositions: O((d_out + d_in) * R^2)
    q_b, r_b = torch.linalg.qr(b_tilde, mode="reduced")     # [d_out, Rb], [Rb, R]
    q_a, r_a = torch.linalg.qr(a_tilde.T, mode="reduced")   # [d_in, Ra], [Ra, R]

    # Exact SVD on tiny core M in R^{Rb x Ra} (Rb, Ra <= R, typically 16..64)
    core_m = r_b @ r_a.T
    u_m, s_raw, vh_m = torch.linalg.svd(core_m, full_matrices=False)
    s = torch.clamp(s_raw, min=0.0)

    u_full = q_b @ u_m          # [d_out, K_eff], orthonormal columns
    vh_full = vh_m @ q_a.T      # [K_eff, d_in], orthonormal rows
    return u_full, s, vh_full


def apply_singular_soft_threshold(
    s: torch.Tensor,
    *,
    soft_threshold: float = 0.0,
    relative_soft_threshold: float = 0.0,
) -> torch.Tensor:
    """Apply optional soft-threshold singular value denoising max(sigma_i - tau, 0)."""
    if soft_threshold < 0.0 or relative_soft_threshold < 0.0:
        raise ValueError("Soft-threshold parameters must be non-negative.")
    if soft_threshold == 0.0 and relative_soft_threshold == 0.0:
        return s
    s_max = float(s[0].item()) if s.numel() > 0 else 0.0
    tau = float(soft_threshold) + float(relative_soft_threshold) * s_max
    return torch.clamp(s - tau, min=0.0)


def materialize_balanced_rank_factors(
    u_full: torch.Tensor,
    s_raw: torch.Tensor,
    vh_full: torch.Tensor,
    *,
    r_out: int,
    alpha_out: int | None = None,
    soft_threshold: float = 0.0,
    relative_soft_threshold: float = 0.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Construct norm-balanced (B_exp [d_out, r_out], A_exp [r_out, d_in]) and spectral stats.

    Satisfies s_out * B_exp @ A_exp == U_{:,:r} diag(S_eff[:r]) V_{:,:r}^T (up to out_dtype rounding)
    with ||B_exp||_F == ||A_exp||_F in FP64 before casting.
    """
    if r_out <= 0:
        raise ValueError(f"r_out must be positive, got {r_out}")
    eff_alpha = int(2 * r_out if alpha_out is None else alpha_out)
    s_out = float(eff_alpha) / float(r_out)
    if s_out <= 0.0:
        raise ValueError(f"Invalid output scaling s_out={s_out}")

    d_out = u_full.shape[0]
    d_in = vh_full.shape[1]
    k_avail = int(s_raw.numel())
    k_use = min(r_out, k_avail)

    s_eff = apply_singular_soft_threshold(
        s_raw,
        soft_threshold=soft_threshold,
        relative_soft_threshold=relative_soft_threshold,
    )

    total_energy = float(torch.sum(s_raw * s_raw).item())
    kept_energy = float(torch.sum(s_eff[:k_use] * s_eff[:k_use]).item())
    if total_energy <= 1e-30:
        eta = 1.0
    else:
        eta = min(1.0, max(0.0, kept_energy / total_energy))

    root_scale = torch.sqrt(torch.clamp(s_eff[:k_use], min=0.0) / s_out)  # [k_use]
    b_k = u_full[:, :k_use] * root_scale.unsqueeze(0)                     # [d_out, k_use]
    a_k = root_scale.unsqueeze(1) * vh_full[:k_use, :]                    # [k_use, d_in]

    if k_use < r_out:
        b_pad = torch.zeros((d_out, r_out - k_use), dtype=torch.float64)
        a_pad = torch.zeros((r_out - k_use, d_in), dtype=torch.float64)
        b_fp64 = torch.cat([b_k, b_pad], dim=1)
        a_fp64 = torch.cat([a_k, a_pad], dim=0)
    else:
        b_fp64 = b_k
        a_fp64 = a_k

    norm_b_fp64 = float(torch.linalg.norm(b_fp64, ord="fro").item())
    norm_a_fp64 = float(torch.linalg.norm(a_fp64, ord="fro").item())

    b_exp = b_fp64.to(dtype=out_dtype).contiguous().cpu()
    a_exp = a_fp64.to(dtype=out_dtype).contiguous().cpu()

    if not (torch.isfinite(b_exp.float()).all() and torch.isfinite(a_exp.float()).all()):
        raise RuntimeError(f"Non-finite exported tensor produced at r_out={r_out}")

    stats = {
        "total_energy": total_energy,
        "kept_energy": kept_energy,
        "eta": eta,
        "sigma_max": float(s_raw[0].item()) if k_avail > 0 else 0.0,
        "sigma_r": float(s_raw[k_use - 1].item()) if k_use > 0 else 0.0,
        "norm_B_fp64": norm_b_fp64,
        "norm_A_fp64": norm_a_fp64,
    }
    return b_exp, a_exp, stats


def direct_block_concat_factors(
    blocks: Sequence[tuple[torch.Tensor, torch.Tensor, float]],
    *,
    r_out: int,
    alpha_out: int | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Zero-SVD exact block concatenation with per-block Frobenius norm balancing.

    Preserves exact signs (coeff < 0 stays on B_k; g_k > 0 always) when sum(r_k) <= r_out.
    Returns (b_exp, a_exp, norm_B_fp64, norm_A_fp64).
    """
    eff_alpha = int(2 * r_out if alpha_out is None else alpha_out)
    s_out = float(eff_alpha) / float(r_out)
    total_r = sum(int(b.shape[1]) for b, _, _ in blocks)
    if total_r > r_out:
        raise ValueError(
            f"direct_block_concat requires sum(r_k)={total_r} <= r_out={r_out}; use qr_svd instead."
        )

    b_list: list[torch.Tensor] = []
    a_list: list[torch.Tensor] = []
    d_out = int(blocks[0][0].shape[0])
    d_in = int(blocks[0][1].shape[1])

    for b_k, a_k, coeff in blocks:
        b64 = b_k.to(dtype=torch.float64, device="cpu")
        a64 = a_k.to(dtype=torch.float64, device="cpu")
        c_scaled = float(coeff) / s_out
        b_scaled = b64 * c_scaled
        nb = float(torch.linalg.norm(b_scaled, ord="fro").item())
        na = float(torch.linalg.norm(a64, ord="fro").item())
        if nb <= 1e-18 or na <= 1e-18:
            b_list.append(torch.zeros_like(b64))
            a_list.append(torch.zeros_like(a64))
        else:
            g = math.sqrt(nb / max(na, 1e-12))
            b_list.append(b_scaled / g)
            a_list.append(a64 * g)

    if total_r < r_out:
        pad = r_out - total_r
        b_list.append(torch.zeros((d_out, pad), dtype=torch.float64))
        a_list.append(torch.zeros((pad, d_in), dtype=torch.float64))

    b_fp64 = torch.cat(b_list, dim=1)
    a_fp64 = torch.cat(a_list, dim=0)
    norm_b_fp64 = float(torch.linalg.norm(b_fp64, ord="fro").item())
    norm_a_fp64 = float(torch.linalg.norm(a_fp64, ord="fro").item())
    b_exp = b_fp64.to(dtype=out_dtype).contiguous().cpu()
    a_exp = a_fp64.to(dtype=out_dtype).contiguous().cpu()
    return b_exp, a_exp, norm_b_fp64, norm_a_fp64


def _file_dev_ino(path: Path) -> tuple[int, int] | None:
    """Return `(st_dev, st_ino)` following symlinks if `path` resolves to an existing entry."""
    try:
        st = os.stat(path)
        return (int(st.st_dev), int(st.st_ino))
    except OSError:
        return None


def _fsync_dir_best_effort(dir_path: Path) -> None:
    """Best-effort POSIX directory `fsync` after atomic `os.replace`."""
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_atomic_text_file(target_path: Path, text: str, *, run_uid: str) -> None:
    """Write UTF-8 text to `<target>.tmp.<pid>.<uid>`, `fsync`, and `os.replace` atomically."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f"{target_path.name}.tmp.{os.getpid()}.{run_uid}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        _fsync_dir_best_effort(target_path.parent)
    finally:
        tmp_path.unlink(missing_ok=True)


def _assert_no_input_output_alias(
    checkpoints: Sequence[LoadedLoRA],
    validated_dirs: Mapping[int, Path],
    report_json_path: str | Path | None,
) -> None:
    """Reject any file/directory/hardlink/symlink overlap between inputs and outputs."""
    input_file_ids: dict[tuple[int, int], Path] = {}
    input_realpaths: dict[str, Path] = {}
    input_dir_ids: dict[tuple[int, int], Path] = {}
    input_dir_realpaths: dict[str, Path] = {}

    for ckpt in checkpoints:
        st_in = Path(ckpt.safetensors_path)
        src_in = Path(ckpt.source_path)
        cfg_in = st_in.parent / "adapter_config.json"

        for f_in in (st_in, cfg_in):
            rp_str = os.path.abspath(os.path.realpath(f_in))
            input_realpaths[rp_str] = f_in
            fid = _file_dev_ino(f_in)
            if fid is not None:
                input_file_ids[fid] = f_in

        for d_in in (st_in.parent, src_in if src_in.is_dir() else st_in.parent):
            drp = os.path.abspath(os.path.realpath(d_in))
            input_dir_realpaths[drp] = d_in
            did = _file_dev_ino(d_in)
            if did is not None:
                input_dir_ids[did] = d_in

    seen_out_dirs: dict[str, int] = {}
    seen_out_dir_ids: dict[tuple[int, int], int] = {}
    all_output_targets: list[Path] = []

    for r_out, out_dir in sorted(validated_dirs.items()):
        out_real = os.path.abspath(os.path.realpath(out_dir))
        if out_real in input_dir_realpaths:
            raise ValueError(
                f"Input/output directory alias forbidden: output rank r={r_out} dir {out_dir} "
                f"aliases input checkpoint directory {input_dir_realpaths[out_real]}"
            )
        out_did = _file_dev_ino(out_dir)
        if out_did is not None and out_did in input_dir_ids:
            raise ValueError(
                f"Input/output directory inode alias forbidden: output rank r={r_out} dir {out_dir} "
                f"shares (st_dev, st_ino) with input directory {input_dir_ids[out_did]}"
            )
        if out_real in seen_out_dirs or (out_did is not None and out_did in seen_out_dir_ids):
            prev_r = seen_out_dirs.get(out_real) or seen_out_dir_ids.get(out_did)  # type: ignore[arg-type]
            raise ValueError(
                f"Duplicate output directory alias across ranks r={prev_r} and r={r_out}: {out_dir}"
            )
        seen_out_dirs[out_real] = r_out
        if out_did is not None:
            seen_out_dir_ids[out_did] = r_out

        for fname in ("adapter_model.safetensors", "adapter_fp32.safetensors", "adapter_config.json"):
            all_output_targets.append(out_dir / fname)

    if report_json_path is not None:
        all_output_targets.append(Path(report_json_path))

    seen_target_realpaths: set[str] = set()
    for target in all_output_targets:
        t_real = os.path.abspath(os.path.realpath(target))
        if t_real in input_realpaths:
            raise ValueError(
                f"Input/output file alias forbidden: target {target} resolves to input {input_realpaths[t_real]}"
            )
        t_id = _file_dev_ino(target)
        if t_id is not None and t_id in input_file_ids:
            raise ValueError(
                f"Input/output hardlink/symlink inode collision forbidden: target {target} "
                f"shares (st_dev, st_ino) with input {input_file_ids[t_id]}"
            )
        if t_real in seen_target_realpaths:
            raise ValueError(f"Output target path collision detected: {target}")
        seen_target_realpaths.add(t_real)


def fuse_and_export_multi_rank(
    checkpoints: Sequence[LoadedLoRA],
    raw_weights: Sequence[float],
    *,
    wise_ft_lambda: float = 1.0,
    export_dirs_by_rank: Mapping[int, str | Path],
    report_json_path: str | Path | None = None,
    base_model: str | None = None,
    denoise_soft_threshold_by_rank: Mapping[int, float] | None = None,
    denoise_rel_threshold_by_rank: Mapping[int, float] | None = None,
    r32_concat_mode: Literal["qr_svd", "block_concat"] = "qr_svd",
    out_dtype: torch.dtype = torch.bfloat16,
    recipe_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Core alchemy engine: fuse K checkpoints in FP64 and export multiple target ranks in one pass.

    Effective delta weight per module:
        dW = wise_ft_lambda * sum_{k=1}^K raw_weights[k] * s_k * B_k @ A_k
    """
    t0 = time.perf_counter()
    if not checkpoints:
        raise ValueError("checkpoints must be non-empty")
    if len(checkpoints) != len(raw_weights):
        raise ValueError(
            f"Length mismatch: {len(checkpoints)} checkpoints vs {len(raw_weights)} weights"
        )
    if not (0.0 < float(wise_ft_lambda) <= 1.0):
        raise ValueError(
            f"wise_ft_lambda must be in (0.0, 1.0], got {wise_ft_lambda}"
        )
    if not export_dirs_by_rank:
        raise ValueError("export_dirs_by_rank must specify at least one target rank")

    # Pre-validate all target directories and reject any input/output file or link alias BEFORE I/O!
    validated_dirs: dict[int, Path] = {}
    for r_out, out_dir in export_dirs_by_rank.items():
        if r_out <= 0:
            raise ValueError(f"Target rank must be > 0, got {r_out}")
        validate_adapter_dir_name(out_dir)
        validated_dirs[int(r_out)] = Path(out_dir)

    _assert_no_input_output_alias(checkpoints, validated_dirs, report_json_path)

    ref_mods = list(checkpoints[0].module_index.keys())
    ref_set = set(ref_mods)
    for ckpt in checkpoints[1:]:
        if set(ckpt.module_index.keys()) != ref_set:
            raise ValueError(
                f"Checkpoint module keys mismatch between {checkpoints[0].source_path} and {ckpt.source_path}"
            )

    resolved_base = base_model or checkpoints[0].base_model or DEFAULT_BASE_MODEL
    abs_thresh_map = dict(denoise_soft_threshold_by_rank or {})
    rel_thresh_map = dict(denoise_rel_threshold_by_rank or {})

    if out_dtype not in _ST_WRITE_DTYPE:
        raise ValueError(f"Unsupported out_dtype for safetensors streaming: {out_dtype}")
    st_dtype_name, elem_bytes = _ST_WRITE_DTYPE[out_dtype]

    per_module_report: dict[str, dict[str, Any]] = {}
    layer_energy_tot: dict[int, float] = {}
    layer_energy_kept: dict[int, dict[int, float]] = {r_out: {} for r_out in validated_dirs}
    global_total_energy = 0.0
    global_kept_energy: dict[int, float] = {r_out: 0.0 for r_out in validated_dirs}
    total_concat_rank = sum(c.r for c in checkpoints)

    # Stream to `.tmp.<pid>.<uuid>` files first; never truncate destination before full read + fsync + check!
    run_uid = uuid.uuid4().hex[:12]
    out_files: dict[int, BinaryIO] = {}
    tmp_st_paths: dict[int, Path] = {}
    expected_st_bytes: dict[int, int] = {}
    export_keys_by_rank: dict[int, list[str]] = {}
    export_params_by_rank: dict[int, int] = {}

    in_files: list[tuple[BinaryIO, dict[str, Any], int]] = []
    try:
        for ckpt in checkpoints:
            fp_in = open(ckpt.safetensors_path, "rb")
            hdr_in, base_in = _read_safetensors_header(fp_in)
            in_files.append((fp_in, hdr_in, base_in))

        for r_out, out_dir in sorted(validated_dirs.items()):
            out_dir.mkdir(parents=True, exist_ok=True)
            header_obj: dict[str, Any] = {"__metadata__": {"format": "pt"}}
            offset = 0
            keys_r: list[str] = []
            params_r = 0
            for mod in ref_mods:
                _b0, _a0, d_out, d_in = checkpoints[0].module_index[mod]
                for suffix, shp in (
                    (".lora_A.weight", [r_out, d_in]),
                    (".lora_B.weight", [d_out, r_out]),
                ):
                    full_k = f"{mod}{suffix}"
                    keys_r.append(full_k)
                    numel = shp[0] * shp[1]
                    params_r += numel
                    nbytes = numel * elem_bytes
                    header_obj[full_k] = {
                        "dtype": st_dtype_name,
                        "shape": shp,
                        "data_offsets": [offset, offset + nbytes],
                    }
                    offset += nbytes
            hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
            pad_len = (8 - (len(hdr_bytes) % 8)) % 8
            if pad_len:
                hdr_bytes += b" " * pad_len
            st_tmp = out_dir / f"adapter_model.safetensors.tmp.{os.getpid()}.{run_uid}"
            tmp_st_paths[r_out] = st_tmp
            expected_st_bytes[r_out] = 8 + len(hdr_bytes) + offset
            fp_out = open(st_tmp, "wb")
            fp_out.write(struct.pack("<Q", len(hdr_bytes)))
            fp_out.write(hdr_bytes)
            out_files[r_out] = fp_out
            export_keys_by_rank[r_out] = keys_r
            export_params_by_rank[r_out] = params_r

        for mod in ref_mods:
            blocks: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            _b0_key, _a0_key, d_out, d_in = checkpoints[0].module_index[mod]

            for ckpt, (fp_in, hdr_in, base_in), w_k in zip(checkpoints, in_files, raw_weights):
                b_key, a_key, c_dout, c_din = ckpt.module_index[mod]
                if c_dout != d_out or c_din != d_in:
                    raise ValueError(
                        f"Shape mismatch on {mod}: expected ({d_out}, {d_in}), "
                        f"got ({c_dout}, {c_din}) in {ckpt.source_path}"
                    )
                b_k = _read_safetensors_tensor(fp_in, base_in, hdr_in[b_key])
                a_k = _read_safetensors_tensor(fp_in, base_in, hdr_in[a_key])
                signed_coeff = float(wise_ft_lambda) * float(w_k) * float(ckpt.scaling)
                blocks.append((b_k, a_k, signed_coeff))

            # Single FP64 QR-SVD shared across all exported ranks!
            u_full, s_raw, vh_full = qr_svd_decompose_fp64(blocks)
            mod_tot_e = float(torch.sum(s_raw * s_raw).item())
            global_total_energy += mod_tot_e

            layer_idx = _extract_layer_index(mod)
            if layer_idx is not None:
                layer_energy_tot[layer_idx] = layer_energy_tot.get(layer_idx, 0.0) + mod_tot_e

            mod_ranks_info: dict[str, Any] = {}
            for r_out in sorted(validated_dirs.keys()):
                alpha_out = 2 * r_out
                b_exp, a_exp, stats = materialize_balanced_rank_factors(
                    u_full,
                    s_raw,
                    vh_full,
                    r_out=r_out,
                    alpha_out=alpha_out,
                    soft_threshold=float(abs_thresh_map.get(r_out, 0.0)),
                    relative_soft_threshold=float(rel_thresh_map.get(r_out, 0.0)),
                    out_dtype=out_dtype,
                )
                if (
                    r_out == 32
                    and r32_concat_mode == "block_concat"
                    and total_concat_rank <= 32
                    and float(abs_thresh_map.get(r_out, 0.0)) == 0.0
                    and float(rel_thresh_map.get(r_out, 0.0)) == 0.0
                ):
                    b_exp, a_exp, nb_bc, na_bc = direct_block_concat_factors(
                        blocks,
                        r_out=r_out,
                        alpha_out=alpha_out,
                        out_dtype=out_dtype,
                    )
                    stats = {**stats, "norm_B_fp64": nb_bc, "norm_A_fp64": na_bc}

                fp_out = out_files[r_out]
                for t_out in (a_exp, b_exp):
                    t_c = t_out.contiguous().cpu()
                    nbytes = t_c.numel() * elem_bytes
                    if nbytes > 0:
                        fp_out.write(ctypes.string_at(t_c.data_ptr(), nbytes))
                del a_exp, b_exp

                global_kept_energy[r_out] += stats["kept_energy"]
                if layer_idx is not None:
                    layer_energy_kept[r_out][layer_idx] = (
                        layer_energy_kept[r_out].get(layer_idx, 0.0) + stats["kept_energy"]
                    )
                mod_ranks_info[f"r{r_out}"] = {
                    "eta": round(stats["eta"], 8),
                    "norm_B_fp64": round(stats["norm_B_fp64"], 6),
                    "norm_A_fp64": round(stats["norm_A_fp64"], 6),
                    "sigma_r": round(stats["sigma_r"], 8),
                }

            mod_sigma_max = round(float(s_raw[0].item()) if s_raw.numel() > 0 else 0.0, 8)
            del blocks, u_full, s_raw, vh_full
            per_module_report[mod] = {
                "d_out": d_out,
                "d_in": d_in,
                "sigma_max": mod_sigma_max,
                "total_energy": mod_tot_e,
                "ranks": mod_ranks_info,
            }

        # 1) Close ALL input handles first
        for fp_in, _h, _b in in_files:
            fp_in.close()
        in_files.clear()

        # 2) Flush + fsync + close all temporary safetensors files
        for r_out, fp_out in list(out_files.items()):
            fp_out.flush()
            os.fsync(fp_out.fileno())
            fp_out.close()
            del out_files[r_out]

        # 3) Validate every temporary safetensors file BEFORE any atomic os.replace
        key_checks_by_rank: dict[int, dict[str, Any]] = {}
        for r_out in sorted(validated_dirs.keys()):
            st_tmp = tmp_st_paths[r_out]
            actual_sz = st_tmp.stat().st_size
            if actual_sz != expected_st_bytes[r_out]:
                raise IOError(
                    f"Temporary safetensors size mismatch for r={r_out}: "
                    f"expected {expected_st_bytes[r_out]}B, got {actual_sz}B"
                )
            with open(st_tmp, "rb") as chk_f:
                chk_hdr, _ = _read_safetensors_header(chk_f)
            chk_keys = [k for k in chk_hdr.keys() if k != "__metadata__"]
            if chk_keys != export_keys_by_rank[r_out]:
                raise IOError(f"Exported safetensors header keys mismatch for r={r_out}")
            kchk = check_peft_export_keys(export_keys_by_rank[r_out])
            if kchk["n_bad"] > 0 or kchk["kv_on_global"]:
                raise ValueError(f"Invalid PEFT export keys for r={r_out}: {kchk}")
            key_checks_by_rank[r_out] = kchk

        # 4) Atomically publish adapter_config.json and adapter_model.safetensors
        exported_summary: dict[str, Any] = {}
        for r_out, out_dir in sorted(validated_dirs.items()):
            st_tmp = tmp_st_paths[r_out]
            st_file = out_dir / "adapter_model.safetensors"
            cfg_file = out_dir / "adapter_config.json"
            cfg_obj = adapter_config_template(resolved_base, r=r_out, lora_alpha=2 * r_out)
            _write_atomic_text_file(cfg_file, json.dumps(cfg_obj, indent=2) + "\n", run_uid=run_uid)
            os.replace(st_tmp, st_file)
            _fsync_dir_best_effort(out_dir)

            keys_r = export_keys_by_rank[r_out]
            global_eta = (
                1.0
                if global_total_energy <= 1e-30
                else min(1.0, max(0.0, global_kept_energy[r_out] / global_total_energy))
            )
            per_layer_eta = {}
            for l_idx in sorted(layer_energy_tot.keys()):
                l_tot = layer_energy_tot[l_idx]
                l_kept = layer_energy_kept[r_out].get(l_idx, 0.0)
                per_layer_eta[str(l_idx)] = (
                    1.0 if l_tot <= 1e-30 else round(min(1.0, max(0.0, l_kept / l_tot)), 8)
                )

            exported_summary[f"r{r_out}"] = {
                "dir": str(out_dir),
                "adapter_name": out_dir.name,
                "r": r_out,
                "lora_alpha": 2 * r_out,
                "use_rslora": False,
                "dtype": str(out_dtype),
                "n_tensors": len(keys_r),
                "params": export_params_by_rank[r_out],
                "bytes": st_file.stat().st_size,
                "global_energy_retention_eta": round(global_eta, 8),
                "per_layer_energy_retention_eta": per_layer_eta,
                "key_check": key_checks_by_rank[r_out],
            }
    finally:
        for fp_in, _h, _b in in_files:
            fp_in.close()
        for fp_out in out_files.values():
            fp_out.close()
        for st_tmp in tmp_st_paths.values():
            st_tmp.unlink(missing_ok=True)

    elapsed_s = time.perf_counter() - t0
    report = {
        "recipe": dict(recipe_meta or {}),
        "wise_ft_lambda": float(wise_ft_lambda),
        "total_concat_rank_R": total_concat_rank,
        "n_checkpoints": len(checkpoints),
        "checkpoints": [
            {
                "path": c.source_path,
                "r": c.r,
                "lora_alpha": c.lora_alpha,
                "use_rslora": c.use_rslora,
                "scaling": c.scaling,
                "raw_weight": float(w),
                "effective_signed_coeff": float(wise_ft_lambda) * float(w) * float(c.scaling),
            }
            for c, w in zip(checkpoints, raw_weights)
        ],
        "n_modules": len(ref_mods),
        "elapsed_seconds": round(elapsed_s, 4),
        "exports": exported_summary,
        "per_module": per_module_report,
    }

    if report_json_path is not None:
        _write_atomic_text_file(Path(report_json_path), json.dumps(report, indent=2) + "\n", run_uid=run_uid)

    return report


def run_checkpoint_soup(
    checkpoint_paths: Sequence[str | Path],
    *,
    out_root: str | Path,
    name_prefix: str = "coder_soup",
    weights: Sequence[float] | None = None,
    normalize_weights: bool = True,
    wise_ft_lambda: float = 1.0,
    export_ranks: Sequence[int] = STANDARD_EXPORT_RANKS,
    r8_rel_soft_threshold: float = 0.0,
    r32_concat_mode: Literal["qr_svd", "block_concat"] = "qr_svd",
    base_model: str | None = None,
) -> dict[str, Any]:
    """Fuse K LoRA checkpoints via weighted Soup + WiSE-FT and export multi-rank BF16 adapters."""
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must be non-empty")
    ckpts = [load_lora_checkpoint(p) for p in checkpoint_paths]
    k = len(ckpts)
    if weights is None:
        w = [1.0 / k] * k
    else:
        if len(weights) != k:
            raise ValueError(f"Expected {k} soup weights, got {len(weights)}")
        w = [float(x) for x in weights]
        if normalize_weights:
            s_w = sum(w)
            if abs(s_w) <= 1e-12:
                raise ValueError("Sum of soup weights is zero; cannot normalize.")
            w = [x / s_w for x in w]

    out_root_p = Path(out_root)
    export_dirs = {int(r): out_root_p / f"{name_prefix}_r{int(r)}" for r in export_ranks}
    rel_denoise = {8: float(r8_rel_soft_threshold)} if r8_rel_soft_threshold > 0.0 else {}
    report_path = out_root_p / f"{name_prefix}_alchemy_report.json"

    return fuse_and_export_multi_rank(
        ckpts,
        w,
        wise_ft_lambda=wise_ft_lambda,
        export_dirs_by_rank=export_dirs,
        report_json_path=report_path,
        base_model=base_model,
        denoise_rel_threshold_by_rank=rel_denoise,
        r32_concat_mode=r32_concat_mode,
        recipe_meta={
            "mode": "soup",
            "normalize_weights": normalize_weights,
            "r8_rel_soft_threshold": r8_rel_soft_threshold,
            "r32_concat_mode": r32_concat_mode,
        },
    )


def run_expo_extrapolation(
    sft_checkpoint: str | Path,
    dpo_checkpoint: str | Path,
    *,
    expo_alpha: float = 1.3,
    wise_ft_lambda: float = 1.0,
    out_root: str | Path,
    name_prefix: str = "coder_expo",
    export_ranks: Sequence[int] = STANDARD_EXPORT_RANKS,
    r8_rel_soft_threshold: float = 0.0,
    r32_concat_mode: Literal["qr_svd", "block_concat"] = "qr_svd",
    base_model: str | None = None,
) -> dict[str, Any]:
    """Run ExPO preference extrapolation dW = lambda * ((1 - alpha) dW_SFT + alpha dW_DPO).

    Handles alpha > 1.0 (where 1 - alpha < 0) losslessly in FP64 without cross terms or NaNs.
    """
    ckpt_sft = load_lora_checkpoint(sft_checkpoint)
    ckpt_dpo = load_lora_checkpoint(dpo_checkpoint)
    w_sft = 1.0 - float(expo_alpha)
    w_dpo = float(expo_alpha)

    out_root_p = Path(out_root)
    export_dirs = {int(r): out_root_p / f"{name_prefix}_r{int(r)}" for r in export_ranks}
    rel_denoise = {8: float(r8_rel_soft_threshold)} if r8_rel_soft_threshold > 0.0 else {}
    report_path = out_root_p / f"{name_prefix}_alchemy_report.json"

    return fuse_and_export_multi_rank(
        [ckpt_sft, ckpt_dpo],
        [w_sft, w_dpo],
        wise_ft_lambda=wise_ft_lambda,
        export_dirs_by_rank=export_dirs,
        report_json_path=report_path,
        base_model=base_model,
        denoise_rel_threshold_by_rank=rel_denoise,
        r32_concat_mode=r32_concat_mode,
        recipe_meta={
            "mode": "expo",
            "expo_alpha": float(expo_alpha),
            "coeff_sft": w_sft,
            "coeff_dpo": w_dpo,
            "r8_rel_soft_threshold": r8_rel_soft_threshold,
            "r32_concat_mode": r32_concat_mode,
        },
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CPU FP64 QR-SVD LoRA Post-Training Alchemy (Soup + ExPO + WiSE-FT)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_soup = sub.add_parser("soup", help="Weighted Checkpoint Soup + WiSE-FT multi-rank export")
    p_soup.add_argument("--checkpoints", nargs="+", required=True, help="K checkpoint dirs or files")
    p_soup.add_argument("--weights", nargs="*", type=float, default=None, help="Optional K weights")
    p_soup.add_argument("--no-normalize", action="store_true", help="Do not normalize soup weights")
    p_soup.add_argument("--wise-lambda", type=float, default=1.0, help="WiSE-FT lambda in (0, 1]")
    p_soup.add_argument("--ranks", nargs="+", type=int, default=[16, 8, 32], help="Target ranks")
    p_soup.add_argument("--r8-denoise-rel", type=float, default=0.0, help="Relative soft threshold for r=8")
    p_soup.add_argument("--r32-mode", choices=["qr_svd", "block_concat"], default="qr_svd")
    p_soup.add_argument("--out-root", required=True, help="Output root directory")
    p_soup.add_argument("--name-prefix", default="coder_soup", help="Adapter folder prefix (no 'gemma4')")
    p_soup.add_argument("--base-model", default=None)

    p_expo = sub.add_parser("expo", help="ExPO (1-alpha)*SFT + alpha*DPO + WiSE-FT multi-rank export")
    p_expo.add_argument("--sft", required=True, help="Stage 1 SFT/ASFT checkpoint dir or safetensors")
    p_expo.add_argument("--dpo", required=True, help="Stage 2 MPO/DPO checkpoint dir or safetensors")
    p_expo.add_argument("--alpha", type=float, default=1.3, help="ExPO extrapolation alpha (supports >1.0)")
    p_expo.add_argument("--wise-lambda", type=float, default=1.0, help="WiSE-FT lambda in (0, 1]")
    p_expo.add_argument("--ranks", nargs="+", type=int, default=[16, 8, 32], help="Target ranks")
    p_expo.add_argument("--r8-denoise-rel", type=float, default=0.0, help="Relative soft threshold for r=8")
    p_expo.add_argument("--r32-mode", choices=["qr_svd", "block_concat"], default="qr_svd")
    p_expo.add_argument("--out-root", required=True, help="Output root directory")
    p_expo.add_argument("--name-prefix", default="coder_expo", help="Adapter folder prefix (no 'gemma4')")
    p_expo.add_argument("--base-model", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.cmd == "soup":
        rep = run_checkpoint_soup(
            args.checkpoints,
            out_root=args.out_root,
            name_prefix=args.name_prefix,
            weights=args.weights,
            normalize_weights=not args.no_normalize,
            wise_ft_lambda=args.wise_lambda,
            export_ranks=args.ranks,
            r8_rel_soft_threshold=args.r8_denoise_rel,
            r32_concat_mode=args.r32_mode,
            base_model=args.base_model,
        )
    else:
        rep = run_expo_extrapolation(
            args.sft,
            args.dpo,
            expo_alpha=args.alpha,
            wise_ft_lambda=args.wise_lambda,
            out_root=args.out_root,
            name_prefix=args.name_prefix,
            export_ranks=args.ranks,
            r8_rel_soft_threshold=args.r8_denoise_rel,
            r32_concat_mode=args.r32_mode,
            base_model=args.base_model,
        )
    summary = {
        "recipe": rep["recipe"],
        "elapsed_seconds": rep["elapsed_seconds"],
        "exports": {
            k: {
                "dir": v["dir"],
                "r": v["r"],
                "lora_alpha": v["lora_alpha"],
                "global_eta": v["global_energy_retention_eta"],
                "n_tensors": v["n_tensors"],
                "params": v["params"],
            }
            for k, v in rep["exports"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
