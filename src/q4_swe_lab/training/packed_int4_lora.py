"""g4lora: Gemma 4 31B W4A16-CT LoRA training core (v2 upgraded, probe.py backward-compatible).

Pieces (all importable, unit-tested on CPU by ../tests/test_local.py & ../tests/test_v2_training.py):
  * dequant_packed_int4 / PackedInt4Linear : compressed-tensors `pack-quantized`
    symmetric INT4 (group 32) weights kept packed on GPU, dequantized to BF16
    on the fly in forward AND recomputed in backward (no BF16 weight is stored).
  * qchunk_attention : query-chunked SDPA (registered over transformers' "sdpa"
    entry) with optional block-diagonal `doc_ids` [B, L] isolation and logical
    `position_ids` [B, L] sliding-window masking (zero cross-sample leakage).
  * LoRALinear : FP32 master A/B, BF16 compute, isometric orthogonal init
    `orthogonal_(lora_A) * (1/sqrt(3))`, `LoRALinear.enabled` context switch for
    zero-VRAM online base reference forward, and `lora_gram_reg_loss`.
  * load_packed_model : builds Gemma4ForConditionalGeneration on `meta`, drops
    vision/audio towers, swaps quantized nn.Linear -> PackedInt4Linear, and
    streams safetensors shards straight to GPU/CPU.
  * chunked_ce / selective_weighted_logprobs / selective_asft_loss :
    active-token-only (`labels != -100`) checkpointed 262k-vocab projection with
    FP32 `tanh(logits / 30.0) * 30.0` softcapping and regional ASFT (Top-32 + tail
    forward KL + thought/action dynamic damping).
  * export_peft_bf16 / export_bf16_adapter : norm-balanced dynamic-range folding
    into standard PEFT BF16 `use_rslora: false` format.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import time
from collections import OrderedDict
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Master plan section 2.3 regex (800 tensors on 31B: q/o/gate/up/down on all 60
# layers + k/v only on the 50 sliding layers; global layers 5,11,...,59 skipped).
TARGET_REGEX = (
    r"(?:^|.*\.)(?:model\.language_model|language_model\.model)\.layers\."
    r"(?:\d+\.(?:self_attn\.(?:q_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
    r"|(?!5\.|11\.|17\.|23\.|29\.|35\.|41\.|47\.|53\.|59\.)\d+\.self_attn\.(?:k_proj|v_proj))$"
)
EXPORT_KEY_RE = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\."
    r"(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj\.lora_([AB])\.weight$"
)
GLOBAL_LAYERS_31B = {5, 11, 17, 23, 29, 35, 41, 47, 53, 59}
DEFAULT_SOFTCAP = 30.0


def adapter_config_template(base_model: str, r: int = 16, alpha: int = 32) -> dict:
    """Exactly the ARCHITECTURE section 2.3 whitelist template (no extra fields)."""
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "modules_to_save": None,
        "target_modules": TARGET_REGEX,
    }


# ----------------------------------------------------------------------------
# PackedInt4 (compressed-tensors pack-quantized, symmetric, group-wise)
# ----------------------------------------------------------------------------
def import_ct_pack_helpers():
    """Return (pack_to_int32, unpack_from_int32) across compressed-tensors versions."""
    for mod in (
        "compressed_tensors.compressors.pack_quantized.helpers",
        "compressed_tensors.compressors.quantized_compressors.pack_quantized",
    ):
        try:
            m = __import__(mod, fromlist=["pack_to_int32", "unpack_from_int32"])
            return m.pack_to_int32, m.unpack_from_int32
        except ImportError:
            continue
    raise ImportError("compressed_tensors pack_to_int32/unpack_from_int32 not found")


def unpack_int4(packed: torch.Tensor, out_f: int, in_f: int) -> torch.Tensor:
    """int32 [out, ceil(in/8)] -> int8 [out, in] in [-8, 7] (compressed-tensors pack_to_int32 layout:
    value+8 stored as nibble j of each int32 at bit offset 4*j, packed along the input dim;
    uses uint8 byte-view so intermediate storage is 4x smaller than int32 shifting)."""
    b = packed.contiguous().view(torch.uint8)
    q = torch.stack((b & 0xF, b >> 4), dim=-1).view(torch.int8).view(out_f, -1)[:, :in_f]
    return q - 8


def dequant_packed_int4(packed, scale, out_f, in_f, group, dtype=torch.bfloat16):
    # Same arithmetic as compressed_tensors dequantize(): x_q.to(scale.dtype) * scale
    w = unpack_int4(packed, out_f, in_f).to(scale.dtype)
    ng = in_f // group
    w = (w.view(out_f, ng, group) * scale.view(out_f, ng, 1)).view(out_f, in_f)
    return w.to(dtype)


class _DQLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, scale, out_f, in_f, group):
        w = dequant_packed_int4(packed, scale, out_f, in_f, group, dtype=x.dtype)
        ctx.save_for_backward(packed, scale)
        ctx.dims = (out_f, in_f, group, x.dtype)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, gy):
        packed, scale = ctx.saved_tensors
        out_f, in_f, group, dt = ctx.dims
        gx = None
        if ctx.needs_input_grad[0]:
            w = dequant_packed_int4(packed, scale, out_f, in_f, group, dtype=dt)
            gx = gy.matmul(w)
        return gx, None, None, None, None, None


class PackedInt4Linear(nn.Module):
    def __init__(self, in_features, out_features, group_size=32, scale_dtype=torch.bfloat16, device=None):
        super().__init__()
        self.in_features, self.out_features, self.group_size = in_features, out_features, group_size
        assert in_features % group_size == 0 and in_features % 8 == 0
        self.register_buffer(
            "weight_packed", torch.empty(out_features, in_features // 8, dtype=torch.int32, device=device)
        )
        self.register_buffer(
            "weight_scale", torch.empty(out_features, in_features // group_size, dtype=scale_dtype, device=device)
        )

    def forward(self, x):
        return _DQLinearFn.apply(x, self.weight_packed, self.weight_scale,
                                 self.out_features, self.in_features, self.group_size)

    def dequantized_weight(self, dtype=torch.bfloat16):
        return dequant_packed_int4(self.weight_packed, self.weight_scale,
                                   self.out_features, self.in_features, self.group_size, dtype)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, group={self.group_size}, int4-packed"


# ----------------------------------------------------------------------------
# Query-chunked attention (replaces transformers' "sdpa" entry)
# ----------------------------------------------------------------------------
ATTN_STATS = {"calls": 0, "max_chunk": 0, "min_chunk": 1 << 30}
ATTN_CFG = {"max_score_elems": 1 << 29, "max_chunk": 2048, "min_chunk": 128}


def _sdpa_block(q, k, v, mask, scale):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, scale=scale,
                                          enable_gqa=q.shape[1] != k.shape[1])


def _normalize_seq_meta(t: torch.Tensor | None, B: int, L: int, dev: torch.device, name: str) -> torch.Tensor | None:
    if t is None:
        return None
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.dim() != 2 or t.shape[1] != L or t.shape[0] not in (1, B):
        raise ValueError(f"{name} must have shape [B, L], [1, L], or [L] (got {tuple(t.shape)} for B={B}, L={L})")
    return t.to(device=dev)


def qchunk_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                     sliding_window=None, **kwargs):
    """query [B,H,L,D], key/value [B,Hkv,Lk,D] -> ([B,L,H,D], None).

    Supports optional `doc_ids: Tensor[B, L]` for exact block-diagonal multi-trajectory
    packing isolation `(kj <= qi) & (doc_ids_q == doc_ids_k)` and optional logical
    `position_ids: Tensor[B, L]` for sliding-window boundary checks
    `pos_id[kj] > pos_id[qi] - sliding_window`."""
    assert attention_mask is None, "qchunk_attention expects attention_mask=None (unpadded/packed training only)"
    assert dropout == 0.0
    B, H, L, D = query.shape
    Lk = key.shape[2]
    assert Lk == L, "no KV cache in training"
    dev = query.device

    doc_ids = _normalize_seq_meta(kwargs.get("doc_ids", None), B, L, dev, "doc_ids")
    position_ids = _normalize_seq_meta(kwargs.get("position_ids", None), B, L, dev, "position_ids")

    # Verify whether logical position_ids advances by >= 1 per step within each document.
    # When true (all standard single-seq and contiguous multi-doc packing), no token at
    # kj < s - sliding_window + 1 can ever lie within logical distance < sliding_window
    # of any same-document query qi >= s, so O(W) physical key slicing is 100% exact.
    can_slice_window = True
    if sliding_window is not None and position_ids is not None and L > 1:
        pos_step = position_ids[:, 1:] - position_ids[:, :-1]
        if doc_ids is not None:
            doc_nondecreasing = bool((doc_ids[:, 1:] >= doc_ids[:, :-1]).all())
            same_doc = doc_ids[:, 1:] == doc_ids[:, :-1]
            can_slice_window = doc_nondecreasing and bool(((pos_step >= 1) | ~same_doc).all())
        else:
            can_slice_window = bool((pos_step >= 1).all())

    span = L if (sliding_window is None or not can_slice_window) else min(L, sliding_window + ATTN_CFG["max_chunk"])
    mc = ATTN_CFG["min_chunk"]
    C = ATTN_CFG["max_score_elems"] // max(1, B * H * span)
    C = max(mc, min(ATTN_CFG["max_chunk"], (C // mc) * mc))
    ATTN_STATS["calls"] += 1
    ATTN_STATS["max_chunk"] = max(ATTN_STATS["max_chunk"], C)
    ATTN_STATS["min_chunk"] = min(ATTN_STATS["min_chunk"], C)

    need_batch_mask = (doc_ids is not None) or (sliding_window is not None and position_ids is not None)
    outs = []
    for s in range(0, L, C):
        e = min(L, s + C)
        ks = 0 if (sliding_window is None or not can_slice_window) else max(0, s - sliding_window + 1)
        if not need_batch_mask:
            qi = torch.arange(s, e, device=dev)[:, None]
            kj = torch.arange(ks, e, device=dev)[None, :]
            m = kj <= qi
            if sliding_window is not None:
                m = m & (kj > qi - sliding_window)
        else:
            qi = torch.arange(s, e, device=dev)[None, :, None]      # [1, Q, 1]
            kj = torch.arange(ks, e, device=dev)[None, None, :]     # [1, 1, K]
            m = kj <= qi                                            # [1, Q, K]
            if doc_ids is not None:
                doc_q = doc_ids[:, s:e, None]                       # [Bd, Q, 1]
                doc_k = doc_ids[:, None, ks:e]                      # [Bd, 1, K]
                m = m & (doc_q == doc_k)
            if sliding_window is not None:
                if position_ids is not None:
                    pos_q = position_ids[:, s:e, None]              # [Bp, Q, 1]
                    pos_k = position_ids[:, None, ks:e]             # [Bp, 1, K]
                    m = m & (pos_k > pos_q - sliding_window)
                else:
                    m = m & (kj > qi - sliding_window)
            m = m.unsqueeze(1)                                      # [Bm, 1, Q, K]
        qc, kc, vc = query[:, :, s:e], key[:, :, ks:e], value[:, :, ks:e]
        if torch.is_grad_enabled() and (qc.requires_grad or kc.requires_grad or vc.requires_grad):
            o = checkpoint(_sdpa_block, qc, kc, vc, m, scaling, use_reentrant=False)
        else:
            o = _sdpa_block(qc, kc, vc, m, scaling)
        outs.append(o)
    out = torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]
    return out.transpose(1, 2).contiguous(), None


def install_qchunk_attention():
    from transformers import AttentionInterface
    AttentionInterface.register("sdpa", qchunk_attention)


# ----------------------------------------------------------------------------
# LoRA (with context switch, isometric orthogonal init & Gram regularization)
# ----------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """FP32 master-weight LoRA wrapper with global/instance `enabled` switch."""

    enabled: bool = True

    def __init__(self, base: nn.Module, r=16, alpha=32, dropout=0.0, device=None, init_mode: str = "orthogonal"):
        super().__init__()
        self.base = base
        in_f, out_f = base.in_features, base.out_features
        self.in_features, self.out_features = in_f, out_f
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty(self.r, in_f, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r, dtype=torch.float32, device=device))
        if self.lora_A.device.type != "meta":
            if init_mode == "orthogonal":
                # Isometric orthogonal init matching kaiming_uniform_(a=sqrt(5)) row norm 1/sqrt(3):
                # A_0 @ A_0^T = (1/3) * I_r (when r <= in_f).
                nn.init.orthogonal_(self.lora_A)
                self.lora_A.data.mul_(1.0 / math.sqrt(3.0))
            elif init_mode == "kaiming":
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            else:
                raise ValueError(f"Unknown LoRALinear init_mode: {init_mode!r}")
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @classmethod
    @contextlib.contextmanager
    def disable_context(cls):
        prev = cls.enabled
        cls.enabled = False
        try:
            yield
        finally:
            cls.enabled = prev

    def forward(self, x):
        y = self.base(x)
        if (not LoRALinear.enabled) or (not self.enabled):
            return y
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        return y + F.linear(F.linear(self.drop(x), a), b) * self.scaling


@contextlib.contextmanager
def lora_disabled(model: nn.Module | None = None):
    """Temporarily disable all LoRALinear adapters for zero-VRAM base pi_0 reference forward."""
    prev_cls = LoRALinear.enabled
    LoRALinear.enabled = False
    prev_mods = []
    if model is not None:
        for m in model.modules():
            if isinstance(m, LoRALinear):
                prev_mods.append((m, m.enabled))
                m.enabled = False
    try:
        yield
    finally:
        for m, st in prev_mods:
            m.enabled = st
        LoRALinear.enabled = prev_cls


def _iter_lora_modules(model_or_wrapped) -> list[LoRALinear]:
    if isinstance(model_or_wrapped, Mapping):
        return [m for m in model_or_wrapped.values() if isinstance(m, LoRALinear)]
    if isinstance(model_or_wrapped, nn.Module):
        return [m for m in model_or_wrapped.modules() if isinstance(m, LoRALinear)]
    return [m for m in model_or_wrapped if isinstance(m, LoRALinear)]


def lora_gram_reg_loss(model, scale: float = 1.0) -> torch.Tensor:
    r"""Scale-invariant product weight decay via r x r Gram inner product:
        0.5 * scale * \sum_m (alpha_m / r_m)^2 <B_m^T B_m, A_m A_m^T>_F
       == 0.5 * scale * \sum_m ||(alpha_m / r_m) B_m A_m||_F^2.
    """
    mods = _iter_lora_modules(model)
    if not mods:
        return torch.zeros((), dtype=torch.float32)
    dev = mods[0].lora_A.device
    if scale == 0.0:
        return mods[0].lora_A[:1, :1].sum() * 0.0
    total = torch.zeros((), dtype=torch.float32, device=dev)
    for m in mods:
        a = m.lora_A.float()                # [r, in_f]
        b = m.lora_B.float()                # [out_f, r]
        btb = b.t().matmul(b)               # [r, r]
        aat = a.matmul(a.t())               # [r, r]
        gram_ip = (btb * aat).sum()
        total = total + (m.scaling * m.scaling) * gram_ip
    return 0.5 * float(scale) * total


def _is_k_eq_v_global_kv_proj(model: nn.Module, module_name: str, attr: str) -> bool:
    """Return True if `module_name` is `k_proj`/`v_proj` on a global k_eq_v attention layer
    (e.g. layers {5,11,...,59} on 31B, or layer 1 on a 4-layer synthetic model)."""
    if attr not in ("k_proj", "v_proj"):
        return False
    parent_name = module_name.rsplit(".", 1)[0]
    attn = model.get_submodule(parent_name)
    # On Gemma4 global layers with attention_k_eq_v=True, v_proj is None.
    if hasattr(attn, "v_proj") and getattr(attn, "v_proj") is None:
        return True
    return False


def attach_lora(model, r=16, alpha=32, dropout=0.0, regex=TARGET_REGEX, init_mode: str = "orthogonal"):
    names = [n for n, _ in model.named_modules() if re.fullmatch(regex, n)]
    dev = None
    wrapped = OrderedDict()
    for n in names:
        parent_name, attr = n.rsplit(".", 1)
        if _is_k_eq_v_global_kv_proj(model, n, attr):
            continue
        parent = model.get_submodule(parent_name)
        base = getattr(parent, attr)
        if base is None:
            continue
        p = next(iter(list(base.parameters()) + list(base.buffers())))
        dev = p.device
        lw = LoRALinear(base, r, alpha, dropout, device=dev, init_mode=init_mode)
        setattr(parent, attr, lw)
        wrapped[n] = lw
    return wrapped


def lora_state_dict(wrapped, dtype=None):
    sd = OrderedDict()
    for n, m in wrapped.items():
        a, b = m.lora_A.detach(), m.lora_B.detach()
        if dtype is not None:
            a, b = a.to(dtype), b.to(dtype)
        # Always clone so CPU FP32 snapshots never alias live parameter storage
        sd[f"base_model.model.{n}.lora_A.weight"] = a.clone().contiguous().cpu()
        sd[f"base_model.model.{n}.lora_B.weight"] = b.clone().contiguous().cpu()
    return sd


def load_lora_state_dict(wrapped: Mapping[str, LoRALinear], state_dict_or_path, strict: bool = True) -> dict:
    """Load FP32/BF16 LoRA weights into `wrapped` in FP32 master precision."""
    if isinstance(state_dict_or_path, (str, os.PathLike)):
        from safetensors.torch import load_file
        sd = load_file(str(state_dict_or_path), device="cpu")
    else:
        sd = state_dict_or_path
    loaded_modules = 0
    missing = []
    used_keys = set()
    for n, m in wrapped.items():
        ka = f"base_model.model.{n}.lora_A.weight"
        kb = f"base_model.model.{n}.lora_B.weight"
        if ka not in sd or kb not in sd:
            missing.extend([k for k in (ka, kb) if k not in sd])
            continue
        ta, tb = sd[ka], sd[kb]
        if tuple(ta.shape) != tuple(m.lora_A.shape) or tuple(tb.shape) != tuple(m.lora_B.shape):
            raise ValueError(
                f"LoRA shape mismatch at {n}: ckpt A={tuple(ta.shape)}, B={tuple(tb.shape)} "
                f"vs model A={tuple(m.lora_A.shape)}, B={tuple(m.lora_B.shape)}"
            )
        with torch.no_grad():
            m.lora_A.copy_(ta.to(device=m.lora_A.device, dtype=torch.float32))
            m.lora_B.copy_(tb.to(device=m.lora_B.device, dtype=torch.float32))
        used_keys.add(ka)
        used_keys.add(kb)
        loaded_modules += 1
    unexpected = sorted(set(sd.keys()) - used_keys)
    if strict and (missing or unexpected):
        raise RuntimeError(f"LoRA state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    return {"loaded_modules": loaded_modules, "missing": missing, "unexpected": unexpected}


def check_export_keys(keys, global_layers=GLOBAL_LAYERS_31B, num_layers=60):
    """Return dict of checks for PEFT keys (expects the 800-tensor layout on 31B)."""
    bad, per = [], {}
    kv_on_global = []
    for k in keys:
        m = EXPORT_KEY_RE.match(k)
        if not m:
            bad.append(k)
            continue
        layer, blk, proj, ab = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        if (blk == "mlp") != (proj in ("gate", "up", "down")):
            bad.append(k)
        if proj in ("k", "v") and layer in global_layers:
            kv_on_global.append(k)
        per.setdefault(layer, set()).add(f"{proj}.{ab}")
    expect_total = 0
    for i in range(num_layers):
        expect_total += 2 * (5 if i in global_layers else 7)
    return {"n_keys": len(keys), "expected": expect_total, "bad_keys": bad[:10], "n_bad": len(bad),
            "kv_on_global": kv_on_global[:10], "layers_present": len(per)}


def fold_lora_pair_bf16(
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    s_train: float,
    s_out: float,
    wise_ft_lambda: float = 1.0,
    balance_norms: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Norm-balanced dynamic-range folding to BF16:
        c = (wise_ft_lambda * s_train) / s_out
        g = sqrt(||c * B||_F / max(||A||_F, 1e-12))
        B_exp = bf16((c / g) * B),  A_exp = bf16(g * A)
    Guarantees s_out * B_exp @ A_exp == wise_ft_lambda * s_train * B @ A + O(eps_bf16)
    while balancing ||B_exp||_F == ||A_exp||_F to prevent BF16 mantissa underflow.
    """
    if s_out <= 0:
        raise ValueError(f"s_out must be positive, got {s_out}")
    if wise_ft_lambda < 0:
        raise ValueError(f"wise_ft_lambda must be >= 0, got {wise_ft_lambda}")
    a = lora_A.detach().float()
    b = lora_B.detach().float()
    c = (float(wise_ft_lambda) * float(s_train)) / float(s_out)
    cb = b * c
    if not balance_norms:
        return a.to(torch.bfloat16).contiguous().cpu(), cb.to(torch.bfloat16).contiguous().cpu()
    cb_norm = float(torch.linalg.vector_norm(cb).item())
    if cb_norm <= 1e-30:
        # Step-0 / zero-delta guard: avoid 0/0 division while keeping A intact and B == 0.
        return (
            a.to(torch.bfloat16).contiguous().cpu(),
            torch.zeros_like(b, dtype=torch.bfloat16).contiguous().cpu(),
        )
    a_norm = max(float(torch.linalg.vector_norm(a).item()), 1e-12)
    g = math.sqrt(cb_norm / a_norm)
    b_exp = (cb / g).to(torch.bfloat16).contiguous().cpu()
    a_exp = (a * g).to(torch.bfloat16).contiguous().cpu()
    return a_exp, b_exp


def export_peft_bf16(
    wrapped: Mapping[str, LoRALinear],
    out_dir: str,
    base_model: str = "google/gemma-4-31B-it-qat-w4a16-ct",
    wise_ft_lambda: float = 1.0,
    target_alpha: int | None = None,
    balance_norms: bool = True,
) -> OrderedDict[str, torch.Tensor]:
    """Export wrapped LoRA modules to PEFT BF16 format (`use_rslora: false`) with
    norm-balanced dynamic-range folding."""
    from safetensors.torch import save_file

    name = os.path.basename(os.path.normpath(out_dir))
    assert "gemma4" not in name.lower(), "adapter dir name must not contain 'gemma4'"
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name), name
    first = next(iter(wrapped.values()))
    r = int(first.r)
    alpha_out = int(target_alpha) if target_alpha is not None else (2 * r)
    s_out = float(alpha_out) / float(r)

    sd = OrderedDict()
    for n, m in wrapped.items():
        if int(m.r) != r:
            raise ValueError(f"Heterogeneous LoRA ranks unsupported by vLLM v0.19.1: {m.r} != {r} at {n}")
        a_exp, b_exp = fold_lora_pair_bf16(
            m.lora_A,
            m.lora_B,
            s_train=m.scaling,
            s_out=s_out,
            wise_ft_lambda=wise_ft_lambda,
            balance_norms=balance_norms,
        )
        sd[f"base_model.model.{n}.lora_A.weight"] = a_exp
        sd[f"base_model.model.{n}.lora_B.weight"] = b_exp

    os.makedirs(out_dir, exist_ok=True)
    save_file(sd, os.path.join(out_dir, "adapter_model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(adapter_config_template(base_model, r, alpha_out), f, indent=2)
    return sd


def export_bf16_adapter(wrapped, out_dir, base_model, wise_ft_lambda: float = 1.0, balance_norms: bool = True):
    """Backward-compatible entry point used by probe.py and test_local.py."""
    first = next(iter(wrapped.values()))
    r = int(first.r)
    default_alpha = int(round(first.scaling * r))
    target_alpha = default_alpha if default_alpha == 2 * r else (2 * r)
    return export_peft_bf16(
        wrapped,
        out_dir=out_dir,
        base_model=base_model,
        wise_ft_lambda=wise_ft_lambda,
        target_alpha=target_alpha,
        balance_norms=balance_norms,
    )


# ----------------------------------------------------------------------------
# Chunked CE (legacy probe.py interface) + Selective Checkpointed Softcap CE & ASFT
# ----------------------------------------------------------------------------
def _ce_block(h, w, y, softcap):
    w_cast = w if w.dtype == h.dtype else w.to(h.dtype)
    logits = F.linear(h, w_cast).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits, y, reduction="sum")


def chunked_ce(h, y, w, softcap=None, chunk=1024):
    """h [N,H] (bf16/fp32), y [N] long, w [V,H]; mean CE over N rows (probe.py compatible)."""
    if h.shape[0] == 0:
        return h.float().sum() * 0.0
    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[0], chunk):
        hs, ys = h[s:s + chunk], y[s:s + chunk]
        if torch.is_grad_enabled() and hs.requires_grad:
            total = total + checkpoint(_ce_block, hs, w, ys, softcap, use_reentrant=False)
        else:
            total = total + _ce_block(hs, w, ys, softcap)
    return total / h.shape[0]


def extract_active_positions(
    labels: torch.Tensor,
    loss_weights: torch.Tensor | None = None,
    region_ids: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    kl_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Identify causal-shifted active positions (`labels[:, 1:] != -100` &
    `(weights > 0 | kl_mask > 0)` & `region_ids > 0` & not crossing a `doc_ids` boundary).

    Returns `(b_idx, pos_idx, act_y, act_w, act_r)` over `shift_hidden = hidden_states[:, :-1, :]`."""
    if labels.dim() == 1:
        labels = labels.unsqueeze(0)
    B, L = labels.shape
    dev = labels.device
    if L <= 1:
        empty_l = torch.empty((0,), dtype=torch.long, device=dev)
        empty_f = torch.empty((0,), dtype=torch.float32, device=dev)
        return empty_l, empty_l, empty_l, empty_f, empty_l

    shift_y = labels[:, 1:]
    if loss_weights is None:
        shift_w = (shift_y != -100).to(torch.float32)
    else:
        lw = loss_weights.unsqueeze(0) if loss_weights.dim() == 1 else loss_weights
        shift_w = lw[:, 1:].to(device=dev, dtype=torch.float32)

    if region_ids is None:
        shift_r = torch.where(shift_y != -100, torch.ones_like(shift_y), torch.zeros_like(shift_y))
    else:
        rg = region_ids.unsqueeze(0) if region_ids.dim() == 1 else region_ids
        shift_r = rg[:, 1:].to(device=dev, dtype=torch.long)

    if kl_mask is not None:
        km = kl_mask.unsqueeze(0) if kl_mask.dim() == 1 else kl_mask
        if km.dim() != 2 or int(km.shape[1]) != L:
            raise ValueError(f"kl_mask shape {tuple(kl_mask.shape)} incompatible with labels shape {(B, L)}")
        shift_km = km[:, 1:].to(device=dev, dtype=torch.float32)
        support = (shift_w > 0.0) | (shift_km > 0.0)
    else:
        support = shift_w > 0.0

    active = (shift_y != -100) & support & (shift_r > 0)
    if doc_ids is not None:
        di = doc_ids.unsqueeze(0) if doc_ids.dim() == 1 else doc_ids
        di = di.to(device=dev)
        if di.shape[0] == 1 and B > 1:
            di = di.expand(B, -1)
        active = active & (di[:, :-1] == di[:, 1:])

    idx = active.nonzero(as_tuple=False)
    if idx.numel() == 0:
        empty_l = torch.empty((0,), dtype=torch.long, device=dev)
        empty_f = torch.empty((0,), dtype=torch.float32, device=dev)
        return empty_l, empty_l, empty_l, empty_f, empty_l

    b_idx, pos_idx = idx[:, 0], idx[:, 1]
    return (
        b_idx,
        pos_idx,
        shift_y[b_idx, pos_idx].long(),
        shift_w[b_idx, pos_idx].float(),
        shift_r[b_idx, pos_idx].long(),
    )


def _weighted_logp_chunk_fn(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    w_c: torch.Tensor,
    softcap: float,
) -> torch.Tensor:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    y_logit = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)
    log_p = y_logit - log_z
    return (log_p * w_c).sum()


def selective_weighted_logprobs(
    hidden_states: torch.Tensor,
    w_logits: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor | None = None,
    softcap: float | None = DEFAULT_SOFTCAP,
    chunk: int = 512,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Slice ONLY `labels != -100` active hidden rows and compute checkpointed FP32
    softcapped weighted log-probabilities `sum_t w_t log pi(y_t | h_t)`.

    Returns `(weighted_logp_sum, weight_sum, n_active)`. Safe on `N_active == 0`
    (preserves autograd graph connection with zero gradient and zero division)."""
    if hidden_states.dim() == 2:
        hidden_states = hidden_states.unsqueeze(0)
    b_idx, pos_idx, act_y, act_w, _ = extract_active_positions(
        labels, loss_weights=loss_weights, region_ids=None, doc_ids=doc_ids
    )
    n_active = int(act_y.numel())
    if n_active == 0:
        zero_connected = hidden_states[:1, :1, :1].float().sum() * 0.0
        zero_w = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
        return zero_connected, zero_w, 0

    shift_h = hidden_states[:, :-1, :]
    act_h = shift_h[b_idx, pos_idx]
    sc = float(softcap) if softcap is not None else 0.0
    total_logp = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
    for s in range(0, n_active, chunk):
        e = min(n_active, s + chunk)
        hc, yc, wc = act_h[s:e], act_y[s:e], act_w[s:e]
        if torch.is_grad_enabled() and (hc.requires_grad or w_logits.requires_grad):
            blk = checkpoint(_weighted_logp_chunk_fn, hc, w_logits, yc, wc, sc, use_reentrant=False)
        else:
            blk = _weighted_logp_chunk_fn(hc, w_logits, yc, wc, sc)
        total_logp = total_logp + blk
    return total_logp, act_w.sum(), n_active


@torch.no_grad()
def precompute_active_ref_topk(
    act_h_ref: torch.Tensor,
    w_logits: torch.Tensor,
    softcap: float = DEFAULT_SOFTCAP,
    top_k: int = 32,
    chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 softcapped Top-K reference `(top_ids [N, K], top_logp [N, K])`
    on active reference hidden states `act_h_ref [N, H]` without materialising `[N, V]`."""
    n = act_h_ref.shape[0]
    k_eff = min(int(top_k), int(w_logits.shape[0]))
    if n == 0:
        return (
            torch.empty((0, k_eff), dtype=torch.int32, device=act_h_ref.device),
            torch.empty((0, k_eff), dtype=torch.float32, device=act_h_ref.device),
        )
    ids_out, logp_out = [], []
    sc = float(softcap) if softcap is not None else 0.0
    for s in range(0, n, chunk):
        hc = act_h_ref[s:s + chunk]
        w_cast = w_logits if w_logits.dtype == hc.dtype else w_logits.to(hc.dtype)
        logits = F.linear(hc, w_cast).float()
        if sc > 0.0:
            logits = torch.tanh(logits / sc) * sc
        log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
        top_vals, top_ids = torch.topk(logits, k=k_eff, dim=-1)
        ids_out.append(top_ids.to(torch.int32))
        logp_out.append(top_vals - log_z)
    return torch.cat(ids_out, dim=0), torch.cat(logp_out, dim=0)


def _topk_tail_forward_kl(
    logits_pol: torch.Tensor,
    log_z_pol: torch.Tensor,
    ref_top_ids: torch.Tensor,
    ref_top_logp: torch.Tensor,
    ref_tail_logp_exact: torch.Tensor | None = None,
) -> torch.Tensor:
    """NaN-proof Top-K + Tail bucketed forward KL `D_KL(pi_0 || pi_theta)` in FP32.

    Uses `logsumexp` over `-inf`-scattered tail logits on the policy side so `log p_theta_tail`
    NEVER suffers `1 - sum(exp)` catastrophic cancellation or `log(0) -> NaN` under `softcap=30.0`."""
    V = logits_pol.shape[-1]
    K = ref_top_ids.shape[-1]
    top_ids_long = ref_top_ids.long()
    pol_top_logp = logits_pol.gather(-1, top_ids_long) - log_z_pol.unsqueeze(-1)

    ref_lp = ref_top_logp.float()
    if ref_tail_logp_exact is None:
        # Offline cached top-K logprobs (may come from FP16): guard against sum(exp) > 1.0.
        log_sum_top = torch.logsumexp(ref_lp, dim=-1, keepdim=True)
        ref_lp = ref_lp - log_sum_top.clamp(min=0.0)

    p0_top = ref_lp.exp()
    top_term = (p0_top * (ref_lp - pol_top_logp)).sum(dim=-1)

    if K >= V:
        return top_term.clamp(min=0.0)

    # Exact policy tail log-probability via logsumexp on non-top-K logits (strictly finite!).
    tail_logits_pol = logits_pol.scatter(1, top_ids_long, float("-inf"))
    pol_tail_logp = torch.logsumexp(tail_logits_pol, dim=-1) - log_z_pol

    if ref_tail_logp_exact is not None:
        p0_tail = ref_tail_logp_exact.exp()
        safe_ref_tail_lp = torch.where(p0_tail > 1e-20, ref_tail_logp_exact, torch.zeros_like(ref_tail_logp_exact))
        tail_term = torch.where(
            p0_tail > 1e-20,
            p0_tail * (safe_ref_tail_lp - pol_tail_logp),
            torch.zeros_like(p0_tail),
        )
    else:
        p0_tail = (1.0 - p0_top.sum(dim=-1)).clamp(min=0.0)
        safe_p0_tail = p0_tail.clamp(min=1e-12)
        safe_ref_tail_lp = safe_p0_tail.log()
        tail_term = torch.where(
            p0_tail > 1e-12,
            p0_tail * (safe_ref_tail_lp - pol_tail_logp),
            torch.zeros_like(p0_tail),
        )

    return (top_term + tail_term).clamp(min=0.0)


def _asft_chunk_WithOnlineRef(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    w_c: torch.Tensor,
    r_c: torch.Tensor,
    h_ref_c: torch.Tensor,
    softcap: float,
    top_k: int,
    beta_thought: float,
    beta_action: float,
    region_weight_struct: float = 1.0,
    region_weight_thought: float = 1.0,
    region_weight_action: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    log_p_y = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1) - log_z
    nll_y = -log_p_y
    p_y_det = log_p_y.detach().exp()
    is_top1 = logits.detach().argmax(dim=-1) == y_c

    with torch.no_grad():
        w_ref = w_logits if w_logits.dtype == h_ref_c.dtype else w_logits.to(h_ref_c.dtype)
        logits_ref = F.linear(h_ref_c, w_ref).float()
        if softcap > 0.0:
            logits_ref = torch.tanh(logits_ref / softcap) * softcap
        log_z_ref = torch.logsumexp(logits_ref, dim=-1)
        k_eff = min(int(top_k), int(logits_ref.shape[-1]))
        top_vals_ref, top_ids = torch.topk(logits_ref, k=k_eff, dim=-1)
        ref_top_logp = top_vals_ref - log_z_ref.unsqueeze(-1)
        if k_eff < logits_ref.shape[-1]:
            tail_logits_ref = logits_ref.scatter(1, top_ids, float("-inf"))
            ref_tail_logp = torch.logsumexp(tail_logits_ref, dim=-1) - log_z_ref
        else:
            ref_tail_logp = None

    kl_t = _topk_tail_forward_kl(logits, log_z, top_ids, ref_top_logp, ref_tail_logp_exact=ref_tail_logp)
    loss_t = _combine_regional_asft(
        nll_y,
        p_y_det,
        is_top1,
        kl_t,
        r_c,
        beta_thought,
        beta_action,
        has_kl=True,
        region_weight_struct=region_weight_struct,
        region_weight_thought=region_weight_thought,
        region_weight_action=region_weight_action,
    )
    return (w_c * loss_t).sum(), (w_c * nll_y.detach()).sum(), (w_c * kl_t.detach()).sum()


def _asft_chunk_WithCachedRef(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    w_c: torch.Tensor,
    r_c: torch.Tensor,
    ref_top_ids_c: torch.Tensor,
    ref_top_logp_c: torch.Tensor,
    softcap: float,
    beta_thought: float,
    beta_action: float,
    region_weight_struct: float = 1.0,
    region_weight_thought: float = 1.0,
    region_weight_action: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    log_p_y = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1) - log_z
    nll_y = -log_p_y
    p_y_det = log_p_y.detach().exp()
    is_top1 = logits.detach().argmax(dim=-1) == y_c

    kl_t = _topk_tail_forward_kl(logits, log_z, ref_top_ids_c, ref_top_logp_c, ref_tail_logp_exact=None)
    loss_t = _combine_regional_asft(
        nll_y,
        p_y_det,
        is_top1,
        kl_t,
        r_c,
        beta_thought,
        beta_action,
        has_kl=True,
        region_weight_struct=region_weight_struct,
        region_weight_thought=region_weight_thought,
        region_weight_action=region_weight_action,
    )
    return (w_c * loss_t).sum(), (w_c * nll_y.detach()).sum(), (w_c * kl_t.detach()).sum()


def _asft_chunk_NoRef(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    w_c: torch.Tensor,
    r_c: torch.Tensor,
    softcap: float,
    region_weight_struct: float = 1.0,
    region_weight_thought: float = 1.0,
    region_weight_action: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    log_p_y = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1) - log_z
    nll_y = -log_p_y
    p_y_det = log_p_y.detach().exp()
    is_top1 = logits.detach().argmax(dim=-1) == y_c
    kl_zero = torch.zeros_like(nll_y)
    loss_t = _combine_regional_asft(
        nll_y,
        p_y_det,
        is_top1,
        kl_zero,
        r_c,
        0.0,
        0.0,
        has_kl=False,
        region_weight_struct=region_weight_struct,
        region_weight_thought=region_weight_thought,
        region_weight_action=region_weight_action,
    )
    return (w_c * loss_t).sum(), (w_c * nll_y.detach()).sum(), torch.zeros((), dtype=torch.float32, device=h_c.device)


def _combine_regional_asft(
    nll_y: torch.Tensor,
    p_y_det: torch.Tensor,
    is_top1: torch.Tensor,
    kl_t: torch.Tensor,
    r_c: torch.Tensor,
    beta_thought: float,
    beta_action: float,
    has_kl: bool,
    region_weight_struct: float = 1.0,
    region_weight_thought: float = 1.0,
    region_weight_action: float = 1.0,
) -> torch.Tensor:
    """Region-specific ASFT token loss:
      * region == 1 (struct)       : region_weight_struct * pure CE (dyn = 1.0, beta = 0.0)
      * region == 2 (thought_body) : (1 - beta_thought) * region_weight_thought * sg(clip(p_theta(y), 0.05, 0.85)) * CE
                                     + beta_thought * KL (un-attenuated KL anchor!)
      * region == 3 (action)       : (1 - beta_action) * region_weight_action * dyn_action * CE
                                     + beta_action * KL (when argmax == y and p > 0.92, dyn_action decays 1.0 -> 0.2)
    """
    ones = torch.ones_like(p_y_det)
    zeros = torch.zeros_like(p_y_det)

    # Region 2: thought_body noise-suppressed dynamic weight in [0.05, 0.85]
    dyn_thought = p_y_det.clamp(min=0.05, max=0.85)

    # Region 3: action high-confidence soft saturation (1.0 at p<=0.92 -> 0.2 at p=1.0 when argmax==y)
    over_conf = ((p_y_det - 0.92) / 0.08).clamp(min=0.0, max=1.0)
    dyn_action = torch.where(is_top1 & (p_y_det > 0.92), 1.0 - 0.8 * over_conf, ones)

    dyn = torch.where(r_c == 2, dyn_thought, torch.where(r_c == 3, dyn_action, ones))
    if (
        float(region_weight_struct) == 1.0
        and float(region_weight_thought) == 1.0
        and float(region_weight_action) == 1.0
    ):
        ce_mult = ones
    else:
        rw1 = torch.full_like(p_y_det, float(region_weight_struct))
        rw2 = torch.full_like(p_y_det, float(region_weight_thought))
        rw3 = torch.full_like(p_y_det, float(region_weight_action))
        ce_mult = torch.where(r_c == 2, rw2, torch.where(r_c == 3, rw3, rw1))

    if not has_kl:
        return ce_mult * dyn * nll_y

    bt = torch.full_like(p_y_det, float(beta_thought))
    ba = torch.full_like(p_y_det, float(beta_action))
    beta = torch.where(r_c == 2, bt, torch.where(r_c == 3, ba, zeros))
    return (1.0 - beta) * ce_mult * dyn * nll_y + beta * kl_t


def selective_asft_loss(
    hidden_states: torch.Tensor,
    w_logits: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor | None = None,
    region_ids: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    h_ref_active: torch.Tensor | None = None,
    ref_top_ids: torch.Tensor | None = None,
    ref_top_logp: torch.Tensor | None = None,
    softcap: float | None = DEFAULT_SOFTCAP,
    top_k: int = 32,
    beta_thought: float = 0.12,
    beta_action: float = 0.06,
    chunk: int = 512,
    region_weight_struct: float = 1.0,
    region_weight_thought: float = 1.0,
    region_weight_action: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Selective Checkpointed Weighted Softcap CE & Regional ASFT Loss.

    Slices ONLY `labels != -100` active rows (saving all `-100` 262k projections),
    wraps each row chunk in `checkpoint(..., use_reentrant=False)`, and returns
    `(weighted_loss_sum, weight_sum, metrics_dict)`."""
    if hidden_states.dim() == 2:
        hidden_states = hidden_states.unsqueeze(0)
    b_idx, pos_idx, act_y, act_w, act_r = extract_active_positions(
        labels, loss_weights=loss_weights, region_ids=region_ids, doc_ids=doc_ids
    )
    n_active = int(act_y.numel())
    dev = hidden_states.device
    if n_active == 0:
        zero_connected = hidden_states[:1, :1, :1].float().sum() * 0.0
        zero_w = torch.zeros((), dtype=torch.float32, device=dev)
        return zero_connected, zero_w, {"n_active": 0, "nll_sum": 0.0, "kl_sum": 0.0}

    shift_h = hidden_states[:, :-1, :]
    act_h = shift_h[b_idx, pos_idx]

    if h_ref_active is not None and h_ref_active.dim() == 3:
        h_ref_active = h_ref_active[:, :-1, :][b_idx, pos_idx]
    if h_ref_active is not None and h_ref_active.shape[0] != n_active:
        raise ValueError(f"h_ref_active rows {h_ref_active.shape[0]} != n_active {n_active}")
    if ref_top_ids is not None and ref_top_ids.shape[0] != n_active:
        raise ValueError(f"ref_top_ids rows {ref_top_ids.shape[0]} != n_active {n_active}")
    if ref_top_logp is not None and ref_top_logp.shape[0] != n_active:
        raise ValueError(f"ref_top_logp rows {ref_top_logp.shape[0]} != n_active {n_active}")

    sc = float(softcap) if softcap is not None else 0.0
    rw_s = float(region_weight_struct)
    rw_t = float(region_weight_thought)
    rw_a = float(region_weight_action)
    use_ckpt = torch.is_grad_enabled() and (act_h.requires_grad or w_logits.requires_grad)

    total_loss = torch.zeros((), dtype=torch.float32, device=dev)
    total_nll = torch.zeros((), dtype=torch.float32, device=dev)
    total_kl = torch.zeros((), dtype=torch.float32, device=dev)

    for s in range(0, n_active, chunk):
        e = min(n_active, s + chunk)
        hc, yc, wc, rc = act_h[s:e], act_y[s:e], act_w[s:e], act_r[s:e]
        if h_ref_active is not None:
            href_c = h_ref_active[s:e].detach()
            if use_ckpt:
                l_blk, nll_blk, kl_blk = checkpoint(
                    _asft_chunk_WithOnlineRef,
                    hc, w_logits, yc, wc, rc, href_c, sc, int(top_k), float(beta_thought), float(beta_action),
                    rw_s, rw_t, rw_a,
                    use_reentrant=False,
                )
            else:
                l_blk, nll_blk, kl_blk = _asft_chunk_WithOnlineRef(
                    hc, w_logits, yc, wc, rc, href_c, sc, int(top_k), float(beta_thought), float(beta_action),
                    rw_s, rw_t, rw_a,
                )
        elif ref_top_ids is not None and ref_top_logp is not None:
            tids_c = ref_top_ids[s:e].to(device=dev)
            tlp_c = ref_top_logp[s:e].to(device=dev)
            if use_ckpt:
                l_blk, nll_blk, kl_blk = checkpoint(
                    _asft_chunk_WithCachedRef,
                    hc, w_logits, yc, wc, rc, tids_c, tlp_c, sc, float(beta_thought), float(beta_action),
                    rw_s, rw_t, rw_a,
                    use_reentrant=False,
                )
            else:
                l_blk, nll_blk, kl_blk = _asft_chunk_WithCachedRef(
                    hc, w_logits, yc, wc, rc, tids_c, tlp_c, sc, float(beta_thought), float(beta_action),
                    rw_s, rw_t, rw_a,
                )
        else:
            if use_ckpt:
                l_blk, nll_blk, kl_blk = checkpoint(
                    _asft_chunk_NoRef, hc, w_logits, yc, wc, rc, sc, rw_s, rw_t, rw_a, use_reentrant=False
                )
            else:
                l_blk, nll_blk, kl_blk = _asft_chunk_NoRef(hc, w_logits, yc, wc, rc, sc, rw_s, rw_t, rw_a)
        total_loss = total_loss + l_blk
        total_nll = total_nll + nll_blk
        total_kl = total_kl + kl_blk

    w_sum = act_w.sum()
    return total_loss, w_sum, {
        "n_active": n_active,
        "nll_sum": float(total_nll.item()),
        "kl_sum": float(total_kl.item()),
    }


@torch.no_grad()
def forward_base_active_hidden(
    lm: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor | None = None,
    region_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run zero-VRAM online base reference forward (`LoRALinear.enabled = False`, `no_grad`)
    and slice ONLY `h_ref[active]` (`~42 MiB` BF16 at 4k active tokens on 31B)."""
    b_idx, pos_idx, act_y, _, _ = extract_active_positions(
        labels, loss_weights=loss_weights, region_ids=region_ids, doc_ids=doc_ids
    )
    if act_y.numel() == 0:
        return torch.empty((0, lm.config.hidden_size), dtype=torch.bfloat16, device=input_ids.device)
    was_training = lm.training
    lm.train(False)
    try:
        with lora_disabled(lm):
            kw = {}
            if doc_ids is not None:
                kw["doc_ids"] = doc_ids
            h_ref = lm(
                input_ids=input_ids,
                attention_mask={"full_attention": None, "sliding_attention": None},
                position_ids=position_ids,
                use_cache=False,
                **kw,
            ).last_hidden_state
            act_h_ref = h_ref[:, :-1, :][b_idx, pos_idx].detach().clone()
            del h_ref
            return act_h_ref
    finally:
        lm.train(was_training)


# ----------------------------------------------------------------------------
# Semi-Online RL (Dr.GRPO Clip-Higher & GSPO Sequence-Clipped + Regional KL)
# ----------------------------------------------------------------------------
@torch.no_grad()
def forward_active_hidden(
    lm: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor | None = None,
    region_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    disable_lora: bool = False,
    kl_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run no_grad forward (with current LoRA enabled OR disabled) and slice ONLY active hidden states."""
    b_idx, pos_idx, act_y, _, _ = extract_active_positions(
        labels, loss_weights=loss_weights, region_ids=region_ids, doc_ids=doc_ids, kl_mask=kl_mask
    )
    if act_y.numel() == 0:
        return torch.empty((0, lm.config.hidden_size), dtype=torch.bfloat16, device=input_ids.device)
    was_training = lm.training
    lm.train(False)
    ctx = lora_disabled(lm) if disable_lora else contextlib.nullcontext()
    try:
        with ctx:
            kw = {}
            if doc_ids is not None:
                kw["doc_ids"] = doc_ids
            h_out = lm(
                input_ids=input_ids,
                attention_mask={"full_attention": None, "sliding_attention": None},
                position_ids=position_ids,
                use_cache=False,
                **kw,
            ).last_hidden_state
            act_h = h_out[:, :-1, :][b_idx, pos_idx].detach().clone()
            del h_out
            return act_h
    finally:
        lm.train(was_training)


@torch.no_grad()
def precompute_active_policy_logprobs(
    act_h: torch.Tensor,
    w_logits: torch.Tensor,
    act_y: torch.Tensor,
    softcap: float | None = DEFAULT_SOFTCAP,
    chunk: int = 512,
) -> torch.Tensor:
    """Compute exact FP32 softcapped per-token `log pi(y_t | h_t)` on active rows without materialising `[N, V]`."""
    n = int(act_h.shape[0])
    if n == 0:
        return torch.empty((0,), dtype=torch.float32, device=act_h.device)
    if int(act_y.shape[0]) != n:
        raise ValueError(f"act_y rows {act_y.shape[0]} != act_h rows {n}")
    sc = float(softcap) if softcap is not None else 0.0
    out: list[torch.Tensor] = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        hc = act_h[s:e]
        yc = act_y[s:e]
        w_cast = w_logits if w_logits.dtype == hc.dtype else w_logits.to(hc.dtype)
        logits = F.linear(hc, w_cast).float()
        if sc > 0.0:
            logits = torch.tanh(logits / sc) * sc
        log_z = torch.logsumexp(logits, dim=-1)
        log_p = logits.gather(-1, yc.unsqueeze(-1)).squeeze(-1) - log_z
        out.append(log_p)
    return torch.cat(out, dim=0)


@torch.no_grad()
def precompute_active_ref_topk_with_tail(
    act_h_ref: torch.Tensor,
    w_logits: torch.Tensor,
    softcap: float | None = DEFAULT_SOFTCAP,
    top_k: int = 32,
    chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute exact FP32 softcapped Top-K `(top_ids [N, K], top_logp [N, K], tail_logp [N])`
    using `-inf`-scattered `logsumexp` for the tail so KL == 0.0 identically when `pi_theta == pi_ref`."""
    n = int(act_h_ref.shape[0])
    v_size = int(w_logits.shape[0])
    k_eff = min(int(top_k), v_size)
    has_tail = k_eff < v_size
    if n == 0:
        return (
            torch.empty((0, k_eff), dtype=torch.int32, device=act_h_ref.device),
            torch.empty((0, k_eff), dtype=torch.float32, device=act_h_ref.device),
            torch.empty((0,), dtype=torch.float32, device=act_h_ref.device) if has_tail else None,
        )
    ids_out, logp_out, tail_out = [], [], []
    sc = float(softcap) if softcap is not None else 0.0
    for s in range(0, n, chunk):
        hc = act_h_ref[s:s + chunk]
        w_cast = w_logits if w_logits.dtype == hc.dtype else w_logits.to(hc.dtype)
        logits = F.linear(hc, w_cast).float()
        if sc > 0.0:
            logits = torch.tanh(logits / sc) * sc
        log_z = torch.logsumexp(logits, dim=-1)
        top_vals, top_ids = torch.topk(logits, k=k_eff, dim=-1)
        ids_out.append(top_ids.to(torch.int32))
        logp_out.append(top_vals - log_z.unsqueeze(-1))
        if has_tail:
            tail_logits = logits.scatter(1, top_ids, float("-inf"))
            tail_out.append(torch.logsumexp(tail_logits, dim=-1) - log_z)
    return (
        torch.cat(ids_out, dim=0),
        torch.cat(logp_out, dim=0),
        torch.cat(tail_out, dim=0) if has_tail else None,
    )


def _slice_optional_active_1d(
    t: torch.Tensor | None,
    b_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    n_active: int,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    name: str,
    default_fill: float | None = None,
) -> torch.Tensor:
    if t is None:
        if default_fill is None:
            raise ValueError(f"{name} is required")
        return torch.full((n_active,), float(default_fill), dtype=torch.float32, device=device)
    if t.dim() == 1 and int(t.shape[0]) == n_active and not (
        batch_size == 1 and int(t.shape[0]) == seq_len and n_active == seq_len
    ):
        return t.to(device=device, dtype=torch.float32)
    t2 = t.unsqueeze(0) if t.dim() == 1 else t
    if t2.dim() == 2 and int(t2.shape[1]) == seq_len and int(t2.shape[0]) == batch_size:
        return t2[:, 1:][b_idx, pos_idx].to(device=device, dtype=torch.float32)
    if t.dim() == 1 and int(t.shape[0]) == n_active:
        return t.to(device=device, dtype=torch.float32)
    raise ValueError(
        f"{name} shape {tuple(t.shape)} incompatible with n_active={n_active} or [B={batch_size}, L={seq_len}]"
    )


def _drgrpo_chunk_with_ref(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    m_c: torch.Tensor,
    kl_m_c: torch.Tensor,
    r_c: torch.Tensor,
    old_lp_c: torch.Tensor,
    tis_w_c: torch.Tensor,
    ref_top_ids_c: torch.Tensor,
    ref_top_lp_c: torch.Tensor,
    ref_tail_lp_c: torch.Tensor,
    has_tail: bool,
    adv: float,
    softcap: float,
    eps_low: float,
    eps_high: float,
    beta_struct: float,
    beta_thought: float,
    beta_action: float,
    use_cispo: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    log_p = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1) - log_z

    log_ratio = (log_p - old_lp_c).clamp(min=-10.0, max=10.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(min=1.0 - eps_low, max=1.0 + eps_high)
    if use_cispo:
        # MiniMax-M1 CISPO: stop-gradient clipped IS weight keeps bounded grad on OOB tokens
        pg_t = -tis_w_c * clipped.detach() * adv * log_p
    else:
        surr1 = ratio * adv
        surr2 = clipped * adv
        pg_t = -tis_w_c * torch.minimum(surr1, surr2)

    tail_arg = ref_tail_lp_c if has_tail else None
    kl_t = _topk_tail_forward_kl(logits, log_z, ref_top_ids_c, ref_top_lp_c, ref_tail_logp_exact=tail_arg)
    bs = torch.full_like(kl_t, float(beta_struct))
    bt = torch.full_like(kl_t, float(beta_thought))
    ba = torch.full_like(kl_t, float(beta_action))
    beta = torch.where(r_c == 2, bt, torch.where(r_c == 3, ba, bs))

    pg_sum = (m_c * pg_t).sum()
    kl_loss_sum = (kl_m_c * beta * kl_t).sum()
    kl_raw_sum = (kl_m_c * kl_t.detach()).sum()
    pg_kl_raw_sum = (m_c * kl_t.detach()).sum()
    r_det = ratio.detach()
    pg_bool = m_c > 0.0
    pg_f = pg_bool.float()
    pg_tok_cnt = pg_f.sum()
    oob_bool = ((r_det < (1.0 - eps_low)) | (r_det > (1.0 + eps_high))) & pg_bool
    oob_cnt = oob_bool.float().sum()
    if use_cispo:
        act_clip_cnt = oob_cnt if adv != 0.0 else torch.zeros((), dtype=torch.float32, device=h_c.device)
    elif adv > 0.0:
        act_clip_cnt = ((r_det > (1.0 + eps_high)) & pg_bool).float().sum()
    elif adv < 0.0:
        act_clip_cnt = ((r_det < (1.0 - eps_low)) & pg_bool).float().sum()
    else:
        act_clip_cnt = torch.zeros((), dtype=torch.float32, device=h_c.device)
    ratio_sum = (r_det * pg_f).sum()
    max_err = torch.where(pg_bool, (r_det - 1.0).abs(), torch.zeros_like(r_det)).max()
    max_tok_lr = (log_p.detach() - old_lp_c).abs().max()
    return pg_sum, kl_loss_sum, kl_raw_sum, pg_kl_raw_sum, pg_tok_cnt, oob_cnt, act_clip_cnt, ratio_sum, max_err, max_tok_lr


def _drgrpo_chunk_no_ref(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    m_c: torch.Tensor,
    old_lp_c: torch.Tensor,
    tis_w_c: torch.Tensor,
    adv: float,
    softcap: float,
    eps_low: float,
    eps_high: float,
    use_cispo: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    log_p = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1) - log_z

    log_ratio = (log_p - old_lp_c).clamp(min=-10.0, max=10.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(min=1.0 - eps_low, max=1.0 + eps_high)
    if use_cispo:
        pg_t = -tis_w_c * clipped.detach() * adv * log_p
    else:
        pg_t = -tis_w_c * torch.minimum(ratio * adv, clipped * adv)

    zero = torch.zeros((), dtype=torch.float32, device=h_c.device)
    pg_sum = (m_c * pg_t).sum()
    r_det = ratio.detach()
    pg_bool = m_c > 0.0
    pg_f = pg_bool.float()
    pg_tok_cnt = pg_f.sum()
    oob_cnt = (((r_det < (1.0 - eps_low)) | (r_det > (1.0 + eps_high))) & pg_bool).float().sum()
    if use_cispo:
        act_clip_cnt = oob_cnt if adv != 0.0 else zero
    elif adv > 0.0:
        act_clip_cnt = ((r_det > (1.0 + eps_high)) & pg_bool).float().sum()
    elif adv < 0.0:
        act_clip_cnt = ((r_det < (1.0 - eps_low)) & pg_bool).float().sum()
    else:
        act_clip_cnt = zero
    ratio_sum = (r_det * pg_f).sum()
    max_err = torch.where(pg_bool, (r_det - 1.0).abs(), torch.zeros_like(r_det)).max()
    max_tok_lr = (log_p.detach() - old_lp_c).abs().max()
    return pg_sum, zero, zero, pg_tok_cnt, oob_cnt, act_clip_cnt, ratio_sum, max_err, max_tok_lr


def _gspo_chunk_with_ref(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    m_c: torch.Tensor,
    kl_m_c: torch.Tensor,
    r_c: torch.Tensor,
    old_lp_c: torch.Tensor,
    ref_top_ids_c: torch.Tensor,
    ref_top_lp_c: torch.Tensor,
    ref_tail_lp_c: torch.Tensor,
    has_tail: bool,
    softcap: float,
    beta_struct: float,
    beta_thought: float,
    beta_action: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    log_p = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1) - log_z

    raw_delta = log_p - old_lp_c
    delta_lp_sum = (m_c * raw_delta).sum()
    max_tok_lr = raw_delta.detach().abs().max()
    tail_arg = ref_tail_lp_c if has_tail else None
    kl_t = _topk_tail_forward_kl(logits, log_z, ref_top_ids_c, ref_top_lp_c, ref_tail_logp_exact=tail_arg)
    bs = torch.full_like(kl_t, float(beta_struct))
    bt = torch.full_like(kl_t, float(beta_thought))
    ba = torch.full_like(kl_t, float(beta_action))
    beta = torch.where(r_c == 2, bt, torch.where(r_c == 3, ba, bs))
    kl_loss_sum = (kl_m_c * beta * kl_t).sum()
    kl_raw_sum = (kl_m_c * kl_t.detach()).sum()
    pg_kl_raw_sum = (m_c * kl_t.detach()).sum()
    return delta_lp_sum, kl_loss_sum, kl_raw_sum, pg_kl_raw_sum, max_tok_lr


def _gspo_chunk_no_ref(
    h_c: torch.Tensor,
    w_logits: torch.Tensor,
    y_c: torch.Tensor,
    m_c: torch.Tensor,
    old_lp_c: torch.Tensor,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_cast = w_logits if w_logits.dtype == h_c.dtype else w_logits.to(h_c.dtype)
    logits = F.linear(h_c, w_cast).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    log_z = torch.logsumexp(logits, dim=-1)
    log_p = logits.gather(-1, y_c.unsqueeze(-1)).squeeze(-1) - log_z

    raw_delta = log_p - old_lp_c
    delta_lp_sum = (m_c * raw_delta).sum()
    max_tok_lr = raw_delta.detach().abs().max()
    zero = torch.zeros((), dtype=torch.float32, device=h_c.device)
    return delta_lp_sum, zero, zero, max_tok_lr


def selective_rl_loss(
    hidden_states: torch.Tensor,
    w_logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    region_ids: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantage: float,
    *,
    algo: str = "drgrpo",
    kl_mask: torch.Tensor | None = None,
    tis_weights: torch.Tensor | None = None,
    ref_top_ids: torch.Tensor | None = None,
    ref_top_logp: torch.Tensor | None = None,
    ref_tail_logp: torch.Tensor | None = None,
    softcap: float | None = DEFAULT_SOFTCAP,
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
    chunk: int = 512,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Memory-safe chunked checkpointed Semi-Online RL loss (Dr.GRPO, CISPO, or GSPO) with Regional Forward KL.

    Contract: expects single-trajectory input `B == 1` (since `advantage` is scalar per trajectory).

    Decoupled PG vs KL mask:
      * `loss_mask` weights the policy-gradient term (may include negative damping `neg_thought_mult`,
        `neg_action_mult`, and per-group negative active-weight cap `s_i`).
      * `kl_mask` (optional; defaults to `loss_mask` for backward compatibility) weights the regional
        forward KL penalty and `fixed_mask_kl` health metric so negative PG attenuation NEVER weakens
        KL drift restraint on long failed trajectories!
    """
    algo_norm = str(algo).strip().lower()
    if algo_norm not in ("drgrpo", "gspo", "cispo"):
        raise ValueError(f"Unsupported RL algo={algo!r}; expected 'drgrpo', 'cispo', or 'gspo'")
    if hidden_states.dim() == 2:
        hidden_states = hidden_states.unsqueeze(0)
    B, L, _ = hidden_states.shape
    if B != 1:
        raise ValueError(f"selective_rl_loss requires single-trajectory B==1 (got B={B} with scalar advantage)")
    dev = hidden_states.device

    kl_mask_for_union = (
        kl_mask
        if (kl_mask is not None and int(kl_mask.shape[-1]) == L and (kl_mask.dim() == 1 or int(kl_mask.shape[0]) == B))
        else None
    )
    b_idx, pos_idx, act_y, act_m, act_r = extract_active_positions(
        labels, loss_weights=loss_mask, region_ids=region_ids, doc_ids=doc_ids, kl_mask=kl_mask_for_union
    )
    n_active = int(act_y.numel())
    if n_active == 0:
        zero_connected = hidden_states[:1, :1, :1].float().sum() * 0.0
        return zero_connected, {
            "algo": algo_norm,
            "n_active": 0,
            "n_pg_active": 0,
            "pg_seq_count": 0,
            "weight_sum": 0.0,
            "kl_weight_sum": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "mean_kl": 0.0,
            "fixed_mask_kl": 0.0,
            "pg_weighted_kl": 0.0,
            "clip_count": 0.0,
            "active_clip_count": 0.0,
            "clip_frac": 0.0,
            "active_clip_frac": 0.0,
            "mean_ratio": 1.0,
            "max_abs_ratio_minus_1": 0.0,
            "max_abs_token_log_ratio": 0.0,
        }

    act_kl_m = (
        _slice_optional_active_1d(kl_mask, b_idx, pos_idx, n_active, L, B, dev, "kl_mask", default_fill=None)
        if kl_mask is not None
        else act_m
    )
    act_old_lp = _slice_optional_active_1d(
        old_logprobs, b_idx, pos_idx, n_active, L, B, dev, "old_logprobs", default_fill=None
    )
    act_tis_w = _slice_optional_active_1d(
        tis_weights, b_idx, pos_idx, n_active, L, B, dev, "tis_weights", default_fill=1.0
    )

    has_ref = ref_top_ids is not None and ref_top_logp is not None
    if has_ref:
        if int(ref_top_ids.shape[0]) != n_active or int(ref_top_logp.shape[0]) != n_active:
            raise ValueError(
                f"ref_top_ids/logp rows ({ref_top_ids.shape[0]}, {ref_top_logp.shape[0]}) != n_active {n_active}"
            )
        if ref_tail_logp is not None and int(ref_tail_logp.shape[0]) != n_active:
            raise ValueError(f"ref_tail_logp rows {ref_tail_logp.shape[0]} != n_active {n_active}")

    shift_h = hidden_states[:, :-1, :]
    act_h = shift_h[b_idx, pos_idx]
    sc = float(softcap) if softcap is not None else 0.0
    adv_f = float(advantage)
    use_ckpt = torch.is_grad_enabled() and (act_h.requires_grad or w_logits.requires_grad)
    w_sum = float(act_m.sum().item())
    kl_w_sum = float(act_kl_m.sum().item())

    if algo_norm in ("drgrpo", "cispo"):
        use_cispo = (algo_norm == "cispo")
        pg_sum = torch.zeros((), dtype=torch.float32, device=dev)
        kl_loss_sum = torch.zeros((), dtype=torch.float32, device=dev)
        kl_raw_sum = torch.zeros((), dtype=torch.float32, device=dev)
        pg_kl_raw_sum = torch.zeros((), dtype=torch.float32, device=dev)
        pg_tok_sum = torch.zeros((), dtype=torch.float32, device=dev)
        oob_clip_cnt = torch.zeros((), dtype=torch.float32, device=dev)
        act_clip_cnt = torch.zeros((), dtype=torch.float32, device=dev)
        ratio_sum = torch.zeros((), dtype=torch.float32, device=dev)
        max_abs_err = torch.zeros((), dtype=torch.float32, device=dev)
        max_tok_lr = torch.zeros((), dtype=torch.float32, device=dev)

        for s in range(0, n_active, chunk):
            e = min(n_active, s + chunk)
            hc = act_h[s:e]
            yc = act_y[s:e]
            mc = act_m[s:e]
            kmc = act_kl_m[s:e]
            rc = act_r[s:e]
            olpc = act_old_lp[s:e]
            tisc = act_tis_w[s:e]
            if has_ref:
                tids_c = ref_top_ids[s:e].to(device=dev)
                tlp_c = ref_top_logp[s:e].to(device=dev)
                has_tail = ref_tail_logp is not None
                tail_c = ref_tail_logp[s:e].to(device=dev) if has_tail else torch.zeros((e - s,), dtype=torch.float32, device=dev)
                if use_ckpt:
                    p_b, kll_b, klr_b, pgkl_b, pgt_b, oob_b, acl_b, rs_b, me_b, mlr_b = checkpoint(
                        _drgrpo_chunk_with_ref,
                        hc, w_logits, yc, mc, kmc, rc, olpc, tisc, tids_c, tlp_c, tail_c, has_tail,
                        adv_f, sc, float(eps_low), float(eps_high),
                        float(beta_struct), float(beta_thought), float(beta_action), use_cispo,
                        use_reentrant=False,
                    )
                else:
                    p_b, kll_b, klr_b, pgkl_b, pgt_b, oob_b, acl_b, rs_b, me_b, mlr_b = _drgrpo_chunk_with_ref(
                        hc, w_logits, yc, mc, kmc, rc, olpc, tisc, tids_c, tlp_c, tail_c, has_tail,
                        adv_f, sc, float(eps_low), float(eps_high),
                        float(beta_struct), float(beta_thought), float(beta_action), use_cispo,
                    )
            else:
                if use_ckpt:
                    p_b, kll_b, klr_b, pgt_b, oob_b, acl_b, rs_b, me_b, mlr_b = checkpoint(
                        _drgrpo_chunk_no_ref,
                        hc, w_logits, yc, mc, olpc, tisc, adv_f, sc, float(eps_low), float(eps_high), use_cispo,
                        use_reentrant=False,
                    )
                else:
                    p_b, kll_b, klr_b, pgt_b, oob_b, acl_b, rs_b, me_b, mlr_b = _drgrpo_chunk_no_ref(
                        hc, w_logits, yc, mc, olpc, tisc, adv_f, sc, float(eps_low), float(eps_high), use_cispo,
                    )
                pgkl_b = klr_b
            pg_sum = pg_sum + p_b
            kl_loss_sum = kl_loss_sum + kll_b
            kl_raw_sum = kl_raw_sum + klr_b
            pg_kl_raw_sum = pg_kl_raw_sum + pgkl_b
            pg_tok_sum = pg_tok_sum + pgt_b
            oob_clip_cnt = oob_clip_cnt + oob_b
            act_clip_cnt = act_clip_cnt + acl_b
            ratio_sum = ratio_sum + rs_b
            max_abs_err = torch.maximum(max_abs_err, me_b)
            max_tok_lr = torch.maximum(max_tok_lr, mlr_b)

        denom = max(float(l_norm), 1.0)
        pg_loss = pg_sum / denom
        kl_loss = kl_loss_sum / denom
        total_loss = pg_loss + kl_loss
        n_pg_active = int(round(float(pg_tok_sum.item())))
        fixed_kl = float(kl_raw_sum.item() / max(kl_w_sum, 1e-8))
        pg_kl = float(pg_kl_raw_sum.item() / max(w_sum, 1e-8))
        return total_loss, {
            "algo": algo_norm,
            "n_active": n_active,
            "n_pg_active": n_pg_active,
            "pg_seq_count": 1 if n_pg_active > 0 else 0,
            "weight_sum": w_sum,
            "kl_weight_sum": kl_w_sum,
            "pg_loss": float(pg_loss.detach().item()),
            "kl_loss": float(kl_loss.detach().item()),
            "mean_kl": fixed_kl,
            "fixed_mask_kl": fixed_kl,
            "pg_weighted_kl": pg_kl,
            "clip_count": float(oob_clip_cnt.item()),
            "active_clip_count": float(act_clip_cnt.item()),
            "clip_frac": float(oob_clip_cnt.item() / float(n_pg_active)) if n_pg_active > 0 else 0.0,
            "active_clip_frac": float(act_clip_cnt.item() / float(n_pg_active)) if n_pg_active > 0 else 0.0,
            "mean_ratio": float(ratio_sum.item() / float(n_pg_active)) if n_pg_active > 0 else 1.0,
            "max_abs_ratio_minus_1": float(max_abs_err.item()),
            "max_abs_token_log_ratio": float(max_tok_lr.item()),
        }

    # algo == "gspo": sequence-level geometric-mean importance ratio clipping
    delta_lp_sum = torch.zeros((), dtype=torch.float32, device=dev)
    kl_loss_sum = torch.zeros((), dtype=torch.float32, device=dev)
    kl_raw_sum = torch.zeros((), dtype=torch.float32, device=dev)
    pg_kl_raw_sum = torch.zeros((), dtype=torch.float32, device=dev)
    max_tok_lr = torch.zeros((), dtype=torch.float32, device=dev)

    for s in range(0, n_active, chunk):
        e = min(n_active, s + chunk)
        hc = act_h[s:e]
        yc = act_y[s:e]
        mc = act_m[s:e]
        kmc = act_kl_m[s:e]
        rc = act_r[s:e]
        olpc = act_old_lp[s:e]
        if has_ref:
            tids_c = ref_top_ids[s:e].to(device=dev)
            tlp_c = ref_top_logp[s:e].to(device=dev)
            has_tail = ref_tail_logp is not None
            tail_c = ref_tail_logp[s:e].to(device=dev) if has_tail else torch.zeros((e - s,), dtype=torch.float32, device=dev)
            if use_ckpt:
                dl_b, kll_b, klr_b, pgkl_b, mlr_b = checkpoint(
                    _gspo_chunk_with_ref,
                    hc, w_logits, yc, mc, kmc, rc, olpc, tids_c, tlp_c, tail_c, has_tail,
                    sc, float(beta_struct), float(beta_thought), float(beta_action),
                    use_reentrant=False,
                )
            else:
                dl_b, kll_b, klr_b, pgkl_b, mlr_b = _gspo_chunk_with_ref(
                    hc, w_logits, yc, mc, kmc, rc, olpc, tids_c, tlp_c, tail_c, has_tail,
                    sc, float(beta_struct), float(beta_thought), float(beta_action),
                )
        else:
            if use_ckpt:
                dl_b, kll_b, klr_b, mlr_b = checkpoint(
                    _gspo_chunk_no_ref, hc, w_logits, yc, mc, olpc, sc, use_reentrant=False
                )
            else:
                dl_b, kll_b, klr_b, mlr_b = _gspo_chunk_no_ref(hc, w_logits, yc, mc, olpc, sc)
            pgkl_b = klr_b
        delta_lp_sum = delta_lp_sum + dl_b
        kl_loss_sum = kl_loss_sum + kll_b
        kl_raw_sum = kl_raw_sum + klr_b
        pg_kl_raw_sum = pg_kl_raw_sum + pgkl_b
        max_tok_lr = torch.maximum(max_tok_lr, mlr_b)

    n_pg_active = int((act_m > 0.0).sum().item())
    has_pg = (w_sum > 0.0) and (n_pg_active > 0)
    kl_denom = max(kl_w_sum, float(w_min_gspo), 1.0)
    kl_loss = kl_loss_sum / kl_denom
    if has_pg:
        denom = max(w_sum, float(w_min_gspo), 1.0)
        mean_log_ratio = (delta_lp_sum / denom).clamp(min=-10.0, max=10.0)
        s_i = mean_log_ratio.exp()
        s_clip = s_i.clamp(min=1.0 - float(eps_seq_low), max=1.0 + float(eps_seq_high))
        # Geometric-mean sequence TIS (neutral 1.0 when token TIS weights are 1.0; log-space symmetric)
        log_tis_mean = ((act_m * act_tis_w.clamp(min=1e-6).log()).sum() / act_m.sum().clamp(min=1e-8)).clamp(-5.0, 5.0)
        tis_seq = float(log_tis_mean.exp().clamp(min=float(tis_min), max=float(tis_max)).detach().item())
        pg_loss = -tis_seq * torch.minimum(s_i * adv_f, s_clip * adv_f)
        s_val = float(s_i.detach().item())
        oob = 1.0 if (s_val < 1.0 - float(eps_seq_low) or s_val > 1.0 + float(eps_seq_high)) else 0.0
        act_clip = 1.0 if ((adv_f > 0.0 and s_val > 1.0 + float(eps_seq_high)) or (adv_f < 0.0 and s_val < 1.0 - float(eps_seq_low))) else 0.0
        pg_seq_count = 1
    else:
        # Zero-PG KL-only row: zero PG loss (never -A!) while keeping autograd graph connected for no-ref backward!
        pg_loss = delta_lp_sum * 0.0
        s_val = 1.0
        oob = 0.0
        act_clip = 0.0
        pg_seq_count = 0
    total_loss = pg_loss + kl_loss

    fixed_kl = float(kl_raw_sum.item() / max(kl_w_sum, 1e-8))
    pg_kl = float(pg_kl_raw_sum.item() / max(w_sum, 1e-8))
    return total_loss, {
        "algo": "gspo",
        "n_active": n_active,
        "n_pg_active": n_pg_active,
        "pg_seq_count": pg_seq_count,
        "weight_sum": w_sum,
        "kl_weight_sum": kl_w_sum,
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "mean_kl": fixed_kl,
        "fixed_mask_kl": fixed_kl,
        "pg_weighted_kl": pg_kl,
        "clip_count": oob,
        "active_clip_count": act_clip,
        "clip_frac": oob,
        "active_clip_frac": act_clip,
        "mean_ratio": s_val,
        "max_abs_ratio_minus_1": abs(s_val - 1.0),
        "max_abs_token_log_ratio": float(max_tok_lr.item()),
    }


# ----------------------------------------------------------------------------
# Loader
# ----------------------------------------------------------------------------
def _model_class(cfg):
    import transformers
    arch = (getattr(cfg, "architectures", None) or ["Gemma4ForConditionalGeneration"])[0]
    return getattr(transformers, arch)


def build_meta_model(cfg):
    cls = _model_class(cfg)
    with torch.device("meta"):
        model = cls._from_config(cfg, dtype=torch.bfloat16) if hasattr(cls, "_from_config") else cls(cfg)
    return model


def text_config(cfg):
    return getattr(cfg, "text_config", None) or cfg


def load_packed_model(model_dir, device="cuda", log=print, keep_towers=False):
    """Returns (model, lm (language model module), logits_weight, info dict)."""
    from safetensors import safe_open
    from transformers import AutoConfig

    t0 = time.time()
    cfg = AutoConfig.from_pretrained(model_dir)
    qcfg = getattr(cfg, "quantization_config", None)
    if qcfg is not None and not isinstance(qcfg, dict):
        qcfg = qcfg.to_dict() if hasattr(qcfg, "to_dict") else dict(qcfg)
    group = 32
    qinfo = {}
    if qcfg:
        try:
            groups = qcfg.get("config_groups", {})
            g0 = next(iter(groups.values()))
            wq = g0.get("weights", {})
            group = int(wq.get("group_size") or 32)
            qinfo = {"format": qcfg.get("format"), "num_bits": wq.get("num_bits"), "symmetric": wq.get("symmetric"),
                     "strategy": wq.get("strategy"), "group_size": group, "type": wq.get("type"),
                     "ignore_n": len(qcfg.get("ignore", []) or [])}
            assert wq.get("num_bits") == 4 and wq.get("symmetric") in (True, None), qinfo
        except StopIteration:
            pass
        try:
            delattr(cfg, "quantization_config")
        except Exception:
            cfg.quantization_config = None
    log(f"[load] quant={qinfo}")
    tcfg = text_config(cfg)

    model = build_meta_model(cfg)
    all_module_names = [n for n, _ in model.named_modules()]
    inner = model.model
    lm = inner.language_model
    lm_prefix = "model.language_model."

    # Read shard index
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = {}
        with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as sf:
            for k in sf.keys():
                weight_map[k] = "model.safetensors"
    ckpt_keys = list(weight_map)
    probe = next(k for k in ckpt_keys if re.search(r"(^|\.)layers\.0\.self_attn\.q_proj\.", k))
    ck_prefix = probe[: probe.index("layers.0.")]
    log(f"[load] ckpt text prefix '{ck_prefix}' -> '{lm_prefix}' ; n_ckpt_keys={len(ckpt_keys)}")

    def to_model_key(k):
        if k.startswith(ck_prefix):
            return lm_prefix + k[len(ck_prefix):]
        return None

    # Drop towers (text-only training) before allocation.
    dropped = []
    if not keep_towers:
        for cname, _ in list(inner.named_children()):
            if cname != "language_model":
                setattr(inner, cname, None)
                dropped.append(cname)
    tied = bool(getattr(tcfg, "tie_word_embeddings", getattr(cfg, "tie_word_embeddings", True)))
    has_lm_head_ckpt = any(k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in ckpt_keys)
    model.lm_head = nn.Identity()

    # Replace quantized linears
    qmods = sorted({to_model_key(k[: -len(".weight_packed")]) for k in ckpt_keys
                    if k.endswith(".weight_packed") and to_model_key(k) is not None})
    for n in qmods:
        parent_name, attr = n.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        old = getattr(parent, attr)
        assert isinstance(old, nn.Linear), (n, type(old))
        assert old.bias is None, n
        setattr(parent, attr, PackedInt4Linear(old.in_features, old.out_features, group, device="meta"))
    log(f"[load] quantized linears in text model: {len(qmods)} ; dropped towers: {dropped} ; tied={tied}")

    model.to_empty(device=device)

    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    loaded, skipped_tower, unknown, zp_nonzero = set(), 0, [], []
    lm_head_w = None
    by_shard = {}
    for k, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(k)
    nbytes = 0
    for shard, keys in sorted(by_shard.items()):
        with safe_open(os.path.join(model_dir, shard), framework="pt", device=str(device)) as sf:
            for k in keys:
                if k == "lm_head.weight" or k.endswith(".lm_head.weight"):
                    if not tied:
                        lm_head_w = sf.get_tensor(k)
                    continue
                mk = to_model_key(k)
                if mk is None:
                    skipped_tower += 1
                    continue
                if mk.endswith(".weight_shape"):
                    t = sf.get_tensor(k)
                    mod = model.get_submodule(mk[: -len(".weight_shape")])
                    assert tuple(int(v) for v in t.tolist()) == (mod.out_features, mod.in_features), mk
                    continue
                if mk.endswith(".weight_zero_point"):
                    t = sf.get_tensor(k)
                    if bool((t != 0).any()):
                        zp_nonzero.append(mk)
                    continue
                if mk not in targets:
                    unknown.append(mk)
                    continue
                t = sf.get_tensor(k)
                dst = targets[mk]
                assert tuple(dst.shape) == tuple(t.shape), (mk, dst.shape, t.shape)
                with torch.no_grad():
                    dst.copy_(t.to(dst.dtype) if dst.dtype != t.dtype and dst.dtype.is_floating_point else t)
                nbytes += t.numel() * t.element_size()
                loaded.add(mk)
    assert not zp_nonzero, f"non-zero zero points (asymmetric?) {zp_nonzero[:3]}"

    # Re-materialise non-persistent buffers (they were garbage after to_empty)
    lm.rotary_emb = type(lm.rotary_emb)(tcfg, device=device)
    for m in lm.modules():
        if hasattr(m, "scalar_embed_scale") and hasattr(m, "embed_scale"):
            m.embed_scale = torch.tensor(m.scalar_embed_scale, device=device)
    persistent_missing = []
    for mn, m in lm.named_modules():
        for bn, b in m._buffers.items():
            if b is None:
                continue
            full = f"{lm_prefix}{mn + '.' if mn else ''}{bn}"
            if bn in m._non_persistent_buffers_set:
                continue
            if full not in loaded:
                persistent_missing.append(full)
        for pn, _ in m._parameters.items():
            full = f"{lm_prefix}{mn + '.' if mn else ''}{pn}"
            if m._parameters[pn] is not None and full not in loaded:
                persistent_missing.append(full)
    # layer_scalar defaults to ones if absent from ckpt (it is nn.Buffer(torch.ones(1)))
    fixed = []
    for full in list(persistent_missing):
        if full.endswith(".layer_scalar"):
            with torch.no_grad():
                targets[full].fill_(1.0)
            fixed.append(full)
            persistent_missing.remove(full)
    if persistent_missing:
        raise RuntimeError(f"unloaded text-model tensors: {len(persistent_missing)} e.g. {persistent_missing[:8]}")

    for p in model.parameters():
        p.requires_grad_(False)
    w_logits = lm_head_w if lm_head_w is not None else lm.embed_tokens.weight
    info = {
        "load_s": round(time.time() - t0, 1), "quant": qinfo, "n_quant_linears": len(qmods),
        "dropped_towers": dropped, "tied_embeddings": tied, "lm_head_in_ckpt": has_lm_head_ckpt,
        "skipped_tower_keys": skipped_tower, "unknown_keys": unknown[:10], "n_unknown": len(unknown),
        "layer_scalar_defaulted": len(fixed), "loaded_tensors": len(loaded), "loaded_GB": round(nbytes / 1e9, 2),
        "ckpt_prefix": ck_prefix, "softcap": getattr(tcfg, "final_logit_softcapping", None),
        "num_layers": tcfg.num_hidden_layers, "layer_types_full": [i for i, t in enumerate(tcfg.layer_types)
                                                                   if t == "full_attention"],
        "sliding_window": tcfg.sliding_window, "attention_k_eq_v": getattr(tcfg, "attention_k_eq_v", None),
        "hidden": tcfg.hidden_size, "intermediate": tcfg.intermediate_size, "vocab": tcfg.vocab_size,
        "all_module_names_regex_hits": sum(1 for n in all_module_names if re.fullmatch(TARGET_REGEX, n)),
    }
    if unknown:
        raise RuntimeError(f"ckpt keys with no model target: {unknown[:8]}")
    return model, lm, w_logits, info
