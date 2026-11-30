#!/usr/bin/env python3
"""Local Gate-1/Gate-2 validation of an exported Gemma 4 31B PEFT BF16 LoRA adapter dir.

Strict checks enforced:
  * Directory name matches `[A-Za-z0-9][A-Za-z0-9._-]*` and NEVER contains `"gemma4"` (case-insensitive)
  * `r in {8, 16, 32}` and `lora_alpha == 2 * r`
  * `use_rslora == False`, `use_dora == False`, `bias == "none"`, `modules_to_save is None`,
    `lora_dropout == 0.0`, exact match against `g4lora.adapter_config_template(base_model, r, 2 * r)`
  * Exactly 800 tensors across 60 layers (zero `k_proj`/`v_proj` on global layers {5,11,...,59})
    and exact parameter count `r * 7,577,600` (unless `--model-config` is explicitly supplied
    for tiny synthetic unit-test models)
  * Pure `torch.bfloat16` tensors, all finite, matching `target_modules` regex
  * Non-zero trained increment (`nonzero_lora_B > 0` and `max_abs > 0.0`) required by default;
    pass `--allow-zero-b` ONLY for Step-0 untrained structural smoke checks.

Usage: validate_adapter.py <adapter_dir> [--model-config <config.json>] [--allow-zero-b]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys

import torch

from q4_swe_lab.training import packed_int4_lora as g4lora

ALLOWED_RANKS = {8, 16, 32}
PARAMS_PER_RANK_31B = 7_577_600
DEFAULT_BASE_MODEL = "google/gemma-4-31B-it-qat-w4a16-ct"


def _expected_spec_from_model_config(model_config_path: str) -> tuple[int, set[int], int]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(os.path.dirname(os.path.abspath(model_config_path))
                                    if os.path.isfile(model_config_path) else model_config_path)
    try:
        delattr(cfg, "quantization_config")
    except Exception:
        cfg.quantization_config = None
    tcfg = g4lora.text_config(cfg)
    num_layers = int(tcfg.num_hidden_layers)
    global_layers = {i for i, lt in enumerate(tcfg.layer_types) if lt == "full_attention"}
    model = g4lora.build_meta_model(cfg)
    params_per_rank = 0
    for n, m in model.named_modules():
        if not re.fullmatch(g4lora.TARGET_REGEX, n):
            continue
        _, attr = n.rsplit(".", 1)
        if g4lora._is_k_eq_v_global_kv_proj(model, n, attr):
            continue
        params_per_rank += int(m.in_features + m.out_features)
    return num_layers, global_layers, params_per_rank


def validate_adapter(
    adapter_dir: str,
    model_config: str | None = None,
    allow_zero_b: bool = False,
) -> dict:
    name = os.path.basename(os.path.normpath(adapter_dir))
    res: dict = {"dir": adapter_dir}
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        cfg = json.load(f)

    r_raw = cfg.get("r")
    rank_allowed = isinstance(r_raw, int) and not isinstance(r_raw, bool) and r_raw in ALLOWED_RANKS
    r = int(r_raw) if rank_allowed else -1
    alpha_raw = cfg.get("lora_alpha")
    alpha_equals_2r = rank_allowed and isinstance(alpha_raw, int) and not isinstance(alpha_raw, bool) and (alpha_raw == 2 * r)

    tmpl_r = r if rank_allowed else 16
    tmpl_alpha = (2 * r) if rank_allowed else 32
    tmpl = g4lora.adapter_config_template(DEFAULT_BASE_MODEL, r=tmpl_r, alpha=tmpl_alpha)
    res["rank_allowed"] = bool(rank_allowed)
    res["alpha_equals_2r"] = bool(alpha_equals_2r)
    res["use_rslora_false"] = (cfg.get("use_rslora") is False)
    res["config_equals_template"] = (cfg == tmpl) and rank_allowed and alpha_equals_2r
    res["config_diff"] = {
        k: (cfg.get(k), tmpl.get(k))
        for k in set(cfg) | set(tmpl)
        if cfg.get(k) != tmpl.get(k)
    }

    if model_config is not None:
        num_layers, global_layers, params_per_rank = _expected_spec_from_model_config(model_config)
    else:
        num_layers, global_layers, params_per_rank = 60, g4lora.GLOBAL_LAYERS_31B, PARAMS_PER_RANK_31B
    expected_tensors = sum(2 * (5 if i in global_layers else 7) for i in range(num_layers))
    expected_params = (r * params_per_rank) if rank_allowed else None

    st = os.path.join(adapter_dir, "adapter_model.safetensors")
    file_bytes = os.path.getsize(st)
    res["bytes"] = file_bytes
    keys, dtypes, shapes = [], set(), {}
    nz_B, nonfinite, maxabs = 0, 0, 0.0
    shape_2d_ok = True
    _DTYPE_MAP = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    # Stream tensors via standard file I/O instead of mmap so validating a 485 MB r=32
    # adapter never accumulates 485 MB of file-backed mmap pages in process RSS (<250 MB peak).
    with open(st, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        items = [(k, v) for k, v in header.items() if k != "__metadata__"]
        items.sort(key=lambda kv: kv[1]["data_offsets"][0])
        for k, meta in items:
            keys.append(k)
            dt_str = meta["dtype"]
            torch_dt = _DTYPE_MAP.get(dt_str)
            dtypes.add(str(torch_dt) if torch_dt is not None else dt_str)
            shp = [int(d) for d in meta["shape"]]
            shapes[k] = shp
            if len(shp) != 2:
                shape_2d_ok = False
            s_off, e_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nbytes = e_off - s_off
            f.seek(data_base + s_off)
            raw = bytearray(f.read(nbytes))
            if torch_dt is None or len(raw) != nbytes:
                nonfinite += 1
                continue
            t = torch.frombuffer(raw, dtype=torch_dt).view(shp)
            tf = t.float()
            if not torch.isfinite(tf).all():
                nonfinite += 1
            if tf.numel() > 0:
                maxabs = max(maxabs, float(tf.abs().max()))
            if k.endswith("lora_B.weight") and bool(tf.ne(0).any()):
                nz_B += 1
            del t, tf, raw

    chk = g4lora.check_export_keys(keys, global_layers=global_layers, num_layers=num_layers)
    r_vals = {
        s[0] for k, s in shapes.items() if len(s) == 2 and k.endswith("lora_A.weight")
    } | {
        s[1] for k, s in shapes.items() if len(s) == 2 and k.endswith("lora_B.weight")
    }
    mods_a = {k[len("base_model.model."): -len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")}
    mods_b = {k[len("base_model.model."): -len(".lora_B.weight")] for k in keys if k.endswith(".lora_B.weight")}
    mods = {k[len("base_model.model."):].rsplit(".lora_", 1)[0] for k in keys if k.startswith("base_model.model.") and ".lora_" in k}
    paired_ab_ok = (mods_a == mods_b) and (2 * len(mods_a) == len(keys))
    target_re = cfg.get("target_modules", "")
    regex_ok = isinstance(target_re, str) and bool(mods) and all(re.fullmatch(target_re, m) for m in mods)
    name_ok = ("gemma4" not in name.lower()) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name))
    total_params = sum(torch.Size(s).numel() for s in shapes.values())
    nonzero_ok = True if allow_zero_b else (nz_B > 0 and maxabs > 0.0)

    res.update({
        "n_tensors": len(keys),
        "expected_tensors": expected_tensors,
        "key_check": chk,
        "paired_ab_ok": bool(paired_ab_ok),
        "dtypes": sorted(dtypes),
        "ranks": sorted(r_vals),
        "nonzero_lora_B": nz_B,
        "allow_zero_b": bool(allow_zero_b),
        "nonzero_weight_ok": bool(nonzero_ok),
        "nonfinite_tensors": nonfinite,
        "max_abs": maxabs,
        "params": total_params,
        "expected_params": expected_params,
        "regex_matches_all_modules": bool(regex_ok),
        "name_ok": bool(name_ok),
    })

    ok = (
        res["config_equals_template"]
        and res["rank_allowed"]
        and res["alpha_equals_2r"]
        and res["use_rslora_false"]
        and shape_2d_ok
        and paired_ab_ok
        and len(keys) == expected_tensors
        and chk["n_bad"] == 0
        and not chk["kv_on_global"]
        and chk["layers_present"] == num_layers
        and res["dtypes"] == ["torch.bfloat16"]
        and res["ranks"] == [r]
        and nonfinite == 0
        and nonzero_ok
        and res["regex_matches_all_modules"]
        and res["name_ok"]
        and total_params == expected_params
    )
    res["PASS"] = bool(ok)
    res["note_nonzero_B"] = (
        "nonzero_lora_B > 0 and max_abs > 0 enforced by default (use --allow-zero-b only for Step-0 structural checks)"
    )
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate exported PEFT BF16 LoRA adapter directory.")
    ap.add_argument("adapter_dir", help="Path to adapter directory containing adapter_config.json & adapter_model.safetensors")
    ap.add_argument("--model-config", default=None, help="Optional config.json path for tiny synthetic model validation")
    ap.add_argument("--allow-zero-b", action="store_true", help="Allow all-zero lora_B (Step-0 structure-only smoke test)")
    args = ap.parse_args(argv)
    res = validate_adapter(args.adapter_dir, model_config=args.model_config, allow_zero_b=args.allow_zero_b)
    print(json.dumps(res, indent=1))
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
