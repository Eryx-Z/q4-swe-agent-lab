#!/usr/bin/env python3
"""CPU unit tests for PackedInt4Linear, query-chunked SDPA, Regional ASFT, and Stage 2 Forked MPO."""
from __future__ import annotations

import re
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from q4_swe_lab.training import packed_int4_lora as g4
from q4_swe_lab.training import stage1_asft as s1
from q4_swe_lab.training import stage2_mpo as s2


def _pack_int4_ref(w_int8: torch.Tensor) -> torch.Tensor:
    """Pack int8 values in [-8, 7] into compressed-tensors int32 layout along in_features."""
    out_f, in_f = w_int8.shape
    assert in_f % 8 == 0
    u = (w_int8.to(torch.int32) + 8).view(out_f, in_f // 8, 8)
    packed = torch.zeros((out_f, in_f // 8), dtype=torch.int32)
    for j in range(8):
        packed |= (u[:, :, j] & 0xF) << (4 * j)
    return packed


class TestPackedInt4AndLoRA(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_packed_int4_forward_backward_matches_dense_linear(self) -> None:
        in_f, out_f, group = 64, 48, 32
        w_q = torch.randint(-8, 8, (out_f, in_f), dtype=torch.int8)
        scale = torch.randn(out_f, in_f // group, dtype=torch.float32) * 0.05
        packed = _pack_int4_ref(w_q)

        layer = g4.PackedInt4Linear(in_f, out_f, group_size=group, scale_dtype=torch.float32)
        layer.weight_packed.copy_(packed)
        layer.weight_scale.copy_(scale)

        w_ref = g4.dequant_packed_int4(packed, scale, out_f, in_f, group, dtype=torch.float32)
        x1 = torch.randn(2, 16, in_f, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)

        y1 = layer(x1)
        y2 = F.linear(x2, w_ref)
        self.assertLess((y1 - y2).abs().max().item(), 1e-6)

        y1.sum().backward()
        y2.sum().backward()
        self.assertLess((x1.grad - x2.grad).abs().max().item(), 1e-5)

    def test_target_regex_skips_global_kv_and_hits_800_tensors(self) -> None:
        matched = []
        for layer_idx in range(60):
            for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                name = f"model.language_model.layers.{layer_idx}.{proj}"
                if re.fullmatch(g4.TARGET_REGEX, name):
                    matched.append(name)
        self.assertEqual(len(matched), 400)  # 800 A/B tensors
        for g_idx in g4.GLOBAL_LAYERS_31B:
            self.assertNotIn(f"model.language_model.layers.{g_idx}.self_attn.k_proj", matched)
            self.assertNotIn(f"model.language_model.layers.{g_idx}.self_attn.v_proj", matched)
            self.assertIn(f"model.language_model.layers.{g_idx}.self_attn.q_proj", matched)

    def test_lora_orthogonal_init_and_zero_vram_reference_toggle(self) -> None:
        base = nn.Linear(64, 48, bias=False)
        lora = g4.LoRALinear(base, r=8, alpha=16, dropout=0.0, init_mode="orthogonal")
        gram = lora.lora_A @ lora.lora_A.T
        eye = torch.eye(8) / 3.0
        self.assertLess((gram - eye).abs().max().item(), 1e-5)
        self.assertLess(g4.lora_gram_reg_loss(lora).item(), 1e-10)

        with torch.no_grad():
            lora.lora_B.normal_(0.0, 0.1)
        x = torch.randn(1, 8, 64)
        y_on = lora(x)
        with g4.lora_disabled(lora):
            y_off = lora(x)
        y_base = base(x)
        self.assertLess((y_off - y_base).abs().max().item(), 1e-6)
        self.assertGreater((y_on - y_off).abs().max().item(), 1e-3)

    def test_qchunk_attention_block_diagonal_doc_isolation(self) -> None:
        class _DummyAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_key_value_groups = 1
                self.sliding_window = 6

        mod = _DummyAttn()
        B, H, L, D = 1, 2, 16, 16
        q = torch.randn(B, H, L, D, requires_grad=True)
        k = torch.randn(B, H, L, D, requires_grad=True)
        v = torch.randn(B, H, L, D, requires_grad=True)
        doc_ids = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)
        pos_ids = torch.tensor([list(range(8)) + list(range(8))], dtype=torch.long)

        out_packed, _ = g4.qchunk_attention(
            mod, q, k, v, attention_mask=None, sliding_window=6, doc_ids=doc_ids, position_ids=pos_ids
        )
        out_doc0, _ = g4.qchunk_attention(
            mod, q[:, :, :8], k[:, :, :8], v[:, :, :8], attention_mask=None, sliding_window=6
        )
        out_doc1, _ = g4.qchunk_attention(
            mod, q[:, :, 8:], k[:, :, 8:], v[:, :, 8:], attention_mask=None, sliding_window=6
        )
        self.assertLess((out_packed[:, :8] - out_doc0).abs().max().item(), 1e-5)
        self.assertLess((out_packed[:, 8:] - out_doc1).abs().max().item(), 1e-5)

    def test_selective_asft_loss_softcap_and_nan_safety(self) -> None:
        B, L, H, V = 1, 16, 32, 128
        h = torch.randn(B, L, H, requires_grad=True)
        h_ref = h.detach() + 0.05 * torch.randn(B, L, H)
        w_lm = torch.randn(V, H) * 0.1
        labels = torch.full((B, L), -100, dtype=torch.long)
        labels[0, 4:14] = torch.randint(0, V, (10,))
        region_ids = torch.zeros((B, L), dtype=torch.long)
        region_ids[0, 4:6] = 1
        region_ids[0, 6:10] = 2
        region_ids[0, 10:14] = 3

        loss_sum, w_sum, stats = g4.selective_asft_loss(
            h, w_lm, labels, region_ids=region_ids, h_ref_active=h_ref[0, 3:13],
            softcap=30.0, top_k=16, beta_thought=0.18, beta_action=0.08, chunk=4,
            region_weight_struct=1.0, region_weight_thought=0.35, region_weight_action=1.0,
        )
        self.assertTrue(torch.isfinite(loss_sum).item())
        self.assertGreater(w_sum.item(), 0.0)
        self.assertGreaterEqual(stats["kl_sum"], 0.0)
        (loss_sum / w_sum).backward()
        self.assertTrue(torch.isfinite(h.grad).all().item())

    def test_stage1_curriculum_packing_and_stage2_forked_mpo_loss(self) -> None:
        samples = [
            s1.Stage1Sample(
                sample_id=f"s{i}",
                instance_id=f"clean__pkg-{i}",
                curriculum_tier="easy" if i < 4 else "hard",
                task_weight=1.0,
                input_ids=[1, 2, 3, 4],
                labels=[-100, 2, 3, 4],
                loss_weights=[0.0, 1.0, 1.0, 1.0],
                region_ids=[0, 1, 2, 3],
            )
            for i in range(10)
        ]
        bins = s1.pack_epoch_with_curriculum(samples, max_seq_len=12, warmup_easy_frac=0.2, pack_window=8, seed=42)
        self.assertGreater(len(bins), 0)
        self.assertEqual(sum(len(b.sample_ids) for b in bins), len(samples))

        # Stage 2 Safe-Forked-MPO pair loss & Step-0 zero-delta identity
        pol_c = torch.tensor(-10.0, requires_grad=True)
        pol_r = torch.tensor(-10.0, requires_grad=True)
        loss, metrics = s2.compute_safe_forked_mpo_pair_loss(
            pol_c, -10.0, 100.0, pol_r, -10.0, 100.0, beta=2.2, w_min_pair=64.0
        )
        self.assertTrue(torch.isfinite(loss).item())
        self.assertAlmostEqual(metrics["delta_c"], 0.0, places=6)
        self.assertAlmostEqual(metrics["delta_r"], 0.0, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pol_c.grad).item())

        bco_loss, bco_metrics = s2.compute_bco_local_loss(
            torch.tensor(-5.0, requires_grad=True), -5.2, 40.0, bco_label=1, mu_ema=0.0
        )
        self.assertTrue(torch.isfinite(bco_loss).item())
        self.assertGreater(bco_metrics["delta_bco"], 0.0)


if __name__ == "__main__":
    unittest.main()
