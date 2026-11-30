#!/usr/bin/env python3
"""CPU unit tests for zero-VRAM FP64 block thin-QR + small-core SVD LoRA merging."""
from __future__ import annotations

import unittest

import torch

from q4_swe_lab.merging import spectral_merge as sm


class TestSpectralLoRAMerging(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_fp64_qr_svd_matches_dense_svd_to_machine_precision(self) -> None:
        d_out, d_in = 128, 96
        b1, a1 = torch.randn(d_out, 8), torch.randn(8, d_in)
        b2, a2 = torch.randn(d_out, 8), torch.randn(8, d_in)
        w1, w2 = 0.65, 0.35

        u, s, vh = sm.qr_svd_decompose_fp64([(b1, a1, w1), (b2, a2, w2)])
        recon_qr = (u * s.unsqueeze(0)) @ vh

        dense = w1 * (b1.double() @ a1.double()) + w2 * (b2.double() @ a2.double())
        _, s_ref, _ = torch.linalg.svd(dense, full_matrices=False)

        self.assertLess((recon_qr - dense).abs().max().item(), 1e-11)
        self.assertLess((s - s_ref[: s.numel()]).abs().max().item(), 1e-11)

    def test_signed_expo_extrapolation_alpha_gt_1_lossless(self) -> None:
        d_out, d_in = 96, 64
        b_sft, a_sft = torch.randn(d_out, 8), torch.randn(8, d_in)
        b_dpo, a_dpo = torch.randn(d_out, 8), torch.randn(8, d_in)
        alpha = 1.35  # 1 - alpha = -0.35 < 0

        u, s, vh = sm.qr_svd_decompose_fp64([
            (b_sft, a_sft, 1.0 - alpha),
            (b_dpo, a_dpo, alpha),
        ])
        self.assertTrue(torch.isfinite(s).all().item())
        dense_target = (1.0 - alpha) * (b_sft.double() @ a_sft.double()) + alpha * (b_dpo.double() @ a_dpo.double())
        recon = (u * s.unsqueeze(0)) @ vh
        self.assertLess((recon - dense_target).abs().max().item(), 1e-11)

        # Norm-balanced multi-rank export at r=16 (exact rank) and r=8 (truncated)
        b16, a16, stats16 = sm.materialize_balanced_rank_factors(u, s, vh, r_out=16, alpha_out=32, out_dtype=torch.float32)
        self.assertAlmostEqual(stats16["eta"], 1.0, places=6)
        self.assertLess(((2.0 * (b16 @ a16)).double() - dense_target).abs().max().item(), 1e-4)

        b8, a8, stats8 = sm.materialize_balanced_rank_factors(u, s, vh, r_out=8, alpha_out=16, out_dtype=torch.bfloat16)
        self.assertEqual(b8.dtype, torch.bfloat16)
        self.assertEqual(a8.dtype, torch.bfloat16)
        self.assertGreater(stats8["eta"], 0.5)
        self.assertLessEqual(stats8["eta"], 1.0001)
        # Balanced Frobenius norms between B and A
        ratio = b8.float().norm().item() / max(a8.float().norm().item(), 1e-9)
        self.assertAlmostEqual(ratio, 1.0, delta=0.05)

    def test_soft_threshold_denoising_and_zero_energy_edge_case(self) -> None:
        s = torch.tensor([4.0, 2.0, 0.3, 0.05], dtype=torch.float64)
        s_den = sm.apply_singular_soft_threshold(s, soft_threshold=0.5)
        self.assertEqual(s_den.tolist(), [3.5, 1.5, 0.0, 0.0])

        u, sz, vh = sm.qr_svd_decompose_fp64([(torch.zeros(32, 4), torch.zeros(4, 32), 1.0)])
        b_out, a_out, stats = sm.materialize_balanced_rank_factors(u, sz, vh, r_out=4, alpha_out=8)
        self.assertTrue(torch.isfinite(b_out).all().item())
        self.assertTrue(torch.isfinite(a_out).all().item())
        self.assertEqual(b_out.abs().max().item(), 0.0)

    def test_adapter_dir_name_guard_rejects_gemma4_substring(self) -> None:
        self.assertEqual(sm.validate_adapter_dir_name("/tmp/swe_s2_wise065_r8"), "swe_s2_wise065_r8")
        with self.assertRaises(ValueError):
            sm.validate_adapter_dir_name("/tmp/gemma4_adapter_r8")


if __name__ == "__main__":
    unittest.main()
