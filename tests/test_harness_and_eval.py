#!/usr/bin/env python3
"""CPU unit tests for inference-time harness auditing, compaction/latency modeling, and McNemar evaluation."""
from __future__ import annotations

import unittest
from pathlib import Path

from q4_swe_lab.harness import compaction_analysis as ca
from q4_swe_lab.harness import eval_funnel as ef
from q4_swe_lab.harness import prompt_audit as pa

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = REPO_ROOT / "configs" / "harness"


class TestHarnessAndEval(unittest.TestCase):
    def test_canonical_5tool_harness_bundle_passes_audit(self) -> None:
        report = pa.audit_harness_bundle(
            HARNESS_DIR / "agent_5tool_editguard.yaml",
            HARNESS_DIR / "eval_budget.yaml",
        )
        self.assertTrue(report.passed, f"Harness audit failed: {report.errors}")
        self.assertEqual(report.tools, pa.MINIMAL_FIVE_TOOLS)
        self.assertEqual(report.placeholders, ("{hints?}", "{problem_description}"))
        self.assertEqual(report.sampling["top_k"], 64)
        self.assertEqual(report.sampling["thinking_config"]["thinking_budget"], 3584)

    def test_all_harness_prompt_candidates_pass_hygiene_and_size_bounds(self) -> None:
        for fname, cap in (
            ("system_5tool_editguard.md", 6144),
            ("system_5tool_compact.md", 4200),
            ("system_5tool_fast_compound.md", 6144),
        ):
            txt = (HARNESS_DIR / "prompts" / fname).read_text(encoding="utf-8")
            errs = pa.audit_prompt_text(txt, max_bytes=cap)
            self.assertEqual(errs, [], f"{fname} failed audit: {errs}")

    def test_orthogonal_temperature_ablation_configs(self) -> None:
        res = pa.verify_orthogonal_sampling_ablation(
            [
                HARNESS_DIR / "sampling_t02_k64_tb2048.yaml",
                HARNESS_DIR / "sampling_t06_k64_tb2048.yaml",
                HARNESS_DIR / "sampling_t10_k64_tb2048.yaml",
            ],
            varying_key="temperature",
        )
        self.assertTrue(res["orthogonal"])
        self.assertEqual(sorted(res["values"].values()), [0.2, 0.6, 1.0])

    def test_exact_mcnemar_and_rung0_kl_screening(self) -> None:
        # Identical outcomes -> p = 1.0
        st_tie = ef.exact_mcnemar_test([True, False, True], [True, False, True])
        self.assertEqual(st_tie.b_lora_only, 0)
        self.assertEqual(st_tie.c_base_only, 0)
        self.assertAlmostEqual(st_tie.p_two_sided_exact, 1.0, places=6)

        # Strongly asymmetric 8 wins vs 0 losses -> two-sided p = 2 * 0.5^8 = 1/128
        st_win = ef.exact_mcnemar_test([False] * 8 + [True] * 2, [True] * 10)
        self.assertEqual(st_win.b_lora_only, 8)
        self.assertEqual(st_win.c_base_only, 0)
        self.assertAlmostEqual(st_win.p_two_sided_exact, 2.0 / 256.0, places=6)

        r0 = ef.evaluate_rung0_offline_kl({0.5: 0.05, 0.65: 0.14, 0.8: 0.21, 1.0: 0.40})
        self.assertTrue(r0.passed)
        self.assertEqual(r0.selected_lambdas, [0.65, 0.8])

    def test_latency_and_compaction_projection(self) -> None:
        recs = [
            ca.TrajectoryMetrics("t1", resolved=True, duration_s=200.0, completion_tokens=4000, max_prompt_tokens=15000, tool_calls=18, edit_calls=2, edit_errors=0),
            ca.TrajectoryMetrics("t2", resolved=True, duration_s=360.0, completion_tokens=7000, max_prompt_tokens=16000, tool_calls=28, edit_calls=3, edit_errors=1),
            ca.TrajectoryMetrics("t3", resolved=False, duration_s=400.0, completion_tokens=9000, max_prompt_tokens=12000, tool_calls=30, edit_calls=5, edit_errors=1),
        ]
        # Base r=0: t2 projects to 360 * 1.2 = 432s > 420s cap -> drops from 2 raw to 1 capped
        s_base = ca.summarize_latency_constrained_eval(recs, lora_rank=0, hw_scale=1.2, per_task_cap_s=420.0)
        self.assertEqual(s_base.raw_solved, 2)
        self.assertEqual(s_base.capped_solved, 1)
        self.assertEqual(s_base.compaction_triggered, 2)
        self.assertAlmostEqual(s_base.edit_error_rate, 0.2, places=6)

        # LoRA r=8 adds 1.06x decode tax on 85% decode fraction
        d_base = ca.project_task_duration_s(300.0, lora_rank=0, hw_scale=1.2)
        d_r8 = ca.project_task_duration_s(300.0, lora_rank=8, hw_scale=1.2)
        self.assertGreater(d_r8, d_base)

    def test_zero_secrets_across_repository(self) -> None:
        hits = pa.scan_directory_for_secrets(REPO_ROOT)
        self.assertEqual(hits, [], f"Accidental secret pattern detected: {hits}")


if __name__ == "__main__":
    unittest.main()
