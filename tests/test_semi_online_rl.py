#!/usr/bin/env python3
"""CPU unit tests for single-GPU semi-online RL rewards, RLOO advantages, TIS/drift, and safety guards."""
from __future__ import annotations

import unittest

import torch

from q4_swe_lab.rl import reward_and_data as rl_d
from q4_swe_lab.rl import train_semi_online_rl as rl_t
from q4_swe_lab.training import packed_int4_lora as g4


class TestSemiOnlineRL(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)

    def test_verifiable_reward_enforces_redlines_before_pass_credit(self) -> None:
        clean_pass = {
            "resolved": True,
            "patch": "diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
            "messages": [
                {"role": "assistant", "tool_calls": [{"function": {"name": "submit_patch", "arguments": {}}}]},
            ],
        }
        r_ok = rl_d.compute_verifiable_reward(clean_pass)
        self.assertGreater(r_ok["reward_total"], 0.8)
        self.assertFalse(r_ok["audit_flags"]["redline_violated"])
        self.assertTrue(r_ok["audit_flags"]["clean_pass"])

        # Touching tests/ on an otherwise passing patch must trigger redline rejection
        bad_pass = {
            "resolved": True,
            "patch": (
                "diff --git a/tests/test_core.py b/tests/test_core.py\n"
                "--- a/tests/test_core.py\n+++ b/tests/test_core.py\n@@ -1 +1 @@\n-assert False\n+assert True\n"
            ),
            "messages": [],
        }
        r_bad = rl_d.compute_verifiable_reward(bad_pass)
        self.assertTrue(r_bad["audit_flags"]["redline_violated"])
        self.assertTrue(r_bad["audit_flags"]["protected_touched"])
        self.assertLessEqual(r_bad["reward_total"], 0.0)

    def test_clean_pass_efficiency_bonus_rewards_concise_clean_passes_only(self) -> None:
        base_patch = (
            "diff --git a/pkg/core.py b/pkg/core.py\n"
            "--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        )
        fast_clean = {
            "resolved": True,
            "patch": base_patch,
            "billable_tool_calls": 16,
            "thought_token_lengths": [1500, 1500],
            "messages": [
                {"role": "assistant", "tool_calls": [{"function": {"name": "submit_patch", "arguments": {}}}]},
            ],
        }
        slow_clean = {
            "resolved": True,
            "patch": base_patch,
            "billable_tool_calls": 32,
            "thought_token_lengths": [4500, 4500],
            "messages": [
                {"role": "assistant", "tool_calls": [{"function": {"name": "submit_patch", "arguments": {}}}]},
            ],
        }
        failed = {
            "resolved": False,
            "patch": base_patch,
            "billable_tool_calls": 12,
            "thought_token_lengths": [1000],
            "messages": [],
        }
        r_fast = rl_d.compute_verifiable_reward(fast_clean, clean_pass_efficiency_bonus_max=0.12)
        r_slow = rl_d.compute_verifiable_reward(slow_clean, clean_pass_efficiency_bonus_max=0.12)
        r_fail = rl_d.compute_verifiable_reward(failed, clean_pass_efficiency_bonus_max=0.12)
        self.assertAlmostEqual(r_fast["efficiency_bonus"], 0.12, places=6)
        self.assertAlmostEqual(r_fast["reward_total"], 1.12, places=6)
        self.assertAlmostEqual(r_slow["efficiency_bonus"], 0.0, places=6)
        self.assertAlmostEqual(r_slow["reward_total"], 1.0, places=6)
        self.assertAlmostEqual(r_fail["efficiency_bonus"], 0.0, places=6)
        self.assertLessEqual(r_fail["reward_total"], 0.0)

    def test_rloo_group_advantages_zero_mean_and_degenerate_detection(self) -> None:
        adv, is_valid = rl_d.compute_rloo_group_advantages([1.0, 1.0, 0.0, 0.0])
        self.assertTrue(is_valid)
        self.assertAlmostEqual(sum(adv), 0.0, places=6)
        self.assertGreater(adv[0], 0.0)
        self.assertLess(adv[2], 0.0)

        adv_zero, is_valid_zero = rl_d.compute_rloo_group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(is_valid_zero)
        self.assertEqual(adv_zero, [0.0, 0.0, 0.0, 0.0])

    def test_tis_clamping_separated_from_replay_drift_diagnostic(self) -> None:
        old_lp = [-1.0, -2.0, -0.5, -1.5]
        # Behavior logprobs shifted slightly -> TIS clamped in [0.5, 2.0]
        beh_lp = [-1.0, -3.5, -0.4, -0.1]
        tis, diffs, diag = rl_d.compute_logprob_drift_and_tis(
            old_lp, beh_lp, compute_tis=True, tis_min=0.5, tis_max=2.0
        )
        self.assertEqual(len(tis), 4)
        self.assertTrue(all(0.5 <= w <= 2.0 for w in tis))
        self.assertEqual(diag["coverage_frac"], 1.0)

        # Replay diagnostic with missing logprobs reports 0 coverage
        tis_none, _, diag_none = rl_d.compute_logprob_drift_and_tis(old_lp, None, compute_tis=False)
        self.assertEqual(tis_none, [1.0] * 4)
        self.assertEqual(diag_none["coverage_frac"], 0.0)

    def test_per_class_bco_ema_tracker_does_not_bias_missing_class(self) -> None:
        tracker = rl_t.PerClassBcoEmaTracker(momentum=0.9, clamp_abs=0.5)
        self.assertEqual(tracker.mu, 0.0)
        tracker.update_pos(0.20)
        self.assertAlmostEqual(tracker.mu, 0.20, places=6)
        tracker.update_neg(-0.10)
        self.assertAlmostEqual(tracker.mu, 0.05, places=6)

    def test_selective_rl_loss_drgrpo_and_cispo_finite_and_backward(self) -> None:
        B, L, H, V = 1, 14, 32, 96
        h = torch.randn(B, L, H, requires_grad=True)
        w_lm = torch.randn(V, H) * 0.1
        labels = torch.full((B, L), -100, dtype=torch.long)
        labels[0, 3:13] = torch.randint(0, V, (10,))
        loss_mask = torch.zeros((B, L), dtype=torch.float32)
        loss_mask[0, 3:13] = 1.0
        region_ids = torch.zeros((B, L), dtype=torch.long)
        region_ids[0, 3:5] = 1
        region_ids[0, 5:9] = 2
        region_ids[0, 9:13] = 3

        with torch.no_grad():
            b_idx, pos_idx, act_y, _, _ = g4.extract_active_positions(
                labels, loss_weights=loss_mask, region_ids=region_ids
            )
            act_h = h.detach()[:, :-1, :][b_idx, pos_idx]
            old_lp = g4.precompute_active_policy_logprobs(act_h, w_lm, act_y, softcap=30.0, chunk=4)

        for algo in ("drgrpo", "gspo", "cispo"):
            h_var = h.detach().clone().requires_grad_(True)
            loss, stats = g4.selective_rl_loss(
                h_var, w_lm, labels, loss_mask, region_ids, old_lp, advantage=0.5,
                algo=algo, softcap=30.0, chunk=4,
            )
            self.assertTrue(torch.isfinite(loss).item(), f"{algo} loss not finite")
            loss.backward()
            self.assertTrue(torch.isfinite(h_var.grad).all().item(), f"{algo} grad not finite")


if __name__ == "__main__":
    unittest.main()
